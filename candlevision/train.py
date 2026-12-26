"""Step 5: train the model.

    python -m candlevision.train --epochs 15 --ensemble 3
    python -m candlevision.train --model resnet18 --lr 1e-4 --batch-size 256
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from .config import add_args, from_args
from .dataset import load_splits
from .model import build_model, save_checkpoint
from .render import add_jitter, render


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class Batches:
    """Holds the prices on the GPU and draws the images only when they are needed."""

    def __init__(self, windows, cfg, device):
        self.cfg, self.device = cfg, device
        self.ohlc = torch.from_numpy(windows.ohlc).to(device)
        self.end = torch.from_numpy(windows.end).to(device)
        self.y = torch.from_numpy(windows.label).to(device)
        self.steps = torch.arange(-cfg.window + 1, 1, device=device)

    def loop(self, train):
        n = len(self.end)
        order = torch.randperm(n, device=self.device) if train else torch.arange(n, device=self.device)
        size = self.cfg.batch_size
        for i in range(0, n, size):
            idx = order[i:i + size]
            if train and len(idx) < 2:
                continue   # BatchNorm cannot train on a single image
            x = self.ohlc[self.end[idx][:, None] + self.steps]
            if train:
                x = add_jitter(x, self.cfg.jitter)
            images = render(x, self.cfg.img_height, self.cfg.candle_px)
            yield images.contiguous(memory_format=torch.channels_last), self.y[idx]


@torch.no_grad()
def predict_proba(models, windows, cfg, device):
    """Average score of all models in the ensemble, one number from 0 to 1 per window."""
    out = []
    for m in models:
        m.eval()
    for x, _ in Batches(windows, cfg, device).loop(train=False):
        out.append(torch.stack([torch.sigmoid(m(x)) for m in models]).mean(0).float().cpu())
    return torch.cat(out).numpy()


def train_one(train_w, val_w, cfg, device, seed):
    torch.manual_seed(seed)
    model = build_model(cfg).to(device, memory_format=torch.channels_last)
    data = Batches(train_w, cfg, device)
    steps = int(np.ceil(len(train_w) / cfg.batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps + 1, pct_start=0.15)
    # If 53% of samples went up, count each "up" sample a bit less. Otherwise "always say up" looks smart.
    up = float(train_w.label.mean())
    w_up, w_down = 0.5 / up, 0.5 / (1 - up)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler(enabled=device == "cuda")   # mixed precision: faster on GPU

    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        total, seen = 0.0, 0
        for x, y in data.loop(train=True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = (loss_fn(model(x), y) * torch.where(y == 1, w_up, w_down)).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
            seen += len(y)

        p = np.clip(predict_proba([model], val_w, cfg, device), 1e-6, 1 - 1e-6)
        y = val_w.label
        w = np.where(y == 1, w_up, w_down)
        val_loss = float(np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=w))
        row = dict(seed=seed, epoch=epoch, train_loss=total / seen, val_loss=val_loss,
                   val_auc=float(roc_auc_score(y, p)), val_acc=float(((p > 0.5) == y).mean()))
        history.append(row)
        better = val_loss < best
        print(f"seed {seed} epoch {epoch:2d}  train loss {row['train_loss']:.4f}  val loss {val_loss:.4f}  "
              f"val AUC {row['val_auc']:.4f}  val acc {row['val_acc']:.2%}  {time.time() - t0:.0f}s"
              f"{'  <- best' if better else ''}", flush=True)
        if better:
            best, wait = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                print("Early stop: validation loss is not getting better.")
                break
    model.load_state_dict(best_state)
    return model, best_state, history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/prices.csv.gz")
    ap.add_argument("--out", default="models/my_model.pt")
    add_args(ap, ["window", "horizon", "model", "epochs", "batch_size", "lr", "weight_decay", "dropout",
                  "patience", "jitter", "deadband", "stride", "ensemble", "zone_frac", "seed"])
    a = ap.parse_args()
    cfg, device = from_args(a), get_device()
    print("Device:", device)

    train_w, val_w, _ = load_splits(a.data, cfg)     # the test set is not touched here
    train_w = train_w[np.arange(len(train_w)) % cfg.stride == 0]
    train_w = train_w[np.abs(train_w.ret) > cfg.deadband * train_w.vol]
    print(f"Training on {len(train_w):,} windows after removing tiny moves")

    models, states, history = [], [], []
    for k in range(cfg.ensemble):
        m, s, h = train_one(train_w, val_w, cfg, device, cfg.seed + k)
        models.append(m), states.append(s), history.extend(h)

    # Choose the zones on VALIDATION data. Choosing them on test data would be cheating.
    p = predict_proba(models, val_w, cfg, device)
    zones = {"sell": float(np.quantile(p, cfg.zone_frac)), "buy": float(np.quantile(p, 1 - cfg.zone_frac))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(a.out, cfg, states, zones)
    Path(a.out).with_suffix(".history.json").write_text(json.dumps(history, indent=1))
    print(f"Saved {a.out}   SELL zone: score <= {zones['sell']:.3f}   BUY zone: score >= {zones['buy']:.3f}")
    print(f"Next: python -m candlevision.evaluate --model {a.out}")


if __name__ == "__main__":
    main()
