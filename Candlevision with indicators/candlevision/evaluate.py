"""Step 6: find out honestly how good the model is, on data it has never seen.

    python -m candlevision.evaluate --model models/my_model.pt
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .dataset import load_splits
from .model import load_checkpoint, save_checkpoint
from .train import get_device, predict_proba


def flat_features(windows, window):
    """The same information as the image, but as plain numbers for the simple baseline."""
    x = windows.prices(window).astype(np.float64)
    lo, hi = x[..., 2].min(1)[:, None, None], x[..., 1].max(1)[:, None, None]
    return ((x - lo) / (hi - lo)).reshape(len(x), -1)


def bootstrap_range(windows, stat, rounds=300, seed=0):
    """95% range of a statistic. Resamples whole weeks, because stocks move together on the same days,
    so 500 stocks on one day are NOT 500 independent tests."""
    week = windows.date.astype("datetime64[W]").astype(int)
    _, group = np.unique(week, return_inverse=True)
    n = group.max() + 1
    rows = [np.flatnonzero(group == g) for g in range(n)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        pick = np.concatenate([rows[g] for g in rng.integers(0, n, n)])
        v = stat(pick)
        if np.isfinite(v):
            values.append(v)
    return [float(q) for q in np.percentile(values, [2.5, 97.5])]


def zone_report(p, windows, zones):
    y, r = windows.label, windows.ret
    out = {}
    for name, hit, good in (("buy", p >= zones["buy"], y), ("sell", p <= zones["sell"], 1 - y)):
        if hit.sum() == 0:
            out[name] = dict(count=0, share=0.0, hit_rate=0.0, base_rate=float(good.mean()), avg_return=0.0)
            continue
        out[name] = dict(
            count=int(hit.sum()), share=float(hit.mean()),
            hit_rate=float(good[hit].mean()), base_rate=float(good.mean()),
            avg_return=float(r[hit].mean()),
            hit_range=bootstrap_range(windows, lambda i: good[i][hit[i]].mean() if hit[i].any() else np.nan))
    out["all_avg_return"] = float(r.mean())
    return out


def plot_deciles(p, y, path):
    """If the model knows something, the bars rise from left to right."""
    order = np.argsort(p, kind="stable")
    rate = [y[g].mean() * 100 for g in np.array_split(order, 10)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(1, 11), rate, color="#4C78A8", width=0.75)
    ax.axhline(y.mean() * 100, color="#333333", lw=1.2, ls="--")
    lo, hi = min(rate + [y.mean() * 100]), max(rate + [y.mean() * 100])
    pad = max(2.0, 0.4 * (hi - lo))
    ax.set(xlabel="Groups by model score (1 = lowest, 10 = highest)", ylabel="Really went up, %",
           title=f"Does a higher score mean more rises? (dashed line = all windows, {y.mean():.1%})", xticks=range(1, 11), ylim=(lo - pad, hi + pad))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_history(history, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, seed in enumerate(sorted({h["seed"] for h in history})):
        h = [r for r in history if r["seed"] == seed]
        e = [r["epoch"] for r in h]
        ax.plot(e, [r["train_loss"] for r in h], color="#4C78A8", marker="o", label="train" if i == 0 else None)
        ax.plot(e, [r["val_loss"] for r in h], color="#E45756", marker="o", label="validation" if i == 0 else None)
    ax.axhline(np.log(2), color="#333333", lw=1, ls="--", label="pure guessing (0.693)")
    ax.set(xlabel="Epoch", ylabel="Loss (lower is better)", title="Learning curves")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/prices.csv.gz")
    ap.add_argument("--model", default="models/my_model.pt")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--no-save", action="store_true", help="do not store these results inside the model file")
    a = ap.parse_args()
    device = get_device()
    cfg, models, ck = load_checkpoint(a.model, device)
    train_w, _, test_w = load_splits(a.data, cfg)
    zones, y = ck["zones"], test_w.label

    p = predict_proba(models, test_w, cfg, device)
    guess = (p > 0.5).astype(np.float32)

    # Baseline 1: always say the more common answer of the training set.
    always = float(train_w.label.mean() > 0.5)
    # Baseline 2: logistic regression on the same candles, without any image.
    some = np.random.default_rng(0).permutation(len(train_w))[:60000]
    scaler = StandardScaler().fit(flat_features(train_w[some], cfg.window))
    lr = LogisticRegression(C=0.01, max_iter=300, class_weight="balanced")
    lr.fit(scaler.transform(flat_features(train_w[some], cfg.window)), train_w.label[some])
    p_lr = lr.predict_proba(scaler.transform(flat_features(test_w, cfg.window)))[:, 1]

    def auc(i):
        return roc_auc_score(y[i], p[i]) if 0 < y[i].mean() < 1 else np.nan

    m = {
        "test_windows": len(test_w),
        "test_from": str(test_w.date.min())[:10], "test_to": str(test_w.date.max())[:10],
        "accuracy": float((guess == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, guess)),
        "auc": float(roc_auc_score(y, p)), "auc_range": bootstrap_range(test_w, auc),
        "always_same_answer_accuracy": float((y == always).mean()),
        "logistic_balanced_accuracy": float(balanced_accuracy_score(y, p_lr > 0.5)),
        "logistic_auc": float(roc_auc_score(y, p_lr)),
        "zones": zone_report(p, test_w, zones),
    }

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    plot_deciles(p, y, out / "deciles.png")
    hist = Path(a.model).with_suffix(".history.json")
    if hist.exists():
        plot_history(json.loads(hist.read_text()), out / "learning_curves.png")
    # Store the results inside the model file, so the app can show them next to each prediction.
    if not a.no_save:
        save_checkpoint(a.model, cfg, [{k: v.cpu() for k, v in s.items()} for s in ck["states"]], zones, m)

    z = m["zones"]
    print(f"\n===== TEST SET ({m['test_from']} to {m['test_to']}, never seen before) =====")
    print(f"{'':34s}{'model':>9s}{'logistic':>10s}{'coin flip':>11s}")
    print(f"{'Balanced accuracy':34s}{m['balanced_accuracy']:9.1%}{m['logistic_balanced_accuracy']:10.1%}{0.5:11.1%}")
    print(f"{'AUC (ranking skill)':34s}{m['auc']:9.3f}{m['logistic_auc']:10.3f}{0.5:11.3f}")
    print(f"  AUC 95% range: {m['auc_range'][0]:.3f} to {m['auc_range'][1]:.3f}")
    print(f"Plain accuracy {m['accuracy']:.1%}   (always saying "
          f"{'UP' if always else 'DOWN'} would give {m['always_same_answer_accuracy']:.1%})")
    for name in ("buy", "sell"):
        r = z[name]
        if r["count"]:
            print(f"{name.upper():4s} zone: right {r['hit_rate']:.1%} of {r['count']:,} calls, normal rate "
                  f"{r['base_rate']:.1%}, 95% range {r['hit_range'][0]:.1%} to {r['hit_range'][1]:.1%}, "
                  f"average return {r['avg_return']:+.2%} (all windows {z['all_avg_return']:+.2%})")
        else:
            print(f"{name.upper():4s} zone: no calls on the test set")
    if m["auc_range"][0] <= 0.5:
        print("\nVerdict: NOT better than guessing. The 95% range of AUC includes 0.5.")
    else:
        print("\nVerdict: a small but measurable edge on this test set. Trading costs are not included.")
    print(f"Charts and numbers saved in {out}/")


if __name__ == "__main__":
    main()
