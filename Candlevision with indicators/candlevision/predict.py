"""Step 7: use the model on a screenshot.

    python -m candlevision.predict my_chart.png --model models/my_model.pt
"""
import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch

from .indicators import LOOKBACK, describe, indicators
from .model import load_checkpoint
from .patterns import MEANING, scan, textbook_signal
from .render import render
from .screenshot import ChartError, draw_boxes, draw_patterns, read_chart


def grad_cam(model, x):
    """Heatmap of the image areas that pushed this model's score, up or down."""
    store = {}
    layer = model.features[2] if isinstance(model.features, torch.nn.Sequential) and len(model.features) == 4 \
        else model.features
    h1 = layer.register_forward_hook(lambda mod, i, o: store.update(a=o))
    try:
        with torch.enable_grad():
            score = model(x.clone().requires_grad_(True)).sum()
            grad, = torch.autograd.grad(score, store["a"])
    finally:
        h1.remove()
    act = store["a"].detach()
    cam = (act * grad.mean((2, 3), keepdim=True)).sum(1).abs()[0]
    cam = cam / cam.max().clamp_min(1e-12)
    return cv2.resize(cam.cpu().numpy(), (x.shape[3], x.shape[2]), interpolation=cv2.INTER_LINEAR)


class Predictor:
    def __init__(self, model_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg, self.models, ck = load_checkpoint(model_path, self.device)
        self.zones, self.metrics = ck["zones"], ck["metrics"]
        stats = Path(model_path).parent / "pattern_stats.json"
        self.stats = json.loads(stats.read_text()) if stats.exists() else None
        extra = Path(model_path).parent / "indicator_model.joblib"      # made by candlevision.indicator_model
        self.indicator_model = joblib.load(extra) if extra.exists() else None

    def score_ohlc(self, ohlc):
        """Last `window` candles as (candles, 4) -> score 0..1, model image, heatmap."""
        x = torch.tensor(np.asarray(ohlc)[-self.cfg.window:], dtype=torch.float32, device=self.device)[None]
        img = render(x, self.cfg.img_height, self.cfg.candle_px)
        with torch.no_grad():
            score = float(torch.stack([torch.sigmoid(m(img)) for m in self.models]).mean())
        heat = np.mean([grad_cam(m, img) for m in self.models], axis=0)
        return score, (img[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), heat

    def zone(self, score):
        if score >= self.zones["buy"]:
            return "BUY"
        if score <= self.zones["sell"]:
            return "SELL"
        return "NO CLEAR SIGNAL"

    def __call__(self, rgb, up_colour="auto"):
        chart = read_chart(rgb, self.cfg.window, up_colour)
        score, img, heat = self.score_ohlc(chart.ohlc)
        names = scan(chart.ohlc)            # patterns at every candle of the chart
        found = names[-1]                   # patterns that finish on the newest candle
        zone = self.zone(score)
        colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        big = lambda im: cv2.resize(im, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        return dict(zone=zone, score=score, patterns=found, signal=textbook_signal(found), history=names,
                    pattern_image=draw_patterns(chart, names, MEANING), candles=len(chart.ohlc), chart=chart,
                    found_image=draw_boxes(chart, self.cfg.window), model_image=big(img),
                    heat_image=cv2.addWeighted(big(img), 0.6, big(colour), 0.6, 0),
                    track_record=self.track_record(zone))

    def indicator_view(self, ohlc):
        """(indicator table, text with the opinion of the indicator model)."""
        if len(ohlc) < LOOKBACK:
            return [], f"The indicators need {LOOKBACK} candles. This chart has {len(ohlc)}. Zoom out a little."
        rows = describe(ohlc)
        if self.indicator_model is None:
            return rows, "The indicator model is not trained yet. Run: python -m candlevision.indicator_model"
        m = self.indicator_model
        x = np.array([[v[0] for v in indicators(ohlc).values()]], np.float32)
        score = float(np.mean([t.predict_proba(x)[0, 1] for t in m["models"]]))
        zone = "BUY" if score >= m["zones"]["buy"] else "SELL" if score <= m["zones"]["sell"] else "NO CLEAR SIGNAL"
        text = f"**Indicator model, next {m['horizon']} candles: {zone}** (score {score:.3f}). "
        r = m["metrics"]["zones"].get(zone.lower())
        if r and r["count"]:
            text += f"On unseen data, {zone} calls were right {r['hit_rate']:.1%} of the time. Without a model: {r['base_rate']:.1%}. "
        if m["metrics"]["auc_range"][0] <= 0.5:
            text += "**This model did NOT beat guessing on its test set.**"
        return rows, text

    def pattern_record(self, name):
        """What really happened after this pattern in the past."""
        r = (self.stats or {}).get("patterns", {}).get(name)
        if not r:
            return "no history measured"
        base, (lo, hi) = self.stats["base_rate"], r["range"]
        text = f"price rose {r['went_up']:.1%} of the time after {r['count']:,} real cases (normal: {base:.1%})"
        return text + (", so no clear effect" if lo <= base <= hi else "")

    def warning(self):
        """Empty text if the model showed skill on its test set."""
        if not self.metrics or self.metrics["auc_range"][0] > 0.5:
            return ""
        return "This model did NOT beat guessing on its test set. Treat its answer as a demo, not as a signal."

    def track_record(self, zone):
        """How often this zone was right on the test set. A signal without this number is worthless."""
        m = self.metrics
        if not m:
            return "This model has not been evaluated yet. Run candlevision.evaluate first."
        if zone == "NO CLEAR SIGNAL":
            return "The score is in the middle. The model has no useful opinion here, and that is a valid answer."
        r = m["zones"][zone.lower()]
        if not r["count"]:
            return "This zone never appeared in the test set, so its quality is unknown."
        word = "rose" if zone == "BUY" else "did not rise"
        lo, hi = r["hit_range"]
        text = (f"On unseen data ({m['test_from']} to {m['test_to']}), price {word} after {r['hit_rate']:.1%} of "
                f"{zone} calls. Without any model it was {r['base_rate']:.1%}.")
        if lo <= r["base_rate"] <= hi:
            text += " That difference is small enough to be luck."
        return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--model", default="models/my_model.pt")
    ap.add_argument("--up-colour", choices=["auto", "green", "blue", "red"], default="auto")
    ap.add_argument("--out", help="save the chart with all patterns labelled")
    a = ap.parse_args()
    bgr = cv2.imread(a.image)
    if bgr is None:
        raise SystemExit(f"Cannot open {a.image}")
    model = Predictor(a.model)
    try:
        r = model(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), a.up_colour)
    except ChartError as err:
        raise SystemExit(f"Could not read the chart: {err}")
    print(f"Pattern:  {', '.join(r['patterns']) or 'none on the newest candle'}")
    print(f"Books say: {r['signal']}")
    for name in r["patterns"]:
        print(f"  {name}: {model.pattern_record(name)}")
    print(f"\nAI zone:  {r['zone']}   (next {model.cfg.horizon} candles)")
    print(f"Score:    {r['score']:.3f}   (SELL <= {model.zones['sell']:.3f}, BUY >= {model.zones['buy']:.3f})")
    print(f"Candles:  found {r['candles']}, used the last {model.cfg.window}")
    print("Record:   " + r["track_record"])
    rows, text = model.indicator_view(r["chart"].ohlc)
    print()
    for name, value, meaning in rows:
        print(f"{name:20s}{value:>14s}   {meaning}")
    print(text.replace("**", ""))
    if model.warning():
        print("WARNING (image model):  " + model.warning())
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.out, cv2.cvtColor(r["pattern_image"], cv2.COLOR_RGB2BGR))
        print("Saved", a.out)


if __name__ == "__main__":
    main()
