"""Train a second model on technical indicators, and test if it helps the image model.

It uses gradient boosting (many small decision trees). It needs no GPU and takes a few minutes.

    python -m candlevision.indicator_model --data data/prices.csv.gz --cnn models/my_model.pt
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .config import Config
from .dataset import load_splits
from .evaluate import bootstrap_range, zone_report
from .indicators import LOOKBACK, indicators


def table(windows):
    """All indicators for all windows -> (numbers, names)."""
    parts = []
    for i in range(0, len(windows), 50000):
        d = indicators(windows[np.arange(i, min(i + 50000, len(windows)))].prices(LOOKBACK))
        parts.append(np.column_stack(list(d.values())))
    return np.concatenate(parts).astype(np.float32), list(d)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(x, y, x_val, y_val, seed):
    """Small, careful trees. The number of trees is chosen on validation data."""
    m = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=250, max_leaf_nodes=8, min_samples_leaf=2000,
                                       l2_regularization=10, max_features=0.5, class_weight="balanced",
                                       early_stopping=False, random_state=seed)
    m.fit(x, y)
    scores = [roc_auc_score(y_val, p[:, 1]) for p in m.staged_predict_proba(x_val)]
    trees = max(20, int(np.argmax(scores)) + 1)
    return m.set_params(max_iter=trees).fit(x, y), trees


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/prices.csv.gz")
    ap.add_argument("--cnn", default="models/my_model.pt", help="image model to combine with")
    ap.add_argument("--out", default="models/indicator_model.joblib")
    ap.add_argument("--horizon", type=int, default=5)
    a = ap.parse_args()

    cfg = Config(window=LOOKBACK, horizon=a.horizon)
    train, val, test = load_splits(a.data, cfg)
    train = train[np.abs(train.ret) > cfg.deadband * train.vol]
    (xt, names), (xv, _), (xs, _) = table(train), table(val), table(test)
    print(f"\n{len(names)} indicators, {len(xt):,} training rows")

    print("\nEach indicator alone (AUC, 0.500 = guessing. Below 0.5 = works in the opposite direction)")
    print(f"{'':32s}{'train':>8s}{'validation':>12s}")
    for i, n in enumerate(names):
        print(f"{n:32s}{roc_auc_score(train.label, xt[:, i]):8.3f}{roc_auc_score(val.label, xv[:, i]):12.3f}")

    models = []
    for seed in range(3):
        m, trees = fit(xt, train.label, xv, val.label, seed)
        models.append(m)
        print(f"model {seed + 1}: {trees} trees")

    def ind_score(x):
        return np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)

    pv, ps = {"indicators": ind_score(xv)}, {"indicators": ind_score(xs)}
    if Path(a.cnn).exists():
        from .model import load_checkpoint
        from .train import get_device, predict_proba
        c, nets, _ = load_checkpoint(a.cnn, get_device())
        if c.horizon != a.horizon:
            print(f"The image model predicts {c.horizon} candles ahead, not {a.horizon}. It is not combined.")
        else:
            pv["image"], ps["image"] = (predict_proba(nets, w, c, get_device()) for w in (val, test))
            scale = {k: (logit(pv[k]).mean(), logit(pv[k]).std() + 1e-9) for k in ("image", "indicators")}
            for p in (pv, ps):      # equal weight after giving both the same spread
                p["combined"] = 1 / (1 + np.exp(-0.1 * sum((logit(p[k]) - scale[k][0]) / scale[k][1] for k in scale)))

    y = test.label
    print(f"\n===== TEST SET ({str(test.date.min())[:10]} to {str(test.date.max())[:10]}, never seen before) =====")
    print(f"{'model':14s}{'val AUC':>9s}{'test AUC':>10s}{'95% range':>18s}{'balanced acc.':>15s}")
    result = {}
    for k in ps:
        lo, hi = bootstrap_range(test, lambda i: roc_auc_score(y[i], ps[k][i]) if 0 < y[i].mean() < 1 else np.nan)
        cut = np.median(pv[k])
        result[k] = dict(auc=float(roc_auc_score(y, ps[k])), auc_range=[lo, hi],
                         balanced_accuracy=float(balanced_accuracy_score(y, ps[k] > cut)))
        print(f"{k:14s}{roc_auc_score(val.label, pv[k]):9.3f}{result[k]['auc']:10.3f}{f'{lo:.3f} to {hi:.3f}':>18s}"
              f"{result[k]['balanced_accuracy']:15.1%}")

    p = pv["indicators"]
    zones = {"sell": float(np.quantile(p, 0.2)), "buy": float(np.quantile(p, 0.8))}
    metrics = dict(result["indicators"], zones=zone_report(ps["indicators"], test, zones),
                   test_from=str(test.date.min())[:10], test_to=str(test.date.max())[:10])
    for k in ("buy", "sell"):
        r = metrics["zones"][k]
        if r["count"]:
            print(f"Indicators {k.upper():4s} zone: right {r['hit_rate']:.1%} of {r['count']:,} calls, normal {r['base_rate']:.1%}")
    print("\nVerdict for the indicators: " + ("a small but measurable edge on this test set. Costs are not included."
          if metrics["auc_range"][0] > 0.5 else "NOT better than guessing. The 95% range includes 0.5."))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(models=models, names=names, zones=zones, metrics=metrics, horizon=a.horizon), a.out)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
