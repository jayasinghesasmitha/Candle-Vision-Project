"""Named candlestick patterns, written as simple rules.

The CNN does not use these. They are here so you can see textbook patterns by name,
and so you can MEASURE whether each one works:

    python -m candlevision.patterns --data data/prices.csv.gz
"""
import argparse

import numpy as np

# name -> what books say it means. "up" / "down" is the claim, not a fact.
MEANING = {
    "Doji": "none", "Hammer": "up", "Hanging Man": "down", "Shooting Star": "down", "Inverted Hammer": "up",
    "Bullish Marubozu": "up", "Bearish Marubozu": "down",
    "Bullish Engulfing": "up", "Bearish Engulfing": "down",
    "Bullish Harami": "up", "Bearish Harami": "down",
    "Piercing Line": "up", "Dark Cloud Cover": "down",
    "Morning Star": "up", "Evening Star": "down",
    "Three White Soldiers": "up", "Three Black Crows": "down",
}


def find_patterns(ohlc):
    """(n, candles, 4) -> {pattern name: array of n True/False}. Looks at the last 1 to 3 candles."""
    x = np.asarray(ohlc, np.float64)
    if x.ndim == 2:
        x = x[None]
    if x.shape[1] < 10:
        raise ValueError("Need at least 10 candles to know the trend and the normal body size.")
    o, h, l, c = (x[..., i] for i in range(4))
    size = h - l + 1e-12
    body = np.abs(c - o)
    normal = body.mean(1) + 1e-12
    up, down = c > o, c < o
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    mid = (o + c) / 2

    # Trend before the pattern: is the close now above or below its recent average?
    before = c[:, -9:-3].mean(1)
    fell, rose = c[:, -2] < before, c[:, -2] > before

    small = body < 0.35 * size
    big = body > 1.2 * normal[:, None]
    a, b, z = -3, -2, -1    # third last, second last, last candle
    long_low = small[:, z] & (lower[:, z] > 2 * body[:, z]) & (upper[:, z] < 0.15 * size[:, z])
    long_up = small[:, z] & (upper[:, z] > 2 * body[:, z]) & (lower[:, z] < 0.15 * size[:, z])
    full = big[:, z] & (body[:, z] > 0.92 * size[:, z])
    top = np.maximum(o, c)
    bot = np.minimum(o, c)
    inside = (top[:, z] < top[:, b]) & (bot[:, z] > bot[:, b]) & (body[:, z] < 0.6 * body[:, b])
    around = (top[:, z] >= top[:, b]) & (bot[:, z] <= bot[:, b]) & (body[:, z] > body[:, b])
    star = big[:, a] & (body[:, b] < 0.5 * body[:, a]) & (body[:, z] > 0.5 * body[:, a])
    three_big = (body[:, -3:] > 0.7 * normal[:, None]).all(1)

    return {
        "Doji": body[:, z] < 0.08 * size[:, z],
        "Hammer": long_low & fell,
        "Hanging Man": long_low & rose,
        "Shooting Star": long_up & rose,
        "Inverted Hammer": long_up & fell,
        "Bullish Marubozu": full & up[:, z],
        "Bearish Marubozu": full & down[:, z],
        "Bullish Engulfing": around & down[:, b] & up[:, z] & fell,
        "Bearish Engulfing": around & up[:, b] & down[:, z] & rose,
        "Bullish Harami": big[:, b] & down[:, b] & up[:, z] & inside & fell,
        "Bearish Harami": big[:, b] & up[:, b] & down[:, z] & inside & rose,
        "Piercing Line": big[:, b] & down[:, b] & up[:, z] & (o[:, z] <= c[:, b]) & (c[:, z] > mid[:, b])
                         & (c[:, z] < o[:, b]) & fell,
        "Dark Cloud Cover": big[:, b] & up[:, b] & down[:, z] & (o[:, z] >= c[:, b]) & (c[:, z] < mid[:, b])
                            & (c[:, z] > o[:, b]) & rose,
        "Morning Star": star & down[:, a] & up[:, z] & (top[:, b] < mid[:, a]) & (c[:, z] > mid[:, a]),
        "Evening Star": star & up[:, a] & down[:, z] & (bot[:, b] > mid[:, a]) & (c[:, z] < mid[:, a]),
        "Three White Soldiers": up[:, -3:].all(1) & (np.diff(c[:, -3:]) > 0).all(1) & three_big
                                & (upper[:, -3:] < 0.3 * size[:, -3:]).all(1),
        "Three Black Crows": down[:, -3:].all(1) & (np.diff(c[:, -3:]) < 0).all(1) & three_big
                             & (lower[:, -3:] < 0.3 * size[:, -3:]).all(1),
    }


def main():
    from .config import Config
    from .dataset import load_splits
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/prices.csv.gz")
    a = ap.parse_args()
    train, _, _ = load_splits(a.data, Config())   # study on training data, keep the test set clean
    base = train.label.mean()
    chunks = [find_patterns(train[np.arange(i, min(i + 50000, len(train)))].prices(20))
              for i in range(0, len(train), 50000)]
    print(f"\nAll windows went up {base:.1%} of the time over the next 5 candles.\n")
    print(f"{'pattern':22s}{'claim':>7s}{'count':>9s}{'went up':>10s}{'vs normal':>11s}")
    for name, claim in MEANING.items():
        hit = np.concatenate([c[name] for c in chunks])
        if hit.sum() < 30:
            print(f"{name:22s}{claim:>7s}{hit.sum():9,}   too few")
            continue
        rate = train.label[hit].mean()
        print(f"{name:22s}{claim:>7s}{hit.sum():9,}{rate:10.1%}{(rate - base) * 100:+10.1f}%")


if __name__ == "__main__":
    main()
