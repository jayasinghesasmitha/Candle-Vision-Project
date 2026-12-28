"""How often does the program name the right pattern from a PICTURE of a chart?

The right answer comes from the real prices, using the same pattern rules. The program only gets the picture.

    python -m candlevision.pattern_test --charts 300
"""
import argparse

import numpy as np
import pandas as pd

from .patterns import MEANING, scan
from .samples import THEMES, fake_screenshot
from .screenshot import ChartError, read_chart


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/prices.csv.gz")
    ap.add_argument("--charts", type=int, default=300)
    ap.add_argument("--zoomed", action="store_true", help="only large, zoomed-in charts (30 to 40 candles)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    groups = [g[["open", "high", "low", "close"]].to_numpy() for _, g in df.groupby("ticker") if len(g) > 200]
    rng = np.random.default_rng(a.seed)
    hit, missed, extra = ({k: 0 for k in MEANING} for _ in range(3))
    unread = candles = same = 0
    for _ in range(a.charts):
        p = groups[rng.integers(len(groups))]
        n = int(rng.integers(30, 41 if a.zoomed else 81))
        i = int(rng.integers(0, len(p) - n))
        true = p[i:i + n]
        img = fake_screenshot(true, rng.choice(list(THEMES)), size=(18, 9) if a.zoomed else [(12, 6), (9, 5), (16, 8)][rng.integers(3)],
                              volume=bool(rng.integers(2)), price_line=bool(rng.integers(2)))
        try:
            read = read_chart(img).ohlc
        except ChartError:
            unread += 1
            continue
        if len(read) != n:
            unread += 1
            continue
        want, got = scan(true), scan(read)
        for w, g in zip(want, got):
            if w is None:
                continue
            candles += 1
            same += set(w) == set(g)
            for k in MEANING:
                hit[k] += k in w and k in g
                missed[k] += k in w and k not in g
                extra[k] += k not in w and k in g
    print(f"Charts: {a.charts}, could not be read: {unread}")
    print(f"\n{'pattern':22s}{'real':>6s}{'found':>8s}{'false alarms':>14s}")
    for k in MEANING:
        real = hit[k] + missed[k]
        if real:
            print(f"{k:22s}{real:6d}{hit[k] / real:8.1%}{extra[k]:14d}")
    H, M, E = (sum(d.values()) for d in (hit, missed, extra))
    print(f"\nReal patterns that were found (recall):       {H / (H + M):.1%} of {H + M}")
    print(f"Named patterns that were right (precision):   {H / (H + E):.1%} of {H + E}")
    print(f"Candles with exactly the right answer:        {same / candles:.1%} of {candles}")


if __name__ == "__main__":
    main()
