"""Draw charts that look like trading-app screenshots. Used for tests and for the samples folder.

    python -m candlevision.samples --data data/prices.csv.gz
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

THEMES = {
    "light": dict(bg="#ffffff", grid="#e8ebf0", text="#333333", up="#089981", down="#f23645"),
    "dark": dict(bg="#131722", grid="#232733", text="#b2b5be", up="#089981", down="#f23645"),
    "classic": dict(bg="#ffffff", grid="#dddddd", text="#000000", up="#26a65b", down="#e03131"),
    "blue": dict(bg="#ffffff", grid="#eeeeee", text="#333333", up="#2962ff", down="#f23645"),
}


def fake_screenshot(ohlc, theme="light", size=(12, 6), dpi=100, volume=False, grid=True, price_line=False, title="DEMO"):
    """(candles, 4) -> RGB image."""
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=size, dpi=dpi)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    lo, hi = ohlc[:, 2].min(), ohlc[:, 1].max()
    span = hi - lo
    if grid:
        ax.grid(color=t["grid"], lw=0.8, zorder=0)
    thinnest = 1.5 * span / (0.8 * size[1] * dpi)      # apps draw a body at least one pixel tall
    rng = np.random.default_rng(len(ohlc))
    for i, (o, h, l, c) in enumerate(ohlc):
        colour = t["up"] if c >= o else t["down"]
        if volume:
            ax.add_patch(Rectangle((i - 0.35, lo - 0.30 * span), 0.7, span * rng.uniform(0.04, 0.2),
                                   color=colour, alpha=0.4, lw=0, zorder=1))
        ax.plot([i, i], [l, h], color=colour, lw=1.2, zorder=2, solid_capstyle="butt")
        ax.add_patch(Rectangle((i - 0.35, min(o, c)), 0.7, max(abs(c - o), thinnest), color=colour, lw=0, zorder=3))
    if price_line:
        ax.axhline(ohlc[-1, 3], color=t["up"], lw=0.8, ls=":", zorder=1)
    ax.set_xlim(-2, len(ohlc) + 3)
    ax.set_ylim(lo - (0.33 if volume else 0.06) * span, hi + 0.06 * span)
    ax.tick_params(colors=t["text"], labelsize=8)
    ax.yaxis.tick_right()
    for s in ax.spines.values():
        s.set_color(t["grid"])
    ax.set_title(title, color=t["text"], loc="left", fontsize=10)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    import cv2
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/prices.csv.gz")
    ap.add_argument("--out", default="samples")
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    Path(a.out).mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    for k, (theme, volume) in enumerate([("light", False), ("dark", False), ("classic", True)]):
        ticker = rng.choice(df.ticker.unique())
        p = df[df.ticker == ticker][["open", "high", "low", "close"]].to_numpy()
        i = rng.integers(60, len(p))
        img = fake_screenshot(p[i - 45:i], theme, volume=volume, title=f"{ticker}  1D")
        cv2.imwrite(f"{a.out}/sample_{k + 1}_{theme}.png", img[..., ::-1])
    print("Saved sample charts in", a.out)


if __name__ == "__main__":
    main()
