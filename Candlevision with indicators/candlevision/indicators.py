"""Technical indicators, calculated only from the candles you can see on the chart.

A screenshot has no real prices, only pixel heights. So every indicator here is built from
differences and ratios. It gives the same number for a real price table and for a screenshot.
Volume is not included, because it cannot be read reliably from a picture.
"""
import numpy as np

LOOKBACK = 40     # candles needed to calculate all indicators


def ema(x, n):
    """Exponential moving average along axis 1. Starts at the first visible candle."""
    out = np.empty_like(x)
    out[:, 0] = x[:, 0]
    a = 2 / (n + 1)
    for t in range(1, x.shape[1]):
        out[:, t] = a * x[:, t] + (1 - a) * out[:, t - 1]
    return out


def indicators(ohlc):
    """(n, 40, 4) prices -> {name: array of n numbers}."""
    x = np.asarray(ohlc, np.float64)
    if x.ndim == 2:
        x = x[None]
    if x.shape[1] < LOOKBACK:
        raise ValueError(f"Need {LOOKBACK} candles for the indicators.")
    x = x[:, -LOOKBACK:]
    o, h, l, c = (x[..., i] for i in range(4))
    eps = 1e-9 * (h.max(1) - l.min(1)) + 1e-12
    move = np.diff(c, axis=1)
    true_range = np.maximum(h[:, 1:], c[:, :-1]) - np.minimum(l[:, 1:], c[:, :-1])
    atr = true_range[:, -14:].mean(1) + eps              # the size of a normal candle

    def rsi(n):
        up, down = np.maximum(move[:, -n:], 0).sum(1), np.maximum(-move[:, -n:], 0).sum(1)
        return 100 * (up + eps / 2) / (up + down + eps)

    def stochastic(n):
        lo, hi = l[:, -n:].min(1), h[:, -n:].max(1)
        return 100 * (c[:, -1] - lo) / (hi - lo + eps)

    macd = ema(c, 12) - ema(c, 26)
    signal = ema(macd, 9)
    mean20, std20 = c[:, -20:].mean(1), c[:, -20:].std(1) + eps
    std40 = c.std(1) + eps
    up_move, down_move = np.diff(h, axis=1)[:, -14:], -np.diff(l, axis=1)[:, -14:]
    plus = np.where((up_move > down_move) & (up_move > 0), up_move, 0).sum(1)
    minus = np.where((down_move > up_move) & (down_move > 0), down_move, 0).sum(1)

    return {
        "RSI 14": rsi(14),
        "RSI 5": rsi(5),
        "Stochastic 14": stochastic(14),
        "Position in 40-candle range": stochastic(40),
        "MACD": macd[:, -1] / atr,
        "MACD histogram": (macd - signal)[:, -1] / atr,
        "Bollinger position": (c[:, -1] - mean20) / std20,
        "Bollinger squeeze": std20 / std40,
        "Distance to SMA 10": (c[:, -1] - c[:, -10:].mean(1)) / atr,
        "Distance to SMA 20": (c[:, -1] - mean20) / atr,
        "Distance to SMA 40": (c[:, -1] - c.mean(1)) / atr,
        "Momentum 1": move[:, -1] / atr,
        "Momentum 5": (c[:, -1] - c[:, -6]) / atr,
        "Momentum 10": (c[:, -1] - c[:, -11]) / atr,
        "Momentum 20": (c[:, -1] - c[:, -21]) / atr,
        "Directional index (DI)": 100 * (plus - minus) / (plus + minus + eps),
        "Volatility change": true_range[:, -5:].mean(1) / (true_range[:, -20:].mean(1) + eps),
        "Last candle size": (h[:, -1] - l[:, -1]) / atr,
    }


def describe(ohlc):
    """The well-known indicators of ONE chart with their usual textbook meaning: (name, value, meaning)."""
    v = {k: float(a[0]) for k, a in indicators(ohlc).items()}
    r, s, b = v["RSI 14"], v["Stochastic 14"], v["Bollinger position"]
    return [
        ["RSI 14", f"{r:.0f}", "overbought (books say down)" if r > 70 else "oversold (books say up)" if r < 30 else "neutral"],
        ["Stochastic 14", f"{s:.0f}", "overbought (books say down)" if s > 80 else "oversold (books say up)" if s < 20 else "neutral"],
        ["MACD histogram", f"{v['MACD histogram']:+.2f}", "above signal line (books say up)" if v["MACD histogram"] > 0 else "below signal line (books say down)"],
        ["Bollinger position", f"{b:+.1f} std", "above upper band" if b > 2 else "below lower band" if b < -2 else "inside the bands"],
        ["Distance to SMA 20", f"{v['Distance to SMA 20']:+.1f} candles", "price above average (up trend)" if v["Distance to SMA 20"] > 0 else "price below average (down trend)"],
        ["Directional index", f"{v['Directional index (DI)']:+.0f}", "buyers stronger" if v["Directional index (DI)"] > 0 else "sellers stronger"],
    ]
