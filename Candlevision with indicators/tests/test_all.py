"""Run with:  python -m pytest -q tests     (or:  python tests/test_all.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from candlevision.data import clean, synthetic
from candlevision.dataset import make_windows, split_by_time
from candlevision.patterns import find_patterns
from candlevision.render import add_jitter, render
from candlevision.samples import fake_screenshot
from candlevision.screenshot import ChartError, read_chart


def prices(n=3, bars=600):
    return clean(synthetic(False, n_tickers=n, n_bars=bars))


def unit(x):
    lo, hi = x[:, 2].min(), x[:, 1].max()
    return (x - lo) / (hi - lo)


def test_label_uses_the_right_future_candle():
    df = prices(1)
    w = make_windows(df, 20, 5)
    c = df.close.to_numpy()
    assert np.isclose(w.ret[0], c[24] / c[19] - 1)
    assert np.allclose(w.prices(20)[0, -1, 3], c[19])       # the last visible candle is number 19


def test_windows_never_mix_markets():
    df = prices(3)
    w = make_windows(df, 20, 5)
    owner = df.ticker.to_numpy()
    assert (owner[w.end] == owner[w.end - 19]).all() and (owner[w.end] == owner[w.end + 5]).all()


def test_image_does_not_change_when_the_future_changes():
    df = prices(1)
    w = make_windows(df, 20, 5)
    df2 = df.copy()
    df2.loc[100:, ["open", "high", "low", "close"]] *= 3
    w2 = make_windows(df2, 20, 5)
    past = w.end < 100
    assert np.array_equal(w[past].prices(20), w2[past].prices(20))


def test_split_has_no_overlap_in_time():
    tr, va, te = split_by_time(make_windows(prices(), 20, 5), 0.7, 0.15)
    assert tr.label_date.max() < va.date.min() and va.label_date.max() < te.date.min()


def test_render_shape_and_colours():
    x = torch.tensor([[[1., 3, 0, 2], [2, 3, 0, 1]]])       # one rising candle, one falling candle
    img = render(x, 64, 4)
    assert img.shape == (1, 3, 64, 8)
    assert img[0, 1, :, :4].sum() > 0 and img[0, 0, :, :4].sum() == 0
    assert img[0, 0, :, 4:].sum() > 0 and img[0, 1, :, 4:].sum() == 0


def test_image_ignores_the_price_level():
    x = torch.tensor(prices(1)[["open", "high", "low", "close"]].to_numpy()[:20])[None]
    assert torch.equal(render(x), render(x * 50))


def test_jitter_keeps_candles_valid():
    x = torch.tensor(prices(1)[["open", "high", "low", "close"]].to_numpy()[:20])[None]
    j = add_jitter(x, 0.02)
    assert (j[..., 1] >= j.amax(-1) - 1e-9).all() and (j[..., 2] <= j.amin(-1) + 1e-9).all()


def test_known_patterns():
    base = np.array([[10 - i * .1, 10.2 - i * .1, 9.7 - i * .1, 9.9 - i * .1] for i in range(20)])
    x = base.copy()
    x[-2], x[-1] = [8.3, 8.35, 8.0, 8.1], [8.05, 8.55, 8.0, 8.5]
    assert find_patterns(x)["Bullish Engulfing"][0]
    x = base.copy()
    x[-1] = [8.1, 8.16, 7.5, 8.15]
    assert find_patterns(x)["Hammer"][0]


def test_screenshot_reading():
    df = prices(4, 600)
    p = df[["open", "high", "low", "close"]].to_numpy()
    cases = [dict(theme=t, volume=v, price_line=l, size=s)
             for t in ("light", "dark", "classic", "blue") for v in (False, True) for l in (False, True)
             for s in ((12, 6), (7, 4))]
    worst = 0
    for k, kw in enumerate(cases):
        for n in (30, 60):
            true = p[600 * (k % 4) + 13 * k:][:n]
            chart = read_chart(fake_screenshot(true, **kw))
            assert len(chart.ohlc) == n, (kw, n, len(chart.ohlc))
            a, b = unit(true[-20:]), unit(chart.ohlc[-20:])
            assert ((true[-20:, 3] >= true[-20:, 0]) == (chart.ohlc[-20:, 3] >= chart.ohlc[-20:, 0])).all()
            worst = max(worst, np.abs(a - b).max())
    print(f"worst reading error: {worst:.1%} of the chart height")
    assert worst < 0.06


def test_patterns_from_a_picture_match_the_real_prices():
    from candlevision.patterns import scan
    p = prices(4, 600)[["open", "high", "low", "close"]].to_numpy()
    same = total = 0
    for k in range(20):
        true = p[600 * (k % 4) + 20 * k:][:40]
        read = read_chart(fake_screenshot(true, size=(16, 8))).ohlc
        for w, g in zip(scan(true), scan(read)):
            if w is not None:
                total += 1
                same += set(w) == set(g)
    assert same / total > 0.93, same / total


def test_pale_wicks_are_read():
    import cv2
    p = prices(4, 600)[["open", "high", "low", "close"]].to_numpy()
    for k, theme in enumerate(("light", "dark", "classic", "blue")):
        true = p[600 * k + 50:][:32]
        img = fake_screenshot(true, theme, size=(14, 8))
        img = cv2.resize(img, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)    # smoothing makes wicks pale
        read = read_chart(img).ohlc
        assert len(read) == 32
        assert np.abs(unit(true) - unit(read)).max() < 0.04, theme


def test_vertical_grid_lines_are_not_wicks():
    p = prices(1)[["open", "high", "low", "close"]].to_numpy()[50:90]
    img = fake_screenshot(p, "light", grid=False)
    clean_read = read_chart(img).ohlc
    boxes = read_chart(img).boxes
    white = (img == 255).all(axis=2)
    for x0, _, x1, _ in boxes[::3]:                       # a grey line exactly behind every third candle
        x = int(x0 + x1) // 2
        img[:, x][white[:, x]] = 200
    assert np.abs(unit(read_chart(img).ohlc) - unit(clean_read)).max() < 0.02


def test_indicators_are_the_same_from_a_picture():
    from candlevision.indicators import indicators
    p = prices(4, 600)[["open", "high", "low", "close"]].to_numpy()
    for k in range(8):
        true = p[600 * (k % 4) + 40 * k:][:42]
        read = read_chart(fake_screenshot(true, size=(16, 8))).ohlc
        a, b = indicators(true), indicators(read)
        for name in ("RSI 14", "Stochastic 14", "Position in 40-candle range"):
            assert abs(a[name][0] - b[name][0]) < 3, name
        for name in ("MACD", "Distance to SMA 20", "Bollinger position", "Momentum 10"):
            assert abs(a[name][0] - b[name][0]) < 0.12, name


def test_indicators_ignore_price_level_and_scale():
    from candlevision.indicators import indicators
    p = prices(1)[["open", "high", "low", "close"]].to_numpy()[:40]
    a, b = indicators(p), indicators(p * 7 + 100)
    assert all(np.allclose(a[k], b[k], atol=1e-4) for k in a)


def test_grey_wicks_are_refused():
    p = prices(1)[["open", "high", "low", "close"]].to_numpy()[:40].copy()
    p[:, 1], p[:, 2] = p[:, [0, 3]].max(1), p[:, [0, 3]].min(1)      # bodies only, as if wicks were not seen
    try:
        read_chart(fake_screenshot(p))
    except ChartError:
        return
    raise AssertionError("should have failed")


def test_bad_picture_gives_a_clear_message():
    for img in (np.full((400, 800, 3), 255, np.uint8), np.zeros((300, 300, 3), np.uint8)):
        try:
            read_chart(img)
        except ChartError:
            continue
        raise AssertionError("should have failed")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
