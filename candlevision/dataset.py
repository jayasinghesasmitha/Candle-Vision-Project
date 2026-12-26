"""Step 2: cut the prices into windows, label each window, and split by time."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Windows:
    """Window i is the candles ohlc[end[i] - window + 1 : end[i] + 1].

    We store positions, not copies, so 500,000 windows use very little memory.
    """
    ohlc: np.ndarray       # (all candles, 4)
    end: np.ndarray        # position of the last candle the model may see
    ret: np.ndarray        # return over the next `horizon` candles (the future)
    vol: np.ndarray        # normal size of a move over that horizon
    date: np.ndarray       # date of the last visible candle
    label_date: np.ndarray # date on which the answer is known

    def __len__(self):
        return len(self.end)

    def __getitem__(self, mask):
        return Windows(self.ohlc, self.end[mask], self.ret[mask], self.vol[mask],
                       self.date[mask], self.label_date[mask])

    @property
    def label(self):
        return (self.ret > 0).astype(np.float32)   # 1 = price went up, 0 = it did not

    def prices(self, window):
        """Real copies of the windows, shape (n, window, 4)."""
        return self.ohlc[self.end[:, None] + np.arange(-window + 1, 1)]


def make_windows(prices, window, horizon):
    ohlc, end, ret, vol, date, label_date = [], [], [], [], [], []
    offset = 0
    for _, g in prices.groupby("ticker", sort=False):
        p = g[["open", "high", "low", "close"]].to_numpy(np.float64)
        d = g["date"].to_numpy("datetime64[ns]")
        n = len(p)
        if n >= window + horizon:
            close = p[:, 3]
            e = np.arange(window - 1, n - horizon)
            step = pd.Series(np.log(close)).diff()
            v = step.rolling(window - 1).std().to_numpy()[e] * np.sqrt(horizon)
            end.append(e + offset)
            ret.append(close[e + horizon] / close[e] - 1)   # uses the future: only for the label
            vol.append(v)
            date.append(d[e])
            label_date.append(d[e + horizon])
        ohlc.append(p.astype(np.float32))
        offset += n
    if not end:
        raise SystemExit("Not enough candles for even one window.")
    w = Windows(np.concatenate(ohlc), *[np.concatenate(x) for x in (end, ret, vol, date, label_date)])
    return w[np.isfinite(w.ret) & (w.vol > 0)]


def split_by_time(w, train_frac, val_frac):
    """Past -> train, later -> validation, latest -> test.

    A sample is only kept in train if its ANSWER was known before validation starts.
    Without this rule the last training labels would leak information from the validation period.
    """
    days = np.unique(w.date)
    val_start = days[int(len(days) * train_frac)]
    test_start = days[int(len(days) * (train_frac + val_frac))]
    train = w[w.label_date < val_start]
    val = w[(w.date >= val_start) & (w.label_date < test_start)]
    test = w[w.date >= test_start]
    return train, val, test


def load_splits(path, cfg):
    prices = pd.read_csv(path, parse_dates=["date"])
    train, val, test = split_by_time(make_windows(prices, cfg.window, cfg.horizon), cfg.train_frac, cfg.val_frac)
    for name, s in (("train", train), ("val", val), ("test", test)):
        if not len(s):
            raise SystemExit(f"The {name} split is empty. You need more history.")
        print(f"{name:5s} {len(s):8,} windows  {str(s.date.min())[:10]} to {str(s.date.max())[:10]}  "
              f"went up: {s.label.mean():.1%}")
    return train, val, test
