"""Step 1: get price data. No image dataset is needed, because we draw the images ourselves.

    python -m candlevision.data --source yahoo --universe stocks     # best choice on Colab / Kaggle
    python -m candlevision.data --source sp500                       # backup, one file from GitHub
    python -m candlevision.data --source csv --csv-dir my_csv_files  # your own data
    python -m candlevision.data --source random                      # fake prices with NO pattern
    python -m candlevision.data --source planted                     # fake prices WITH a hidden pattern

Everything is saved as one table: ticker, date, open, high, low, close.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import UNIVERSES

COLS = ["ticker", "date", "open", "high", "low", "close"]
SP500_URL = "https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv"


def clean(df):
    """Remove broken rows. Bad data teaches the model bad habits."""
    df = df[COLS].copy()
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    df = df.dropna()
    p = df[["open", "high", "low", "close"]]
    ok = (p > 0).all(axis=1)
    ok &= df["high"] >= p.max(axis=1) - 1e-6 * df["close"]
    ok &= df["low"] <= p.min(axis=1) + 1e-6 * df["close"]
    df = df[ok]
    # Candles with no movement at all are usually holidays or missing trades.
    df = df[df["high"] > df["low"]]
    return df.drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"]).reset_index(drop=True)


def from_yahoo(tickers, start, interval):
    import yfinance as yf

    parts, failed = [], []
    for i, ticker in enumerate(tickers, 1):
        df = None
        for attempt in range(3):
            try:
                args = dict(interval=interval, auto_adjust=True)
                # Yahoo limits how far back intraday data goes, so ask for the longest it allows.
                if interval in ("1d", "1wk"):
                    args["start"] = start
                else:
                    args["period"] = "730d" if interval in ("60m", "1h") else "60d"
                df = yf.Ticker(ticker).history(**args)
                if len(df):
                    break
            except Exception as err:
                print(f"  {ticker}: {type(err).__name__}, waiting before a retry")
            time.sleep(5 * (attempt + 1))
        if df is None or df.empty:
            failed.append(ticker)
            continue
        df = df.reset_index()
        df.columns = [str(c).lower() for c in df.columns]
        df = df.rename(columns={"datetime": "date"})
        df["ticker"] = ticker
        parts.append(df[COLS])
        print(f"[{i}/{len(tickers)}] {ticker}: {len(df)} candles")
        time.sleep(0.3)  # be polite, Yahoo blocks fast callers
    if failed:
        print("Could not download:", ", ".join(failed))
    if not parts:
        raise SystemExit("Yahoo returned nothing (it may be blocking you). Try: --source sp500")
    return pd.concat(parts)


def from_sp500(url=SP500_URL):
    print("Downloading about 30 MB from GitHub ...")
    return pd.read_csv(url).rename(columns={"Name": "ticker"})


def from_csv(folder):
    """One CSV per market. The file name is the ticker. Needs date, open, high, low, close columns."""
    parts = []
    for path in sorted(Path(folder).glob("*.csv")):
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        df = df.rename(columns={"datetime": "date", "time": "date", "timestamp": "date"})
        df["ticker"] = path.stem
        parts.append(df[COLS])
    if not parts:
        raise SystemExit(f"No .csv files in {folder}")
    return pd.concat(parts)


def synthetic(planted, n_tickers=60, n_bars=2000, seed=0, strength=0.5):
    """Fake prices, used to test the pipeline.

    planted=False: a pure random walk. Nothing can be predicted, so accuracy must stay near 50%.
    planted=True:  an engulfing candle pushes the next 5 candles in its direction. The model should find it.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_bars)
    vol = 0.015
    parts = []
    for k in range(n_tickers):
        noise = rng.normal(0, vol, n_bars)
        gap = rng.normal(0, vol * 0.2, n_bars)
        wick = np.abs(rng.normal(0, vol * 0.4, (n_bars, 2)))
        o, c = np.zeros(n_bars), np.zeros(n_bars)
        last, push, left = 0.0, 0.0, 0
        for t in range(n_bars):
            o[t] = last + gap[t]
            c[t] = o[t] + noise[t] + (push if left > 0 else 0.0)
            left -= 1
            if planted and t:
                hi, lo = max(o[t - 1], c[t - 1]), min(o[t - 1], c[t - 1])
                if c[t] > o[t] and o[t] <= lo and c[t] >= hi:
                    push, left = strength * vol, 5
                elif c[t] < o[t] and o[t] >= hi and c[t] <= lo:
                    push, left = -strength * vol, 5
            last = c[t]
        high = np.maximum(o, c) + wick[:, 0]
        low = np.minimum(o, c) - wick[:, 1]
        parts.append(pd.DataFrame({"ticker": f"FAKE{k:02d}", "date": dates, "open": 100 * np.exp(o),
                                   "high": 100 * np.exp(high), "low": 100 * np.exp(low),
                                   "close": 100 * np.exp(c)}))
    return pd.concat(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["yahoo", "sp500", "csv", "random", "planted"], default="yahoo")
    ap.add_argument("--universe", choices=list(UNIVERSES), default="stocks")
    ap.add_argument("--tickers", nargs="*", help="use these symbols instead of a universe")
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--interval", default="1d", help="1d, 1wk, 60m, 15m ...")
    ap.add_argument("--csv-dir", default="my_csv_files")
    ap.add_argument("--out", default="data/prices.csv.gz")
    a = ap.parse_args()

    if a.source == "yahoo":
        df = from_yahoo(a.tickers or UNIVERSES[a.universe], a.start, a.interval)
    elif a.source == "sp500":
        df = from_sp500()
    elif a.source == "csv":
        df = from_csv(a.csv_dir)
    else:
        df = synthetic(planted=a.source == "planted")

    df = clean(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Saved {len(df):,} candles from {df.ticker.nunique()} markets, "
          f"{df.date.min().date()} to {df.date.max().date()} -> {a.out}")


if __name__ == "__main__":
    main()
