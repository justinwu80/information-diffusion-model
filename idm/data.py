"""Price data: download from Yahoo Finance, cache to disk, turn into log returns.

All timestamps are converted to *naive New York time* so that event times
(e.g. "FOMC statement at 14:00") can be compared with bar times directly.

Yahoo limits on intraday history:
    1m  -> last ~7 days        5m/15m/30m -> last ~60 days
    1h  -> last ~730 days      1d         -> decades
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
NY = "America/New_York"


def _to_naive_ny(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if idx.tz is not None:
        idx = idx.tz_convert(NY).tz_localize(None)
    return idx


def load_prices(ticker: str, interval: str = "1d", start: str = "2012-01-01",
                refresh: bool = False) -> pd.Series:
    """Adjusted close prices, cached as CSV under data/cache/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{ticker.replace('^', '_')}_{interval}.csv"
    if path.exists() and not refresh:
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        s.name = ticker
        return s

    t = yf.Ticker(ticker)
    if interval == "1d":
        df = t.history(start=start, interval="1d", auto_adjust=True)
    else:
        # intraday: ask for the maximum lookback Yahoo allows for this interval
        period = {"1h": "730d", "60m": "730d", "30m": "60d", "15m": "60d",
                  "5m": "60d", "2m": "60d", "1m": "7d"}[interval]
        df = t.history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker} ({interval})")

    s = df["Close"].copy()
    s.index = _to_naive_ny(s.index)
    if interval == "1d":
        s.index = s.index.normalize()
    s.name = ticker
    s.to_csv(path)
    return s


def log_returns(prices: pd.Series) -> pd.Series:
    """r_t = ln(P_t / P_{t-1}).  The return labelled t covers (close_{t-1}, close_t].

    Log returns add over time, so a cumulative abnormal return (CAR) is just a sum.
    """
    return np.log(prices).diff().dropna()


def load_returns(ticker: str, interval: str = "1d", refresh: bool = False) -> pd.Series:
    return log_returns(load_prices(ticker, interval, refresh=refresh))
