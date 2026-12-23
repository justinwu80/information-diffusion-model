"""Event calendars and the mapping from an event timestamp to the bar that first
contains the news.

The timing convention matters more than anything else in an event study: put
t=0 one bar too early and you will "discover" pre-event leakage; one bar too
late and you will "discover" instant incorporation.

Rule used here: a return bar covers (end of previous bar, end of this bar].
The event bar (tau = 0) is the first bar whose END is strictly after the
event time.
    * daily bars end at 16:00 -> an earnings release at 16:05 lands on the
      next trading day, one at 07:00 lands on the same day.
    * hourly Yahoo bars are labelled by start (09:30, 10:30, ... 15:30) and
      end one hour later, except the last which ends at 16:00. The 09:30 bar's
      return also contains the overnight gap.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from .data import CACHE_DIR

# ---------------------------------------------------------------------------
# FOMC: scheduled statement dates (day 2 of each meeting), statement at 14:00 ET.
# Source: federalreserve.gov/monetarypolicy/fomccalendars.htm  -- verify there
# before relying on a specific date. Unscheduled/emergency actions (e.g. 2020-03-03,
# 2020-03-15) are deliberately excluded: we only study *scheduled* news.
# ---------------------------------------------------------------------------
FOMC_DATES = """
2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
""".split()


# Emergency statements: not studied, but kept out of the placebo sample.
FOMC_UNSCHEDULED = ["2020-03-03 10:00", "2020-03-15 17:00"]


def fomc_events() -> pd.DataFrame:
    times = pd.to_datetime(FOMC_DATES) + pd.Timedelta(hours=14)
    return pd.DataFrame({
        "event_id": [f"FOMC_{t:%Y-%m-%d}" for t in times],
        "ticker": "",
        "time": times,
        "time_known": True,
    })


def earnings_events(ticker: str, limit: int = 40, refresh: bool = False) -> pd.DataFrame:
    """Past earnings announcements with EPS surprise, from Yahoo (cached to disk).

    Columns: event_id, ticker, time (naive NY), time_known, eps_est, eps_act, surprise_pct
    Yahoo stamps announcements with a time of day (16:00 = after close,
    ~06:00-08:00 = before open). A stamp of exactly 00:00 means "time unknown".
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"earnings_{ticker}_{limit}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["time"])
    out = _fetch_earnings(ticker, limit)
    if not out.empty:
        out.to_csv(path, index=False)
    return out


def _fetch_earnings(ticker: str, limit: int) -> pd.DataFrame:
    df = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    if df is None or df.empty:
        warnings.warn(f"No earnings dates for {ticker}")
        return pd.DataFrame()
    df = df.dropna(subset=["Reported EPS"])          # drop future (unreported) dates
    idx = df.index.tz_convert("America/New_York").tz_localize(None)
    out = pd.DataFrame({
        "ticker": ticker,
        "time": idx,
        "time_known": idx != idx.normalize(),
        "eps_est": df["EPS Estimate"].to_numpy(),
        "eps_act": df["Reported EPS"].to_numpy(),
        "surprise_pct": df["Surprise(%)"].to_numpy(),
    })
    out["event_id"] = [f"{ticker}_{t:%Y-%m-%d}" for t in out["time"]]
    return out.sort_values("time").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Event time -> bar position
# ---------------------------------------------------------------------------
def is_daily(index: pd.DatetimeIndex) -> bool:
    return bool((index == index.normalize()).all())


def bar_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    close = index.normalize() + pd.Timedelta(hours=16)
    if is_daily(index):
        return close
    step = pd.Series(index).diff().mode().iloc[0]     # bar length, e.g. 1h
    ends = index + step
    return pd.DatetimeIndex(np.minimum(ends.values, close.values))


def locate_event(index: pd.DatetimeIndex, event_time: pd.Timestamp,
                 ends: pd.DatetimeIndex | None = None) -> int | None:
    """Integer position of the first bar whose end is after event_time."""
    if ends is None:
        ends = bar_ends(index)
    pos = int(np.searchsorted(ends.values, np.datetime64(event_time), side="right"))
    return pos if pos < len(index) else None
