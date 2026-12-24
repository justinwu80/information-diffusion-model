"""Study builders: turn user choices into an event panel + how to sign/regress it.

Shared by the command-line scripts and the Streamlit app, so both always run
exactly the same analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from .abnormal import EventPanel, align_returns, build_panel, concat_panels
from .data import load_returns
from .diffusion import rank_score
from .events import FOMC_UNSCHEDULED, bar_ends, earnings_events, fomc_events, locate_event
from .placebo import PlaceboPool, build_pool, concat_pools
from .simulate import simulate_panel

EARNINGS_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "JNJ", "XOM",
                    "WMT", "PG", "KO", "DIS", "NFLX", "INTC", "CSCO", "PFE", "HD", "NKE",
                    "BA", "ORCL", "ADBE", "CRM", "MCD", "CAT", "GS", "UNH", "COST", "PEP", "T",
                    "V", "MA", "BAC", "WFC", "MS", "AXP", "LLY", "MRK", "ABBV", "ABT", "AMGN",
                    "GILD", "CVX", "COP", "LOW", "TGT", "SBUX", "TSLA", "AMD", "QCOM", "TXN",
                    "AVGO", "IBM", "GE", "HON", "UPS", "LMT", "VZ", "CMCSA", "NEE"]
FOMC_ASSETS = ["SPY", "TLT", "GLD", "UUP", "QQQ", "IWM", "IEF", "HYG"]

# window defaults: (pre, post, estimation window, unit)
WINDOWS = {
    ("earnings", "1d"): (5, 20, (-250, -30), "day"),
    ("earnings", "1h"): (7, 35, (-7 * 40, -7 * 3), "hour"),
    ("fomc", "1d"): (5, 10, (-120, -10), "day"),
    ("fomc", "1h"): (7, 21, (-7 * 25, -7 * 2), "hour"),
}


@dataclass
class Study:
    panel: EventPanel
    sign: pd.Series            # direction of the news, per event
    x: pd.Series               # regressor for the lagged regressions
    K: int                     # diffusion horizon (bars after the event)
    unit: str                  # "day" | "hour"
    x_label: str
    x_is_return: bool          # True -> slopes are continuation fractions
    title: str
    name: str                  # output folder name
    log: list[str] = field(default_factory=list)
    truth: dict | None = None  # known parameters (simulation only)
    clusters: pd.Series | None = None  # event-bar trading date for earnings inference
    placebo: PlaceboPool | None = None  # matched days without news (market studies only)


def _panel_and_pool(ret, events, news_times, pre, post, est, model, mkt=None):
    """Event panel plus placebo candidates that avoid every time in news_times."""
    panel = build_panel(ret, events, pre, post, est=est, model=model, mkt=mkt)
    if not panel.n:
        return panel, None
    index = align_returns(ret, model, mkt).index
    ends = bar_ends(index)
    bars = [locate_event(index, t, ends) for t in news_times]
    pool = build_pool(ret, panel.info, [b for b in bars if b is not None], pre, post, est, model, mkt)
    return panel, pool


def earnings_study(tickers: list[str], freq: str = "1d", pre: int | None = None,
                   post: int | None = None, sign_mode: str = "surprise", limit: int = 60,
                   refresh: bool = False,
                   progress: Callable[[int, int, str], None] | None = None) -> Study:
    d_pre, d_post, est, unit = WINDOWS[("earnings", freq)]
    pre, post = pre or d_pre, post or d_post
    mkt = load_returns("SPY", freq, refresh=refresh)
    panels, pools, log = [], [], []
    for i, t in enumerate(tickers):
        if progress:
            progress(i, len(tickers), t)
        try:
            ev = earnings_events(t, limit=limit, refresh=refresh)
            if ev.empty:
                log.append(f"{t}: no earnings dates")
                continue
            p, pool = _panel_and_pool(load_returns(t, freq, refresh=refresh), ev, ev["time"],
                                      pre, post, est, "market", mkt)
            log.append(f"{t}: {p.n} events ({(~ev['time_known']).sum()} unknown time of day)")
            if p.n:
                panels.append(p)
                pools.append(pool)
        except Exception as e:  # one bad ticker shouldn't kill the run
            log.append(f"{t}: skipped ({e})")
    if not panels:
        raise ValueError("No usable events. Check tickers / window lengths.")
    panel = concat_panels(panels)
    panel = panel.subset(panel.info["surprise_pct"].notna().to_numpy())

    if sign_mode == "surprise":
        sign, x = panel.info["surprise_pct"], rank_score(panel.info["surprise_pct"])
        x_label = "surprise rank (-.5..+.5)"
    else:
        sign, x, x_label = panel.ar[0], panel.ar[0], "event-bar AR"
    return Study(panel, sign, x, post, unit, x_label, sign_mode == "reaction",
                 f"Earnings announcements ({freq}, signed by {sign_mode})",
                 f"earnings_{freq}_{sign_mode}", log, clusters=panel.info["bar0"].dt.normalize(),
                 placebo=concat_pools(pools))


def fomc_study(asset: str, freq: str = "1d", pre: int | None = None,
               post: int | None = None, refresh: bool = False) -> Study:
    d_pre, d_post, est, unit = WINDOWS[("fomc", freq)]
    pre, post = pre or d_pre, post or d_post
    r = load_returns(asset, freq, refresh=refresh)
    ev = fomc_events()
    news = [*ev["time"], *pd.to_datetime(FOMC_UNSCHEDULED)]
    p, pool = _panel_and_pool(r, ev, news, pre, post, est, "mean")
    if p.n < 5:
        raise ValueError(f"Only {p.n} usable FOMC events for {asset} at {freq}.")
    return Study(p, p.ar[0], p.ar[0], post, unit, "event-bar AR", True,
                 f"FOMC statements → {asset} ({freq})", f"fomc_{freq}_{asset}",
                 [f"{asset}: {p.n} FOMC meetings"], placebo=pool)


def simulation_study(lam: float = 0.25, n_events: int = 500, post: int = 20,
                     leak: float = 0.0, jump_sd: float = 0.04, noise_sd: float = 0.015,
                     surprise_noise: float = 0.02, seed: int = 0) -> Study:
    p = simulate_panel(n_events=n_events, lam=lam, post=post, leak=leak, jump_sd=jump_sd,
                       noise_sd=noise_sd, surprise_noise=surprise_noise, seed=seed)
    s = p.info["surprise"]
    return Study(p, s, rank_score(s), post, "day", "surprise rank (-.5..+.5)", False,
                 f"Simulated market: λ={lam:g}, leakage={leak:.0%}", "simulation",
                 truth={"lam": lam, "leak": leak})
