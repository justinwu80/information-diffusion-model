"""FOMC statements: how fast does monetary-policy news get into asset prices?

    python run_fomc.py                       # daily, SPY TLT GLD UUP
    python run_fomc.py --freq 1h             # hourly, last ~2 years (~16-23 meetings)
    python run_fomc.py --assets SPY QQQ IWM --post 10

There is no free fed-funds-futures surprise series, so the "news" is measured by
each asset's own event-bar reaction (AR at tau=0). Events are signed by that
reaction and later bars are regressed on it, so b_k reads as: "what fraction of
the event-bar move is added (b>0, underreaction) or given back (b<0, overreaction)
k bars later". In an efficient market every b_k for k >= 1 is ~0.

Abnormal returns use the constant-mean model: the market IS what FOMC moves,
so a market model would subtract the effect we want to measure.
"""
import argparse

from idm.report import analyze
from idm.studies import fomc_study

ap = argparse.ArgumentParser()
ap.add_argument("--assets", nargs="+", default=["SPY", "TLT", "GLD", "UUP"])
ap.add_argument("--freq", default="1d", choices=["1d", "1h"])
ap.add_argument("--pre", type=int)
ap.add_argument("--post", type=int)
ap.add_argument("--refresh", action="store_true")
args = ap.parse_args()

for a in args.assets:
    try:
        analyze(fomc_study(a, args.freq, args.pre, args.post, args.refresh))
    except ValueError as e:
        print(f"{a}: {e}")
