"""Earnings announcements: how fast do EPS surprises get into prices?

    python run_earnings.py                       # daily, default large caps
    python run_earnings.py --tickers NVDA AMD INTC --post 40
    python run_earnings.py --freq 1h             # hourly (only ~2y of history -> fewer events)
    python run_earnings.py --sign reaction       # sign by the price reaction instead of EPS surprise
    python run_earnings.py --compare-surprises   # compare smaller and larger EPS surprises

Abnormal returns use the market model vs SPY.
"""
import argparse

from idm.report import analyze
from idm.studies import EARNINGS_TICKERS, earnings_study

ap = argparse.ArgumentParser()
ap.add_argument("--tickers", nargs="+", default=EARNINGS_TICKERS)
ap.add_argument("--freq", default="1d", choices=["1d", "1h"])
ap.add_argument("--pre", type=int)
ap.add_argument("--post", type=int)
ap.add_argument("--limit", type=int, default=60, help="earnings dates per ticker to request")
ap.add_argument("--sign", default="surprise", choices=["surprise", "reaction"])
ap.add_argument("--compare-surprises", action="store_true",
                help="compare earnings events split at the median absolute EPS surprise")
ap.add_argument("--refresh", action="store_true")
args = ap.parse_args()

analyze(earnings_study(args.tickers, args.freq, args.pre, args.post, args.sign,
                       args.limit, args.refresh), compare_surprises=args.compare_surprises)
