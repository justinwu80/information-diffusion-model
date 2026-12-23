"""Information Diffusion Model (IDM).

Measure how fast scheduled news (earnings, FOMC) is incorporated into prices.

Pipeline:
    data.py       download + cache prices, convert to log returns
    events.py     event calendars (FOMC, earnings) and mapping events to bars
    abnormal.py   expected-return models -> abnormal-return event panel
    diffusion.py  speed-of-incorporation metrics + lagged regressions
    placebo.py    the same analysis on matched days without news
    simulate.py   synthetic markets with a known adjustment speed (for validation)
    plots.py      the standard 4-panel diffusion figure
"""
