"""Synthetic markets with a KNOWN diffusion speed.

Use this to check that the estimators in diffusion.py recover the truth before
trusting them on real data (and to build intuition for what each metric shows).

Data-generating process for each event i:
    true value jump        J_i ~ N(0, jump_sd)
    observed surprise      S_i = J_i + N(0, surprise_noise)     (analysts' surprise is a noisy signal)
    price gap to close     g_tau = J_i  for tau >= 0
    partial adjustment     dp_tau = lam * (J_i - p_{tau-1})          (p_{-1} = 0)
    abnormal return        AR_tau = dp_tau + N(0, noise_sd)           (non-news noise)

    Pre-event bars: optional leakage — a fraction `leak` of J arrives evenly
    over the `pre` bars before the event.

Theory to check against:
    mean signed CAR(k)  ~ |J| * (1 - (1-lam)^(k+1))
    lagged slope b_k    = lam (1-lam)^k * Cov(J,S)/Var(S)   (geometric decay at rate 1-lam)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .abnormal import EventPanel


def simulate_panel(n_events: int = 400, lam: float = 0.4, pre: int = 5, post: int = 20,
                   jump_sd: float = 0.04, noise_sd: float = 0.015,
                   surprise_noise: float = 0.02, leak: float = 0.0,
                   seed: int = 0) -> EventPanel:
    rng = np.random.default_rng(seed)
    taus = np.arange(-pre, post + 1)
    J = rng.normal(0, jump_sd, n_events)
    S = J + rng.normal(0, surprise_noise, n_events)

    ar = np.zeros((n_events, len(taus)))
    for i in range(n_events):
        p = 0.0
        for j, tau in enumerate(taus):
            if tau < 0:
                dp = leak * J[i] / pre if pre else 0.0
            else:
                dp = lam * (J[i] - p)
            p += dp
            ar[i, j] = dp
    ar += rng.normal(0, noise_sd, ar.shape)

    ids = [f"SIM_{i:04d}" for i in range(n_events)]
    ar_df = pd.DataFrame(ar, index=ids, columns=taus)
    ar_df.columns.name = "tau"
    # activity ratio relative to pure-noise mean |AR| = noise_sd * sqrt(2/pi)
    absz = ar_df.abs() / (noise_sd * np.sqrt(2 / np.pi))
    info = pd.DataFrame({"surprise": S, "jump": J}, index=ids)
    return EventPanel(ar_df, absz, info)
