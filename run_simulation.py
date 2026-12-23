"""Sanity check: can the estimators recover a known adjustment speed?

    python run_simulation.py

Each row: 30 independent simulated samples of 500 events -> mean (sd) of the estimate.
Always validate an estimator on data where you know the answer before trusting it.
"""
import numpy as np
import pandas as pd

from idm.diffusion import lagged_regressions, lambda_from_lags, signed, speed_metrics
from idm.report import analyze
from idm.studies import simulation_study
from idm.simulate import simulate_panel

K, N_REP = 20, 30
rows = []
for lam in [1.0, 0.7, 0.4, 0.2, 0.1]:
    est = []
    for seed in range(N_REP):
        p = simulate_panel(n_events=500, lam=lam, post=K, seed=seed)
        sp = speed_metrics(signed(p.ar, p.info["surprise"]), K)
        sp.update(lambda_from_lags(lagged_regressions(p.ar, p.info["surprise"], K), K))
        # same markets, but signed by the first reaction (as when no surprise is available)
        sp["reaction_lambda"] = speed_metrics(signed(p.ar, p.ar[0]), K)["pa_lambda"]
        est.append(sp)
    e = pd.DataFrame(est)
    f = lambda c: f"{e[c].mean():.3f} ({e[c].std():.3f})"
    rows.append({"true λ": lam,
                 "true half-life": round(np.log(.5) / np.log(1 - lam), 2) if lam < 1 else 0.0,
                 "λ: CAR fit": f("pa_lambda"), "λ: lag-slope fit": f("reg_lambda"),
                 "λ: signed by reaction (biased)": f("reaction_lambda"),
                 "half-life": f("half_life_bars"), "IPT": f("ipt"),
                 "drift share": f("drift_share")})

print(f"Recovery of known diffusion speed: mean (sd) over {N_REP} samples x 500 events")
print(pd.DataFrame(rows).to_string(index=False))

# full report for one slow-diffusion world, with some pre-event leakage
analyze(simulation_study(lam=0.25, n_events=500, post=K, leak=0.15, seed=2))
