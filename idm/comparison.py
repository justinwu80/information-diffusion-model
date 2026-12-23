"""Compare earnings diffusion across groups defined by EPS surprise magnitude."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .diffusion import bootstrap_rows, car_path, speed_metrics

SMALLER = "Smaller surprises"
LARGER = "Larger surprises"
DIFFERENCE = "Larger minus smaller"
METRICS = {"car_0_K": "Total signed CAR", "pa_lambda": "Speed λ", "drift_share": "Drift share"}


@dataclass
class SurpriseComparison:
    cutoff: float
    counts: pd.DataFrame
    metrics: pd.DataFrame
    path: pd.DataFrame
    n_boot: int

    def metrics_csv(self) -> str:
        table = self.metrics.join(self.counts, on="cohort")
        table["cutoff_abs_surprise_pct"] = self.cutoff
        table["bootstrap_draws"] = self.n_boot
        return table.to_csv()

    @property
    def weak_signal(self) -> bool:
        return not self.metrics.loc[[(SMALLER, "car_0_K"), (LARGER, "car_0_K")], "ci_lo"].gt(0).all()

    def display_table(self) -> pd.DataFrame:
        rows = []
        for (cohort, metric), result in self.metrics.iterrows():
            amount = "{:,.1f} bp" if metric == "car_0_K" else "{:.3f}"
            scale = 1e4 if metric == "car_0_K" else 1.0
            if metric == "drift_share":
                scale = 100
                amount = "{:.1f} pp" if cohort == DIFFERENCE else "{:.1f}%"
            estimate, lo, hi = [amount.format(value * scale) if np.isfinite(value) else "—"
                                for value in (result["estimate"], result["ci_lo"], result["ci_hi"])]
            rows.append({"Group": cohort, "Metric": METRICS[metric], "Estimate": estimate,
                         "Bootstrap 95% CI": f"{lo} to {hi}" if lo != "—" else "—",
                         "Usable draws": f"{int(result['valid_draws'])}/{self.n_boot}"})
        return pd.DataFrame(rows)


def compare_surprise_sizes(sar: pd.DataFrame, surprises: pd.Series, clusters: pd.Series,
                           K: int, n_boot: int = 500, seed: int = 0) -> SurpriseComparison | None:
    """Split signed events at the sample median of absolute surprise, in percent.

    Keep group membership fixed across bootstrap draws. Resample dates jointly
    so the difference accounts for shocks on dates shared by both groups.
    """
    magnitudes = surprises.reindex(sar.index).abs()
    magnitudes = magnitudes[np.isfinite(magnitudes)]
    returns = sar.loc[magnitudes.index, 0:K]
    dates = clusters.reindex(returns.index)
    cutoff = magnitudes.median()
    masks = {SMALLER: magnitudes.le(cutoff).to_numpy(), LARGER: magnitudes.gt(cutoff).to_numpy()}
    if not all(mask.any() for mask in masks.values()):
        return None

    counts = pd.DataFrame.from_dict({name: {"n_events": int(mask.sum()),
                                          "n_dates": dates[mask].nunique()}
                                    for name, mask in masks.items()}, orient="index")
    paths, estimates, draws = {}, {}, {}
    for name, mask in masks.items():
        sample = returns.iloc[mask]
        path = car_path(sample, clusters=dates)
        paths[name] = path[["n", "car", "car_lo", "car_hi"]]
        estimates[name] = pd.Series(speed_metrics(sample, K)).reindex(METRICS)
        draws[name] = pd.DataFrame(index=range(n_boot), columns=list(METRICS), dtype=float)

    for draw, rows in enumerate(bootstrap_rows(returns.index, n_boot, seed, clusters=dates)):
        for name, mask in masks.items():
            cohort_rows = rows[mask[rows]]
            if len(cohort_rows) and counts.loc[name, "n_dates"] >= 2:
                stats = speed_metrics(returns.iloc[cohort_rows], K)
                draws[name].loc[draw] = [stats[metric] for metric in METRICS]

    estimates[DIFFERENCE] = estimates[LARGER] - estimates[SMALLER]
    draws[DIFFERENCE] = draws[LARGER] - draws[SMALLER]
    metrics = pd.concat({name: pd.DataFrame({
        "estimate": estimate,
        "ci_lo": draws[name].quantile(0.025),
        "ci_hi": draws[name].quantile(0.975),
        "valid_draws": draws[name].count(),
    }) for name, estimate in estimates.items()}, names=["cohort", "metric"])
    return SurpriseComparison(float(cutoff), counts, metrics,
                              pd.concat(paths, names=["cohort", "tau"]), n_boot)
