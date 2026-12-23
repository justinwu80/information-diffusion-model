"""The standard 4-panel diffusion figure (static PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .diffusion import partial_adjustment_curve

TEAL, AMBER = "#238477", "#c26b27"
INK, INK2, GRID = "#142f3d", "#526a75", "#e1e9e9"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(0, color=INK2, lw=0.8)


def _fraction_panel(ax, path_df, speed, K, unit, unreliable):
    car0 = path_df.loc[0:K, "car_rebased"]
    total = car0.iloc[-1]
    k = np.arange(K + 1)
    if np.isfinite(total) and total > 0:
        ax.plot(k, car0 / total, color=TEAL, lw=2, marker="o", ms=4, label="observed")
        if np.isfinite(speed.get("pa_lambda", np.nan)):
            fit = partial_adjustment_curve(speed["pa_lambda"], speed["pa_A"], K) / total
            ax.plot(k, fit, color=AMBER, lw=2, ls="--",
                    label=f"partial adjustment  λ={speed['pa_lambda']:.2f}, "
                          f"half-life={speed['half_life_bars']:.2f} {unit}s")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    else:
        ax.text(0.5, 0.2, "A positive total CAR is required to plot the observed fraction.",
                transform=ax.transAxes, ha="center", color=INK2, fontsize=8)
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    warn = "\nPositive total CAR is uncertain" if unreliable else ""
    _style(ax, f"Fraction of {K}-{unit} move incorporated  (IPT={speed['ipt']:.2f}){warn}",
           f"{unit}s from event", "CAR(0..k) / CAR(0..K)")


def _placebo_panel(ax, placebo, unit):
    if placebo is None:
        ax.text(0.5, 0.5, "No placebo window this long fits between events.",
                transform=ax.transAxes, ha="center", color=INK2, fontsize=8)
    else:
        path = placebo.path * 1e4
        ax.fill_between(path.index, path["lo"], path["hi"], color=INK2, alpha=0.2, lw=0,
                        label="placebo 95% range")
        ax.plot(path.index, path["median"], color=INK2, lw=1.5, ls="--", label="placebo median")
        ax.plot(path.index, path["actual"], color=TEAL, lw=2, label="real events")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _style(ax, "Real events vs. days without news", f"{unit}s from event",
           "signed CAR from event bar, bp")


def diffusion_figure(path: str | Path, title: str, path_df: pd.DataFrame, speed: dict,
                     lags: pd.DataFrame, act: dict, K: int, unit: str = "day",
                     x_label: str = "surprise", b_scale: float = 1e4, unreliable: bool = False,
                     placebo=None, by_reaction: bool = False) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=130)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    bp = 1e4  # show returns in basis points

    # (a) signed CAR path, re-based to 0 at tau = -1 so tau=0 shows the event move
    ax = axes[0, 0]
    tau = path_df.index.to_numpy()
    ax.fill_between(tau, path_df["car_rebased_lo"] * bp, path_df["car_rebased_hi"] * bp,
                    color=TEAL, alpha=0.17, lw=0)
    ax.plot(tau, path_df["car_rebased"] * bp, color=TEAL, lw=2)
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    _style(ax, "Signed cumulative abnormal return (95% band)", f"{unit}s from event", "bp")

    # (b) placebo comparison, or fraction incorporated vs partial-adjustment fit
    if by_reaction:
        _placebo_panel(axes[0, 1], placebo, unit)
    else:
        _fraction_panel(axes[0, 1], path_df, speed, K, unit, unreliable)

    # (c) lagged regression slopes
    ax = axes[1, 0]
    lg = lags.drop(index="drift(1..K)", errors="ignore")
    if b_scale == 1:
        lg = lg.drop(index=0, errors="ignore")
    kk = lg.index.astype(int)
    ax.bar(kk, lg["b"] * b_scale, color=TEAL, width=0.7)
    intervals = lg.dropna(subset=["ci_lo", "ci_hi"])
    error = (intervals["ci_hi"] - intervals["ci_lo"]) * (b_scale / 2)
    ax.errorbar(intervals.index.astype(int), intervals["b"] * b_scale, yerr=error,
                fmt="none", ecolor=INK2, lw=1)
    d = lags.loc["drift(1..K)"]
    if b_scale == 1:
        drift_txt, ylab = f"{d['b']:+.2f}", "fraction of event-bar move (k ≥ 1)"
    else:
        drift_txt, ylab = f"{d['b']*b_scale:+.0f}bp", "bp per unit x"
    _style(ax, f"Lagged slopes b_k on {x_label}\ndrift(1..K): b={drift_txt}, t={d['t']:.2f}",
           f"{unit}s from event (k)", ylab)

    # (d) abnormal activity
    ax = axes[1, 1]
    r = act["ratio"]
    ax.plot(r.index, r.values, color=TEAL, lw=2)
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    H = act["act_half_life_bars"]
    _style(ax, f"Abnormal activity |AR| / normal   (half-life {H:.2f} {unit}s)",
           f"{unit}s from event", "ratio")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)
