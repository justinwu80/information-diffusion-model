"""Interactive Plotly versions of the four diffusion charts (used by the app).

Colors: teal = observed data, amber = model fit, gray = reference.
Text and axes are left to the Streamlit theme so the charts follow light/dark mode.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .diffusion import partial_adjustment_curve

TEAL, AMBER, GRAY = "#238477", "#c26b27", "#7e9098"
BAND = "rgba(35,132,119,0.20)"
BP = 1e4


def _layout(fig: go.Figure, title: str, xlab: str, ylab: str, height: int = 325) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0, xanchor="left", font=dict(size=15)),
                      height=height, margin=dict(l=10, r=12, t=47, b=20),
                      hovermode="x unified", showlegend=True,
                      legend=dict(orientation="h", y=-0.23, yanchor="top", x=0, font=dict(size=10)))
    fig.update_xaxes(title=xlab, zeroline=False, showline=False)
    fig.update_yaxes(title=ylab, zeroline=True, zerolinewidth=1, showline=False)
    return fig


def car_chart(path_df: pd.DataFrame, unit: str) -> go.Figure:
    tau = path_df.index.to_numpy()
    car, lo, hi = [path_df[c].to_numpy() * BP
                   for c in ("car_rebased", "car_rebased_lo", "car_rebased_hi")]
    fig = go.Figure()
    valid = np.isfinite(lo) & np.isfinite(hi)
    hover = "%{y:.1f} bp"
    if valid.any():
        band_tau, band_lo, band_hi = tau[valid], lo[valid], hi[valid]
        fig.add_scatter(x=np.r_[band_tau, band_tau[::-1]], y=np.r_[band_hi, band_lo[::-1]],
                        fill="toself", fillcolor=BAND, line=dict(width=0),
                        hoverinfo="skip", name="95% band")
        hover += "  (95%: %{customdata[0]:.1f} to %{customdata[1]:.1f})"
    fig.add_scatter(x=tau, y=car, mode="lines", line=dict(color=TEAL, width=2.4),
                    name="mean signed CAR", customdata=np.c_[lo, hi],
                    hovertemplate=hover + "<extra></extra>")
    fig.add_vline(x=0, line_dash="dash", line_color=GRAY, line_width=1)
    return _layout(fig, "Signed cumulative abnormal return", f"{unit}s from event",
                   "bp (0 at τ = −1)")


def surprise_car_chart(paths: pd.DataFrame, unit: str) -> go.Figure:
    fig = go.Figure()
    for (name, path), color in zip(paths.groupby(level="cohort", sort=False), (TEAL, AMBER)):
        bounds = path[["car_lo", "car_hi"]].to_numpy() * BP
        hover = "%{y:.1f} bp"
        if np.isfinite(bounds).all():
            hover += " (95%: %{customdata[0]:.1f} to %{customdata[1]:.1f} bp)"
        fig.add_scatter(x=path.index.get_level_values("tau"), y=path["car"] * BP,
                        mode="lines", line=dict(color=color, width=2), name=name,
                        customdata=bounds, hovertemplate=hover + f"<extra>{name}</extra>")
    return _layout(fig, "Signed cumulative abnormal return by surprise size",
                   f"{unit}s from event", "CAR from event bar (bp)")


def fraction_chart(path_df: pd.DataFrame, speed: dict, K: int, unit: str,
                   truth: dict | None = None) -> go.Figure:
    car0 = path_df.loc[0:K, "car_rebased"].to_numpy()
    total = car0[-1]
    k = np.arange(K + 1)
    fig = go.Figure()
    if np.isfinite(total) and total > 0:
        fig.add_scatter(x=k, y=car0 / total, mode="lines+markers",
                        line=dict(color=TEAL, width=2.4), marker=dict(size=6), name="Observed",
                        hovertemplate="%{y:.1%} incorporated<extra>observed</extra>")
        lam = speed.get("pa_lambda", np.nan)
        if np.isfinite(lam):
            fit = partial_adjustment_curve(lam, speed["pa_A"], K) / total
            fig.add_scatter(x=k, y=fit, mode="lines", line=dict(color=AMBER, width=2, dash="dash"),
                            name=f"Model fit (λ={lam:.2f})",
                            hovertemplate="%{y:.1%}<extra>fit</extra>")
    else:
        fig.add_annotation(text="A positive total CAR is required to plot the observed fraction.",
                           x=0.5, y=0.2, xref="paper", yref="paper", showarrow=False)
    if truth:
        tl = truth["lam"]
        true_curve = (1 - (1 - tl) ** (k + 1)) / (1 - (1 - tl) ** (K + 1))
        fig.add_scatter(x=k, y=true_curve, mode="lines", line=dict(color=GRAY, width=2, dash="dot"),
                        name=f"True curve (λ={tl:g})",
                        hovertemplate="%{y:.1%}<extra>truth</extra>")
    fig.add_hline(y=1, line_dash="dot", line_color=GRAY, line_width=1)
    _layout(fig, f"Fraction of the {K}-{unit} move incorporated",
            f"{unit}s from event", "Share of total CAR")
    return fig.update_yaxes(tickformat=".0%")


def placebo_chart(path: pd.DataFrame, unit: str) -> go.Figure:
    tau = path.index.to_numpy()
    actual, median, lo, hi = [path[c].to_numpy() * BP for c in ("actual", "median", "lo", "hi")]
    fig = go.Figure()
    fig.add_scatter(x=np.r_[tau, tau[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                    fillcolor="rgba(126,144,152,0.25)", line=dict(width=0), hoverinfo="skip",
                    name="Placebo 95% range")
    fig.add_scatter(x=tau, y=median, mode="lines", line=dict(color=GRAY, width=2, dash="dash"),
                    name="Placebo median", customdata=np.c_[lo, hi],
                    hovertemplate="%{y:.1f} bp  (95%: %{customdata[0]:.1f} to %{customdata[1]:.1f})"
                                  "<extra>placebo</extra>")
    fig.add_scatter(x=tau, y=actual, mode="lines", line=dict(color=TEAL, width=2.4),
                    name="Real events", hovertemplate="%{y:.1f} bp<extra>real</extra>")
    return _layout(fig, "Real events vs. days without news", f"{unit}s from event",
                   "signed CAR from event bar (bp)")


def lags_chart(lags: pd.DataFrame, unit: str, x_is_return: bool) -> go.Figure:
    lg = lags.drop(index="drift(1..K)", errors="ignore")
    if x_is_return:
        lg = lg.drop(index=0, errors="ignore")
    k = lg.index.astype(int)
    scale = 1.0 if x_is_return else BP
    b = lg["b"].astype(float) * scale
    error = (lg["ci_hi"] - lg["ci_lo"]) * (scale / 2)
    t = lg["t"].astype(float)
    fig = go.Figure(go.Bar(
        x=k, y=b, marker_color=TEAL, marker_line_width=0, name="slope b_k",
        error_y=dict(type="data", array=error, color=GRAY, thickness=1.2, width=3),
        customdata=np.c_[t, lg["p"].astype(float)],
        hovertemplate=("b = %{y:.3f}" if x_is_return else "b = %{y:.1f} bp") +
                      "   t = %{customdata[0]:.2f}, p = %{customdata[1]:.3f}<extra></extra>"))
    if x_is_return:
        ylab = "fraction of event-bar move (k ≥ 1)"
    else:
        ylab = "bp, top- minus bottom-surprise"
    _layout(fig, "Lagged slopes b_k (95% CI)", f"{unit}s after event (k)", ylab)
    return fig.update_layout(hovermode="closest", showlegend=False)


def activity_chart(act: dict, unit: str) -> go.Figure:
    r = act["ratio"]
    fig = go.Figure(go.Scatter(x=r.index, y=r.values, mode="lines",
                               line=dict(color=TEAL, width=2.4), name="|AR| / normal",
                               hovertemplate="%{y:.2f}× normal<extra></extra>"))
    fig.add_hline(y=1, line_dash="dot", line_color=GRAY, line_width=1)
    fig.add_vline(x=0, line_dash="dash", line_color=GRAY, line_width=1)
    _layout(fig, "Abnormal activity: |AR| relative to normal", f"{unit}s from event",
            "ratio (1 = normal)")
    return fig.update_layout(showlegend=False)
