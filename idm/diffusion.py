"""Speed-of-incorporation metrics.

Notation: tau = bars relative to the event (tau = 0 is the first bar containing
the news). K = horizon over which we measure diffusion. Returns are *signed*
before averaging (multiplied by the sign of the news) so good and bad news do
not cancel.

Metrics
-------
1. Signed CAR path             mean cumulative abnormal return, with 95% band.
                               Pre-event drift = anticipation/leakage.
2. Partial-adjustment speed    fit   CAR(k) = A * (1 - (1-lam)^(k+1)),  k = 0..K
   (lambda, half-life)         i.e. each bar the price closes a fraction lam of the
                               remaining gap to its new value A.
                               lam = 1 -> instant; half-life = ln(.5)/ln(1-lam) bars.
3. IPT (intra-period           mean over k=0..K of CAR(k)/CAR(K): the area under the
   timeliness)                 normalised CAR curve. 1 = everything at tau=0,
                               ~0.5 = linear drift over the window.
4. Drift share                 CAR(1..K) / CAR(0..K): fraction of the total move that
                               happens AFTER the event bar. 0 = efficient at this
                               sampling frequency.
5. Lagged regressions          AR_{i,tau=k} = a_k + b_k * x_i + e     for each k
                               x = surprise (or the tau=0 reaction). Efficient
                               markets: b_k = 0 for every k >= 1. b_k > 0 at k >= 1
                               is underreaction (slow diffusion, e.g. post-earnings
                               drift); b_k < 0 is overreaction / reversal.
6. Activity decay              mean |AR| relative to normal for that time slot.
                               Fit  ratio(tau) - 1 = B * 2^(-tau/H)  ->  H = half-life of
                               abnormal trading activity: how long the market keeps
                               "processing" the news, regardless of direction.
"""
from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as student_t


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def rank_score(x: pd.Series) -> pd.Series:
    """Map a surprise to [-0.5, 0.5] by its rank. Robust to outliers (an EPS
    surprise of +4000% on a near-zero estimate stops mattering), and the slope
    of a regression on it reads as 'top-minus-bottom surprise return'."""
    return x.rank(pct=True) - 0.5


def signed(ar: pd.DataFrame, sign: pd.Series) -> pd.DataFrame:
    s = np.sign(sign.reindex(ar.index)).replace(0, np.nan)
    return ar.mul(s, axis=0).dropna(how="all")


def _grid_fit(y: np.ndarray, basis) -> tuple[float, float, float]:
    """Fit y ~ A * basis(theta) by grid search over theta, A in closed form.
    Returns (theta, A, sse). Simple, transparent, never fails to converge."""
    best = (np.nan, np.nan, np.inf)
    for theta, g in basis:
        A = (g @ y) / (g @ g)
        sse = ((y - A * g) ** 2).sum()
        if sse < best[2]:
            best = (theta, A, sse)
    return best


LAM_GRID = np.concatenate([np.linspace(0.002, 0.2, 100), np.linspace(0.2, 1.0, 161)[1:]])


@lru_cache(maxsize=32)
def _adjustment_basis(K: int) -> tuple[np.ndarray, np.ndarray]:
    basis = 1 - (1 - LAM_GRID[:, None]) ** (np.arange(K + 1) + 1)
    return basis, (basis ** 2).sum(axis=1)


def fit_lambda(path: np.ndarray) -> tuple[float, float]:
    """Least-squares (lambda, A) for path(k) = A * (1 - (1-lam)^(k+1)). The same grid
    search as _grid_fit, done for all lambdas at once because every resample needs it."""
    basis, norm = _adjustment_basis(len(path) - 1)
    A = basis @ path / norm
    sse = ((path - A[:, None] * basis) ** 2).sum(axis=1)
    if not np.isfinite(sse).any():
        return np.nan, np.nan
    best = int(np.nanargmin(sse))
    return LAM_GRID[best], A[best]


# ---------------------------------------------------------------------------
# 1. CAR path
# ---------------------------------------------------------------------------
def _align_clusters(clusters: pd.Series, index: pd.Index) -> pd.Series:
    groups = clusters.reindex(index)
    if groups.isna().any():
        raise ValueError("Each event must have a cluster label.")
    return groups


def _mean_se(values: pd.DataFrame, clusters: pd.Series | None) -> tuple[pd.Series, pd.Series | float]:
    n = values.count()
    if clusters is None:
        return values.std(ddof=1) / np.sqrt(n), 1.96

    # Cluster-robust intercept-only OLS, with the finite-sample correction G / (G - 1).
    scores = values.sub(values.mean()).groupby(clusters).sum()
    groups = (values.groupby(clusters).count() > 0).sum()
    df = (groups - 1).where(groups > 1)
    se = np.sqrt(scores.pow(2).sum() * groups / df) / n
    critical = pd.Series(student_t.ppf(0.975, df), index=values.columns)
    return se, critical


def car_path(sar: pd.DataFrame, *, clusters: pd.Series | None = None) -> pd.DataFrame:
    """Mean signed AR and CAR per bar, with pointwise 95% confidence bands.

    The original CAR starts at the first column. The chart uses CAR rebased to
    zero at tau = -1, including a confidence band computed after rebasing each event.
    """
    if clusters is not None:
        clusters = _align_clusters(clusters, sar.index)
    mean_ar = sar.mean()
    ar_se, _ = _mean_se(sar, clusters)
    out = pd.DataFrame({"n": sar.count(), "mean_ar": mean_ar,
                        "t_ar": mean_ar / ar_se.where(ar_se > 0)})
    car = sar.cumsum(axis=1)
    rebased = car.sub(car[-1], axis=0) if -1 in car.columns else car
    for name, values in (("car", car), ("car_rebased", rebased)):
        mean = values.mean()
        se, critical = _mean_se(values, clusters)
        out[name] = mean
        out[f"{name}_se"] = se
        out[f"{name}_lo"] = mean - critical * se
        out[f"{name}_hi"] = mean + critical * se
    return out


# ---------------------------------------------------------------------------
# 2-4. speed metrics on the mean signed CAR from tau = 0
# ---------------------------------------------------------------------------
def speed_metrics(sar: pd.DataFrame, K: int) -> dict:
    return speed_from_path(sar.loc[:, 0:K].cumsum(axis=1).mean().to_numpy())


def speed_from_path(car0: np.ndarray) -> dict:
    """Speed metrics from a mean signed path CAR(0..k), k = 0..K."""
    lam, A = fit_lambda(car0)
    total = car0[-1]
    ok = A > 0 and total > 0
    half_life = np.log(0.5) / np.log(1 - lam) if lam < 1 else 0.0
    return {
        "car_0_K": total,
        "pa_lambda": lam if ok else np.nan,
        "pa_A": A,
        "half_life_bars": half_life if ok else np.nan,
        "bars_to_90pct": (np.log(0.1) / np.log(1 - lam) if lam < 1 else 0.0) if ok else np.nan,
        "ipt": np.mean(car0 / total) if ok else np.nan,
        "drift_share": (total - car0[0]) / total if ok else np.nan,
    }


def partial_adjustment_curve(lam: float, A: float, K: int) -> np.ndarray:
    k = np.arange(K + 1)
    return A * (1 - (1 - lam) ** (k + 1))


def bootstrap_rows(index: pd.Index, n_boot: int, seed: int,
                   *, clusters: pd.Series | None = None) -> Iterator[np.ndarray]:
    """Draw row positions, resampling individual events or entire clusters."""
    rng = np.random.default_rng(seed)
    blocks = None
    if clusters is not None:
        groups = _align_clusters(clusters, index)
        blocks = list(groups.groupby(groups, sort=False).indices.values())
    n_units = len(index) if blocks is None else len(blocks)
    if n_units >= 2:
        for _ in range(n_boot):
            chosen = rng.integers(n_units, size=n_units)
            yield chosen if blocks is None else np.concatenate([blocks[i] for i in chosen])


def bootstrap_speed(sar: pd.DataFrame, K: int, n_boot: int = 500, seed: int = 0,
                    *, clusters: pd.Series | None = None) -> pd.DataFrame:
    """Percentile CIs from resampling events or whole clusters with replacement."""
    draws = []
    for rows in bootstrap_rows(sar.index, n_boot, seed, clusters=clusters):
        draws.append(speed_metrics(sar.iloc[rows], K))
    point = pd.Series(speed_metrics(sar, K))
    d = pd.DataFrame(draws, columns=point.index, dtype=float)
    return pd.DataFrame({"estimate": point,
                         "ci_lo": d.quantile(0.025),
                         "ci_hi": d.quantile(0.975)})


# ---------------------------------------------------------------------------
# 5. lagged regressions
# ---------------------------------------------------------------------------
def lagged_regressions(ar: pd.DataFrame, x: pd.Series, K: int,
                       start: int = 0, *, clusters: pd.Series | None = None) -> pd.DataFrame:
    """AR at each tau = k regressed on x, with HC1 or cluster-robust SEs.
    Also a final row 'drift' = CAR(1..K) on x: the classic post-announcement drift test."""
    x = x.reindex(ar.index)
    groups = _align_clusters(clusters, ar.index) if clusters is not None else None
    rows = {}
    targets = {k: ar[k] for k in range(start, K + 1)}
    targets["drift(1..K)"] = ar.loc[:, 1:K].sum(axis=1)
    for name, y in targets.items():
        columns = [y.rename("y"), x.rename("x")]
        if groups is not None:
            columns.append(groups.rename("cluster"))
        d = pd.concat(columns, axis=1).dropna()
        row = dict.fromkeys(("b", "se", "t", "p", "r2", "ci_lo", "ci_hi"), np.nan)
        row["n"] = len(d)
        rows[name] = row
        if groups is not None:
            row["n_clusters"] = d["cluster"].nunique()
        if d["x"].nunique() < 2:
            continue

        model = sm.OLS(d["y"], sm.add_constant(d["x"]))
        if len(d) <= 2 or (groups is not None and row["n_clusters"] < 2):
            fit = model.fit()
            row.update(b=fit.params["x"], r2=fit.rsquared)
            continue
        if groups is None:
            fit = model.fit(cov_type="HC1")
        else:
            fit = model.fit(cov_type="cluster", cov_kwds={"groups": d["cluster"]}, use_t=True)
        lo, hi = fit.conf_int().loc["x"]
        row.update(b=fit.params["x"], se=fit.bse["x"], t=fit.tvalues["x"], p=fit.pvalues["x"],
                   r2=fit.rsquared, ci_lo=lo, ci_hi=hi)
    return pd.DataFrame(rows).T


def lambda_from_lags(lags: pd.DataFrame, K: int) -> dict:
    """Regression analogue of the partial-adjustment fit.

    Under partial adjustment b_k = C * lam * (1-lam)^k, so the cumulative slope
    sum_{j<=k} b_j = C * (1 - (1-lam)^(k+1)) -- the same curve as the CAR fit,
    but weighting events by surprise *magnitude* rather than only its sign."""
    cb = lags.loc[list(range(0, K + 1)), "b"].astype(float).cumsum().to_numpy()
    lam, C = fit_lambda(cb)
    ok = C > 0
    return {"reg_lambda": lam if ok else np.nan,
            "reg_half_life_bars": (np.log(0.5) / np.log(1 - lam) if lam < 1 else 0.0) if ok else np.nan}


# ---------------------------------------------------------------------------
# 6. activity decay
# ---------------------------------------------------------------------------
def activity_decay(absz: pd.DataFrame, K: int) -> dict:
    ratio = absz.mean()
    y = ratio.loc[0:K].to_numpy() - 1.0
    tau = np.arange(K + 1)
    H_grid = np.geomspace(0.1, 10 * max(K, 1), 300)
    H, B, _ = _grid_fit(y, ((h, 2.0 ** (-tau / h)) for h in H_grid))
    return {"ratio": ratio, "act_half_life_bars": H if B > 0 else np.nan, "act_B": B,
            "pre_ratio": ratio.loc[:-1].mean()}
