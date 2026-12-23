"""Placebo test: run the same analysis on days WITHOUT scheduled news.

Why it matters: when events are signed by their own first reaction, tau = 0 is
positive by construction. Ordinary noise then looks like news that was absorbed
instantly, and lambda is pushed toward 1 even if no information arrived. The
placebo shows what each statistic looks like when there is nothing to find.

How a placebo sample is drawn
    * Every event moves by a random number of trading days (up to a year either
      way), keeping its asset and time of day.
    * Events on the same date move together, so shared market shocks stay shared.
    * A placebo bar must be more than max(pre, post) bars from every known event
      of that asset, and lie inside the span of its known event calendar.
    * Expected returns are re-fit before each placebo bar, exactly as for events.
Each event keeps its own surprise, so surprise-signed studies test whether the
surprise "predicts" returns around the wrong dates.

Not replicated: the larger-|AR| rule for events with an unknown time of day.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .abnormal import align_returns
from .diffusion import speed_from_path

MAX_SHIFT_DAYS = 250
ROWS = {"day0": "Event-bar move", "pa_lambda": "Speed λ", "drift_t": "Later drift, t-statistic"}


@dataclass
class PlaceboPool:
    ar: np.ndarray        # abnormal returns, one row per eligible placebo bar, tau = 0..post
    rows: pd.DataFrame    # event_id x shift -> row of `ar` (-1 = not eligible)


@dataclass
class PlaceboResult:
    table: pd.DataFrame   # index = ROWS; actual, median, lo, hi, p
    path: pd.DataFrame    # index = tau 0..K; actual, median, lo, hi (signed CAR from tau = 0)
    n_draws: int
    coverage: float       # average share of events that have a placebo bar in a draw

    @property
    def has_signal(self) -> bool:
        """Is the event-bar move clearly larger than on days without news?"""
        return bool(self.table.loc["day0", "p"] < 0.05)

    @property
    def ratio(self) -> float:
        actual, median = self.table.loc["day0", ["actual", "median"]]
        return actual / median if median > 0 else np.nan

    def display_table(self) -> pd.DataFrame:
        rows = []
        for key, label in ROWS.items():
            r = self.table.loc[key]
            scale, fmt = (1e4, "{:.0f} bp") if key == "day0" else (1.0, "{:.2f}")
            a, m, lo, hi = [fmt.format(v * scale) if np.isfinite(v) else "—"
                            for v in r[["actual", "median", "lo", "hi"]]]
            rows.append({"Measure": label, "Real events": a, "Placebo median": m,
                         "Placebo 95% range": f"{lo} to {hi}", "p-value": format_p(r["p"])})
        return pd.DataFrame(rows)


def format_p(p: float) -> str:
    return "—" if not np.isfinite(p) else "<0.01" if p < 0.01 else f"{p:.2f}"


def build_pool(ret: pd.Series, info: pd.DataFrame, event_bars: list[int], pre: int, post: int,
               est: tuple[int, int], model: str = "market",
               mkt: pd.Series | None = None) -> PlaceboPool:
    """Placebo candidates for one asset.

    info        EventPanel.info of the real events (uses index and bar0)
    event_bars  bar positions of ALL known news, including events not in the panel
    """
    df = align_returns(ret, model, mkt)
    r, m, idx = df["r"].to_numpy(), df["m"].to_numpy(), df.index
    n, bars = len(idx), np.unique(event_bars)
    shifts = np.r_[-MAX_SHIFT_DAYS:0, 1:MAX_SHIFT_DAYS + 1]

    # eligible bars: enough history and future, and far enough from any known event
    pos = np.arange(n)
    after = np.searchsorted(bars, pos).clip(max=len(bars) - 1)
    distance = np.minimum(np.abs(pos - bars[after]), np.abs(pos - bars[(after - 1).clip(min=0)]))
    p = pos[(pos + est[0] >= 0) & (pos + post < n) & (distance > max(pre, post))
            & (pos > bars[0]) & (pos < bars[-1])]
    row_of = np.full(n, -1)
    row_of[p] = np.arange(len(p))

    # expected-return model on each bar's own estimation window (rolling sums)
    def rolling(v):
        total = np.r_[0.0, np.cumsum(v)]
        return (total[p + est[1]] - total[p + est[0]]) / (est[1] - est[0])

    if model == "raw":
        alpha = beta = np.zeros(len(p))
    else:
        beta = np.zeros(len(p))
        if model == "market":
            beta = (rolling(r * m) - rolling(r) * rolling(m)) / (rolling(m * m) - rolling(m) ** 2)
        alpha = rolling(r) - beta * rolling(m)
    window = p[:, None] + np.arange(post + 1)
    ar = r[window] - alpha[:, None] - beta[:, None] * m[window]

    # move each event by whole trading days, keeping its time-of-day slot
    day, days = pd.factorize(idx.normalize())
    slot, slots = pd.factorize(idx.time)
    bar_at = np.full((len(days), len(slots)), -1)
    bar_at[day, slot] = pos
    event_pos = idx.get_indexer(pd.DatetimeIndex(info["bar0"]))
    target_day = day[event_pos][:, None] + shifts
    bar = np.where((target_day >= 0) & (target_day < len(days)),
                   bar_at[target_day.clip(0, len(days) - 1), slot[event_pos][:, None]], -1)
    rows = np.where(bar >= 0, row_of[bar], -1)
    return PlaceboPool(ar, pd.DataFrame(rows, index=info.index, columns=shifts))


def concat_pools(pools: list[PlaceboPool]) -> PlaceboPool:
    offset, rows = 0, []
    for pool in pools:
        rows.append(pool.rows.where(pool.rows < 0, pool.rows + offset))
        offset += len(pool.ar)
    return PlaceboPool(np.concatenate([pool.ar for pool in pools]), pd.concat(rows))


def slope_t(y: np.ndarray, x: np.ndarray, clusters: np.ndarray | None = None) -> float:
    """t-statistic of the slope in y = a + b x, matching diffusion.lagged_regressions
    (HC1, or cluster-robust when integer cluster codes are given)."""
    n, xd = len(y), x - x.mean()
    sxx = xd @ xd
    if n <= 2 or sxx == 0:
        return np.nan
    b = xd @ y / sxx
    score = xd * (y - y.mean() - b * xd)
    correction = n / (n - 2)
    if clusters is not None:
        groups = len(np.unique(clusters))
        if groups < 2:
            return np.nan
        score = np.bincount(clusters, score)
        correction = groups / (groups - 1) * (n - 1) / (n - 2)
    variance = correction * (score @ score) / sxx ** 2
    return b / np.sqrt(variance) if variance > 0 else np.nan


def _statistics(ar: np.ndarray, sign: np.ndarray, x: np.ndarray, K: int,
                clusters: np.ndarray | None) -> tuple[list[float], np.ndarray]:
    use = np.isfinite(sign) & (sign != 0)
    path = (ar[use, :K + 1] * np.sign(sign[use])[:, None]).mean(axis=0).cumsum()
    ok = np.isfinite(x)
    drift_t = slope_t(ar[ok, 1:K + 1].sum(axis=1), x[ok], None if clusters is None else clusters[ok])
    return [path[0], speed_from_path(path)["pa_lambda"], drift_t], path


def run_placebo(pool: PlaceboPool, ar: pd.DataFrame, sign: pd.Series, x: pd.Series, K: int,
                *, by_reaction: bool, clusters: pd.Series | None = None,
                n_draws: int = 500, seed: int = 0) -> PlaceboResult | None:
    """Compare a study with placebo samples. None if no event has a placebo bar.

    by_reaction  sign and regress each placebo on its own first bar, as the study does
    """
    rows = pool.rows.loc[ar.index].to_numpy()
    codes = np.arange(len(ar)) if clusters is None else pd.factorize(clusters.reindex(ar.index))[0]
    test_codes = None if clusters is None else codes
    real_sign, real_x = [s.reindex(ar.index).to_numpy(dtype=float) for s in (sign, x)]

    # Shifts allowed for each date: those that place (nearly) all of its events.
    valid = pd.DataFrame(rows >= 0).groupby(codes).sum().to_numpy()
    best = valid.max(axis=1, keepdims=True)
    group, option = np.nonzero((valid > 0) & (valid >= 0.8 * best))
    n_options = np.bincount(group, minlength=len(valid))
    if not n_options.any():
        return None
    first = np.r_[0, np.cumsum(n_options)[:-1]]

    rng = np.random.default_rng(seed)
    stats, paths, used = [], [], []
    for _ in range(n_draws):
        pick = first + (rng.random(len(valid)) * n_options).astype(int)
        shift = np.where(n_options > 0, option[pick.clip(max=len(option) - 1)], 0)
        row = rows[np.arange(len(rows)), shift[codes]]
        keep = (row >= 0) & (n_options[codes] > 0)
        sample = pool.ar[row[keep]]
        s, regressor = ((sample[:, 0], sample[:, 0]) if by_reaction
                        else (real_sign[keep], real_x[keep]))
        stat, path = _statistics(sample, s, regressor, K,
                                 None if test_codes is None else test_codes[keep])
        stats.append(stat)
        paths.append(path)
        used.append(keep.mean())

    actual, actual_path = _statistics(ar.loc[:, 0:K].to_numpy(), real_sign, real_x, K, test_codes)
    draws = pd.DataFrame(stats, columns=list(ROWS))
    table = pd.DataFrame({"actual": pd.Series(actual, index=list(ROWS)), "median": draws.median(),
                          "lo": draws.quantile(0.025), "hi": draws.quantile(0.975)})
    # Monte Carlo p-values: is day 0 larger, and is the drift more extreme, than without news?
    # lambda gets none: a value inside the placebo range is uninformative, not "efficient".
    table["p"] = np.nan
    table.loc["day0", "p"] = (1 + (draws["day0"] >= actual[0]).sum()) / (1 + n_draws)
    if np.isfinite(actual[2]):
        table.loc["drift_t", "p"] = (1 + (draws["drift_t"].abs() >= abs(actual[2])).sum()) / (1 + n_draws)
    p = np.array(paths)
    path = pd.DataFrame({"actual": actual_path, "median": np.median(p, axis=0),
                         "lo": np.quantile(p, 0.025, axis=0), "hi": np.quantile(p, 0.975, axis=0)})
    path.index.name = "tau"
    return PlaceboResult(table, path, n_draws, float(np.mean(used)))
