"""Offline tests (no network): event timing, panel construction, estimator recovery.

    pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from idm.abnormal import build_panel
from idm.diffusion import (bootstrap_speed, car_path, lagged_regressions, lambda_from_lags,
                           signed, speed_metrics)
from idm.events import bar_ends, locate_event
from idm.simulate import simulate_panel


# ---------------------------------------------------------------- event timing
def test_daily_timing_before_and_after_close():
    idx = pd.bdate_range("2024-01-01", periods=10)
    after_close = pd.Timestamp("2024-01-03 16:05")
    before_open = pd.Timestamp("2024-01-03 07:00")
    at_close = pd.Timestamp("2024-01-03 16:00")
    assert idx[locate_event(idx, before_open)] == pd.Timestamp("2024-01-03")
    assert idx[locate_event(idx, after_close)] == pd.Timestamp("2024-01-04")
    assert idx[locate_event(idx, at_close)] == pd.Timestamp("2024-01-04")


def test_hourly_timing_fomc_lands_in_1330_bar():
    days = pd.bdate_range("2024-01-02", periods=3)
    starts = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    idx = pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} {s}") for d in days for s in starts])
    ends = bar_ends(idx)
    assert ends[6] == pd.Timestamp("2024-01-02 16:00")       # last bar is half an hour
    pos = locate_event(idx, pd.Timestamp("2024-01-03 14:00"))
    assert idx[pos] == pd.Timestamp("2024-01-03 13:30")
    pos = locate_event(idx, pd.Timestamp("2024-01-03 16:00"))  # after close -> next open
    assert idx[pos] == pd.Timestamp("2024-01-04 09:30")


# ------------------------------------------------------------- panel building
def test_build_panel_recovers_injected_jump():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=600)
    ret = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    event_day = idx[400]
    ret[event_day] += 0.05
    ev = pd.DataFrame({"event_id": ["E1"], "time": [event_day + pd.Timedelta(hours=9)],
                       "time_known": [True]})
    p = build_panel(ret, ev, pre=5, post=10, model="mean")
    assert p.n == 1
    assert p.ar.loc["E1", 0] == pytest.approx(0.05, abs=0.03)
    assert p.ar.loc["E1", 0] == p.ar.loc["E1"].abs().max()
    assert p.absz.loc["E1", 0] > 3


def test_events_without_history_are_dropped():
    idx = pd.bdate_range("2020-01-01", periods=100)
    ret = pd.Series(0.0, index=idx)
    ev = pd.DataFrame({"event_id": ["E1"], "time": [idx[50]], "time_known": [True]})
    assert build_panel(ret, ev, pre=5, post=10, est=(-250, -30), model="mean").n == 0


# ----------------------------------------------------------- estimator recovery
@pytest.mark.parametrize("lam", [0.7, 0.3, 0.15])
def test_lambda_recovered(lam):
    est_car, est_reg = [], []
    for seed in range(8):
        p = simulate_panel(n_events=600, lam=lam, post=20, seed=seed)
        est_car.append(speed_metrics(signed(p.ar, p.info["surprise"]), 20)["pa_lambda"])
        lags = lagged_regressions(p.ar, p.info["surprise"], 20)
        est_reg.append(lambda_from_lags(lags, 20)["reg_lambda"])
    assert np.mean(est_car) == pytest.approx(lam, abs=0.06)
    assert np.mean(est_reg) == pytest.approx(lam, abs=0.06)


def test_instant_market_has_no_drift():
    p = simulate_panel(n_events=1500, lam=1.0, post=10, seed=3)
    lags = lagged_regressions(p.ar, p.info["surprise"], 10)
    assert abs(lags.loc["drift(1..K)", "t"]) < 3


def test_clustered_car_band_uses_rebased_returns():
    ar = pd.DataFrame({-1: [1.0, 4.0, 2.0, 8.0], 0: [0.0, 0.0, 2.0, 2.0]})
    clusters = pd.Series(["a", "a", "b", "b"]).iloc[::-1]
    path = car_path(ar, clusters=clusters)

    assert path.loc[-1, ["car_rebased", "car_rebased_lo", "car_rebased_hi"]].eq(0).all()
    assert path.loc[-1, "car_se"] > 0
    assert path.loc[0, "car_rebased"] == pytest.approx(1.0)
    assert path.loc[0, "car_rebased_se"] == pytest.approx(1.0)
    assert path.loc[0, "car_rebased_hi"] == pytest.approx(1.0 + 12.7062)


def test_speed_bootstrap_draws_whole_clusters():
    ar = pd.DataFrame({0: [0.0, 0.0, 0.0, 4.0], 1: [0.0] * 4})
    clusters = pd.Series(["a", "a", "a", "b"])
    result = bootstrap_speed(ar, 1, n_boot=20, seed=0, clusters=clusters)

    # Each draw contains either the three zero-return events twice, the one
    # four-return event twice, or all four events once.
    draws = np.random.default_rng(0).integers(2, size=(20, 2)).sum(axis=1)
    expected = np.quantile(np.array([0.0, 1.0, 4.0])[draws], [0.025, 0.975])
    assert result.loc["car_0_K", "estimate"] == pytest.approx(1.0)
    np.testing.assert_allclose(result.loc["car_0_K", ["ci_lo", "ci_hi"]], expected)


def test_clustered_lags_keep_slopes_and_use_cluster_degrees_of_freedom():
    ar = pd.DataFrame({0: [0.4, 0.6, 1.1, 1.5], 1: [1.0, 2.0, 1.0, 5.0]})
    x = pd.Series([0.0, 1.0, 0.0, 2.0])
    clusters = pd.Series(["a", "a", "b", "b"])
    independent = lagged_regressions(ar, x, 1)
    clustered = lagged_regressions(ar, x, 1, clusters=clusters)

    assert clustered["b"].to_numpy() == pytest.approx(independent["b"].to_numpy())
    assert clustered["n_clusters"].eq(2).all()
    assert clustered.loc[1, "se"] != pytest.approx(independent.loc[1, "se"])
    row = clustered.loc[1]
    assert row["ci_hi"] == pytest.approx(row["b"] + 12.7062 * row["se"])


def test_single_cluster_has_point_estimates_without_intervals():
    ar = pd.DataFrame({0: [1.0, 2.0, 3.0], 1: [0.5, 1.0, 1.5]})
    clusters = pd.Series(["same date"] * 3)
    result = bootstrap_speed(ar, 1, n_boot=20, clusters=clusters)
    assert result.loc["car_0_K", "estimate"] == pytest.approx(3.0)
    assert result[["ci_lo", "ci_hi"]].isna().all().all()
    assert car_path(ar, clusters=clusters)["car_rebased_hi"].isna().all()

    lags = lagged_regressions(ar, ar[0], 1, clusters=clusters)
    assert lags.loc[1, "b"] == pytest.approx(0.5)
    assert lags[["ci_lo", "ci_hi", "p"]].isna().all().all()
