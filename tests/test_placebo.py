"""Offline tests for the placebo test and for how the app reports reaction-signed studies."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from idm import studies
from idm.abnormal import build_panel
from idm.diffusion import lagged_regressions, signed, speed_metrics
from idm.placebo import PlaceboPool, build_pool, run_placebo, slope_t
from idm.report import compute
from idm.simulate import simulate_panel

EST = (-120, -10)


def market(jump=0.0, n_days=2600, seed=0):
    """Noise returns with a jump of random sign every 60 days."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n_days)
    ret = pd.Series(rng.normal(0, 0.01, n_days), index=idx)
    bars = np.arange(200, n_days - 60, 60)
    ret.iloc[bars] += jump * rng.choice([-1, 1], len(bars))
    events = pd.DataFrame({"event_id": [f"E{b}" for b in bars],
                           "time": idx[bars] + pd.Timedelta(hours=14), "time_known": True})
    return ret, events, bars


def reaction_placebo(jump, n_draws=100, seed=0):
    ret, events, bars = market(jump, seed=seed)
    panel = build_panel(ret, events, 5, 10, est=EST, model="mean")
    pool = build_pool(ret, panel.info, bars, 5, 10, EST, "mean")
    return run_placebo(pool, panel.ar, panel.ar[0], panel.ar[0], 10, by_reaction=True, n_draws=n_draws)


@pytest.mark.parametrize("model", ["mean", "market"])
def test_pool_matches_event_panel_and_avoids_news(model):
    ret, events, bars = market()
    mkt = pd.Series(np.random.default_rng(9).normal(0, 0.01, len(ret)), index=ret.index)
    panel = build_panel(ret, events, 5, 10, est=EST, model=model, mkt=mkt)
    pool = build_pool(ret, panel.info, bars, 5, 10, EST, model, mkt)
    event = panel.ar.index[10]
    allowed = pool.rows.loc[event]
    allowed = allowed[allowed >= 0]
    moved = ret.index.get_loc(panel.info.loc[event, "bar0"]) + allowed.index.to_numpy()
    assert np.abs(moved[:, None] - bars).min() > 10

    fake = pd.DataFrame({"event_id": moved, "time": ret.index[moved], "time_known": True})
    expected = build_panel(ret, fake, 5, 10, est=EST, model=model, mkt=mkt).ar.loc[:, 0:]
    np.testing.assert_allclose(pool.ar[allowed], expected, atol=1e-12)


def test_hourly_placebos_keep_time_of_day():
    days = pd.bdate_range("2024-01-02", periods=120)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9.5 + h) for d in days for h in range(7)])
    # each bar's return encodes its slot, so a wrong slot would show up in the pool
    ret = pd.Series(np.tile(np.arange(7.0), len(days)), index=idx)
    bars = np.arange(7 * 30 + 4, len(idx) - 40, 7 * 15)
    info = pd.DataFrame({"bar0": idx[bars]}, index=[f"E{b}" for b in bars])
    pool = build_pool(ret, info, bars, 7, 21, (-70, -14), "raw")
    rows = pool.rows.to_numpy()
    assert (rows >= 0).any()
    assert np.all(pool.ar[rows[rows >= 0], 0] == 4)


def test_noise_looks_fast_but_fails_the_placebo_test():
    # The reason for this module: with no news at all, lambda still looks close to instant.
    lam = [speed_metrics(signed(p.ar, p.ar[0]), 20)["pa_lambda"]
           for p in (simulate_panel(n_events=600, jump_sd=0, seed=s) for s in range(8))]
    assert np.mean(lam) > 0.8

    # a 5% test should rarely fire on noise: at most 2 of 10 independent markets
    assert sum(reaction_placebo(jump=0.0, seed=s).has_signal for s in range(10)) <= 2
    real = reaction_placebo(jump=0.03)
    assert real.has_signal
    assert real.ratio > 2


def test_events_on_one_date_move_together():
    # Pool rows are labelled by shift, so matching first bars mean matching shifts.
    shifts = np.array([-3, -2, -1, 1, 2, 3])
    pool = PlaceboPool(np.column_stack([shifts, np.zeros(6)]).astype(float),
                       pd.DataFrame([np.arange(6)] * 4, index=list("abcd"), columns=shifts))
    ar = pd.DataFrame({0: [1.0] * 4, 1: [0.0] * 4}, index=list("abcd"))
    dates = pd.Series(["d1", "d1", "d2", "d2"], index=list("abcd"))
    # Opposite signs within each date cancel exactly, but only if the shift is shared.
    sign = pd.Series([1.0, -1.0, 1.0, -1.0], index=list("abcd"))
    result = run_placebo(pool, ar, sign, sign, 1, by_reaction=False, clusters=dates, n_draws=50)
    assert result.table.loc["day0", ["lo", "hi"]].eq(0).all()
    independent = run_placebo(pool, ar, sign, sign, 1, by_reaction=False, n_draws=50)
    assert independent.table.loc["day0", "hi"] > 0


def test_slope_t_matches_regressions():
    p = simulate_panel(n_events=80, post=5, seed=1)
    x, y = p.info["surprise"], p.ar.loc[:, 1:5].sum(axis=1)
    dates = pd.Series(np.arange(80) // 3, index=p.ar.index)
    for clusters in (None, dates):
        expected = lagged_regressions(p.ar, x, 5, clusters=clusters).loc["drift(1..K)", "t"]
        codes = None if clusters is None else clusters.to_numpy()
        assert slope_t(y.to_numpy(), x.to_numpy(), codes) == pytest.approx(expected)


def test_no_placebo_when_windows_cannot_fit():
    ret, events, bars = market()
    panel = build_panel(ret, events, 5, 40, est=EST, model="mean")
    pool = build_pool(ret, panel.info, bars, 5, 40, EST, "mean")
    assert run_placebo(pool, panel.ar, panel.ar[0], panel.ar[0], 40, by_reaction=True) is None


@pytest.mark.parametrize("post", [10, 30])
def test_app_reports_placebo_instead_of_lambda_for_fomc(monkeypatch, post):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2013-01-01", "2026-12-18")
    monkeypatch.setattr(studies, "load_returns",
                        lambda *a, **k: pd.Series(rng.normal(0, 0.01, len(idx)), index=idx))
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    assert "Adjustment speed λ" in [m.label for m in app.metric]

    app.radio(key="dataset").set_value("FOMC").run()
    app.slider[1].set_value(post).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    labels = [m.label for m in app.metric]
    assert "Compared with placebo days" in labels
    assert "Adjustment speed λ" not in labels
    assert "Placebo test" in [t.label for t in app.tabs]


def test_earnings_study_carries_placebo_through_compute(monkeypatch):
    ret, events, _ = market(jump=0.03)
    events = events.assign(ticker="X", surprise_pct=np.random.default_rng(1).normal(size=len(events)))
    noise = pd.Series(np.random.default_rng(2).normal(0, 0.01, len(ret)), index=ret.index)
    monkeypatch.setattr(studies, "load_returns", lambda t, *a, **k: noise if t == "SPY" else ret)
    monkeypatch.setattr(studies, "earnings_events", lambda t, **k: events.assign(
        event_id=[f"{t}_{e}" for e in events["event_id"]]))
    for mode in ("reaction", "surprise"):
        study = studies.earnings_study(["X", "Y"], sign_mode=mode)
        result = compute(study, 30)
        drift_t = result["lags"].loc["drift(1..K)", "t"]
        assert result["placebo"].table.loc["drift_t", "actual"] == pytest.approx(drift_t)
        assert result["placebo"].has_signal == (mode == "reaction")
