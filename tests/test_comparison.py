import numpy as np
import pandas as pd
import pytest

from idm.comparison import DIFFERENCE, LARGER, SMALLER, compare_surprise_sizes
from idm.diffusion import partial_adjustment_curve, signed


def test_surprise_comparison_recovers_group_speeds_and_uses_paired_dates():
    dates = pd.Series(pd.to_datetime(["2024-01-03", "2024-01-03", "2024-01-04", "2024-01-04",
                                     "2024-01-05", "2024-01-05", "2024-01-05"]))
    surprise = pd.Series([2.0, -8.0, -3.0, 7.0, 3.0, -8.0, 0.0])
    car = []
    for magnitude, base in zip(surprise, [1, 1, 8, 8, 15, 15, 90]):
        larger = abs(magnitude) > 3
        lam = 0.8 if larger else 0.2
        curve = partial_adjustment_curve(lam, 1.0, 3)
        car.append((base + 2 * larger) * curve / curve[-1])
    returns = pd.DataFrame(np.diff(np.array(car), axis=1, prepend=0))
    returns.loc[surprise < 0] *= -1

    result = compare_surprise_sizes(signed(returns, surprise), surprise, dates, K=3, n_boot=20)
    assert result is not None
    assert result.cutoff == pytest.approx(5.0)
    assert result.counts["n_events"].to_dict() == {SMALLER: 3, LARGER: 3}
    assert result.metrics.loc[(SMALLER, "pa_lambda"), "estimate"] == pytest.approx(0.2)
    assert result.metrics.loc[(LARGER, "pa_lambda"), "estimate"] == pytest.approx(0.8)
    assert result.metrics.loc[(DIFFERENCE, "pa_lambda"), "estimate"] == pytest.approx(0.6)
    # Every date has both groups and the same difference, despite large variation across dates.
    difference = result.metrics.loc[(DIFFERENCE, "car_0_K")]
    assert difference[["estimate", "ci_lo", "ci_hi"]].to_numpy() == pytest.approx([2, 2, 2])
    assert difference["valid_draws"] == 20


def test_ties_stay_in_smaller_group_and_one_date_has_no_bootstrap_interval():
    returns = pd.DataFrame({0: [1.0, 1.0, 1.0, 2.0], 1: [1.0, 1.0, 1.0, 2.0]})
    surprise = pd.Series([1.0, 2.0, 2.0, 3.0])
    dates = pd.Series(["a", "b", "b", "c"])
    result = compare_surprise_sizes(returns, surprise, dates, K=1, n_boot=20)
    assert result is not None
    assert result.cutoff == pytest.approx(2.0)
    assert result.counts.loc[SMALLER, "n_events"] == 3
    assert result.counts.loc[LARGER, "n_dates"] == 1
    assert result.metrics.loc[(LARGER, "car_0_K"), "estimate"] == pytest.approx(4.0)
    assert result.metrics.loc[LARGER, "ci_lo"].isna().all()
    assert result.metrics.loc[DIFFERENCE, "ci_lo"].isna().all()

    assert compare_surprise_sizes(returns, surprise * 0 + 2, dates, K=1) is None
