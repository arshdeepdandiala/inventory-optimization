import numpy as np
import pandas as pd
import pytest
from scipy import stats

from inventory_optimization.demand import (
    DemandDist,
    bias_factors,
    horizon_level_share,
    rescaled_mean,
    with_lead_time_variability,
)
from inventory_optimization.meio import solve_gsm_dist
from inventory_optimization.service import fill_rate


def two_store_case():
    # 10-day demand: stores 30 and 20 units, DC 50 units with some pooling
    stores = [DemandDist.of("normal", 30.0, 60.0), DemandDist.of("normal", 20.0, 40.0)]
    dc = DemandDist.of("normal", 50.0, 70.0)
    return stores, dc


def test_dc_buffer_is_the_csl_quantile_over_its_own_cover() -> None:
    stores, dc = two_store_case()
    policy, costs = solve_gsm_dist(stores, dc, 10, 1.0, [1.5, 1.5], 7, 2, 0.95, dc_csl=0.95)
    s0 = policy.service_time[0]
    tau = 7 - s0
    if tau > 0:
        expected = 5.0 * tau + stats.norm.ppf(0.95) * np.sqrt(7.0 * tau)
        assert policy.base_dc[0] == pytest.approx(expected)
        assert policy.ss_dc[0] == pytest.approx(expected - 5.0 * tau)
    assert costs.shape == (1, 8)
    assert costs[0, s0] == costs[0].min()


def test_store_levels_meet_the_fill_target_and_are_the_smallest() -> None:
    stores, dc = two_store_case()
    for h_dc in (0.1, 5.0):  # one case per corner: S0 = 0 and S0 = T0
        policy, _ = solve_gsm_dist(stores, dc, 10, h_dc, [[1.5, 1.5]], 7, 2, 0.95)
        s0 = policy.service_time[0]
        for k, dist in enumerate(stores):
            tau = s0 + 2
            b = policy.base_store[0, k]
            daily = dist.scaled(1, 10).mean
            covered, before = dist.scaled(tau, 10), dist.scaled(tau - 1, 10)
            assert fill_rate(covered, b, daily, before)[0] >= 0.95
            assert fill_rate(covered, b - 1, daily, before)[0] < 0.95


def test_expensive_stores_push_stock_to_the_dc() -> None:
    stores, dc = two_store_case()
    cheap_dc, _ = solve_gsm_dist(stores, dc, 10, 0.1, [[5.0, 5.0]], 7, 2, 0.95)
    cheap_store, _ = solve_gsm_dist(stores, dc, 10, 5.0, [[0.1, 0.1]], 7, 2, 0.95)
    assert cheap_dc.service_time[0] == 0  # DC holds the buffer and quotes zero
    assert cheap_store.service_time[0] == 7  # stores hold it all


def test_vectorised_over_rows() -> None:
    stores = [DemandDist.of("gamma", [30.0, 3.0], [60.0, 9.0])]
    dc = DemandDist.of("negbin", [30.0, 3.0], [70.0, 9.0])
    policy, costs = solve_gsm_dist(stores, dc, 10, 1.0, 1.5, 7, 2, 0.98)
    assert policy.base_store.shape == (2, 1)
    np.testing.assert_array_equal(costs.argmin(axis=1), policy.service_time)


def test_lead_time_variability_adds_mean_squared_times_lead_variance() -> None:
    daily = DemandDist.of("gamma", 4.0, 6.0)
    risk = with_lead_time_variability(daily, days=10, lead_std=2.0)
    assert (risk.mean[0], risk.var[0]) == pytest.approx((40.0, 60.0 + 16.0 * 4.0))
    assert risk.family[0] == "gamma"


def test_rescaled_mean_keeps_the_coefficient_of_variation() -> None:
    d = rescaled_mean(DemandDist.of("normal", [10.0, 0.0], [25.0, 0.0]), [20.0, 5.0])
    np.testing.assert_allclose(d.var, [100.0, 0.0])


def test_level_share_scaling_bends_variance_towards_time_squared() -> None:
    d = DemandDist.of("normal", 10.0, 100.0)
    assert d.scaled(5, 10).var[0] == pytest.approx(50.0)  # textbook: variance ~ time
    assert d.scaled(5, 10, level_share=1.0).var[0] == pytest.approx(25.0)  # pure level error
    assert d.scaled(5, 10, level_share=0.5).var[0] == pytest.approx(37.5)


def test_horizon_level_share_separates_noise_from_a_persistent_level() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(10, 2, (400, 300))
    # even pure noise has a level error: a 28-day mean is off by sigma^2 / 28, so the share
    # at 10 days is (100 / 28) / (100 / 28 + 10) = 10 / 38
    assert horizon_level_share(noise) == pytest.approx(10 / 38, abs=0.03)
    level = rng.normal(10, 3, (400, 1)) * np.ones((1, 300))
    level[:, 150:] += rng.normal(0, 3, (400, 1))  # the level moves, so a trailing mean is wrong
    assert horizon_level_share(level + rng.normal(0, 0.1, level.shape)) > 0.8


def test_bias_factors_use_only_finished_windows() -> None:
    origins = pd.date_range("2015-01-05", periods=4, freq="7D")
    windows = pd.DataFrame(
        {
            "store_id": "CA_1",
            "origin": origins,
            "horizon_days": 10,
            "mean": [10.0, 10.0, 10.0, 10.0],
            "actual": [8.0, 6.0, 4.0, 2.0],
        }
    )
    f = bias_factors(windows).droplevel("store_id")
    assert f.iloc[0] == 1.0 and f.iloc[1] == 1.0  # nothing has finished yet
    assert f.iloc[2] == pytest.approx(0.8)  # only the first window has ended (5 + 10 <= 19)
    assert f.iloc[3] == pytest.approx(0.7)  # first two windows
