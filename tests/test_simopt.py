import numpy as np
import pytest

from inventory_optimization.demand import DemandDist
from inventory_optimization.simopt import (
    in_model_fill,
    levels_for,
    sample_daily_demand,
    tune_multipliers,
)


def test_levels_scale_only_the_safety_stock_and_round_up() -> None:
    mean, formula = np.array([20.0, 3.0]), np.array([30.0, 5.0])
    np.testing.assert_array_equal(levels_for(mean, formula, 1.0), [30, 5])
    np.testing.assert_array_equal(levels_for(mean, formula, 0.5), [25, 4])
    np.testing.assert_array_equal(levels_for(mean, formula, 0.0), [20, 3])


def test_tune_picks_the_smallest_multiplier_that_meets_the_target() -> None:
    grid = np.array([0.0, 0.5, 1.0, 1.5])
    fills = {
        0.0: np.array([0.80, 0.90, 0.5]),
        0.5: np.array([0.94, 0.96, 0.6]),
        1.0: np.array([0.96, 0.97, 0.7]),
        1.5: np.array([0.99, 0.99, 0.8]),
    }
    m = tune_multipliers(lambda x: fills[x], 0.95, grid)
    np.testing.assert_array_equal(m, [1.0, 0.5, 1.5])  # the last item never makes it


def test_sampled_demand_matches_the_daily_mean_and_variance() -> None:
    risk = DemandDist.of("normal", [20.0, 5.0], [80.0, 4.0])  # 10-day; 2nd is under-dispersed
    x = sample_daily_demand(risk, 10, 100_000, np.random.default_rng(0))
    assert x.mean(axis=1) == pytest.approx([2.0, 0.5], rel=0.02)
    assert x.var(axis=1)[0] == pytest.approx(8.0, rel=0.05)
    assert x.var(axis=1)[1] == pytest.approx(0.5, rel=0.05)  # Poisson floor


def test_in_model_fill_rises_with_the_multiplier() -> None:
    risk = DemandDist.of("normal", [20.0, 60.0], [60.0, 200.0])
    formula = risk.mean + 2 * np.sqrt(risk.var)
    low = in_model_fill(risk, formula, 0.0, 7, 3, 10, weeks=200)
    high = in_model_fill(risk, formula, 1.5, 7, 3, 10, weeks=200)
    assert (high > low).all()
    assert (high <= 1).all() and (low > 0.5).all()
