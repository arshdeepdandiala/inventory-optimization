"""The C++ core against the NumPy reference. Skipped when the core is not installed."""

import numpy as np
import pytest

from inventory_optimization import fastsim
from inventory_optimization.simulate import simulate_periodic

pytestmark = pytest.mark.skipif(not fastsim.has_cpp(), reason="C++ core not installed")

REVIEW, LEAD, WARMUP = 7, 3, 28


@pytest.fixture(scope="module")
def items():
    rng = np.random.default_rng(11)
    mean = rng.lognormal(0.0, 1.2, 40)
    var = mean * rng.uniform(1.0, 5.0, 40)
    return mean, var


@pytest.fixture(scope="module")
def demand(items):
    mean, var = items
    return fastsim.sample_demand(fastsim.Sampled(mean, var, 500, seed=4), backend="numpy")


def _same(a: fastsim.GridStats, b: fastsim.GridStats) -> None:
    for field in ("sold", "lost", "on_hand", "orders"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)


def test_grid_evaluation_is_identical(items, demand) -> None:
    s, S = fastsim.policy_grid(*items, REVIEW, LEAD)
    args = (demand, s, S, REVIEW, LEAD, WARMUP)
    _same(fastsim.evaluate(*args, backend="cpp"), fastsim.evaluate(*args, backend="numpy"))


def test_fractional_demand_gives_the_same_arithmetic(items) -> None:
    rng = np.random.default_rng(2)
    d = rng.gamma(0.8, 2.5, (40, 300))
    s, S = fastsim.policy_grid(*items, REVIEW, LEAD, z=[0.5, 1.5], gap=[0.0, 1.0])
    _same(
        fastsim.evaluate(d, s + 0.3, S + 0.7, REVIEW, LEAD, WARMUP, backend="cpp"),
        fastsim.evaluate(d, s + 0.3, S + 0.7, REVIEW, LEAD, WARMUP, backend="numpy"),
    )


def test_fill_search_and_cost_search_pick_the_same_policies(items, demand) -> None:
    hi = fastsim.policy_grid(*items, REVIEW, LEAD)[1].max(axis=1)
    for target in (0.9, 0.98):
        a = fastsim.search_fill(demand, target, REVIEW, LEAD, hi, WARMUP, backend="cpp")
        b = fastsim.search_fill(demand, target, REVIEW, LEAD, hi, WARMUP, backend="numpy")
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    kw = dict(holding=0.01, lost_penalty=1.0, order_cost=3.0, warmup=WARMUP)
    a = fastsim.search_cost(demand, *items, REVIEW, LEAD, backend="cpp", **kw)
    b = fastsim.search_cost(demand, *items, REVIEW, LEAD, backend="numpy", **kw)
    np.testing.assert_array_equal(a.index, b.index)
    np.testing.assert_array_equal(a.cost, b.cost)


def test_replay_matches_simulate_periodic_with_changing_levels(demand) -> None:
    rng = np.random.default_rng(8)
    levels = rng.integers(0, 40, (demand.shape[0], 500 // REVIEW)).astype(float)  # stops early
    a = fastsim.replay_periodic(demand, levels, REVIEW, LEAD, backend="cpp")
    b = simulate_periodic(demand, levels, REVIEW, LEAD)
    for field in ("sold", "lost", "on_hand"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)


def test_thread_count_does_not_change_results(items) -> None:
    spec = fastsim.Sampled(*items, days=400, seed=9)
    s, S = fastsim.policy_grid(*items, REVIEW, LEAD, z=[0.0, 2.0], gap=[0.0, 2.0])
    one = fastsim.evaluate(spec, s, S, REVIEW, LEAD, WARMUP, backend="cpp", threads=1)
    four = fastsim.evaluate(spec, s, S, REVIEW, LEAD, WARMUP, backend="cpp", threads=4)
    _same(one, four)


def test_sampling_inside_the_core_equals_feeding_its_draws_to_numpy(items) -> None:
    spec = fastsim.Sampled(*items, days=400, seed=9)
    s, S = fastsim.policy_grid(*items, REVIEW, LEAD, z=[1.0], gap=[0.0, 1.0])
    inside = fastsim.evaluate(spec, s, S, REVIEW, LEAD, WARMUP, backend="cpp")
    drawn = fastsim.sample_demand(spec, backend="cpp")
    _same(inside, fastsim.evaluate(drawn, s, S, REVIEW, LEAD, WARMUP, backend="numpy"))


def test_core_sampler_matches_numpy_in_distribution() -> None:
    mean = np.array([0.05, 0.4, 2.0, 15.0, 60.0])
    var = mean * np.array([1.0, 3.0, 4.0, 1.0, 6.0])
    spec = fastsim.Sampled(mean, var, days=200_000, seed=3)
    x = fastsim.sample_demand(spec, backend="cpp")
    y = fastsim.sample_demand(spec, backend="numpy")
    assert x.mean(axis=1) == pytest.approx(mean, rel=0.03)
    assert x.var(axis=1) == pytest.approx(var, rel=0.06)
    # the whole distribution, not just two moments: P(D = 0) and the 95th percentile agree
    assert (x == 0).mean(axis=1) == pytest.approx((y == 0).mean(axis=1), abs=0.005)
    np.testing.assert_allclose(np.quantile(x, 0.95, axis=1), np.quantile(y, 0.95, axis=1), atol=1)


def test_sampled_fill_agrees_statistically(items) -> None:
    # Different random numbers, same distribution. Slow movers are noisy item by item (a few
    # hundred units in 20,000 days), so items get 6 points and the 40-item average 0.3.
    s, S = fastsim.policy_grid(*items, REVIEW, LEAD, z=[1.0], gap=[0.0])
    spec = fastsim.Sampled(*items, days=20_000, seed=5)
    a = fastsim.evaluate(spec, s, S, REVIEW, LEAD, WARMUP, backend="cpp")
    b = fastsim.evaluate(spec, s, S, REVIEW, LEAD, WARMUP, backend="numpy")
    np.testing.assert_allclose(a.fill, b.fill, atol=0.06)
    assert abs(a.fill.mean() - b.fill.mean()) < 0.003


def test_core_rejects_bad_shapes(demand) -> None:
    with pytest.raises(ValueError, match="one row per item"):
        fastsim.evaluate(demand, np.zeros((3, 2)), np.ones((3, 2)), REVIEW, LEAD, backend="cpp")
