"""The NumPy reference engine of fastsim. Runs everywhere, with or without the C++ core."""

import numpy as np
import pytest

from inventory_optimization import fastsim
from inventory_optimization.simulate import simulate_periodic


def _demand(n_items=6, n_days=250, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.poisson(rng.uniform(0.3, 6.0, (n_items, 1)), (n_items, n_days)).astype(float)


def test_order_up_to_matches_the_existing_simulator() -> None:
    d = _demand()
    S = np.array([10.0, 20.0, 35.0, 50.0, 8.0, 0.0])
    st = fastsim.evaluate(d, S - 1, S, review=7, lead=3, backend="numpy")
    ref = simulate_periodic(d, np.repeat(S[:, None], 250 // 7 + 1, axis=1), 7, 3)
    np.testing.assert_array_equal(st.sold[:, 0], ref.sold.sum(axis=1))
    np.testing.assert_array_equal(st.lost[:, 0], ref.lost.sum(axis=1))
    np.testing.assert_array_equal(st.on_hand[:, 0], ref.on_hand.sum(axis=1))


def test_reorder_point_below_the_level_skips_reviews() -> None:
    # 2 a day, R = 7, L = 3, S = 34. With s = 19 the site only orders every second review.
    d = np.full((1, 140), 2.0)
    rs = fastsim.evaluate(d, [33.0], [34.0], 7, 3, warmup=28, backend="numpy")
    ss = fastsim.evaluate(d, [19.0], [34.0], 7, 3, warmup=28, backend="numpy")
    assert rs.orders[0, 0] == 16 and ss.orders[0, 0] == 8
    assert rs.fill[0, 0] == ss.fill[0, 0] == 1.0
    assert ss.days == 112


def test_bisection_matches_a_linear_scan() -> None:
    d = _demand(n_items=5, n_days=300, seed=3)
    level, fill = fastsim.search_fill(d, 0.95, 7, 3, s_hi=80, warmup=28, backend="numpy")
    for i in range(5):
        fills = [
            fastsim.evaluate(d[i : i + 1], [lv - 1.0], [lv], 7, 3, 28, "numpy").fill[0, 0]
            for lv in range(81)
        ]
        first = next(lv for lv, f in enumerate(fills) if f >= 0.95)
        assert level[i] == first
        assert fill[i] == fills[first]


def test_level_cap_is_returned_when_the_target_is_out_of_reach() -> None:
    d = _demand(n_items=2)
    level, fill = fastsim.search_fill(d, 0.999, 7, 3, s_hi=[3, 4], backend="numpy")
    np.testing.assert_array_equal(level, [3, 4])
    assert (fill < 0.999).all()


def test_policy_grid_puts_order_up_to_in_the_first_gap_column() -> None:
    s, S = fastsim.policy_grid([2.0, 0.1], [4.0, 0.1], 7, 3, z=[0.0, 1.0], gap=[0.0, 1.0])
    assert s.shape == S.shape == (2, 4)
    # z = 0: S = ceil(2 * 10) = 20; z = 1: S = ceil(20 + sqrt(40)) = 27
    np.testing.assert_array_equal(S[0], [20, 20, 27, 27])
    np.testing.assert_array_equal(s[0], [19, 5, 26, 12])  # gap 1 = one week of demand (14)
    assert (s[1] >= np.minimum(S[1] - 1, 0)).all()


def test_cost_search_picks_the_cheapest_allowed_policy() -> None:
    d = _demand(n_items=4, n_days=400, seed=5)
    mean, var = d.mean(axis=1), d.var(axis=1)
    res = fastsim.search_cost(d, mean, var, 7, 3, holding=0.02, lost_penalty=1.0, order_cost=5.0,
                              warmup=28, backend="numpy")  # fmt: skip
    rows = np.arange(4)
    np.testing.assert_array_equal(res.cost, res.grid_cost.min(axis=1))
    np.testing.assert_array_equal(res.S, res.grid_S[rows, res.index])
    strict = fastsim.search_cost(d, mean, var, 7, 3, 0.02, 1.0, 5.0, 28, min_fill=0.99,
                                 backend="numpy")  # fmt: skip
    assert (strict.fill >= 0.99).all()
    assert (strict.cost >= res.cost).all()


def test_sampled_demand_has_the_requested_moments() -> None:
    spec = fastsim.Sampled(np.array([2.0, 0.5]), np.array([8.0, 0.2]), days=100_000, seed=1)
    x = fastsim.sample_demand(spec, backend="numpy")
    assert x.mean(axis=1) == pytest.approx([2.0, 0.5], rel=0.02)
    assert x.var(axis=1) == pytest.approx([8.0, 0.5], rel=0.05)  # second row: Poisson floor


def test_bad_arguments_are_rejected() -> None:
    d = _demand()
    with pytest.raises(ValueError, match="review"):
        fastsim.evaluate(d, np.zeros(6), np.ones(6), review=0, lead=3)
    with pytest.raises(ValueError, match="backend"):
        fastsim.resolve_backend("fortran")
    with pytest.raises(ValueError, match="same length"):
        fastsim.Sampled(np.ones(3), np.ones(2), days=10)
    if not fastsim.has_cpp():
        with pytest.raises(ImportError, match="pip install"):
            fastsim.resolve_backend("cpp")


def test_environment_variable_forces_the_reference(monkeypatch) -> None:
    monkeypatch.setenv("IOPT_BACKEND", "numpy")
    assert fastsim.resolve_backend() == "numpy"
    assert fastsim.resolve_backend("numpy") == "numpy"
