import numpy as np
import pytest

from inventory_optimization.meio import gsm_costs, policy_for, solve_gsm


def test_costs_by_hand(two_store_stats) -> None:
    h_dc, h_store = np.array([1.0]), np.array([1.5])
    c = gsm_costs(two_store_stats, h_dc, h_store, dc_lead=4, store_lead=1, z=1.0)
    # S0 = 0: DC 2.5 * sqrt(4) = 5; stores 1.5 * (2 + 1) * sqrt(1) = 4.5
    assert c[0, 0] == pytest.approx(9.5)
    # S0 = 4: DC 0; stores 4.5 * sqrt(5)
    assert c[0, 4] == pytest.approx(4.5 * np.sqrt(5))


def test_cost_is_concave_so_optimum_is_an_end_point(two_store_stats) -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        h = rng.uniform(0.1, 3, size=2)
        c = gsm_costs(two_store_stats, h[:1], h[1:], dc_lead=7, store_lead=2)[0]
        assert np.all(np.diff(c, 2) <= 1e-12)  # concave
        assert c.argmin() in (0, 7)


def test_pooling_and_cheap_dc_choose_central_stock(two_store_stats) -> None:
    p = solve_gsm(two_store_stats, np.array([1.0]), np.array([1.5]), dc_lead=7, store_lead=2)
    assert p.service_time[0] == 0


def test_expensive_dc_pushes_stock_to_stores(two_store_stats) -> None:
    p = solve_gsm(two_store_stats, np.array([10.0]), np.array([1.0]), dc_lead=7, store_lead=2)
    assert p.service_time[0] == 7
    assert p.ss_dc[0] == 0 and p.base_dc[0] == 0


def test_policy_levels(two_store_stats) -> None:
    p = policy_for(two_store_stats, np.array([3]), dc_lead=7, store_lead=2, z=2.0)
    assert p.ss_dc[0] == pytest.approx(2.0 * 2.5 * 2.0)  # sqrt(7 - 3)
    assert p.base_dc[0] == pytest.approx(8 * 4 + 10.0)
    assert p.ss_store[0, 0] == pytest.approx(2.0 * 2.0 * np.sqrt(5))
    assert p.base_store[0, 1] == pytest.approx(3 * 5 + 2.0 * 1.0 * np.sqrt(5))
