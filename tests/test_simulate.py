import numpy as np
import pytest

from inventory_optimization.policy import Policy, stack_over_time
from inventory_optimization.simulate import inventory_value, simulate


def _policy(base_dc, base_store) -> Policy:
    base_dc = np.asarray(base_dc, float)
    base_store = np.asarray(base_store, float)
    return Policy(
        service_time=np.zeros(base_dc.shape[0], dtype=int),
        base_dc=base_dc,
        base_store=base_store,
        ss_dc=np.zeros(base_dc.shape[0]),
        ss_store=np.zeros(base_store.shape[:2]),
    )


def test_steady_demand_with_exact_pipeline_cover_loses_nothing() -> None:
    # Store sells 5/day, transit 2 days -> B_store = 10. DC lead 3 days -> B_dc = 15.
    demand = np.full((1, 1, 30), 5.0)
    r = simulate(demand, _policy([15.0], [[10.0]]), dc_lead=3, store_lead=2)
    assert r.fill_rate == pytest.approx(1.0)
    assert r.lost.sum() == 0
    # The shelf never holds more than its base-stock level.
    assert r.store_on_hand[0, 0, 10:].max() <= 10


def test_dc_short_rations_in_proportion() -> None:
    # DC holds nothing and never reorders in time; stores owed 6 and 2 share 4 units 3:1.
    demand = np.zeros((1, 2, 3))
    demand[0, :, 0] = [6.0, 2.0]
    pol = _policy([4.0], [[6.0, 2.0]])
    r = simulate(demand, pol, dc_lead=5, store_lead=1)
    # Day 0: stores sell 6 and 2, then order 6 and 2. DC has 4: ships 3 and 1.
    assert r.store_on_hand[0, :, 1] == pytest.approx([3.0, 1.0])
    assert r.dc_late_share > 0


def test_lost_sales_when_shelf_empty() -> None:
    demand = np.zeros((1, 1, 5))
    demand[0, 0, 0] = 8.0
    r = simulate(demand, _policy([0.0], [[5.0]]), dc_lead=1, store_lead=1)
    assert r.lost[0, 0, 0] == 3.0
    assert r.fill_rate == pytest.approx(5 / 8)


def test_time_varying_levels_and_inventory_value() -> None:
    a = _policy([0.0], [[2.0]])
    b = _policy([0.0], [[6.0]])
    pol = stack_over_time([a, b], [0, 2], 4)
    assert pol.base_store.shape == (1, 1, 4)
    assert pol.base_store[0, 0].tolist() == [2, 2, 6, 6]
    r = simulate(np.zeros((1, 1, 4)), pol, dc_lead=1, store_lead=1)
    dc, st = inventory_value(r, np.array([10.0]))
    assert dc == 0.0 and st > 0
