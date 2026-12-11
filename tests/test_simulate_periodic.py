import numpy as np
import pytest

from inventory_optimization.simulate import simulate_periodic


def test_constant_demand_with_exact_level_never_runs_out() -> None:
    # 2 units a day, R = 7, L = 3: S = 2 * 10 covers every cycle exactly.
    demand = np.full((1, 70), 2.0)
    res = simulate_periodic(demand, np.full((1, 10), 20.0), review=7, lead=3)
    assert res.fill_rate() == 1.0
    # after the first order lands, the shelf bottoms out at 2 * 3 units the day before arrival
    assert res.on_hand[0, 14:].min() == pytest.approx(0.0)


def test_level_one_unit_short_loses_at_most_one_unit_per_cycle() -> None:
    # With lost sales the unit short is not owed, so the next order over-fills a little and
    # the loss shows up every other cycle: between 0 and 1 unit per 14 demanded.
    demand = np.full((1, 70), 2.0)
    res = simulate_periodic(demand, np.full((1, 10), 19.0), review=7, lead=3)
    lost = res.lost[0, 14:70].sum()  # eight cycles after warm-up, 112 units demanded
    assert 0 < lost <= 8


def test_orders_arrive_lead_plus_one_days_after_review() -> None:
    demand = np.zeros((1, 21))
    demand[0, 0] = 5.0  # shelf empties on day 0; the order placed that evening lands on day 4
    res = simulate_periodic(demand, np.full((1, 3), 5.0), review=7, lead=3)
    np.testing.assert_allclose(res.on_hand[0, :5], [0, 0, 0, 0, 5])
