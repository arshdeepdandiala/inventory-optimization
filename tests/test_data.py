import numpy as np
import pandas as pd
import pytest

from inventory_optimization import data as data_mod
from inventory_optimization.data import (
    DemandStats,
    Network,
    demand_stats,
    holding_costs,
    load_network,
    pooling_ratio,
    read_network,
    save_network,
)


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    """M5-layout files: 2 FOODS_3 items at 2 stores, 1 other dept, 14 days."""
    monkeypatch.setattr(data_mod, "HOLDOUT_DAYS", 7)
    dates = pd.date_range("2016-01-04", periods=14)
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": [1] * 7 + [2] * 7}).to_csv(
        tmp_path / "calendar.csv", index=False
    )
    rows = []
    for item in ("FOODS_3_001", "FOODS_3_002", "HOBBIES_1_001"):
        for store in ("CA_1", "CA_2"):
            dept = item.rsplit("_", 1)[0]
            rows.append({"item_id": item, "dept_id": dept, "store_id": store})
    sales = pd.DataFrame(rows)
    for k in range(1, 15):
        sales[f"d_{k}"] = [k, 2 * k, 1, 1, 9, 9]
    sales.to_csv(tmp_path / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "CA_2", "CA_2", "CA_1", "CA_2"],
            "item_id": ["FOODS_3_001"] * 3 + ["FOODS_3_002"] * 3,
            "wm_yr_wk": [1, 2, 1, 1, 2, 2],
            "sell_price": [2.0, 2.0, 2.0, 4.0, 4.0, 4.0],
        }
    ).to_csv(tmp_path / "sell_prices.csv", index=False)
    return tmp_path


def test_load_network_shapes_and_launch(raw_dir) -> None:
    net = load_network(raw_dir, stores=("CA_1", "CA_2"))
    assert list(net.items) == ["FOODS_3_001", "FOODS_3_002"]
    assert net.demand.shape == (2, 2, 14)
    # FOODS_3_002 at CA_1 is first priced in week 2, so week 1 is NaN.
    assert np.isnan(net.demand[1, 0, :7]).all() and net.demand[1, 0, 7] == 1
    assert net.demand[0, 1, 3] == 8  # 2 * day 4
    dc = net.dc_demand()
    assert dc[0, 0] == 1 + 2 and dc[1, 0] == 1  # NaN store ignored in the sum
    assert net.price[0] == pytest.approx(2.0)


def test_round_trip(raw_dir, tmp_path) -> None:
    net = load_network(raw_dir, stores=("CA_1", "CA_2"))
    save_network(net, tmp_path / "n.npz")
    back = read_network(tmp_path / "n.npz")
    np.testing.assert_array_equal(back.demand, net.demand)
    assert back.stores == net.stores and (back.dates == net.dates).all()


def test_demand_stats_uses_only_the_window() -> None:
    demand = np.zeros((1, 2, 10))
    demand[0, 0] = [0, 0, 0, 0, 2, 4, 2, 4, 99, 99]
    demand[0, 1] = [0, 0, 0, 0, 1, 1, 1, 1, 99, 99]
    net = Network(
        items=np.array(["A"]),
        stores=("S1", "S2"),
        dates=pd.date_range("2016-01-01", periods=10),
        demand=demand,
        price=np.array([1.0]),
    )
    st = demand_stats(net, window=4, end=8)
    assert st.mu_store[0, 0] == pytest.approx(3.0) and st.sigma_store[0, 0] == pytest.approx(1.0)
    assert st.mu_dc[0] == pytest.approx(4.0) and st.sigma_dc[0] == pytest.approx(1.0)


def test_pooling_ratio_and_costs() -> None:
    st = DemandStats(
        mu_store=np.ones((1, 4)),
        sigma_store=np.full((1, 4), 2.0),
        mu_dc=np.array([4.0]),
        sigma_dc=np.array([4.0]),  # independent stores: sqrt(4) * 2
    )
    assert pooling_ratio(st)[0] == pytest.approx(0.5)
    v, h_dc, h_store = holding_costs(np.array([10.0]), 0.7, 0.2, 1.5)
    assert v[0] == pytest.approx(7.0)
    assert h_dc[0] == pytest.approx(0.2 * 7 / 365)
    assert h_store[0] == pytest.approx(1.5 * h_dc[0])
