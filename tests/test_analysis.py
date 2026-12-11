import pandas as pd
import pytest

from inventory_optimization.analysis import inventory_at_fill


def test_inventory_at_fill_interpolates_any_column() -> None:
    curve = pd.DataFrame(
        {"fill_rate": [0.9, 0.8], "total_inventory": [200.0, 100.0], "holding_cost": [20.0, 10.0]}
    )
    assert inventory_at_fill(curve, 0.85) == pytest.approx(150.0)
    assert inventory_at_fill(curve, 0.85, "holding_cost") == pytest.approx(15.0)
