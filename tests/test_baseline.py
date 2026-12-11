import pytest

from inventory_optimization.baseline import days_of_cover


def test_days_of_cover_levels(two_store_stats) -> None:
    p = days_of_cover(two_store_stats, dc_lead=7, store_lead=2, dc_days=7, store_days=3)
    assert p.service_time[0] == 0
    assert p.ss_dc[0] == pytest.approx(56.0)
    assert p.base_dc[0] == pytest.approx(8 * 7 + 56)
    assert p.ss_store[0].tolist() == [15.0, 9.0]
    assert p.base_store[0].tolist() == [5 * 2 + 15, 3 * 2 + 9]
