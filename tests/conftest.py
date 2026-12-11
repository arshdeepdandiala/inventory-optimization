import numpy as np
import pytest

from inventory_optimization.data import DemandStats


@pytest.fixture
def two_store_stats() -> DemandStats:
    """One item, two stores, hand-picked numbers."""
    return DemandStats(
        mu_store=np.array([[5.0, 3.0]]),
        sigma_store=np.array([[2.0, 1.0]]),
        mu_dc=np.array([8.0]),
        sigma_dc=np.array([2.5]),
    )
