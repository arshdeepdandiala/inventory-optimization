"""Current-practice baseline: every location keeps its own fixed days of cover.

The DC holds ``dc_days`` of its average demand as safety stock, each store ``store_days`` of
its own, and the DC promises immediate service (S0 = 0). Base-stock levels are pipeline
cover plus that safety stock.
"""

from __future__ import annotations

import numpy as np

from inventory_optimization.data import DemandStats
from inventory_optimization.policy import Policy

DC_DAYS = 7
STORE_DAYS = 3


def days_of_cover(
    stats: DemandStats,
    dc_lead: int,
    store_lead: int,
    dc_days: float = DC_DAYS,
    store_days: float = STORE_DAYS,
) -> Policy:
    ss_dc = dc_days * stats.mu_dc
    ss_store = store_days * stats.mu_store
    n = len(stats.mu_dc)
    return Policy(
        service_time=np.zeros(n, dtype=int),
        base_dc=stats.mu_dc * dc_lead + ss_dc,
        base_store=stats.mu_store * store_lead + ss_store,
        ss_dc=ss_dc,
        ss_store=ss_store,
    )
