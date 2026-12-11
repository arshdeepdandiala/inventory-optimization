"""Single-period newsvendor for perishable and seasonal items (IOMS ch. 11).

Order q once, sell min(D, q) at ``price``, pay ``cost`` per unit, recover ``salvage`` per
unit left over. Underage cost c_u = price - cost, overage cost c_o = cost - salvage, and the
optimal q is the critical-ratio quantile of demand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inventory_optimization.demand import DemandDist


def critical_ratio(price, cost, salvage=0.0) -> np.ndarray:
    """c_u / (c_u + c_o) = (price - cost) / (price - salvage)."""
    price, cost, salvage = (np.asarray(x, dtype=float) for x in (price, cost, salvage))
    return (price - cost) / (price - salvage)


def optimal_quantity(demand: DemandDist, price, cost, salvage=0.0) -> np.ndarray:
    """The order quantity at the critical ratio (not rounded)."""
    return demand.ppf(critical_ratio(price, cost, salvage))


@dataclass(frozen=True)
class NewsvendorOutcome:
    sales: np.ndarray
    leftover: np.ndarray
    lost: np.ndarray
    profit: np.ndarray


def expected_outcome(demand: DemandDist, q, price, cost, salvage=0.0) -> NewsvendorOutcome:
    """Expected sales, leftovers, lost sales and profit when ordering ``q``."""
    q = np.broadcast_to(np.asarray(q, dtype=float), demand.mean.shape)
    lost = demand.expected_shortage(q)
    sales = demand.mean - lost
    leftover = q - sales
    profit = price * sales + salvage * leftover - cost * q
    return NewsvendorOutcome(sales, leftover, lost, profit)
