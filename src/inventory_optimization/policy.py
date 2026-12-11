"""Inventory policies.

Single-site rules (IOMS ch. 1, 5, 7, 8), vectorised over items:
- ``order_up_to_for_csl`` and ``order_up_to_for_fill``: the level S of a periodic (R, S) policy;
- ``reorder_point_for_fill``: the reorder point s of a continuous (s, Q) policy;
- ``cost_optimal_csl``: the service level that minimises holding + lost-sales cost.

``Policy`` is the network policy used by the guaranteed-service model (``meio``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inventory_optimization.demand import DemandDist
from inventory_optimization.service import fill_rate


def order_up_to_for_csl(risk: DemandDist, alpha) -> np.ndarray:
    """S with P(D(R+L) <= S) = alpha, rounded up to whole units."""
    return np.ceil(risk.ppf(alpha) - 1e-9)


def order_up_to_for_fill(risk: DemandDist, cycle_mean, beta, iterations: int = 60) -> np.ndarray:
    """Smallest whole S whose expected fill rate reaches ``beta`` (IOMS ch. 7).

    ``risk`` is demand over R + L and ``cycle_mean`` the mean demand over R. The fill rate
    rises with S, so a bisection between 0 and a far quantile finds the level, and the
    result is rounded up.
    """
    beta = np.broadcast_to(np.asarray(beta, dtype=float), risk.mean.shape)
    lo = np.zeros(risk.mean.shape)
    hi = np.maximum(risk.ppf(0.99999), risk.mean) + 1.0
    for _ in range(iterations):
        mid = (lo + hi) / 2
        ok = fill_rate(risk, mid, cycle_mean) >= beta
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    s = np.ceil(hi - 1e-9)
    lower = np.maximum(s - 1, 0)  # the rounding can leave one spare unit
    return np.where(fill_rate(risk, lower, cycle_mean) >= beta, lower, s)


def reorder_point_for_fill(lead: DemandDist, order_qty, beta) -> np.ndarray:
    """Reorder point s of an (s, Q) policy: E[(D(L) - s)^+] <= (1 - beta) Q (IOMS ch. 7)."""
    return order_up_to_for_fill(lead, order_qty, beta)


def cost_optimal_csl(holding_per_day, shortage_cost, review_days) -> np.ndarray:
    """CSL that minimises holding + lost-sales cost for an (R, S) policy (IOMS ch. 8).

    Raising S by one unit costs about ``h R`` per cycle (it sits on the shelf for the cycle)
    and saves ``b`` whenever demand exceeds S. Setting ``b P(D > S) = h R P(D <= S)`` gives
    ``alpha* = b / (b + h R)``.
    """
    h = np.asarray(holding_per_day, dtype=float) * review_days
    b = np.asarray(shortage_cost, dtype=float)
    return b / (b + h)


@dataclass(frozen=True)
class Policy:
    service_time: np.ndarray  # (n_items,) days the DC quotes its stores (S0)
    base_dc: np.ndarray  # (n_items,) DC base-stock level
    base_store: np.ndarray  # (n_items, n_stores) store base-stock levels
    ss_dc: np.ndarray  # (n_items,) planned DC safety stock
    ss_store: np.ndarray  # (n_items, n_stores) planned store safety stock

    def safety_stock_value(self, unit_cost: np.ndarray) -> tuple[float, float]:
        """Planned safety-stock value at the DC and summed over the stores."""
        return (
            float(np.sum(unit_cost * self.ss_dc)),
            float(np.sum(unit_cost[:, None] * self.ss_store)),
        )


def stack_over_time(policies: list[Policy], starts: list[int], n_days: int) -> Policy:
    """Combine policies that each apply from ``starts[i]`` into one time-varying policy.

    Base-stock levels get a trailing day axis. Safety stock is averaged over the days, so
    ``safety_stock_value`` reports the average planned value.
    """
    edges = [*starts, n_days]
    spans = [edges[i + 1] - edges[i] for i in range(len(policies))]

    def expand(attr: str) -> np.ndarray:
        parts = [
            np.repeat(getattr(p, attr)[..., None], n, axis=-1)
            for p, n in zip(policies, spans, strict=True)
        ]
        return np.concatenate(parts, axis=-1)

    def average(attr: str) -> np.ndarray:
        w = np.array(spans, dtype=float) / n_days
        return sum(wi * getattr(p, attr) for wi, p in zip(w, policies, strict=True))

    return Policy(
        service_time=policies[-1].service_time,
        base_dc=expand("base_dc"),
        base_store=expand("base_store"),
        ss_dc=average("ss_dc"),
        ss_store=average("ss_store"),
    )
