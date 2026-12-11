"""Service measures for a given stock level (IOMS ch. 4.1 and 7).

All functions take a ``DemandDist`` and are vectorised over its rows.

- Cycle service level (CSL): probability of no stock-out in a cycle, ``P(D <= S)``.
- Fill rate: share of demand served from stock. For a periodic (R, S) policy with backorders,
  ``1 - E[(D(R+L) - S)^+] / E[D(R)]`` (IOMS ch. 7). With lost sales the true fill rate is
  slightly higher, so this is a safe-side estimate.
"""

from __future__ import annotations

import numpy as np

from inventory_optimization.demand import DemandDist


def cycle_service_level(risk: DemandDist, s) -> np.ndarray:
    """P(demand over the risk period <= s)."""
    return risk.cdf(s)


def fill_rate(risk: DemandDist, s, cycle_mean, lead: DemandDist | None = None) -> np.ndarray:
    """Expected fill rate: 1 - expected units short per cycle / expected demand per cycle.

    ``risk`` is demand over the risk period (R + L for (R, S), L for (s, Q)), and
    ``cycle_mean`` is expected demand per replenishment cycle (mean over R, or Q).
    Passing ``lead`` (demand over L alone) subtracts shortages already counted in the
    previous cycle: short = E[(D(R+L) - s)^+] - E[(D(L) - s)^+]. That term is small when R is
    long, and matters for daily base-stock (R = 1). Rows with no demand get a fill rate of 1.
    """
    cycle_mean = np.broadcast_to(np.asarray(cycle_mean, dtype=float), risk.mean.shape)
    short = risk.expected_shortage(s)
    if lead is not None:
        short = short - lead.expected_shortage(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = 1.0 - short / cycle_mean
    return np.where(cycle_mean > 0, np.clip(beta, 0.0, 1.0), 1.0)
