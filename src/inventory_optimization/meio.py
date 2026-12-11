"""Guaranteed-service model for one DC and its stores, solved item by item.

For DC service time S0 in {0, ..., T0}:

    tau_DC    = T0 - S0           (what the DC still has to cover itself)
    tau_store = S0 + T_store      (stores wait for the DC, then for transit)
    cost(S0)  = h_DC z sigma_DC sqrt(tau_DC) + sum_k h_k z sigma_k sqrt(tau_store)

The cost is concave in S0, so the optimum is at S0 = 0 or S0 = T0 in theory. With integer
service times we evaluate every value, which is exact and vectorised over all items.
"""

from __future__ import annotations

import numpy as np

from inventory_optimization.data import DemandStats
from inventory_optimization.policy import Policy

Z_95 = 1.6449


def gsm_costs(
    stats: DemandStats,
    h_dc: np.ndarray,
    h_store: np.ndarray,
    dc_lead: int,
    store_lead: int,
    z: float = Z_95,
) -> np.ndarray:
    """Safety-stock holding cost per day for every item and every S0: shape (n_items, T0+1)."""
    s0 = np.arange(dc_lead + 1)
    tau_dc = np.sqrt(dc_lead - s0)[None, :]
    tau_store = np.sqrt(s0 + store_lead)[None, :]
    dc = (h_dc * z * stats.sigma_dc)[:, None] * tau_dc
    store = (h_store[:, None] * z * stats.sigma_store).sum(axis=1)[:, None] * tau_store
    return dc + store


def policy_for(
    stats: DemandStats, service_time: np.ndarray, dc_lead: int, store_lead: int, z: float = Z_95
) -> Policy:
    """Safety stock and base-stock levels implied by a DC service time per item."""
    s0 = np.asarray(service_time)
    tau_dc = dc_lead - s0
    tau_store = (s0 + store_lead)[:, None]
    ss_dc = z * stats.sigma_dc * np.sqrt(tau_dc)
    ss_store = z * stats.sigma_store * np.sqrt(tau_store)
    return Policy(
        service_time=s0,
        base_dc=stats.mu_dc * tau_dc + ss_dc,
        base_store=stats.mu_store * tau_store + ss_store,
        ss_dc=ss_dc,
        ss_store=ss_store,
    )


def solve_gsm(
    stats: DemandStats,
    h_dc: np.ndarray,
    h_store: np.ndarray,
    dc_lead: int,
    store_lead: int,
    z: float = Z_95,
) -> Policy:
    """Cost-minimising DC service time per item, and the policy it implies."""
    costs = gsm_costs(stats, h_dc, h_store, dc_lead, store_lead, z)
    return policy_for(stats, costs.argmin(axis=1), dc_lead, store_lead, z)
