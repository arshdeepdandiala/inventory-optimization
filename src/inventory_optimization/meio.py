"""Guaranteed-service model for one DC and its stores, solved item by item (IOMS ch. 10).

v1 (``gsm_costs``, ``policy_for``, ``solve_gsm``) uses normal demand and a z-factor.
v2 (``solve_gsm_dist``) uses fitted demand distributions and a store fill-rate target.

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
from inventory_optimization.demand import DemandDist
from inventory_optimization.policy import Policy, order_up_to_for_fill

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


# --------------------------------------------------------------------------- v2: fitted demand


def solve_gsm_dist(
    store_demand: list[DemandDist],
    dc_demand: DemandDist,
    horizon: int,
    h_dc: np.ndarray,
    h_store: np.ndarray,
    dc_lead: int,
    store_lead: int,
    store_fill: float,
    dc_csl: float = 0.95,
    level_share: float = 0.0,
) -> tuple[Policy, np.ndarray]:
    """Guaranteed-service model with fitted demand distributions (IOMS ch. 10).

    ``store_demand[k]`` and ``dc_demand`` describe demand over ``horizon`` days, one row per
    item (or item and week). For every DC service time S0 in {0, ..., T0}:

    - the DC covers tau_DC = T0 - S0 days: B_DC is the ``dc_csl`` quantile of D_DC(tau_DC);
    - store k covers tau_k = S0 + T_k days with daily review: B_k is the smallest whole level
      whose fill rate reaches ``store_fill``. With daily review, short per day =
      E[(D(tau) - B)^+] - E[(D(tau - 1) - B)^+] (``policy.order_up_to_for_fill`` with R = 1);
    - safety stock = B - mean demand over tau, costed at the holding rates.

    Demand over tau days scales the mean with tau; the variance follows
    ``DemandDist.scaled`` with ``level_share`` (``demand.horizon_level_share``). Returns the
    cheapest S0 per row and the cost table, shape (rows, T0 + 1).
    """
    n = len(dc_demand)
    h_dc = np.broadcast_to(np.asarray(h_dc, dtype=float), (n,))
    h_store = np.broadcast_to(np.asarray(h_store, dtype=float), (n, len(store_demand)))
    options = []
    for s0 in range(dc_lead + 1):
        tau_dc = dc_lead - s0
        if tau_dc > 0:
            dc_tau = dc_demand.scaled(tau_dc, horizon, level_share)
            base_dc = np.maximum(dc_tau.ppf(dc_csl), 0.0)
            ss_dc = base_dc - dc_tau.mean
        else:
            base_dc = ss_dc = np.zeros(n)
        base_st, ss_st = [], []
        for dist in store_demand:
            tau = s0 + store_lead
            covered = dist.scaled(tau, horizon, level_share)
            before = dist.scaled(tau - 1, horizon, level_share)
            b = order_up_to_for_fill(covered, dist.scaled(1, horizon).mean, store_fill, before)
            base_st.append(b)
            ss_st.append(b - covered.mean)
        base_st, ss_st = np.column_stack(base_st), np.column_stack(ss_st)
        cost = h_dc * ss_dc + (h_store * ss_st).sum(axis=1)
        options.append((base_dc, base_st, ss_dc, ss_st, cost))

    costs = np.column_stack([o[4] for o in options])
    best = costs.argmin(axis=1)
    rows = np.arange(n)

    def pick(k: int) -> np.ndarray:
        return np.stack([o[k] for o in options])[best, rows]

    policy = Policy(
        service_time=best,
        base_dc=pick(0),
        base_store=pick(1),
        ss_dc=pick(2),
        ss_store=pick(3),
    )
    return policy, costs
