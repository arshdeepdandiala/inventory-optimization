"""Simulate the two-echelon network day by day to check the model's service promises.

Every location runs a daily base-stock policy. One day ``t``, for all items at once:

1. Deliveries due today arrive: supplier -> DC, and DC -> stores.
2. Each store serves customers from the shelf. Demand it cannot meet is lost.
3. Each store orders up to its base-stock level: ``B_k - (on hand + in transit + owed by DC)``.
4. The DC ships what it can against everything it owes the stores. When it is short, it
   splits stock in proportion to what each store is owed (fair-share rationing). Unshipped
   units stay owed. Shipments reach the store ``T_store`` days later.
5. The DC orders up to its own level: ``B_DC - (on hand + on order - owed to stores)``.
   Supplier orders arrive ``T_DC`` days later.

So an order placed today is on the shelf ``T`` days later, and a base-stock level of
``mu * tau + safety stock`` covers exactly ``tau`` days, matching the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inventory_optimization.policy import Policy


@dataclass(frozen=True)
class SimResult:
    fill_rate: float
    dc_on_hand: np.ndarray  # (n_items, n_days) end of day
    store_on_hand: np.ndarray  # (n_items, n_stores, n_days) end of day
    lost: np.ndarray  # (n_items, n_stores, n_days)
    dc_late_share: float  # share of days on which the DC owed units it could not ship


def simulate(
    demand: np.ndarray,
    policy: Policy,
    dc_lead: int,
    store_lead: int,
    warmup: int = 0,
) -> SimResult:
    """Run the network on ``demand`` shaped (n_items, n_stores, n_days). NaN counts as 0.

    The policy's base-stock levels may be fixed, shaped (n_items,) and (n_items, n_stores),
    or vary by day with an extra trailing axis of length n_days.
    """
    d = np.nan_to_num(np.asarray(demand, dtype=float))
    n_items, n_stores, n_days = d.shape
    # Levels may be fixed, or change over time with a trailing day axis.
    base_dc = np.asarray(policy.base_dc, float)
    base_store = np.asarray(policy.base_store, float)
    if base_dc.ndim == 1:
        base_dc = np.repeat(base_dc[:, None], n_days, axis=1)
    if base_store.ndim == 2:
        base_store = np.repeat(base_store[:, :, None], n_days, axis=2)

    dc = base_dc[:, 0].copy()
    store = base_store[:, :, 0].copy()
    owed = np.zeros((n_items, n_stores))
    to_dc = np.zeros((n_items, n_days + dc_lead + 1))
    to_store = np.zeros((n_items, n_stores, n_days + store_lead + 1))

    dc_hist = np.zeros((n_items, n_days))
    store_hist = np.zeros((n_items, n_stores, n_days))
    lost = np.zeros((n_items, n_stores, n_days))
    late_days = 0

    for t in range(n_days):
        dc += to_dc[:, t]
        store += to_store[:, :, t]

        sold = np.minimum(store, d[:, :, t])
        store -= sold
        lost[:, :, t] = d[:, :, t] - sold

        in_transit = to_store[:, :, t + 1 :].sum(axis=2)
        owed += np.maximum(0.0, base_store[:, :, t] - (store + in_transit + owed))

        total_owed = owed.sum(axis=1)
        ship_total = np.minimum(dc, total_owed)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(total_owed > 0, ship_total / total_owed, 0.0)
        ship = owed * share[:, None]
        owed -= ship
        dc -= ship_total
        to_store[:, :, t + store_lead] += ship
        if t >= warmup and (owed.sum(axis=1) > 1e-9).any():
            late_days += 1

        on_order = to_dc[:, t + 1 :].sum(axis=1)
        to_dc[:, t + dc_lead] += np.maximum(0.0, base_dc[:, t] - (dc + on_order - owed.sum(axis=1)))

        dc_hist[:, t] = dc
        store_hist[:, :, t] = store

    served = d[:, :, warmup:].sum() - lost[:, :, warmup:].sum()
    total = d[:, :, warmup:].sum()
    return SimResult(
        fill_rate=float(served / total) if total > 0 else 1.0,
        dc_on_hand=dc_hist,
        store_on_hand=store_hist,
        lost=lost,
        dc_late_share=late_days / max(n_days - warmup, 1),
    )


def inventory_value(
    result: SimResult, unit_cost: np.ndarray, warmup: int = 0
) -> tuple[float, float]:
    """Average on-hand inventory value at the DC and summed over the stores."""
    dc = float((unit_cost[:, None] * result.dc_on_hand[:, warmup:]).mean(axis=1).sum())
    st = float((unit_cost[:, None, None] * result.store_on_hand[:, :, warmup:]).mean(axis=2).sum())
    return dc, st
