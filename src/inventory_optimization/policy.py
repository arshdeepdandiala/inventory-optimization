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


def order_up_to_for_fill(
    risk: DemandDist, cycle_mean, beta, lead: DemandDist | None = None
) -> np.ndarray:
    """Smallest whole S >= 0 whose expected fill rate reaches ``beta`` (IOMS ch. 7).

    ``risk`` is demand over R + L and ``cycle_mean`` the mean demand over R; ``lead`` is
    passed on to ``service.fill_rate``. The fill rate rises with S, so a bisection over
    whole units between 0 and a far quantile finds the level in about a dozen steps.
    Count-valued rows (negative binomial / Poisson) are solved exactly from a cumulative table
    instead, which is much faster than recomputing their loss sums at every step.
    """
    beta = np.broadcast_to(np.asarray(beta, dtype=float), risk.mean.shape)
    cycle_mean = np.broadcast_to(np.asarray(cycle_mean, dtype=float), risk.mean.shape)
    out = np.zeros(risk.mean.shape)
    counts = (risk.family == "negbin") & (risk.mean > 0)
    if counts.any():
        out[counts] = _discrete_fill_level(
            _rows(risk, counts),
            cycle_mean[counts],
            beta[counts],
            None if lead is None else _rows(lead, counts),
        )
    rest = ~counts
    if rest.any():
        out[rest] = _bisect_fill_level(
            _rows(risk, rest),
            cycle_mean[rest],
            beta[rest],
            None if lead is None else _rows(lead, rest),
        )
    return out


def _rows(d: DemandDist, rows) -> DemandDist:
    """The rows of ``d`` picked by a boolean mask or a slice."""
    return DemandDist(d.family[rows], d.mean[rows], d.var[rows])


def _bisect_fill_level(risk, cycle_mean, beta, lead) -> np.ndarray:
    def ok(s):
        return fill_rate(risk, s, cycle_mean, lead) >= beta

    hi = np.ceil(np.maximum(risk.ppf(0.99999), risk.mean)) + 1.0
    hi = np.where(ok(hi), hi, hi * 4 + 10)  # heavy tails: widen once
    lo = np.full(risk.mean.shape, -1.0)  # invariant: lo fails (or is -1), hi passes
    while (hi - lo > 1).any():
        mid = np.floor((lo + hi) / 2)
        good = ok(np.maximum(mid, 0.0))
        active = hi - lo > 1
        hi = np.where(active & good, mid, hi)
        lo = np.where(active & ~good, mid, lo)
    return np.maximum(hi, 0.0)


def _shortage_table(d: DemandDist, top: int) -> np.ndarray:
    """E[(D - s)^+] for s = 0..top, rows x (top + 1): mean - s + sum_{j < s} F(j)."""
    s = np.arange(top + 1)
    cdf = d.cdf_table(top)
    below = np.concatenate([np.zeros((len(d), 1)), np.cumsum(cdf, axis=1)], axis=1)
    return d.mean[:, None] - s[None, :] + below


def _discrete_fill_level(risk, cycle_mean, beta, lead, chunk: int = 2000) -> np.ndarray:
    out = np.empty(len(risk))
    for start in range(0, len(risk), chunk):
        sl = slice(start, start + chunk)
        r = _rows(risk, sl)
        top = int(np.ceil(max(r.ppf(0.99999).max(), r.mean.max()))) + 2
        short = _shortage_table(r, top)
        if lead is not None:
            short = short - _shortage_table(_rows(lead, sl), top)
        with np.errstate(divide="ignore", invalid="ignore"):
            fill = 1.0 - short / cycle_mean[sl, None]
        meets = (fill >= beta[sl, None]) | (cycle_mean[sl, None] <= 0)
        first = meets.argmax(axis=1).astype(float)
        out[sl] = np.where(meets.any(axis=1), first, top)
    return out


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
