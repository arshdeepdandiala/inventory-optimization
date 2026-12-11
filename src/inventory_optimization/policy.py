"""A network policy: the DC's service time plus base-stock levels at every location."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
