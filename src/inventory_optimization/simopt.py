"""Simulation optimisation: tune each item's level until *simulated* fill meets the target
(IOMS ch. 13).

The fill-rate formula assumes backorders, while the shelf loses sales, and S moves in whole
units. M2 showed it misses targets by up to 4.5 points either way. Instead of a better formula,
simulate: give each item a safety-stock multiplier m, so ``S = mean + m * (S_formula - mean)``,
simulate a few values of m, and keep the smallest that meets the target.

Two sources for the simulated demand:
- ``in_model_fill``: demand drawn from the forecast distribution itself (negative binomial
  with the forecast's mean and variance). This fixes the formula, with no peeking at history.
- a backtest: replay real demand over a tuning window (see ``simopt_study``). This also
  absorbs forecast error, but can overfit items with little demand.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from inventory_optimization.demand import DemandDist
from inventory_optimization.simulate import simulate_periodic

MULTIPLIERS = np.round(np.arange(0.0, 2.01, 0.1), 2)


def levels_for(mean: np.ndarray, formula: np.ndarray, multiplier) -> np.ndarray:
    """Whole order-up-to levels with the safety stock scaled by ``multiplier``."""
    return np.maximum(np.ceil(mean + np.asarray(multiplier) * (formula - mean) - 1e-9), 0.0)


def tune_multipliers(
    fill_for: Callable[[float], np.ndarray], target: float, grid=MULTIPLIERS
) -> np.ndarray:
    """Smallest multiplier per item whose simulated fill reaches ``target``.

    ``fill_for(m)`` returns simulated fill per item when every item uses multiplier m. Items
    that miss the target even at the largest multiplier get the largest.
    """
    fills = np.column_stack([fill_for(m) for m in grid])  # (items, len(grid))
    meets = fills >= target
    first = meets.argmax(axis=1)
    return np.where(meets.any(axis=1), np.asarray(grid)[first], grid[-1])


def sample_daily_demand(
    risk: DemandDist, horizon: int, days: int, rng: np.random.Generator
) -> np.ndarray:
    """Daily count demand, iid, with the per-day mean and variance of ``risk`` (rows x days).

    Negative binomial when the daily variance exceeds the mean, Poisson otherwise.
    """
    m = np.maximum(risk.mean / horizon, 0.0)[:, None]
    extra = np.maximum(risk.var[:, None] / horizon - m, 0.0)  # variance above Poisson
    over = (extra > 1e-9) & (m > 0)
    # negative binomial as a gamma-Poisson mixture: rate ~ Gamma(m^2 / extra, extra / m)
    shape = np.where(over, m**2 / np.where(over, extra, 1.0), 1.0)
    scale = np.where(over, extra / np.where(over, m, 1.0), 0.0)
    rate = np.where(over, rng.gamma(shape, scale, (len(m), days)), m)
    return rng.poisson(rate).astype(float)


def in_model_fill(
    risk: DemandDist,
    formula: np.ndarray,
    multiplier: float,
    review: int,
    lead: int,
    horizon: int,
    weeks: int = 300,
    warmup_weeks: int = 2,
    seed: int = 0,
) -> np.ndarray:
    """Simulated lost-sales fill per row, demand drawn from ``risk`` (the R + L distribution).

    The same seed for every multiplier, so differences between multipliers are not noise.
    """
    rng = np.random.default_rng(seed)
    demand = sample_daily_demand(risk, horizon, weeks * review, rng)
    s = levels_for(risk.mean, formula, multiplier)
    res = simulate_periodic(
        np.pad(demand, ((0, 0), (1, 0))), np.repeat(s[:, None], weeks, axis=1), review, lead
    )
    start = warmup_weeks * review + 1
    sold = res.sold[:, start:].sum(axis=1)
    total = sold + res.lost[:, start:].sum(axis=1)
    return np.where(total > 0, sold / np.where(total > 0, total, 1), 1.0)


def in_model_fills(
    risk: DemandDist,
    formula: np.ndarray,
    review: int,
    lead: int,
    horizon: int,
    grid=MULTIPLIERS,
    weeks: int = 300,
    warmup_weeks: int = 2,
    seed: int = 0,
    backend: str = "auto",
) -> np.ndarray:
    """``in_model_fill`` for every multiplier in ``grid`` at once: fill per (row, multiplier).

    Same demand draws and the same answers as calling ``in_model_fill`` once per multiplier, but
    the whole grid goes to ``fastsim`` in one call, so the C++ core (when installed) simulates
    every multiplier of an item side by side on all cores.
    """
    from inventory_optimization import fastsim

    rng = np.random.default_rng(seed)
    demand = np.pad(sample_daily_demand(risk, horizon, weeks * review, rng), ((0, 0), (1, 0)))
    levels = np.column_stack([levels_for(risk.mean, formula, m) for m in grid])
    stats = fastsim.evaluate(
        demand,
        levels - 1.0,
        levels,
        review,
        lead,
        warmup=warmup_weeks * review + 1,
        backend=backend,
    )
    return stats.fill


def first_meeting(fills: np.ndarray, target: float, grid=MULTIPLIERS) -> np.ndarray:
    """``tune_multipliers`` on a precomputed (rows, len(grid)) fill table."""
    return tune_multipliers(lambda m: fills[:, list(grid).index(m)], target, grid)
