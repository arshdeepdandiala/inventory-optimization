"""Fast Monte Carlo for single-site policies: score many (s, S) policies per item, then pick one.

Two engines give the same answers:

- ``"cpp"``: the optional C++20 core (``pip install ./cpp``, module ``iopt_core``). Items run in
  parallel on all cores, with the GIL released.
- ``"numpy"``: the reference written here, vectorised over items x policies. It needs no compiler,
  so the library keeps working everywhere, and it is what the C++ core is tested against.

``backend="auto"`` (the default) picks C++ when it is installed; set the environment variable
``IOPT_BACKEND=numpy`` to force the reference everywhere (for timing or debugging). Design and
speed-ups: ``docs/cpp-core.md``.

The simulation is ``simulate.simulate_periodic`` with an (s, S) rule (IOMS ch. 5 and 8): review
every R days, order up to S when the inventory position is at or below s, the order lands L + 1
days later, unmet demand is lost. With whole units, ``s = S - 1`` is the (R, S) policy.

Demand is either a stored ``(n_items, n_days)`` array, which both engines read identically, or a
``Sampled`` spec of daily count demand. The C++ core samples from its own portable generator inside
each worker; NumPy uses ``np.random``. Same distribution, different random numbers, so results with
``Sampled`` agree statistically, not bit for bit. Pass ``sample_demand(spec)`` as an array when
both engines must see the same path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from inventory_optimization.demand import DemandDist
from inventory_optimization.simulate import SiteResult, simulate_periodic

try:  # the optional C++ core
    import iopt_core as _core
except ImportError:  # pragma: no cover - depends on the install
    _core = None

#: Safety factors of the search grid: S = ceil(mean(R+L) + z * sd(R+L)).
Z_GRID = np.round(np.arange(-1.0, 4.01, 0.125), 3)
#: Reorder gaps of the search grid, in review-period demands: s = S - 1 - round(gap * mean(R)).
#: gap 0 is the (R, S) policy; larger gaps skip reviews to save order costs.
GAP_GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])


@dataclass(frozen=True)
class Sampled:
    """Daily count demand to draw: Poisson, or negative binomial when ``var > mean``."""

    mean: np.ndarray  # (n_items,) units per day
    var: np.ndarray  # (n_items,) variance per day
    days: int
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", np.ascontiguousarray(self.mean, dtype=float))
        object.__setattr__(self, "var", np.ascontiguousarray(self.var, dtype=float))
        if self.mean.shape != self.var.shape or self.mean.ndim != 1:
            raise ValueError("mean and var must be 1-D arrays of the same length")

    @classmethod
    def from_risk(cls, risk: DemandDist, horizon: int, days: int, seed: int = 0) -> Sampled:
        """Daily demand with the per-day mean and variance of a demand-over-``horizon`` view."""
        return cls(risk.mean / horizon, risk.var / horizon, days, seed)

    @property
    def n_items(self) -> int:
        return len(self.mean)


@dataclass(frozen=True)
class GridStats:
    """Sums over the counted days, each (n_items, n_candidates)."""

    sold: np.ndarray
    lost: np.ndarray
    on_hand: np.ndarray  # end-of-day units summed over days
    orders: np.ndarray  # orders placed
    days: int  # counted days (after warm-up)

    @property
    def fill(self) -> np.ndarray:
        demand = self.sold + self.lost
        return np.where(demand > 0, self.sold / np.where(demand > 0, demand, 1.0), 1.0)

    @property
    def avg_on_hand(self) -> np.ndarray:
        return self.on_hand / max(self.days, 1)


@dataclass(frozen=True)
class CostSearch:
    """The cheapest grid policy per item, and the whole grid for inspection."""

    s: np.ndarray  # (n_items,)
    S: np.ndarray  # (n_items,)
    cost: np.ndarray  # (n_items,) per day
    fill: np.ndarray  # (n_items,)
    index: np.ndarray  # (n_items,) column of the grid that won
    grid_s: np.ndarray  # (n_items, n_candidates)
    grid_S: np.ndarray
    grid_cost: np.ndarray
    stats: GridStats


def has_cpp() -> bool:
    """True when the C++ core is installed."""
    return _core is not None


def resolve_backend(requested: str = "auto") -> str:
    """The engine that ``requested`` resolves to: ``"cpp"`` or ``"numpy"``."""
    if requested == "auto":
        requested = os.environ.get("IOPT_BACKEND", "auto")
    if requested == "auto":
        return "cpp" if _core is not None else "numpy"
    if requested == "cpp" and _core is None:
        raise ImportError("the C++ core is not installed: pip install ./cpp")
    if requested not in ("cpp", "numpy"):
        raise ValueError(f"backend must be 'auto', 'cpp' or 'numpy', not {requested!r}")
    return requested


def _matrix(demand) -> np.ndarray:
    d = np.ascontiguousarray(np.nan_to_num(np.asarray(demand, dtype=float)))
    if d.ndim != 2:
        raise ValueError("demand must be (n_items, n_days)")
    return d


def _check(review: int, lead: int) -> None:
    if review < 1:
        raise ValueError("review must be at least 1 day")
    if lead < 0:
        raise ValueError("lead must be 0 or more days")


def sample_demand(spec: Sampled, backend: str = "auto", threads: int = 0) -> np.ndarray:
    """Draw ``spec`` as an (n_items, days) array with the chosen engine's generator."""
    if resolve_backend(backend) == "cpp":
        return _core.sample_demand(spec.mean, spec.var, spec.days, spec.seed, threads)
    from inventory_optimization.simopt import sample_daily_demand

    risk = DemandDist.of("normal", spec.mean, spec.var)  # only mean and var are used
    return sample_daily_demand(risk, 1, spec.days, np.random.default_rng(spec.seed))


# --- the NumPy reference engine ----------------------------------------------------------------


def _np_evaluate(
    d: np.ndarray, s: np.ndarray, S: np.ndarray, review: int, lead: int, warmup: int
) -> tuple[np.ndarray, ...]:
    """All items x candidates at once, one day per step. Same timing as the C++ kernel.

    On-order stock is a running total and arrivals sit in a ring of L + 1 slots: the slot read
    on day t is the one an order placed that day fills, because it lands on day t + L + 1.
    """
    n_items, n_days = d.shape
    shape = s.shape
    on_hand = S.astype(float).copy()
    on_order = np.zeros(shape)
    ring = np.zeros((lead + 1, *shape))
    sold_sum, lost_sum, oh_sum, orders = (np.zeros(shape) for _ in range(4))
    sold = np.empty(shape)
    for t in range(n_days):
        slot = ring[t % (lead + 1)]
        on_hand += slot
        on_order -= slot
        slot[:] = 0.0
        dt = d[:, t][:, None]
        np.minimum(on_hand, dt, out=sold)
        on_hand -= sold
        counted = t >= warmup
        if counted:
            sold_sum += sold
            lost_sum += dt - sold
            oh_sum += on_hand
        if t % review == 0:
            position = on_hand + on_order
            q = np.where(position <= s, S - position, 0.0)
            q = np.where(q > 0.0, q, 0.0)
            slot += q
            on_order += q
            if counted:
                orders += q > 0.0
    return sold_sum, lost_sum, oh_sum, orders


def _np_search_fill(
    d: np.ndarray, s_hi: np.ndarray, target: float, review: int, lead: int, warmup: int
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised bisection over items still searching; same steps as the C++ search."""

    def fill_at(rows: np.ndarray, level: np.ndarray) -> np.ndarray:
        lv = level[:, None]
        sold, lost, _, _ = _np_evaluate(d[rows], lv - 1.0, lv, review, lead, warmup)
        total = (sold + lost)[:, 0]
        return np.where(total > 0, sold[:, 0] / np.where(total > 0, total, 1.0), 1.0)

    n = d.shape[0]
    lo = np.zeros(n)
    hi = s_hi.astype(float).copy()
    fill_hi = fill_at(np.arange(n), hi)
    active = np.flatnonzero((fill_hi >= target) & (lo < hi))
    while active.size:
        mid = np.floor((lo[active] + hi[active]) / 2.0)
        f = fill_at(active, mid)
        ok = f >= target
        hi[active[ok]] = mid[ok]
        fill_hi[active[ok]] = f[ok]
        lo[active[~ok]] = mid[~ok] + 1.0
        active = active[lo[active] < hi[active]]
    return hi, fill_hi


# --- public API ---------------------------------------------------------------------------------


def evaluate(
    demand: np.ndarray | Sampled,
    s,
    S,
    review: int,
    lead: int,
    warmup: int = 0,
    backend: str = "auto",
    threads: int = 0,
) -> GridStats:
    """Simulate every (s, S) pair per item on the same demand path (common random numbers).

    ``s`` and ``S`` are (n_items,) for one policy each, or (n_items, n_candidates).
    ``threads=0`` uses every core (C++ only).
    """
    _check(review, lead)
    s2 = np.atleast_2d(np.asarray(s, dtype=float).T).T  # (n,) -> (n, 1)
    S2 = np.atleast_2d(np.asarray(S, dtype=float).T).T
    s2, S2 = np.ascontiguousarray(s2), np.ascontiguousarray(S2)
    if s2.shape != S2.shape:
        raise ValueError("s and S must have the same shape")
    engine = resolve_backend(backend)
    days = demand.days if isinstance(demand, Sampled) else np.shape(demand)[1]
    if engine == "cpp":
        if isinstance(demand, Sampled):
            out = _core.evaluate_sampled(
                demand.mean,
                demand.var,
                demand.days,
                demand.seed,
                s2,
                S2,
                review,
                lead,
                warmup,
                threads,
            )
        else:
            out = _core.evaluate_matrix(_matrix(demand), s2, S2, review, lead, warmup, threads)
    else:
        d = sample_demand(demand, "numpy") if isinstance(demand, Sampled) else _matrix(demand)
        out = _np_evaluate(d, s2, S2, review, lead, warmup)
    return GridStats(*out, days=max(days - warmup, 0))


def search_fill(
    demand: np.ndarray | Sampled,
    target: float,
    review: int,
    lead: int,
    s_hi,
    warmup: int = 0,
    backend: str = "auto",
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Smallest whole (R, S) level per item whose simulated fill reaches ``target``.

    Bisection between 0 and ``s_hi`` (per item): fill rises with S on a fixed demand path, so
    about log2(s_hi) simulations per item instead of s_hi. Items that miss even at ``s_hi`` get
    ``s_hi``. Returns the levels and their simulated fill.
    """
    _check(review, lead)
    n = demand.n_items if isinstance(demand, Sampled) else np.shape(demand)[0]
    hi = np.ascontiguousarray(np.broadcast_to(np.ceil(np.asarray(s_hi, dtype=float)), (n,)))
    if resolve_backend(backend) == "cpp":
        if isinstance(demand, Sampled):
            return _core.search_fill_sampled(
                demand.mean,
                demand.var,
                demand.days,
                demand.seed,
                hi,
                target,
                review,
                lead,
                warmup,
                threads,
            )
        return _core.search_fill_matrix(_matrix(demand), hi, target, review, lead, warmup, threads)
    d = sample_demand(demand, "numpy") if isinstance(demand, Sampled) else _matrix(demand)
    return _np_search_fill(d, hi, target, review, lead, warmup)


def policy_grid(
    mean, var, review: int, lead: int, z=Z_GRID, gap=GAP_GRID
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate (s, S) per item from daily mean and variance, each (n_items, len(z) * len(gap)).

    The grid is in the books' units, so one grid fits fast and slow movers alike: S is the mean
    over R + L plus z standard deviations, and s sits ``gap`` review-period demands below S.
    """
    mean = np.asarray(mean, dtype=float)[:, None, None]
    var = np.asarray(var, dtype=float)[:, None, None]
    z = np.asarray(z, dtype=float)[None, :, None]
    gap = np.asarray(gap, dtype=float)[None, None, :]
    horizon = review + lead
    S = np.maximum(np.ceil(mean * horizon + z * np.sqrt(var * horizon) - 1e-9), 0.0)
    s = S - 1.0 - np.round(gap * mean * review)
    s = np.maximum(s, np.minimum(S - 1.0, 0.0))
    S = np.broadcast_to(S, s.shape)
    n = s.shape[0]
    return np.ascontiguousarray(s.reshape(n, -1)), np.ascontiguousarray(S.reshape(n, -1))


def search_cost(
    demand: np.ndarray | Sampled,
    mean,
    var,
    review: int,
    lead: int,
    holding,
    lost_penalty,
    order_cost=0.0,
    warmup: int = 0,
    z=Z_GRID,
    gap=GAP_GRID,
    min_fill: float = 0.0,
    backend: str = "auto",
    threads: int = 0,
) -> CostSearch:
    """Cheapest (s, S) per item on a grid, scored by simulation.

    Cost per day = holding * average on hand + lost_penalty * units lost + order_cost * orders,
    averaged over the counted days (IOMS ch. 8 and 13). ``holding`` is per unit per day.
    ``min_fill`` drops policies below a fill floor; if none meet it, the highest-fill policy wins.
    Ties go to the first grid column, so both engines pick the same policy.
    """
    s, S = policy_grid(mean, var, review, lead, z, gap)
    st = evaluate(demand, s, S, review, lead, warmup, backend, threads)

    def per_item(x) -> np.ndarray:
        return np.asarray(x, dtype=float).reshape(-1, 1)

    cost = (
        per_item(holding) * st.on_hand
        + per_item(lost_penalty) * st.lost
        + per_item(order_cost) * st.orders
    ) / max(st.days, 1)
    fill = st.fill
    allowed = fill >= min_fill
    score = np.where(allowed, cost, np.inf)
    best = np.where(allowed.any(axis=1), score.argmin(axis=1), fill.argmax(axis=1))
    rows = np.arange(len(best))
    return CostSearch(
        s=s[rows, best],
        S=S[rows, best],
        cost=cost[rows, best],
        fill=fill[rows, best],
        index=best,
        grid_s=s,
        grid_S=S,
        grid_cost=cost,
        stats=st,
    )


def replay_periodic(
    demand: np.ndarray,
    levels: np.ndarray,
    review: int,
    lead: int,
    backend: str = "auto",
    threads: int = 0,
) -> SiteResult:
    """``simulate.simulate_periodic`` (daily trace, a level per review) on the chosen engine."""
    _check(review, lead)
    if resolve_backend(backend) == "cpp":
        lv = np.ascontiguousarray(np.asarray(levels, dtype=float))
        return SiteResult(*_core.replay_periodic(_matrix(demand), lv, review, lead, threads))
    return simulate_periodic(demand, levels, review, lead)
