"""Read the forecasting engine's demand contract.

The engine (repo ``demand-forecast-replenishment``) writes ``forecasts/quantiles.csv.gz``: one row
per item, store and weekly forecast origin, with quantiles of demand over the next ``horizon_days``
days.
This module reads that file and checks it, so every later module can trust its input.

Store ``CA`` is the sum of the four California stores and stands in for the DC.

Book: Vandeput, *Inventory Optimization: Models and Simulations* (IOMS) ch. 4.3 and 9.
It also fits a demand distribution to each row (normal, gamma or negative binomial) and
scales it to other horizons.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

CONTRACT_URL = (
    "https://raw.githubusercontent.com/arshdeepdandiala/demand-forecast-replenishment/"
    "main/forecasts/quantiles.csv.gz"
)
KEY_COLUMNS = ("item_id", "store_id", "origin")
QUANTILE_COLUMNS = ("q50", "q80", "q90", "q95", "q98", "q99")
REQUIRED_COLUMNS = (*KEY_COLUMNS, "horizon_days", "mean", "std", *QUANTILE_COLUMNS)
DC_STORE = "CA"
ROUNDING_SLACK = 0.011  # the file is written with 2 decimals


class ContractError(ValueError):
    """The contract file breaks one of the rules the library relies on."""


def quantile_levels(columns: tuple[str, ...] = QUANTILE_COLUMNS) -> np.ndarray:
    """Probability levels of the quantile columns: ``q95`` -> 0.95."""
    return np.array([int(c[1:]) / 100 for c in columns])


def read_contract(
    source: str | Path = CONTRACT_URL, stores: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Read and validate the contract from a local path or URL.

    ``stores`` keeps only those store ids (e.g. ``("CA_1", "CA")``). Rows come back sorted by
    store, item and origin, with ``origin`` as a datetime.
    """
    df = pd.read_csv(source, parse_dates=["origin"])
    if stores is not None:
        missing = sorted(set(stores) - set(df["store_id"]))
        if missing:
            raise ContractError(f"stores not in the contract: {missing}")
        df = df[df["store_id"].isin(stores)]
    df = df.sort_values(["store_id", "item_id", "origin"]).reset_index(drop=True)
    validate_contract(df)
    return df


def validate_contract(df: pd.DataFrame) -> None:
    """Raise ``ContractError`` if the frame breaks a contract rule.

    Rules: required columns present, one row per (item, store, origin), one horizon,
    no missing values, non-negative demand, and quantiles non-decreasing in the level.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ContractError(f"missing columns: {missing}")
    if df.empty:
        raise ContractError("the contract has no rows")
    if df.duplicated(list(KEY_COLUMNS)).any():
        raise ContractError("more than one row for some (item_id, store_id, origin)")
    horizons = df["horizon_days"].unique()
    if len(horizons) != 1 or horizons[0] <= 0:
        raise ContractError(f"expected one positive horizon, got {sorted(horizons)}")
    numeric = ["mean", "std", *QUANTILE_COLUMNS]
    if df[numeric].isna().any().any():
        raise ContractError("missing values in mean, std or quantile columns")
    if (df[numeric] < 0).any().any():
        raise ContractError("negative demand in mean, std or quantile columns")
    q = df[list(QUANTILE_COLUMNS)].to_numpy()
    if (np.diff(q, axis=1) < -ROUNDING_SLACK).any():
        raise ContractError("quantiles decrease with the level for some rows")


def horizon_days(df: pd.DataFrame) -> int:
    """The single risk horizon (days) the quantiles describe."""
    return int(df["horizon_days"].iloc[0])


def quantile_matrix(df: pd.DataFrame) -> np.ndarray:
    """Quantiles as an array shaped (rows, levels), levels from ``quantile_levels()``."""
    return df[list(QUANTILE_COLUMNS)].to_numpy(dtype=float)


# --------------------------------------------------------------------------- distributions

FAMILIES = ("normal", "gamma", "negbin")
_CV2_GRID = np.geomspace(0.01, 25.0, 64)  # candidate squared coefficients of variation


@dataclass(frozen=True)
class DemandDist:
    """Demand over one horizon for many rows, each with its own family, mean and variance.

    ``family`` is one of ``FAMILIES`` per row. ``negbin`` with variance <= mean is treated as
    Poisson. Rows with mean <= 0 are a point mass at zero. Arrays broadcast against each other.
    """

    family: np.ndarray  # (n,) of str
    mean: np.ndarray  # (n,)
    var: np.ndarray  # (n,)

    @classmethod
    def of(cls, family: str | np.ndarray, mean, var) -> DemandDist:
        mean = np.atleast_1d(np.asarray(mean, dtype=float))
        var = np.broadcast_to(np.asarray(var, dtype=float), mean.shape).copy()
        fam = np.broadcast_to(np.asarray(family, dtype=object), mean.shape).copy()
        unknown = set(fam) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown families: {sorted(unknown)}")
        return cls(fam, mean, np.maximum(var, 0.0))

    def __len__(self) -> int:
        return len(self.mean)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var)

    def scaled(self, days: float, horizon: float, level_share: float = 0.0) -> DemandDist:
        """Demand over ``days`` instead of ``horizon`` days.

        The mean scales with time. The variance has two parts (``horizon_level_share``):
        day-to-day noise that grows with time (independent days, IOMS ch. 4.3), and a share
        ``level_share`` that comes from a wrong level and grows with time squared. With the
        default 0 it is the textbook rule, variance proportional to time.
        """
        f = days / horizon
        g = level_share * f**2 + (1 - level_share) * f
        return DemandDist(self.family, self.mean * f, self.var * g)

    def ppf(self, p) -> np.ndarray:
        """Quantile at probability ``p`` (scalar or one per row)."""
        p = np.broadcast_to(np.asarray(p, dtype=float), self.mean.shape)
        return self._apply(lambda d, m: d.ppf(p[m]), zero=0.0)

    def cdf(self, x) -> np.ndarray:
        x = np.broadcast_to(np.asarray(x, dtype=float), self.mean.shape)
        return self._apply(lambda d, m: d.cdf(x[m]), zero=lambda m: (x[m] >= 0).astype(float))

    def cdf_table(self, top: int) -> np.ndarray:
        """P(D <= j) for j = 0..top-1, shape (rows, top), one vectorised call per family."""
        j = np.arange(top, dtype=float)[None, :]
        out = np.ones((len(self.mean), top))
        for fam in FAMILIES:
            m = (self.family == fam) & (self.mean > 0)
            if m.any():
                for sub, frozen in _frozen(fam, self.mean[m], self.var[m]):
                    idx = np.flatnonzero(m)[sub]
                    args, kwds = _column(frozen.args), _column(frozen.kwds)
                    out[idx] = frozen.dist.cdf(j, *args, **kwds)
        return out

    def expected_shortage(self, s) -> np.ndarray:
        """E[(D - s)^+]: expected units of demand above ``s`` (the loss function, IOMS ch. 7)."""
        s = np.broadcast_to(np.asarray(s, dtype=float), self.mean.shape)
        out = np.empty(self.mean.shape)
        zero = self.mean <= 0
        out[zero] = np.maximum(-s[zero], 0.0)
        for fam in FAMILIES:
            m = (self.family == fam) & ~zero
            if m.any():
                out[m] = _SHORTAGE[fam](self.mean[m], self.var[m], s[m])
        return np.maximum(out, 0.0)

    def _apply(self, fn, zero) -> np.ndarray:
        out = np.empty(self.mean.shape)
        is_zero = self.mean <= 0
        out[is_zero] = zero(is_zero) if callable(zero) else zero
        for fam in FAMILIES:
            m = (self.family == fam) & ~is_zero
            if m.any():
                for sub, frozen in _frozen(fam, self.mean[m], self.var[m]):
                    idx = np.flatnonzero(m)[sub]
                    mask = np.zeros(self.mean.shape, bool)
                    mask[idx] = True
                    out[idx] = fn(frozen, mask)
        return out


def _frozen(family: str, mean: np.ndarray, var: np.ndarray):
    """scipy frozen distributions, split into sub-masks where one family has two forms."""
    if family == "normal":
        yield slice(None), stats.norm(mean, np.sqrt(var))
    elif family == "gamma":
        v = np.maximum(var, 1e-12)
        yield slice(None), stats.gamma(mean**2 / v, scale=v / mean)
    else:
        over = var > mean * (1 + 1e-9)
        if (~over).any():
            yield ~over, stats.poisson(mean[~over])
        if over.any():
            mo, vo = mean[over], var[over]
            yield over, stats.nbinom(mo**2 / (vo - mo), mo / vo)


def _column(params):
    """A frozen distribution's 1-D parameters as column vectors, for broadcasting."""
    if isinstance(params, dict):
        return {k: np.asarray(v)[:, None] for k, v in params.items()}
    return tuple(np.asarray(a)[:, None] for a in params)


def _shortage_normal(mean, var, s):
    sd = np.sqrt(np.maximum(var, 1e-12))
    z = (s - mean) / sd
    return sd * (stats.norm.pdf(z) - z * stats.norm.sf(z))


def _shortage_gamma(mean, var, s):
    v = np.maximum(var, 1e-12)
    k, theta = mean**2 / v, v / mean
    s_pos = np.maximum(s, 0.0)
    tail = mean * stats.gamma.sf(s_pos, k + 1, scale=theta) - s_pos * stats.gamma.sf(
        s_pos, k, scale=theta
    )
    return np.where(s < 0, mean - s, tail)


def _shortage_discrete(mean, var, s):
    """E[(D-s)^+] = mean - s + E[(s-D)^+], with E[(s-D)^+] = sum_{x <= s} (s - x) p(x)."""
    out = np.empty(mean.shape)
    for sub, frozen in _frozen("negbin", mean, var):
        idx = np.arange(len(mean))[sub]
        top = int(np.floor(s[idx].max(initial=-1.0)))
        below = np.zeros(len(idx))
        if top >= 0:
            x = np.arange(top + 1)[:, None]
            below = (frozen.pmf(x) * np.maximum(s[idx] - x, 0.0)).sum(axis=0)
        out[idx] = mean[idx] - s[idx] + below
    return out


_SHORTAGE = {"normal": _shortage_normal, "gamma": _shortage_gamma, "negbin": _shortage_discrete}


def fit_quantiles(
    df: pd.DataFrame, families: tuple[str, ...] = FAMILIES
) -> tuple[DemandDist, pd.DataFrame]:
    """Fit each contract row with every family in ``families`` and keep the best.

    The mean is the contract's point forecast. The variance is picked from a grid of
    coefficients of variation to minimise the squared gap to q50 … q99, scaled by the mean.
    Returns the chosen distributions and a frame of the scaled error per family
    (IOMS ch. 9: pick the family by fit, not by habit).
    """
    mean = df["mean"].to_numpy(dtype=float)
    q = quantile_matrix(df)
    levels = quantile_levels()
    scale = np.maximum(mean, 0.5)
    best_var = {}
    errors = {}
    for fam in families:
        err = np.empty((len(mean), len(_CV2_GRID)))
        for j, cv2 in enumerate(_CV2_GRID):
            dist = DemandDist.of(fam, mean, cv2 * mean**2)
            fitted = np.column_stack([dist.ppf(u) for u in levels])
            err[:, j] = (((fitted - q) / scale[:, None]) ** 2).mean(axis=1)
        j_best = err.argmin(axis=1)
        best_var[fam] = _CV2_GRID[j_best] * mean**2
        errors[fam] = np.sqrt(err[np.arange(len(mean)), j_best])
    err_frame = pd.DataFrame(errors, index=df.index)
    choice = err_frame.idxmin(axis=1).to_numpy()
    var = np.select([choice == f for f in families], [best_var[f] for f in families])
    return DemandDist.of(choice, mean, var), err_frame


def with_lead_time_variability(daily: DemandDist, days: float, lead_std: float) -> DemandDist:
    """Demand over a risk period of ``days`` whose lead-time part varies with std ``lead_std``.

    Random sum of daily demands: Var = days * var_d + mean_d^2 * lead_std^2 (IOMS ch. 6).
    The family stays the same; only the variance grows.
    """
    mean = daily.mean * days
    var = daily.var * days + daily.mean**2 * lead_std**2
    return DemandDist(daily.family, mean, var)


def rescaled_mean(dist: DemandDist, mean) -> DemandDist:
    """Same family and coefficient of variation, new mean."""
    mean = np.asarray(mean, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv2 = np.where(dist.mean > 0, dist.var / dist.mean**2, 0.0)
    return DemandDist(dist.family, mean, cv2 * mean**2)


def horizon_level_share(
    history: np.ndarray, horizon: int = 10, window: int = 28, step: int = 7
) -> float:
    """Share of ``horizon``-day forecast-error variance that comes from a persistent level error.

    ``history`` is daily demand shaped (items, days) with no missing values. At every
    ``step``-th day a trailing ``window``-day mean forecasts the next 1..``horizon`` days.
    Total squared error over tau days is fitted as a tau^2 + b tau (a level error that
    persists, plus independent daily noise), with a, b >= 0. The share is a H^2 / (a H^2 + b H).
    """
    taus = np.arange(1, horizon + 1, dtype=float)
    sse = np.zeros(len(taus))
    for o in range(window, history.shape[1] - horizon, step):
        rate = history[:, o - window : o].mean(axis=1, keepdims=True)
        actual = np.cumsum(history[:, o : o + horizon], axis=1)
        sse += ((actual - rate * taus) ** 2).sum(axis=0)
    (a, b), _ = optimize.nnls(np.column_stack([taus**2, taus]), sse)
    level, noise = a * horizon**2, b * horizon
    return float(level / (level + noise)) if level + noise > 0 else 0.0


def bias_factors(windows: pd.DataFrame, lookback_days: int = 56) -> pd.Series:
    """Causal level correction per (store, origin): sales / forecast over recent windows.

    ``windows`` has ``store_id``, ``origin``, ``horizon_days``, ``mean`` and ``actual`` (the
    realised sum over the window). At each origin, only windows that have fully ended count:
    origin' + horizon <= origin, and origin' >= origin - ``lookback_days``. Origins with no
    finished window get 1.0.
    """
    h = pd.to_timedelta(windows["horizon_days"].iloc[0], unit="D")
    look = pd.to_timedelta(lookback_days, unit="D")
    totals = windows.groupby(["store_id", "origin"])[["mean", "actual"]].sum()
    out = {}
    for store, g in totals.groupby(level="store_id"):
        g = g.droplevel("store_id")
        for origin in g.index:
            done = g[(g.index + h <= origin) & (g.index >= origin - look)]
            fc = done["mean"].sum()
            out[(store, origin)] = done["actual"].sum() / fc if fc > 0 else 1.0
    return pd.Series(out, name="bias_factor").rename_axis(["store_id", "origin"])
