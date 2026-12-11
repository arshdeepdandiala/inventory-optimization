"""Read the forecasting engine's demand contract.

The engine (repo ``demand-forecast-replenishment``) writes ``forecasts/quantiles.csv.gz``: one row
per item, store and weekly forecast origin, with quantiles of demand over the next ``horizon_days``
days.
This module reads that file and checks it, so every later module can trust its input.

Store ``CA`` is the sum of the four California stores and stands in for the DC.

Book: Vandeput, *Inventory Optimization: Models and Simulations* (IOMS) ch. 4.3 and 9.
Distribution fitting and τ-scaling are added in milestone M2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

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
