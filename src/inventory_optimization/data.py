"""Build the network and store demand from public M5 data.

The network is one DC supplying the four California stores. For one department we build
a daily demand array shaped (items, stores, days). DC demand is the sum over stores, so
any correlation between stores is kept.

Days before an item's first recorded price at a store are treated as not on sale (NaN).
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

M5_URL = "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip"
M5_FILES = ("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv")
STORES = ("CA_1", "CA_2", "CA_3", "CA_4")
DEPT = "FOODS_3"
HOLDOUT_DAYS = 364
STATS_DAYS = 182  # demand statistics use the last 26 weeks of training

RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/network.npz")

COST_SHARE = 0.70  # unit cost as a share of selling price
DC_HOLDING_RATE = 0.20  # annual holding cost at the DC as a share of unit cost
STORE_HOLDING_MULTIPLIER = 1.5  # store holding cost relative to the DC


@dataclass(frozen=True)
class Network:
    """Daily demand and prices for one department across the stores of one DC."""

    items: np.ndarray  # (n_items,)
    stores: tuple[str, ...]
    dates: pd.DatetimeIndex  # (n_days,)
    demand: np.ndarray  # (n_items, n_stores, n_days), NaN before launch
    price: np.ndarray  # (n_items,), average selling price over the training period

    @property
    def n_train(self) -> int:
        return len(self.dates) - HOLDOUT_DAYS

    def dc_demand(self) -> np.ndarray:
        """DC demand per item and day: the sum over stores (NaN only if no store sells it)."""
        all_nan = np.isnan(self.demand).all(axis=1)
        total = np.nansum(self.demand, axis=1)
        return np.where(all_nan, np.nan, total)


def download_m5(raw_dir: Path = RAW_DIR, url: str = M5_URL) -> Path:
    """Download and extract the three M5 files we need. Skips files already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if all((raw_dir / f).exists() for f in M5_FILES):
        return raw_dir
    zip_path = raw_dir / "m5.zip"
    if not zip_path.exists():
        with urllib.request.urlopen(url) as resp, open(zip_path, "wb") as out:
            shutil.copyfileobj(resp, out)
    with zipfile.ZipFile(zip_path) as zf:
        for name in M5_FILES:
            zf.extract(name, raw_dir)
    zip_path.unlink()
    return raw_dir


def load_network(
    raw_dir: Path = RAW_DIR, stores: tuple[str, ...] = STORES, dept: str = DEPT
) -> Network:
    """Read M5 and return the demand array for ``dept`` at ``stores``."""
    cal = pd.read_csv(raw_dir / "calendar.csv", parse_dates=["date"])
    if "d" not in cal.columns:  # some mirrors drop the d_ column; rows are in day order
        cal["d"] = [f"d_{k}" for k in range(1, len(cal) + 1)]

    chunks = []
    for chunk in pd.read_csv(raw_dir / "sales_train_evaluation.csv", chunksize=2000):
        chunks.append(chunk[chunk["store_id"].isin(stores) & (chunk["dept_id"] == dept)])
    sales = pd.concat(chunks, ignore_index=True)
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    dates = pd.DatetimeIndex(cal.set_index("d").loc[day_cols, "date"])
    week_of_day = cal.set_index("d").loc[day_cols, "wm_yr_wk"].to_numpy()

    price_chunks = []
    for chunk in pd.read_csv(raw_dir / "sell_prices.csv", chunksize=500_000):
        keep = chunk["store_id"].isin(stores) & chunk["item_id"].str.startswith(dept + "_")
        price_chunks.append(chunk[keep])
    prices = pd.concat(price_chunks, ignore_index=True)
    first_week = prices.groupby(["item_id", "store_id"])["wm_yr_wk"].min()

    items = np.array(sorted(sales["item_id"].unique()))
    item_pos = {it: i for i, it in enumerate(items)}
    store_pos = {s: k for k, s in enumerate(stores)}
    demand = np.full((len(items), len(stores), len(day_cols)), np.nan)
    values = sales[day_cols].to_numpy(dtype=float)
    for row, (item, store) in enumerate(zip(sales["item_id"], sales["store_id"], strict=True)):
        launched = week_of_day >= first_week.get((item, store), np.inf)
        demand[item_pos[item], store_pos[store]] = np.where(launched, values[row], np.nan)

    n_train = len(day_cols) - HOLDOUT_DAYS
    train_weeks = set(week_of_day[:n_train])
    avg_price = prices[prices["wm_yr_wk"].isin(train_weeks)].groupby("item_id")["sell_price"].mean()
    all_price = prices.groupby("item_id")["sell_price"].mean()
    price = avg_price.reindex(items).fillna(all_price.reindex(items)).to_numpy()
    return Network(items=items, stores=tuple(stores), dates=dates, demand=demand, price=price)


def save_network(net: Network, path: Path = PROCESSED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        items=net.items,
        stores=np.array(net.stores),
        dates=net.dates.values,
        demand=net.demand,
        price=net.price,
    )


def read_network(path: Path = PROCESSED_PATH) -> Network:
    f = np.load(path, allow_pickle=False)
    return Network(
        items=f["items"],
        stores=tuple(str(s) for s in f["stores"]),
        dates=pd.DatetimeIndex(f["dates"]),
        demand=f["demand"],
        price=f["price"],
    )


@dataclass(frozen=True)
class DemandStats:
    """Mean and std of daily demand per item at the DC and at each store."""

    mu_store: np.ndarray  # (n_items, n_stores)
    sigma_store: np.ndarray  # (n_items, n_stores)
    mu_dc: np.ndarray  # (n_items,)
    sigma_dc: np.ndarray  # (n_items,)


def demand_stats(net: Network, window: int = STATS_DAYS, end: int | None = None) -> DemandStats:
    """Statistics over the ``window`` days before day index ``end`` (default: end of training).

    Only past days are used, so a policy set on day ``end`` never sees its own future.
    """
    end = net.n_train if end is None else end
    store = net.demand[:, :, end - window : end]
    dc = net.dc_demand()[:, end - window : end]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # items not on sale in the window
        return DemandStats(
            mu_store=np.nan_to_num(np.nanmean(store, axis=2)),
            sigma_store=np.nan_to_num(np.nanstd(store, axis=2)),
            mu_dc=np.nan_to_num(np.nanmean(dc, axis=1)),
            sigma_dc=np.nan_to_num(np.nanstd(dc, axis=1)),
        )


def holding_costs(
    price: np.ndarray,
    cost_share: float = COST_SHARE,
    dc_rate: float = DC_HOLDING_RATE,
    store_multiplier: float = STORE_HOLDING_MULTIPLIER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit cost, daily DC holding cost and daily store holding cost per item."""
    unit_cost = cost_share * price
    h_dc = dc_rate * unit_cost / 365
    return unit_cost, h_dc, store_multiplier * h_dc


def pooling_ratio(stats: DemandStats) -> np.ndarray:
    """sigma_DC / sum of store sigmas: 1 = no pooling benefit, 1/sqrt(n) = independent stores."""
    total = stats.sigma_store.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, stats.sigma_dc / total, np.nan)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download M5 and build the network demand.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_PATH)
    args = parser.parse_args()
    download_m5(args.raw_dir)
    net = load_network(args.raw_dir)
    save_network(net, args.out)
    stats = demand_stats(net)
    ratio = pooling_ratio(stats)
    print(f"{len(net.items)} items x {len(net.stores)} stores x {len(net.dates)} days")
    print(f"median sigma_DC / sum(sigma_store): {np.nanmedian(ratio):.3f}")


if __name__ == "__main__":
    main()
