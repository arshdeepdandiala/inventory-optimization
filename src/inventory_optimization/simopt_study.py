"""Does simulation optimisation close the calibration gap on CA_1? (v2, milestone M4)

Same store, policy and simulator as the M2 calibration (``calibration``): weekly (R, S),
R = 7, L = 3, lost sales, S from the engine's 10-day quantiles (normal demand, which tied the
fitted families in M2). The hold-out year is split in two: tuning uses only the first 26
reviews, and every policy is scored on the last 25.

Policies compared, per fill target:
- **formula**: the M2 level, multiplier 1;
- **in-model simopt**: one multiplier per item, tuned on demand drawn from the item's own
  forecast distribution (``simopt.in_model_fill``). No history is used;
- **backtest simopt**: one multiplier per item, tuned by replaying the item's real sales over
  the tuning half. Items that sold under 20 units there keep their in-model multiplier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_optimization.calibration import (
    BAND_LABELS,
    LEAD,
    REVIEW,
    STORE,
    TARGETS,
    level_matrix,
    velocity_band,
)
from inventory_optimization.data import COST_SHARE, PROCESSED_PATH, read_network
from inventory_optimization.demand import CONTRACT_URL, DemandDist, horizon_days, read_contract
from inventory_optimization.policy import order_up_to_for_fill
from inventory_optimization.simopt import (
    MULTIPLIERS,
    in_model_fill,
    levels_for,
    tune_multipliers,
)
from inventory_optimization.simulate import simulate_periodic

TUNE_REVIEWS = 26
MIN_TUNE_UNITS = 20
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("docs/figures")


def item_representative(contract: pd.DataFrame, items: np.ndarray) -> DemandDist:
    """One stationary distribution per item: median mean and variance over the tuning reviews."""
    first = sorted(contract["origin"].unique())[:TUNE_REVIEWS]
    g = contract[contract["origin"].isin(first)].groupby("item_id")
    mean = g["mean"].median().reindex(items).fillna(0.0).to_numpy()
    var = (g["std"].median() ** 2).reindex(items).fillna(0.0).to_numpy()
    return DemandDist.of("normal", mean, var)


def run(contract: pd.DataFrame, network_path: Path = PROCESSED_PATH) -> pd.DataFrame:
    net = read_network(network_path)
    k = net.stores.index(STORE)
    items = net.items
    origins = pd.DatetimeIndex(sorted(contract["origin"].unique()))
    h = horizon_days(contract)
    first = net.dates.get_loc(origins[0]) + 1
    n_days = len(origins) * REVIEW
    demand = np.pad(np.nan_to_num(net.demand[:, k, first : first + n_days]), ((0, 0), (1, 0)))
    unit_cost = COST_SHARE * net.price
    band = np.asarray(velocity_band(contract, items))
    split = TUNE_REVIEWS * REVIEW + 1  # first simulated day of the test half
    tune_days = slice(2 * REVIEW + 1, split)  # skip a 2-week warm-up

    rows_dist = DemandDist.of("normal", contract["mean"], contract["std"] ** 2)
    rep = item_representative(contract, items)
    tune_units = demand[:, tune_days].sum(axis=1)

    def simulate(target: float, multiplier: np.ndarray | float):
        formula = order_up_to_for_fill(rows_dist, rows_dist.mean * REVIEW / h, target)
        m = pd.Series(multiplier, index=items) if np.ndim(multiplier) else multiplier
        m_rows = m.reindex(contract["item_id"]).to_numpy() if np.ndim(multiplier) else m
        s = levels_for(rows_dist.mean, formula, m_rows)
        return simulate_periodic(demand, level_matrix(contract, s, items, origins), REVIEW, LEAD)

    def fill(res, rows, days) -> np.ndarray:
        sold = res.sold[rows, days].sum(axis=-1)
        total = sold + res.lost[rows, days].sum(axis=-1)
        return np.where(total > 0, sold / np.where(total > 0, total, 1), 1.0)

    out = []
    for target in TARGETS:
        rep_formula = order_up_to_for_fill(rep, rep.mean * REVIEW / h, target)
        m_model = tune_multipliers(
            lambda m, f=rep_formula: in_model_fill(rep, f, m, REVIEW, LEAD, h), target
        )
        tuned = {m: fill(simulate(target, m), slice(None), tune_days) for m in MULTIPLIERS}
        m_back = tune_multipliers(lambda m, t=tuned: t[m], target)
        m_back = np.where(tune_units >= MIN_TUNE_UNITS, m_back, m_model)
        for policy, mult in (
            ("formula", 1.0),
            ("in-model simopt", m_model),
            ("backtest simopt", m_back),
        ):
            res = simulate(target, mult)
            test = slice(split, None)
            inv = float((res.on_hand[:, test].mean(axis=1) * unit_cost).sum())
            for label in ("all", *BAND_LABELS):
                mask = np.ones(len(items), bool) if label == "all" else band == label
                sold = res.sold[mask, test].sum()
                total = sold + res.lost[mask, test].sum()
                out.append(
                    {
                        "target": target,
                        "policy": policy,
                        "band": label,
                        "fill": float(sold / total),
                        "inventory_value": inv if label == "all" else np.nan,
                        "median_multiplier": float(np.median(np.atleast_1d(mult)[mask]))
                        if np.ndim(mult)
                        else 1.0,
                    }
                )
    df = pd.DataFrame(out)
    df["gap_pts"] = 100 * (df["fill"] - df["target"])
    return df


def plot(results: pd.DataFrame, path: Path) -> None:
    """Gap to target by policy and band, one panel per target."""
    import matplotlib.pyplot as plt

    ink, muted, grid = "#1f2328", "#6e7781", "#d0d7de"
    colors = {"formula": "#6e7781", "in-model simopt": "#2f6fbd", "backtest simopt": "#d4762c"}
    labels = ["all", *BAND_LABELS]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(12, 4.2), sharey=True)
    for ax, target in zip(axes, TARGETS, strict=True):
        ax.axhspan(-1, 1, color="#2e9e6a", alpha=0.12, lw=0)
        ax.axhline(0, color=ink, lw=1)
        for i, (policy, color) in enumerate(colors.items()):
            g = results[(results["policy"] == policy) & (results["target"] == target)]
            gap = g.set_index("band").reindex(labels)["gap_pts"]
            ax.plot(
                x + (i - 1) * 0.2, gap, "o", ms=8, color=color, mec="white", mew=2, label=policy
            )
        ax.set_xticks(x, labels, fontsize=8, color=muted)
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"Target {target:.0%}", color=ink)
    axes[0].set_ylabel("simulated minus target fill (points)", color=ink)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("CA_1, test half of the hold-out year", color=ink, x=0.99, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contract", default=CONTRACT_URL, help="path or URL of quantiles.csv.gz")
    parser.add_argument("--network", type=Path, default=PROCESSED_PATH)
    args = parser.parse_args()
    results = run(read_contract(args.contract, stores=(STORE,)), args.network)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "simopt.csv", index=False, float_format="%.4f")
    plot(results, FIGURES_DIR / "simopt.png")
    with pd.option_context("display.width", 160):
        print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
