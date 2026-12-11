"""Does a policy built for X% fill deliver X% on the shelf? (v2 milestone M2)

Store CA_1, FOODS_3, the hold-out year. Every Monday the store orders up to S for the next
R + L = 7 + 3 days, with S set from the forecasting engine's 10-day quantiles:

- **normal**: normal demand with the contract's mean and normal-equivalent std (v1's habit);
- **fitted**: the family (normal, gamma or negative binomial) that best fits each row's
  quantiles (``demand.fit_quantiles``).

Each S is the smallest level whose expected fill rate reaches the target (``policy``).
The simulation replays recorded sales with lost sales (``simulate.simulate_periodic``), and
reports units fill by sales-velocity band against the target.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_optimization.data import (
    COST_SHARE,
    DC_HOLDING_RATE,
    PROCESSED_PATH,
    STORE_HOLDING_MULTIPLIER,
    read_network,
)
from inventory_optimization.demand import (
    CONTRACT_URL,
    DemandDist,
    fit_quantiles,
    horizon_days,
    read_contract,
)
from inventory_optimization.policy import order_up_to_for_fill
from inventory_optimization.service import fill_rate
from inventory_optimization.simulate import simulate_periodic

STORE = "CA_1"
REVIEW = 7
LEAD = 3
TARGETS = (0.90, 0.95, 0.98)
WARMUP_DAYS = 14
BANDS = (0.0, 0.5, 1.0, 3.0, np.inf)  # forecast units per day
BAND_LABELS = ("< 0.5/day", "0.5-1/day", "1-3/day", ">= 3/day")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("docs/figures")


def distributions(contract: pd.DataFrame) -> dict[str, DemandDist]:
    """The two demand models for every contract row."""
    normal = DemandDist.of("normal", contract["mean"], contract["std"] ** 2)
    fitted, _ = fit_quantiles(contract)
    return {"normal": normal, "fitted": fitted}


def level_matrix(
    contract: pd.DataFrame, levels: np.ndarray, items: np.ndarray, origins: pd.DatetimeIndex
) -> np.ndarray:
    """Levels shaped (items, origins). Items not yet on sale at an origin get S = 0."""
    s = pd.Series(levels, index=pd.MultiIndex.from_frame(contract[["item_id", "origin"]]))
    return s.unstack("origin").reindex(index=items, columns=origins).fillna(0.0).to_numpy()


def velocity_band(contract: pd.DataFrame, items: np.ndarray) -> np.ndarray:
    per_day = contract.groupby("item_id")["mean"].mean() / horizon_days(contract)
    return pd.cut(per_day.reindex(items).fillna(0), BANDS, labels=BAND_LABELS, right=False)


def run(contract: pd.DataFrame, network_path: Path = PROCESSED_PATH) -> pd.DataFrame:
    net = read_network(network_path)
    k = net.stores.index(STORE)
    origins = pd.DatetimeIndex(sorted(contract["origin"].unique()))
    first = net.dates.get_loc(origins[0]) + 1  # the day after the first review
    n_days = len(origins) * REVIEW
    demand = net.demand[:, k, first : first + n_days]
    unit_cost = COST_SHARE * net.price
    holding_rate = DC_HOLDING_RATE * STORE_HOLDING_MULTIPLIER
    band = np.asarray(velocity_band(contract, net.items))
    cycle_share = REVIEW / horizon_days(contract)
    if horizon_days(contract) != REVIEW + LEAD:
        raise ValueError("the contract horizon must equal R + L")

    rows = []
    for model, dist in distributions(contract).items():
        cycle_mean = dist.mean * cycle_share
        for target in TARGETS:
            s = order_up_to_for_fill(dist, cycle_mean, target)
            levels = level_matrix(contract, s, net.items, origins)
            # day 0 is the first origin (no demand counted), so review k falls on origin k
            res = simulate_periodic(np.pad(demand, ((0, 0), (1, 0))), levels, REVIEW, LEAD)
            sold, lost, on_hand = res.sold[:, 1:], res.lost[:, 1:], res.on_hand[:, 1:]
            inv_value = float((on_hand[:, WARMUP_DAYS:].mean(axis=1) * unit_cost).sum())
            for label in ("all", *BAND_LABELS):
                rows_mask = np.ones(len(band), bool) if label == "all" else band == label
                d_sum = (sold + lost)[rows_mask, WARMUP_DAYS:].sum()
                rows.append(
                    {
                        "model": model,
                        "target": target,
                        "band": label,
                        "items": int(rows_mask.sum()),
                        "fill": float(sold[rows_mask, WARMUP_DAYS:].sum() / d_sum),
                        "inventory_value": inv_value if label == "all" else np.nan,
                        "holding_cost": inv_value * holding_rate if label == "all" else np.nan,
                    }
                )
    out = pd.DataFrame(rows)
    out["gap_pts"] = 100 * (out["fill"] - out["target"])
    return out


def in_model_check(
    rates=(0.3, 2.0, 10.0), n_items: int = 300, weeks: int = 200, seed: int = 0
) -> pd.DataFrame:
    """Separate the formula from the forecast: Poisson demand whose distribution is known
    exactly, S from the same fill-rate formula, simulated with lost sales."""
    rng = np.random.default_rng(seed)
    rows = []
    for rate in rates:
        risk = DemandDist.of("negbin", (REVIEW + LEAD) * rate, (REVIEW + LEAD) * rate)
        demand = rng.poisson(rate, (n_items, weeks * REVIEW)).astype(float)
        for target in TARGETS:
            s = order_up_to_for_fill(risk, REVIEW * rate, target)
            levels = np.full((n_items, weeks), s[0])
            res = simulate_periodic(np.pad(demand, ((0, 0), (1, 0))), levels, REVIEW, LEAD)
            rows.append(
                {
                    "rate_per_day": rate,
                    "target": target,
                    "S": s[0],
                    "formula_fill": float(fill_rate(risk, s, REVIEW * rate)[0]),
                    "simulated_fill": res.fill_rate(start=WARMUP_DAYS + 1),
                }
            )
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame, path: Path) -> None:
    """Gap between simulated and target fill, in points, by velocity band."""
    import matplotlib.pyplot as plt

    ink, muted, grid = "#1f2328", "#6e7781", "#d0d7de"
    colors = {"normal": "#d4762c", "fitted": "#2f6fbd"}
    labels = ["all", *BAND_LABELS]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(12, 4.2), sharey=True)
    for ax, target in zip(axes, TARGETS, strict=True):
        ax.axhspan(-1, 1, color="#2e9e6a", alpha=0.12, lw=0)
        ax.axhline(0, color=ink, lw=1)
        for i, (model, color) in enumerate(colors.items()):
            g = results[(results["model"] == model) & (results["target"] == target)]
            gap = g.set_index("band").reindex(labels)["gap_pts"]
            ax.plot(
                x + (i - 0.5) * 0.18,
                gap,
                "o",
                ms=8,
                color=color,
                mec="white",
                mew=2,
                label=f"{model} demand",
            )
        ax.set_xticks(x, labels, fontsize=8, color=muted)
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"Built for {target:.0%} fill", color=ink)
    axes[0].set_ylabel("simulated minus target fill (points)", color=ink)
    axes[0].text(
        len(labels) - 0.6, 0.75, "±1 pt goal", ha="right", va="top", color=muted, fontsize=8
    )
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("CA_1 hold-out year, recorded sales: simulated vs target fill", color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contract", default=CONTRACT_URL, help="path or URL of quantiles.csv.gz")
    parser.add_argument("--network", type=Path, default=PROCESSED_PATH)
    args = parser.parse_args()
    contract = read_contract(args.contract, stores=(STORE,))
    results = run(contract, args.network)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "calibration.csv", index=False, float_format="%.4f")
    plot(results, FIGURES_DIR / "calibration.png")
    check = in_model_check()
    check.to_csv(RESULTS_DIR / "calibration_in_model.csv", index=False, float_format="%.4f")
    print(check.round(4).to_string(index=False))
    with pd.option_context("display.width", 140):
        print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
