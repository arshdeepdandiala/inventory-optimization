"""v2 guaranteed-service model on the DC + four stores, fed by the engine's quantiles (M3).

Same network, costs, lead times and simulator as v1 (``analysis.Lab``): one DC (T0 = 7 days)
supplying CA_1..CA_4 (T_k = 2 days), daily base-stock, lost sales at the shelf. What changes:

- demand comes from the engine's 10-day quantiles, refreshed weekly, as a normal or a fitted
  distribution (``demand.fit_quantiles``);
- stores get a fill-rate target and the DC a cycle service level, two separate levers swept
  on a grid (v1 tied both to one z); buffers are quantiles of the demand distribution
  (``meio.solve_gsm_dist``);
- DC demand: the engine's CA total gives the shape (coefficient of variation, so pooling is
  kept), but its mean is rescaled to the sum of the store forecasts. The stores order what
  their own forecasts say, and those include demand lost on empty shelves, which the total
  barely sees (engine docs/quantiles.md).

Every policy is simulated on the same hold-out year as v1, under recorded sales and with short
stock-outs filled (``views``). Two ablations record fixes that were tried and did not help: a
causal sales/forecast level correction, and a measured level-error share in the horizon
scaling. Reproduce with ``python -m inventory_optimization.network_study`` (needs the
``engine`` extra for the second view).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_optimization.analysis import Z_GRID, Lab, inventory_at_fill
from inventory_optimization.data import PROCESSED_PATH, read_network
from inventory_optimization.demand import (
    CONTRACT_URL,
    DC_STORE,
    QUANTILE_COLUMNS,
    DemandDist,
    bias_factors,
    fit_quantiles,
    horizon_days,
    horizon_level_share,
    read_contract,
    rescaled_mean,
)
from inventory_optimization.meio import solve_gsm_dist
from inventory_optimization.policy import Policy
from inventory_optimization.views import short_stockouts_filled

STORE_TARGETS = (0.85, 0.90, 0.95, 0.98)
DC_CSLS = (0.90, 0.95, 0.99, 0.999)
ABLATION_CSL = 0.99
ABLATION_TARGETS = (0.90, 0.95, 0.98)
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("docs/figures")


def grid_dists(contract: pd.DataFrame, items: np.ndarray, origins: pd.DatetimeIndex, models):
    """For each model and series, a DemandDist over the (item, origin) grid, row-major.

    Items with no contract row at an origin (not yet on sale) get zero demand.
    """
    full = pd.MultiIndex.from_product([items, origins], names=["item_id", "origin"])
    out = {}
    for store, g in contract.groupby("store_id"):
        g = g.set_index(["item_id", "origin"]).reindex(full)
        present = g["mean"].notna().to_numpy()
        mean = g["mean"].fillna(0.0).to_numpy()
        for model in models:
            if model == "normal":
                fam = np.full(len(g), "normal", dtype=object)
                var = g["std"].fillna(0.0).to_numpy() ** 2
            else:
                fitted, _ = fit_quantiles(g[present].reset_index())
                fam = np.full(len(g), "normal", dtype=object)
                var = np.zeros(len(g))
                fam[present], var[present] = fitted.family, fitted.var
            out[(model, store)] = DemandDist.of(fam, mean, var)
    return out


def daily_policy(policy: Policy, n_items: int, n_origins: int, n_days: int) -> Policy:
    """Weekly policies on the (item, origin) grid -> per-day levels for the simulator.

    Day 0 of the hold-out is the first origin, so day d uses origin (d - 1) // 7, clipped.
    """
    week = np.clip((np.arange(n_days) - 1) // 7, 0, n_origins - 1)

    def per_day(x: np.ndarray) -> np.ndarray:
        x = x.reshape(n_items, n_origins, *x.shape[1:])
        return np.moveaxis(x[:, week], 1, -1)

    def average(x: np.ndarray) -> np.ndarray:
        return x.reshape(n_items, n_origins, *x.shape[1:])[:, week].mean(axis=1)

    return Policy(
        service_time=policy.service_time.reshape(n_items, n_origins)[:, -1],
        base_dc=per_day(policy.base_dc),
        base_store=per_day(policy.base_store),
        ss_dc=average(policy.ss_dc),
        ss_store=average(policy.ss_store),
    )


def with_actuals(contract: pd.DataFrame, net) -> pd.DataFrame:
    """Add each window's realised sales (sum of the ``horizon`` days after the origin)."""
    h = horizon_days(contract)
    series = {s: net.demand[:, k, :] for k, s in enumerate(net.stores)}
    series[DC_STORE] = np.nansum(net.demand, axis=1)
    parts = []
    for store, values in series.items():
        frame = pd.DataFrame(np.nan_to_num(values), index=net.items, columns=net.dates)
        ahead = frame.T.rolling(h).sum().shift(-h).T  # days origin+1 .. origin+h
        s = ahead.stack().rename("actual")
        s.index.names = ["item_id", "origin"]
        parts.append(s.to_frame().assign(store_id=store).reset_index())
    actual = pd.concat(parts).set_index(["store_id", "item_id", "origin"])["actual"]
    return contract.join(actual, on=["store_id", "item_id", "origin"])


def level_corrected(contract: pd.DataFrame, net) -> pd.DataFrame:
    """Scale each store's forecasts by its causal sales/forecast ratio (``bias_factors``)."""
    factors = bias_factors(with_actuals(contract, net).dropna(subset=["actual"]))
    f = contract.join(factors, on=["store_id", "origin"])["bias_factor"].fillna(1.0)
    out = contract.copy()
    for col in ("mean", "std", *QUANTILE_COLUMNS):
        out[col] = out[col] * f
    return out


def store_level_share(net) -> float:
    """Level-error share of 10-day error variance, last training year, four stores pooled."""
    hist = net.demand[:, :, net.n_train - 364 : net.n_train]
    rows = hist.transpose(1, 0, 2).reshape(-1, hist.shape[2])
    return horizon_level_share(rows[~np.isnan(rows).any(axis=1)])


@dataclass(frozen=True)
class Variant:
    name: str
    model: str  # "normal" or "fitted"
    dc_csl: float
    store_fill: float
    level_corrected: bool = False
    level_share: float = 0.0


def variants(models, level_share: float) -> list[Variant]:
    """The main grid, plus two ablations: the fixes tried for v2's first loss to v1."""
    # The full grid uses normal demand. Fitted families are slow to solve and did not beat the
    # normal in M2, so they get one DC level.
    out = [Variant("v2", "normal", csl, fill) for csl in DC_CSLS for fill in STORE_TARGETS]
    if "fitted" in models:
        out += [Variant("v2", "fitted", ABLATION_CSL, fill) for fill in STORE_TARGETS]
    for fill in ABLATION_TARGETS:
        out.append(Variant("v2 + level corrected", "normal", ABLATION_CSL, fill, True))
        out.append(
            Variant("v2 + level-error scaling", "normal", ABLATION_CSL, fill, False, level_share)
        )
    return out


def run(
    contract: pd.DataFrame,
    models=("normal", "fitted"),
    network: Path = PROCESSED_PATH,
    views: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate today's rule, the v1 curve and every v2 variant, under each demand view.

    ``views`` maps a name to full-history demand shaped like ``net.demand``; the default is
    recorded sales only. Policies are planned the same way in every view (v1 from sales
    history, v2 from the engine); only the demand they are tested against changes.
    """
    net = read_network(network)
    lab = Lab(net)
    stores = list(net.stores)
    origins = pd.DatetimeIndex(sorted(contract["origin"].unique()))
    n_items, n_origins, n_days = len(net.items), len(origins), lab.demand.shape[2]
    if net.dates[net.n_train] != origins[0]:
        raise ValueError("the contract's first origin must be the first hold-out day")
    h = horizon_days(contract)
    dists = {
        False: grid_dists(contract, net.items, origins, models),
        True: grid_dists(level_corrected(contract, net), net.items, origins, ("normal",)),
    }
    h_dc = np.repeat(lab.h_dc, n_origins)
    h_store = np.repeat(lab.h_store, n_origins)[:, None].repeat(len(stores), axis=1)

    policies = {}
    for v in variants(models, store_level_share(net)):
        d = dists[v.level_corrected]
        store_d = [d[(v.model, s)] for s in stores]
        dc = rescaled_mean(d[(v.model, DC_STORE)], sum(x.mean for x in store_d))
        weekly, _ = solve_gsm_dist(
            store_d,
            dc,
            h,
            h_dc,
            h_store,
            lab.dc_lead,
            lab.store_lead,
            v.store_fill,
            v.dc_csl,
            v.level_share,
        )
        policies[v] = (weekly, daily_policy(weekly, n_items, n_origins, n_days))

    rows, curves = [], []
    for view, demand in (views or {"sales": net.demand}).items():
        lab.demand = demand[:, :, net.n_train :]
        v1 = pd.DataFrame([lab.gsm(z) for z in Z_GRID]).rename(columns={"setting": "z"})
        curves.append(v1.assign(view=view))
        rows.append(lab.baseline() | {"view": view, "variant": "today's rule"})
        for v, (weekly, pol) in policies.items():
            row = lab.run(pol, "v2 guaranteed-service", v.store_fill)
            row |= {
                "view": view,
                "variant": v.name,
                "model": v.model,
                "dc_csl": v.dc_csl,
                "store_fill_target": v.store_fill,
                "level_share": v.level_share,
            }
            row["share_weeks_central"] = float(np.mean(weekly.service_time == 0))
            inside = v1["fill_rate"].min() <= row["fill_rate"] <= v1["fill_rate"].max()
            row["v1_inventory_at_same_fill"] = (
                inventory_at_fill(v1, row["fill_rate"]) if inside else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def frontier(points: pd.DataFrame) -> pd.DataFrame:
    """Policies that no other policy beats on both fill and inventory."""
    p = points.sort_values(["fill_rate", "total_inventory"], ascending=[False, True])
    keep = p["total_inventory"] < p["total_inventory"].cummin().shift(fill_value=np.inf)
    return p[keep].sort_values("fill_rate")


def summary(results: pd.DataFrame, v1: pd.DataFrame, fills=(0.95, 0.955, 0.96)) -> pd.DataFrame:
    """v2's frontier against the v1 curve at a few fill rates, on inventory $ and holding cost.

    Each measure gets its own frontier (the cheapest v2 policies on that measure).
    """
    rows = []
    for view, g in results.groupby("view"):
        curve = v1[v1["view"] == view]
        v2 = g[g["variant"] == "v2"]
        for measure in ("total_inventory", "holding_cost"):
            front = frontier(v2.assign(total_inventory=v2[measure]))
            for fill in fills:
                inside = front["fill_rate"].min() <= fill <= front["fill_rate"].max()
                new = inventory_at_fill(front, fill, measure) if inside else np.nan
                old = inventory_at_fill(curve, fill, measure)
                rows.append(
                    {
                        "view": view,
                        "measure": measure,
                        "fill": fill,
                        "v1": old,
                        "v2": new,
                        "v2_vs_v1": new / old - 1,
                    }
                )
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame, v1: pd.DataFrame, path: Path, view: str = "sales") -> None:
    import matplotlib.pyplot as plt

    ink, muted, grid = "#1f2328", "#6e7781", "#d0d7de"
    c_v1, c_v2, c_rule = "#6e7781", "#2f6fbd", "#d4762c"
    g = results[results["view"] == view]
    rule = g[g["variant"] == "today's rule"].iloc[0]
    v2 = g[g["variant"] == "v2"]
    curve = v1[v1["view"] == view].sort_values("fill_rate")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, measure, label in zip(
        axes,
        ("total_inventory", "holding_cost"),
        ("Average inventory ($K)", "Holding cost ($K/yr)"),
        strict=True,
    ):
        front = frontier(v2.assign(total_inventory=v2[measure]))
        ax.plot(
            100 * v2["fill_rate"],
            v2[measure] / 1e3,
            "o",
            ms=5,
            color=c_v2,
            alpha=0.25,
            mec="none",
            label="v2 policies (DC level x store target)",
        )
        ax.plot(
            100 * front["fill_rate"],
            front[measure] / 1e3,
            "-o",
            lw=2,
            ms=6,
            color=c_v2,
            mec="white",
            mew=1.5,
            label="v2 frontier",
        )
        ax.plot(
            100 * curve["fill_rate"],
            curve[measure] / 1e3,
            "-o",
            lw=2,
            ms=6,
            color=c_v1,
            mec="white",
            mew=1.5,
            label="v1 (normal, history, one z)",
        )
        ax.plot(
            100 * rule["fill_rate"],
            rule[measure] / 1e3,
            "D",
            ms=8,
            color=c_rule,
            mec="white",
            mew=1.5,
            label="today's rule",
        )
        ax.set_xlabel("simulated store fill rate (%)", color=ink)
        ax.set_title(label, color=ink)
        ax.grid(color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=muted)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("DC + 4 stores, hold-out year, recorded sales", color=ink, x=0.99, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contract", default=CONTRACT_URL, help="path or URL of quantiles.csv.gz")
    parser.add_argument("--network", type=Path, default=PROCESSED_PATH)
    parser.add_argument(
        "--sensitivity", action="store_true", help="run only the cost and lead-time sensitivity"
    )
    args = parser.parse_args()
    if args.sensitivity:
        table = sensitivity(read_contract(args.contract), args.network)
        RESULTS_DIR.mkdir(exist_ok=True)
        table.to_csv(RESULTS_DIR / "meio_v2_sensitivity.csv", index=False, float_format="%.4f")
        with pd.option_context("display.width", 200):
            print(table.round(3).to_string(index=False))
        return
    net = read_network(args.network)
    views = {"sales": net.demand, "short stock-outs filled": short_stockouts_filled(net)}
    results, v1 = run(read_contract(args.contract), network=args.network, views=views)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "meio_v2.csv", index=False, float_format="%.4f")
    v1.to_csv(RESULTS_DIR / "meio_v1_curve.csv", index=False, float_format="%.4f")
    plot(results, v1, FIGURES_DIR / "meio_v2_frontier.png")
    table = summary(results, v1)
    table.to_csv(RESULTS_DIR / "meio_v2_summary.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 160):
        print(table.round(4).to_string(index=False))


SENSITIVITY = (
    ("base", {}),
    ("store holding = DC", {"store_multiplier": 1.0}),
    ("store holding = 2x DC", {"store_multiplier": 2.0}),
    ("DC lead 3 days", {"dc_lead": 3}),
    ("DC lead 14 days", {"dc_lead": 14}),
    ("store lead 1 day", {"store_lead": 1}),
    ("store lead 4 days", {"store_lead": 4}),
)
SENSITIVITY_CSLS = (0.99, 0.999)
SENSITIVITY_TARGETS = (0.80, 0.85, 0.90, 0.95)
COMPARE_FILL = 0.95


def sensitivity(contract: pd.DataFrame, network: Path = PROCESSED_PATH) -> pd.DataFrame:
    """v2 frontier vs v1 at 95% fill, recorded sales, as costs and lead times change.

    Normal demand, DC level in ``SENSITIVITY_CSLS``, store target in ``SENSITIVITY_TARGETS``.
    """
    net = read_network(network)
    origins = pd.DatetimeIndex(sorted(contract["origin"].unique()))
    h = horizon_days(contract)
    dists = grid_dists(contract, net.items, origins, ("normal",))
    stores = list(net.stores)
    store_d = [dists[("normal", s)] for s in stores]
    dc = rescaled_mean(dists[("normal", DC_STORE)], sum(x.mean for x in store_d))
    rows = []
    for name, kwargs in SENSITIVITY:
        lab = Lab(net, **kwargs)
        n_items, n_origins, n_days = len(net.items), len(origins), lab.demand.shape[2]
        h_dc = np.repeat(lab.h_dc, n_origins)
        h_store = np.repeat(lab.h_store, n_origins)[:, None].repeat(len(stores), axis=1)
        rule = lab.baseline()
        v1 = pd.DataFrame([lab.gsm(z) for z in Z_GRID])
        v2 = []
        for csl in SENSITIVITY_CSLS:
            for fill in SENSITIVITY_TARGETS:
                weekly, _ = solve_gsm_dist(
                    store_d, dc, h, h_dc, h_store, lab.dc_lead, lab.store_lead, fill, csl
                )
                v2.append(lab.run(daily_policy(weekly, n_items, n_origins, n_days), "v2", fill))
        v2 = pd.DataFrame(v2)
        row = {
            "scenario": name,
            "rule_fill": rule["fill_rate"],
            "rule_inventory": rule["total_inventory"],
            "rule_holding": rule["holding_cost"],
        }
        for measure in ("total_inventory", "holding_cost"):
            front = frontier(v2.assign(total_inventory=v2[measure]))
            ok = front["fill_rate"].min() <= COMPARE_FILL <= front["fill_rate"].max()
            ok_v1 = v1["fill_rate"].min() <= COMPARE_FILL <= v1["fill_rate"].max()
            new = inventory_at_fill(front, COMPARE_FILL, measure) if ok else np.nan
            old = inventory_at_fill(v1, COMPARE_FILL, measure) if ok_v1 else np.nan
            row[f"v1_{measure}"], row[f"v2_{measure}"] = old, new
            row[f"v2_vs_v1_{measure}"] = new / old - 1
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
