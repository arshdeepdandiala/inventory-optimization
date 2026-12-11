"""Run the comparison and write results tables and charts.

Every policy is simulated on the same hold-out year with levels refreshed every 4 weeks from
trailing 26-week statistics, so policies differ only in where and how much safety stock they
hold.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_optimization.baseline import days_of_cover
from inventory_optimization.data import (
    COST_SHARE,
    DC_HOLDING_RATE,
    PROCESSED_PATH,
    STORE_HOLDING_MULTIPLIER,
    Network,
    demand_stats,
    holding_costs,
    read_network,
)
from inventory_optimization.meio import policy_for, solve_gsm
from inventory_optimization.policy import Policy, stack_over_time
from inventory_optimization.simulate import inventory_value, simulate

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("docs/figures")
DC_LEAD = 7
STORE_LEAD = 2
REFRESH_DAYS = 28
WARMUP_DAYS = 28
Z_GRID = (1.0, 1.3, 1.645, 2.0, 2.3, 2.6, 3.0)


@dataclass
class Lab:
    """Hold-out simulations for one set of network assumptions."""

    net: Network
    dc_lead: int = DC_LEAD
    store_lead: int = STORE_LEAD
    store_multiplier: float = STORE_HOLDING_MULTIPLIER

    def __post_init__(self) -> None:
        self.unit_cost, self.h_dc, self.h_store = holding_costs(
            self.net.price, COST_SHARE, DC_HOLDING_RATE, self.store_multiplier
        )
        self.demand = self.net.demand[:, :, self.net.n_train :]
        n_days = self.demand.shape[2]
        self.starts = list(range(0, n_days, REFRESH_DAYS))
        self.stats = [demand_stats(self.net, end=self.net.n_train + s) for s in self.starts]

    def _rolling(self, make) -> Policy:
        return stack_over_time([make(s) for s in self.stats], self.starts, self.demand.shape[2])

    def run(self, policy: Policy, name: str, setting: float) -> dict:
        r = simulate(self.demand, policy, self.dc_lead, self.store_lead, warmup=WARMUP_DAYS)
        dc, st = inventory_value(r, self.unit_cost, warmup=WARMUP_DAYS)
        h_dc_cost = float((self.h_dc[:, None] * r.dc_on_hand[:, WARMUP_DAYS:]).sum())
        h_st_cost = float((self.h_store[:, None, None] * r.store_on_hand[:, :, WARMUP_DAYS:]).sum())
        return {
            "policy": name,
            "setting": setting,
            "fill_rate": r.fill_rate,
            "dc_inventory": dc,
            "store_inventory": st,
            "total_inventory": dc + st,
            "holding_cost": h_dc_cost + h_st_cost,
            "share_items_central": float(np.mean(policy.service_time == 0)),
        }

    def baseline(self, dc_days: float = 7, store_days: float = 3) -> dict:
        pol = self._rolling(
            lambda s: days_of_cover(s, self.dc_lead, self.store_lead, dc_days, store_days)
        )
        return self.run(pol, "Days of cover", dc_days * 10 + store_days)

    def gsm(self, z: float) -> dict:
        pol = self._rolling(
            lambda s: solve_gsm(s, self.h_dc, self.h_store, self.dc_lead, self.store_lead, z)
        )
        return self.run(pol, "Guaranteed-service model", z)

    def fixed_service_time(self, s0: int, z: float, name: str) -> dict:
        def make(s):
            return policy_for(s, np.full(len(s.mu_dc), s0), self.dc_lead, self.store_lead, z)

        return self.run(self._rolling(make), name, z)


def curves(lab: Lab, z_grid: tuple[float, ...] = Z_GRID) -> pd.DataFrame:
    rows = []
    for z in z_grid:
        rows.append(lab.gsm(z))
        rows.append(lab.fixed_service_time(lab.dc_lead, z, "All safety stock at stores"))
    return pd.DataFrame(rows)


def rule_of_thumb_grid(lab: Lab) -> pd.DataFrame:
    """Other days-of-cover rules a planner might use, to show the rule family is dominated."""
    rows = []
    for dc_days in (3, 5, 7, 10):
        for store_days in (2, 3, 5):
            row = lab.baseline(dc_days, store_days)
            row["dc_days"], row["store_days"] = dc_days, store_days
            rows.append(row)
    return pd.DataFrame(rows)


def inventory_at_fill(curve: pd.DataFrame, fill: float, column: str = "total_inventory") -> float:
    """Interpolate ``column`` along a policy family's curve at the given fill rate."""
    c = curve.sort_values("fill_rate")
    return float(np.interp(fill, c["fill_rate"], c[column]))


def sensitivity(net: Network, base_fill: float | None = None) -> pd.DataFrame:
    """Where the stock goes, and what it saves, as the cost ratio and lead times change."""
    rows = []
    scenarios = [("store_multiplier", m, {"store_multiplier": m}) for m in (1.0, 1.25, 1.5, 2.0)]
    scenarios += [("dc_lead", t, {"dc_lead": t}) for t in (3, 14)]
    scenarios += [("store_lead", t, {"store_lead": t}) for t in (1, 4)]
    for param, value, kwargs in scenarios:
        lab = Lab(net, **kwargs)
        base = lab.baseline()
        gsm_curve = pd.DataFrame([lab.gsm(z) for z in Z_GRID])
        need = inventory_at_fill(gsm_curve, base["fill_rate"])
        rows.append(
            {
                "parameter": param,
                "value": value,
                "share_items_central": gsm_curve["share_items_central"].iloc[2],
                "baseline_fill": base["fill_rate"],
                "baseline_inventory": base["total_inventory"],
                "gsm_inventory_at_same_fill": need,
                "saving": 1 - need / base["total_inventory"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    from inventory_optimization.plots import plot_frontier, plot_split

    parser = argparse.ArgumentParser(description="Compare safety-stock placement policies.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    net = read_network(args.data)
    lab = Lab(net)
    base = lab.baseline()
    curve = curves(lab)
    rules = rule_of_thumb_grid(lab)
    curve.round(4).to_csv(args.results / "policy_curves.csv", index=False)
    rules.round(4).to_csv(args.results / "rule_of_thumb_grid.csv", index=False)

    gsm_curve = curve[curve["policy"] == "Guaranteed-service model"]
    stores_curve = curve[curve["policy"] == "All safety stock at stores"]
    rows = [{**base, "policy": "Days of cover (DC 7, stores 3)"}]
    for name, c in (
        ("All safety stock at stores", stores_curve),
        ("Guaranteed-service model", gsm_curve),
    ):
        row = {"policy": name}
        for col in ("dc_inventory", "store_inventory", "total_inventory", "holding_cost"):
            row[col] = inventory_at_fill(c, base["fill_rate"], col)
        rows.append(row)
    cols = ["policy", "dc_inventory", "store_inventory", "total_inventory", "holding_cost"]
    summary = pd.DataFrame(rows)[cols]
    summary["fill_rate"] = base["fill_rate"]
    summary["inventory_saving"] = 1 - summary["total_inventory"] / base["total_inventory"]
    summary["holding_cost_saving"] = 1 - summary["holding_cost"] / base["holding_cost"]
    summary.round(4).to_csv(args.results / "equal_fill_comparison.csv", index=False)

    sens = sensitivity(net)
    sens.round(4).to_csv(args.results / "sensitivity.csv", index=False)

    plot_frontier(curve, rules, base, args.figures / "frontier.png")
    plot_split(base, gsm_curve, args.figures / "where_stock_sits.png")

    print(pd.DataFrame([base]).round(4).to_string(index=False))
    print(summary.round(4).to_string(index=False))
    print(sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
