"""Charts for the README. Static PNGs, light background, direct labels instead of legends."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"  # guaranteed-service model (categorical slot 1)
ORANGE = "#f47230"  # all stock at stores (categorical slot 2)
GREY = "#b8b8b8"  # other rules of thumb
INK = "#191919"
QUIET = "#666666"
GRID = "#e6e6e6"


def _style(ax: plt.Axes, grid_axis: str = "both") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=QUIET, labelsize=10, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_frontier(curve: pd.DataFrame, rules: pd.DataFrame, base: dict, path: Path) -> None:
    """Holding cost vs store fill rate for each policy family (the model's objective)."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    ax.scatter(rules["fill_rate"] * 100, rules["holding_cost"] / 1e3, s=28, color=GREY, zorder=2)
    r = rules.sort_values("holding_cost").iloc[-1]
    ax.text(
        r.fill_rate * 100 + 0.15,
        r.holding_cost / 1e3,
        "Other days-of-cover\nrules (DC 3-10, stores 2-5)",
        fontsize=9,
        color=QUIET,
        va="center",
    )
    styles = {
        "Guaranteed-service model": (BLUE, "Guaranteed-service\nmodel"),
        "All safety stock at stores": (ORANGE, "All safety stock\nat the stores"),
    }
    for i, (name, (color, label)) in enumerate(styles.items()):
        g = curve[curve["policy"] == name].sort_values("fill_rate")
        x, y = g["fill_rate"] * 100, g["holding_cost"] / 1e3
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, zorder=3)
        # Model label sits under the line, store-only label at its right end, so they never touch.
        if i == 0:
            ax.text(x.iloc[-2], y.iloc[-2] - 2.2, label, fontsize=9, color=INK, va="top", ha="left")
        else:
            ax.text(x.iloc[-1] + 0.15, y.iloc[-1], label, fontsize=9, color=INK, va="center")
    bx, by = base["fill_rate"] * 100, base["holding_cost"] / 1e3
    ax.scatter([bx], [by], s=70, color=INK, zorder=4)
    ax.annotate(
        "Today's rule\n(DC 7 days, stores 3 days)",
        (bx, by),
        xytext=(bx - 7, by + 9),
        fontsize=9,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": QUIET, "linewidth": 0.8},
    )
    _style(ax)
    ax.set_xlabel("Store fill rate on the hold-out year, %", color=QUIET, fontsize=10)
    ax.set_ylabel("Holding cost over the year, $ thousands", color=QUIET, fontsize=10)
    xmax = max(curve["fill_rate"].max(), rules["fill_rate"].max()) * 100
    ax.set_xlim(curve["fill_rate"].min() * 100 - 0.5, xmax + 3.2)
    ax.set_ylim(0, max(curve["holding_cost"].max(), rules["holding_cost"].max()) / 1e3 * 1.1)
    ax.set_title(
        "The model buys each fill rate for less holding cost than any rule of thumb",
        loc="left",
        fontsize=12,
        color=INK,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_split(base: dict, gsm_curve: pd.DataFrame, path: Path) -> None:
    """Where the stock sits: DC vs stores, today vs the model at the same fill rate."""
    g = gsm_curve.sort_values("fill_rate")
    fill = base["fill_rate"]
    gsm_dc = float(np.interp(fill, g["fill_rate"], g["dc_inventory"]))
    gsm_st = float(np.interp(fill, g["fill_rate"], g["store_inventory"]))
    labels = ["Today's rule", "Guaranteed-service\nmodel"]
    dc = np.array([base["dc_inventory"], gsm_dc]) / 1e3
    st = np.array([base["store_inventory"], gsm_st]) / 1e3
    fig, ax = plt.subplots(figsize=(8, 2.6), dpi=200)
    ax.barh(labels, dc, color=BLUE, height=0.5)
    ax.barh(labels, st, left=dc + 0.6, color=ORANGE, height=0.5)
    for y in range(2):
        ax.text(
            dc[y] / 2, y, f"DC ${dc[y]:,.0f}k", ha="center", va="center", color="white", fontsize=9
        )
        ax.text(
            dc[y] + 0.6 + st[y] / 2,
            y,
            f"Stores ${st[y]:,.0f}k",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
        )
        ax.text(
            dc[y] + st[y] + 2, y, f"${dc[y] + st[y]:,.0f}k", va="center", color=INK, fontsize=10
        )
    _style(ax, "x")
    ax.invert_yaxis()
    ax.set_xlim(0, (dc + st).max() * 1.15)
    ax.set_xlabel(f"Average inventory, $ thousands, at {fill:.1%} store fill rate", color=QUIET)
    ax.tick_params(axis="y", labelsize=10, labelcolor=INK)
    ax.set_title(
        "Today's rule parks most of the buffer at the DC; the model needs far less there",
        loc="left",
        fontsize=11,
        color=INK,
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
