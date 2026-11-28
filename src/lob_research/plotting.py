"""Static figures for the README (PNG, light background)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150,
})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(calib: list[dict], path: Path) -> None:
    x = [c["mean_imbalance"] for c in calib]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=0.8, linestyle="--", label="P(up) = imbalance")
    ax.axhline(0.5, color=GRID, linewidth=1)
    ax.plot(x, [c["p_up_test"] for c in calib], color=SERIES[0], linewidth=1.8, marker="o", markersize=5,
            label="observed, test half")
    ax.set_xlabel("queue imbalance  qb / (qb + qa)")
    ax.set_ylabel("share of next mid moves that are up")
    ax.set_title("Q1: imbalance vs next mid move (1-tick spread)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, path)


def plot_markouts(q3: dict, horizons: list[int], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for color, (name, row) in zip(SERIES, q3["by_own_side_share"].items()):
        ax.plot(horizons, [row[f"markout_{h:g}s_bp"] for h in horizons], color=color, linewidth=1.8, marker="o",
                markersize=5, label=f"own-side share {name}")
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.axhline(q3["maker_fee_bp"], color=TEXT, linewidth=1, linestyle="--")
    ax.annotate(f"needed to cover the {q3['maker_fee_bp']:g} bp maker fee",
                (horizons[0], q3["maker_fee_bp"]), xytext=(0, -12), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(horizons, [f"{h:g} s" for h in horizons])
    ax.set_xlabel("time after the fill")
    ax.set_ylabel("maker markout (bp, before fees)")
    ax.set_title("Q3: markouts of fills at the best price, by own-side queue share")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    _save(fig, path)


def plot_impact(buckets: list[dict], path: Path) -> None:
    x = np.array([b["size_btc_mean"] for b in buckets])
    y = np.array([b["impact_bp_mean"] for b in buckets])
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.loglog(x[y > 0], y[y > 0], color=SERIES[0], linewidth=1.8, marker="o", markersize=5)
    ax.set_xlabel("market order size (BTC, decile mean)")
    ax.set_ylabel("mid move 0.1 s later (bp)")
    ax.set_title("Q4: impact of single market orders")
    _save(fig, path)
