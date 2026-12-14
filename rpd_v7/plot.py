"""Generate the figure from compact V7 report tables."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

COLORS = {
    "metric_bo": "#12345a",
    "inverse": "#ce4c17",
    "placebo": "#9d8bb3",
    "gradient": "#778895",
    "gated": "#078174",
}
LABELS = {
    "metric_bo": "Metric BO",
    "inverse": "Hero inversion",
    "placebo": "Nonhero",
    "gradient": "Gradient",
    "gated": "Gated",
}


def plot(folder):
    curves = pd.read_csv(folder / "trajectories.csv").pivot(
        index="split", columns="arm", values="selected"
    )
    transfer = pd.read_csv(folder / "transfer.csv").set_index("arm")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    fig.subplots_adjust(left=0.077, right=0.965, top=0.75, bottom=0.22, wspace=0.31)
    fig.text(
        0.077,
        0.905,
        "RPD V7    /    From one device to a wafer",
        weight="bold",
        fontsize=19,
        color="#15324a",
    )
    fig.text(
        0.077,
        0.838,
        "32 paired seeds   •   8 scenarios   •   4 wafers per split   •   synthetic performance",
        color="#506479",
        fontsize=11,
    )
    left.axvspan(1, 10, color="#eef3f8")
    for arm in ("placebo", "gradient", "gated", "metric_bo", "inverse"):
        left.plot(
            curves.index,
            curves[arm],
            label=LABELS[arm],
            color=COLORS[arm],
            lw=2 if arm in ("inverse", "metric_bo") else 1.4,
        )
    left.set(
        xlim=(0, 50), xlabel="Optimization split", ylabel="Confirmed mean wafer median"
    )
    left.legend(ncol=2, frameon=False, fontsize=9, loc="lower right")
    left.set_title("Selected recipe", loc="left", weight="bold", pad=10)
    right.set_title("Fourth-slot proposals", loc="left", weight="bold", pad=10)
    for i, arm in enumerate(("inverse", "placebo", "gated")):
        values = transfer.loc[arm, ["closer", "beat_anchor", "joint"]].values
        right.bar(
            np.arange(3) + 0.26 * (i - 1),
            values,
            width=0.24,
            label=LABELS[arm],
            color=COLORS[arm],
        )
    right.set_xticks(range(3), ["Closer to\ntarget", "Higher\nmedian", "Both"])
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.set_ylim(0, 1.05)
    right.legend(
        loc="upper center",
        frameon=False,
        ncol=3,
        fontsize=8,
        columnspacing=0.8,
        handlelength=1,
    )
    for ax in left, right:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ef")
        ax.tick_params(length=0, pad=5, colors="#425569")
    fig.text(
        0.077,
        0.046,
        "Shading marks the primary window. Bars compare accepted proposals with their own anchor, conditional on use.",
        fontsize=10,
        color="#506479",
    )
    fig.savefig(folder / "overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
