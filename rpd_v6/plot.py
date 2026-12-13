"""Generate the figure from compact report tables with python -m rpd_v6.plot."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(folder):
    curves = pd.read_csv(folder / "trajectories.csv").pivot(
        index="split", columns="arm", values="selected"
    )
    cells = pd.read_csv(folder / "cells.csv")
    effects = pd.read_csv(folder / "effects.csv")
    pooled = effects.query(
        "arm=='hero' and reference=='gradient' and metric=='selected20'"
    )
    labels = [
        f"{r.mechanism.title()}  /  {r.control}  /  {r.noise}"
        for r in cells.itertuples()
    ]
    contrasts = pd.concat([pooled, cells])
    colors = {
        "bo": "#637186",
        "gradient": "#2365ae",
        "hero": "#e16928",
        "hero_repeat": "#038273",
    }
    names = ["BO", "Gradient", "Hero", "Hero + repeats"]
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.965, top=0.76, bottom=0.2, wspace=0.61)
    fig.text(
        0.075,
        0.9,
        "RPD V6   /   Selected recipe performance",
        size=19,
        weight="bold",
        color="#15283a",
    )
    fig.text(
        0.075,
        0.84,
        "32 paired seeds   •   8 scenarios   •   4 wafers per split   •   synthetic scores",
        size=11,
        color="#56677a",
    )
    for (arm, color), label in zip(colors.items(), names):
        ax.plot(curves.index, curves[arm], label=label, color=color, lw=2)
    ax.axvline(20, ls=":", color="#708092", lw=1)
    ax.set(
        xlabel="Optimization split", ylabel="Confirmed mean wafer median", xlim=(0, 50)
    )
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
    ax.set_title("Mean across scenarios", loc="left", weight="bold", size=12)
    bx.axvline(0, color="#708092", lw=1)
    bx.set_title("Hero minus gradient at split 20", size=12, weight="bold", loc="left")
    for i, r in enumerate(contrasts.itertuples()):
        bx.errorbar(
            r.mean,
            i,
            xerr=[[r.mean - r.lower], [r.upper - r.mean]],
            fmt="o",
            capsize=3,
            color="#e16928" if i == 0 else "#2365ae",
            lw=2 if i == 0 else 1.3,
        )
    bx.set_yticks(np.arange(len(labels) + 1), ["All scenarios"] + labels, fontsize=9)
    bx.invert_yaxis()
    bx.set_xlabel("Paired difference (95% interval)")
    for a in ax, bx:
        a.spines[["top", "right", "left", "bottom"]].set_visible(False)
        a.tick_params(length=0, pad=6, colors="#425569")
        a.set_axisbelow(True)
        a.grid(axis="y", color="#e7ecf1")
    fig.text(
        0.075,
        0.045,
        "Scenario labels show event type / control / noise. Only the pooled contrast is primary. Cell intervals are exploratory.",
        fontsize=10,
        color="#56677a",
    )
    fig.savefig(folder / "overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
