"""Paired campaign inference and conditional single-proposal diagnostics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rpd_v6.report import CELL, KEY, effect
from rpd_v6.world import CELLS

from .inverse import ARMS

PAIRS = [(arm, "metric_bo") for arm in ARMS[1:]] + [
    ("inverse", "placebo"),
    ("inverse", "gradient"),
    ("gated", "inverse"),
]
PRIMARY = "gain_1_10"


def endpoints(df):
    expected = pd.MultiIndex.from_product(
        [df.seed.unique(), *map(set, zip(*CELLS)), ARMS, range(51)]
    )
    data = df.set_index(KEY + ["split"])
    if (
        df.seed.nunique() < 2
        or not data.index.is_unique
        or len(data) != len(expected)
        or not data.index.isin(expected).all()
    ):
        raise ValueError("Incomplete paired design, need >=2 seeds and 50 splits")
    if not (
        (df.wafers == 80 + 4 * df.split)
        & (df.selected_index >= 0)
        & (df.selected_index < df.wafers)
    ).all():
        raise ValueError("Budget or index mismatch")
    if not np.isfinite(df[["selected", "archive", "p98"]]).all().all():
        raise ValueError("Missing or nonfinite score")
    if (df[df.split == 0].groupby(KEY[:-1]).selected.nunique() != 1).any():
        raise ValueError("Mismatched initial selections")
    scores = data.selected.unstack()
    final = data.xs(50, level="split")
    result = scores[[1, 5, 10, 20, 50]].add_prefix("at_")
    result[PRIMARY] = scores.loc[:, 1:10].mean(axis=1) - scores[0]
    result["gain_1_50"] = scores.loc[:, 1:50].mean(axis=1) - scores[0]
    result["p98_50"] = final.p98
    result["archive_50"] = final.archive
    return result


def diagnostic(df):
    """Rates conditional on replacement, pooled over proposals, not independent trials."""
    rows = []
    for arm, g in df[df.split > 0].groupby("arm"):
        d = g[g.used == 1]
        if d.empty:
            continue
        row = {
            "arm": arm,
            "count": len(d),
            "usage": len(d) / len(g),
            "beat_anchor": (d.vs_anchor > 0).mean(),
            "beat_fourth": (d.vs_fourth > 0).mean(),
            "gain_anchor": d.vs_anchor.mean(),
            "gain_fourth": d.vs_fourth.mean(),
        }
        if arm != "gradient":
            if d[["before", "after", "predicted_fraction"]].isna().any().any():
                raise ValueError("Incomplete inversion diagnostic")
            closer = d.after < d.before
            row.update(
                closer=closer.mean(),
                joint=(closer & (d.vs_anchor > 0)).mean(),
                predicted_reduction=d.predicted_fraction.median(),
                actual_reduction=(1 - (d.after / d.before) ** 2).median(),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def report(df, folder):
    result = endpoints(df)
    folder.mkdir(exist_ok=True, parents=True)

    def write(table, name, index=False):
        table.to_csv(folder / (name + ".csv"), index=index, float_format="%.9f")

    averages = result.groupby(["seed", "arm"]).mean()
    write(averages, "seed_means", True)
    write(averages.groupby("arm").mean(), "summary", True)
    effects = []
    for a, b in PAIRS:
        delta = averages.xs(a, level="arm") - averages.xs(b, level="arm")
        for metric in delta:
            effects.append(
                {"arm": a, "reference": b, "metric": metric, **effect(delta[metric])}
            )
    write(pd.DataFrame(effects), "effects")
    cells = []
    for key, g in result.groupby(CELL):
        s = g[PRIMARY].unstack("arm")
        cells.append({**dict(zip(CELL, key)), **effect(s.inverse - s.metric_bo)})
    write(pd.DataFrame(cells), "cells")
    write(
        df.groupby(["split", "arm"])[["selected", "p98", "archive"]].mean(),
        "trajectories",
        True,
    )
    write(diagnostic(df), "transfer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("v7_report"))
    args = parser.parse_args()
    report(pd.read_csv(args.raw), args.out)
