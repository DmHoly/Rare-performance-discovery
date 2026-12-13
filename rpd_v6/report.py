"""Estimate paired effects. Rows are correlated within each seed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .policy import ARMS, BATCH, DOE
from .world import CELLS

CELL = ["mechanism", "control", "noise"]
KEY = ["seed", *CELL, "arm"]
PAIRS = [(a, "bo") for a in ARMS if a != "bo"] + [
    ("hero", "gradient"),
    ("metric_bo", "hero"),  # Post-run descriptive comparison
    ("hero", "shuffled"),
    ("hero", "uniform"),
    ("hero_repeat", "gradient_repeat"),
    ("hero_repeat", "bo_repeat"),
    ("hero_repeat", "hero"),
    ("gradient_repeat", "gradient"),
    ("gradient_repeat", "bo_repeat"),
]


def validate(df):
    steps = df.split.max()
    if steps != 50 or df.seed.nunique() < 2:
        raise ValueError("Report requires 50 splits and at least two seeds")
    expected = pd.MultiIndex.from_product(
        [df.seed.unique(), *map(set, zip(*CELLS)), ARMS, range(51)]
    )
    actual = df.set_index(KEY + ["split"]).index
    if (
        not actual.is_unique
        or len(actual) != len(expected)
        or not actual.isin(expected).all()
    ):
        raise ValueError("Incomplete or duplicated paired design")
    if not (
        (df.wafers == DOE + BATCH * df.split)
        & (df.readings == 100 * df.wafers)
        & (df.repeats <= df.split)
        & (df.physical <= df.split)
    ).all():
        raise ValueError("Budget mismatch")
    if not np.isfinite(df[["selected", "archive", "p98"]]).all().all():
        raise ValueError("Nonfinite evaluation")
    if (df[df.split == 0].groupby(KEY[:-1]).selected.nunique() != 1).any():
        raise ValueError("Unequal starting incumbents")


def endpoints(df):
    runs = df.sort_values("split").set_index(KEY + ["split"])
    scores = runs.selected.unstack()
    final = runs.xs(50, level="split")
    hit = scores.ge(1.05 * scores[0], axis=0)
    return pd.DataFrame(
        {
            "selected20": scores[20],
            "selected50": scores[50],
            "p98_50": final.p98,
            "archive50": final.archive,
            "mean_gain": scores.loc[:, 1:].mean(axis=1) - scores[0],
            "reached": hit.any(axis=1).astype(float),
            "capped_time": hit.idxmax(axis=1).where(hit.any(axis=1), 50),
            "repeats": final.repeats,
            "physical": final.physical,
        }
    )


def effect(d):
    avg = d.mean()
    half = d.sem() * t.ppf(0.975, len(d) - 1)
    return {
        "mean": avg,
        "lower": avg - half,
        "upper": avg + half,
        "positive": int((d > 0).sum()),
        "seeds": len(d),
    }


def report(df, out):
    validate(df)
    out.mkdir(exist_ok=True, parents=True)
    data = endpoints(df)
    data.groupby("arm").mean().to_csv(out / "summary.csv", float_format="%.8f")
    averages = data.groupby(["seed", "arm"]).mean()
    averages.to_csv(out / "seed_means.csv", float_format="%.8f")
    comparisons = []
    for a, b in PAIRS:
        delta = averages.xs(a, level="arm") - averages.xs(b, level="arm")
        for key in delta:
            comparisons.append(
                dict(arm=a, reference=b, metric=key, **effect(delta[key]))
            )
    pd.DataFrame(comparisons).to_csv(
        out / "effects.csv", index=False, float_format="%.8f"
    )
    cells = []
    for cell, g in data.groupby(CELL):
        s = g.selected20.unstack("arm")
        cells.append(
            dict(
                zip(CELL, cell),
                hero=s.hero.mean(),
                gradient=s.gradient.mean(),
                **effect(s.hero - s.gradient),
            )
        )
    pd.DataFrame(cells).to_csv(out / "cells.csv", index=False, float_format="%.8f")
    trajectory = df.groupby(["split", "arm"])[
        ["selected", "archive", "p98", "repeats"]
    ].mean()
    trajectory.to_csv(out / "trajectories.csv", float_format="%.8f")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("v6_report"))
    args = parser.parse_args()
    report(pd.read_csv(args.raw), args.out)


if __name__ == "__main__":
    main()
