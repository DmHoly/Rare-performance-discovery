"""Post-hoc direct intervention on nominal state. Never fed into search."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rpd_v6.report import CELL, KEY
from rpd_v6.world import World


def diagnose(raw):
    vectors = pd.read_csv(raw.with_name(raw.name + ".vectors.csv.gz"))
    data = pd.read_csv(raw)
    ids = KEY + ["split"]
    rows = data.query("arm=='inverse' and used==1").merge(
        vectors.query("arm=='inverse'"), on=ids, validate="one_to_one", how="outer"
    )
    if (
        len(rows) != len(data.query("arm=='inverse' and used==1"))
        or rows.target.isna().any()
    ):
        raise ValueError("Mismatched recipe vectors")
    results = []
    for key, group in rows.groupby(["seed", *CELL]):
        seed, *cell = key
        world = World(seed, tuple(cell))
        # Fresh bank. All three comparisons use identical exogenous disturbances.
        offsets, u, noise = world.disturbances(np.random.default_rng([seed, 9]), 128)

        def evaluate(z, world=world, offsets=offsets, u=u, noise=noise):
            values = world.response(z[:, None, None, :] + offsets, u, noise)
            return np.median(values, axis=2).mean(axis=1)

        anchor, candidate, target = [
            np.stack([np.fromstring(s, sep=" ") for s in group[k]])
            for k in ("anchor", "proposed", "target")
        ]
        if (np.count_nonzero(candidate - anchor, axis=1) > 2).any():
            raise ValueError("More than two changed settings")
        a, c = world.nominal(anchor), world.nominal(candidate)
        np.testing.assert_allclose(np.linalg.norm(a - target, axis=1), group.before)
        np.testing.assert_allclose(np.linalg.norm(c - target, axis=1), group.after)
        reference = evaluate(a)
        real = evaluate(c) - reference
        exact = evaluate(target) - reference
        results.append(
            {
                **dict(zip(["seed", *CELL], key)),
                "n": len(group),
                "proposal_gain": real.mean(),
                "exact_gain": exact.mean(),
                "proposal_win": (real > 0).mean(),
                "exact_win": (exact > 0).mean(),
                "exact_only": ((exact > 0) & (real <= 0)).mean(),
            }
        )
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("v7_report"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    stats = diagnose(args.raw)
    stats.to_csv(args.out / "intervention.csv", index=False, float_format="%.9f")
    print(stats.mean(numeric_only=True))
