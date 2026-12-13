"""Run from the repository root with python -m rpd_v6.run."""

import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .policy import ARMS, BATCH, DOE, Model, contrasts, initial
from .world import CELLS, Bank, World


def campaign(world, arm, steps, screen, confirm):
    observations, stats, rows = [], [], []
    repeated = physical = 0
    best_screen = -np.inf
    batch = initial(world.seed)
    for t in range(steps + 1):
        for r in batch:
            index = len(observations)
            obs = world.fabricate(r, index, arm.targeted)
            observations.append(obs)
            stats.append(contrasts(obs, np.random.default_rng([world.seed, 4, index])))
            value = screen.score(r)[0]
            if value > best_screen:
                best_screen, archive = value, r
        x = np.stack([o.recipe for o in observations])
        y = np.median(np.stack([o.performance for o in observations]), axis=1)
        model = Model(x, y)
        selected = x[model.best]
        median, p98 = confirm.score(selected)
        rows.append(
            {
                "split": t,
                "wafers": len(x),
                "readings": len(x) * 100,
                "repeats": repeated,
                "physical": physical,
                "selected": median,
                "p98": p98,
                "archive": confirm.score(archive)[0],
                "selected_index": model.best,
                "recipe": " ".join(map(str, selected.tolist())),
            }
        )
        if t < steps:
            rng = np.random.default_rng([world.seed, 5, t])
            batch, rep, prop = model.batch(arm, stats, rng)
            repeated += rep
            physical += prop
    return rows


def block(args):
    seed, cell, steps = args
    world = World(seed, cell)
    screen, confirm = Bank(world, 6, 32), Bank(world, 7, 128)
    rows = []
    for name, arm in ARMS.items():
        for row in campaign(world, arm, steps, screen, confirm):
            rows.append(
                dict(
                    seed=seed,
                    mechanism=cell[0],
                    control=cell[1],
                    noise=cell[2],
                    arm=name,
                    **row,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=6000)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("v6_run.csv.gz"))
    args = parser.parse_args()
    if args.start < 0 or min(args.workers, args.seeds, args.steps) < 1:
        parser.error("Use positive counts and nonnegative starting seed.")
    jobs = [
        (s, c, args.steps)
        for s in range(args.start, args.start + args.seeds)
        for c in CELLS
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, records in enumerate(pool.map(block, jobs), 1):
            rows.extend(records)
            if i % len(CELLS) == 0:
                print(f"{i}/{len(jobs)} blocks", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == len(jobs) * len(ARMS) * (args.steps + 1)
    assert (df.wafers == DOE + BATCH * df.split).all()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
