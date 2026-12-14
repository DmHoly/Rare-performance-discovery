"""Paired V7 benchmark. Run with python -m rpd_v7.run."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rpd_v6.policy import ARMS as V6
from rpd_v6.policy import Model, contrasts, initial
from rpd_v6.world import CELLS, Bank, World

from .inverse import ARMS, propose


def evaluate(world, bank, anchor, alternative, recipe, proposal):
    """Privileged diagnostics computed only after the proposal is frozen."""
    value = bank.score(recipe)[0]
    info = {
        "vs_anchor": value - bank.score(anchor)[0],
        "vs_fourth": value - bank.score(alternative)[0],
    }
    if proposal is not None:
        goal = proposal.target
        before = np.linalg.norm(world.nominal(anchor) - goal.state)
        after = np.linalg.norm(world.nominal(recipe) - goal.state)
        info.update(
            source=goal.wafer,
            site=goal.position,
            support=proposal.support,
            predicted_fraction=proposal.fraction,
            before=before,
            after=after,
            target=" ".join(map(str, goal.state.tolist())),
            proposed=" ".join(map(str, recipe.tolist())),
            anchor=" ".join(map(str, anchor.tolist())),
        )
    return info


def campaign(world, arm, steps, screen, confirm):
    obs, stats, rows = [], [], []
    batch = initial(world.seed)
    best_screen = -np.inf
    info = {}
    for t in range(steps + 1):
        for r in batch:
            idx = len(obs)
            o = world.fabricate(r, idx, True)
            obs.append(o)
            stats.append(contrasts(o, np.random.default_rng([world.seed, 4, idx])))
            score = screen.score(r)[0]
            if score > best_screen:
                best_screen, archive = score, r
        x = np.stack([o.recipe for o in obs])
        y = np.median(np.stack([o.performance for o in obs]), axis=1)
        model = Model(x, y)
        selected = x[model.best]
        median, p98 = confirm.score(selected)
        rows.append(
            {
                "split": t,
                "wafers": len(x),
                "selected": median,
                "p98": p98,
                "archive": confirm.score(archive)[0],
                "used": int(bool(info)),
                "selected_index": model.best,
                **info,
            }
        )
        if t == steps:
            break
        batch, _, _ = model.batch(
            V6["metric_bo"], stats, np.random.default_rng([world.seed, 5, t])
        )
        recipe, p = propose(
            arm, model, obs, stats, batch[:3], np.random.default_rng([world.seed, 8, t])
        )
        info = {}
        if recipe is not None:
            info = evaluate(world, confirm, selected, batch[3], recipe, p)
            batch[3] = recipe
    return rows


def block(args):
    seed, cell, steps = args
    world = World(seed, cell)
    screen, confirm = Bank(world, 6, 32), Bank(world, 7, 128)
    rows = []
    for arm in ARMS:
        for record in campaign(world, arm, steps, screen, confirm):
            rows.append(
                {
                    "seed": seed,
                    "mechanism": cell[0],
                    "control": cell[1],
                    "noise": cell[2],
                    "arm": arm,
                    **record,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=7000)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("v7_run.csv.gz"))
    args = parser.parse_args()
    if args.start < 0 or min(args.workers, args.seeds, args.steps) < 1:
        parser.error("Use positive counts and a nonnegative seed")
    jobs = [
        (s, c, args.steps)
        for s in range(args.start, args.start + args.seeds)
        for c in CELLS
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(block, jobs), 1):
            rows.extend(result)
            if i % len(CELLS) == 0:
                print(f"{i}/{len(jobs)} blocks", flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == len(jobs) * len(ARMS) * (args.steps + 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Store vectors separately from the compact numerical report input.
    vectors = ["target", "anchor", "proposed"]
    if "target" in df:
        ids = ["seed", "mechanism", "control", "noise", "arm", "split"]
        df.loc[df.target.notna(), ids + vectors].to_csv(
            args.out.with_name(args.out.name + ".vectors.csv.gz"), index=False
        )
    df.drop(columns=vectors, errors="ignore").to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
