from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from rpd_v6.policy import ARMS, Model, contrasts, initial
from rpd_v6.report import report
from rpd_v6.run import campaign
from rpd_v6.world import CELLS, Bank, Observation, World

SEED = 9


def test_observation_boundary_and_sampling():
    world = World(SEED, CELLS[0])
    x = initial(SEED)
    assert len(np.unique(x, axis=0)) == 64
    obs = world.fabricate(x[0], 0, True)
    uniform = world.fabricate(x[0], 0, False)
    assert {f.name for f in fields(Observation)} == {
        "recipe",
        "performance",
        "sites",
        "metrics",
        "weights",
    }
    np.testing.assert_array_equal(obs.performance, uniform.performance)
    rank = np.argsort(obs.performance).argsort()[obs.sites]
    assert (rank < 5).sum() == (rank >= 45).sum() == 2
    for o in (obs, uniform):
        assert len(set(o.sites)) == 10 and o.metrics.shape == (10, 10)
        assert np.isclose(o.weights.sum(), 50)
    # A constant offset within a wafer leaves both signals unchanged.
    before = contrasts(obs, np.random.default_rng(1))
    obs.performance[:] += 2
    after = contrasts(obs, np.random.default_rng(1))
    for a, b in zip(before, after):
        np.testing.assert_allclose(a, b, atol=1.0e-12)


def test_control_and_event():
    aligned = World(SEED, CELLS[0])
    weak = World(SEED, ("aligned", "weak", "low"))
    hidden = World(SEED, ("hidden", "strong", "low"))
    r = initial(SEED)[0]
    assert np.isclose(weak.nominal(r)[0], 0.1 * aligned.nominal(r)[0])
    m = np.zeros((2, 10))
    m[1, 0] = 3
    a = aligned.response(m, 0.5, 0)
    h = hidden.response(m, 0.5, 0)
    assert a[1] > a[0] and h[1] == h[0]


def test_common_budget_and_two_coordinates():
    w = World(SEED, CELLS[0])
    x = initial(SEED)
    obs = [w.fabricate(r, i, True) for i, r in enumerate(x)]
    stats = [contrasts(o, np.random.default_rng(i)) for i, o in enumerate(obs)]
    model = Model(x, np.array([np.median(o.performance) for o in obs]))
    for arm in ARMS.values():
        batch, repeat, physical = model.batch(arm, stats, np.random.default_rng(4))
        assert batch.shape == (4, 24) and np.abs(batch).max() <= 1
        assert np.unique(batch, axis=0).shape[0] == 4
        changed = (batch[:, None, :] != x).sum(axis=2).min(axis=1)
        assert changed.max() <= 2 and (changed == 0).sum() == repeat
        assert repeat <= arm.adaptive and physical <= 1


def test_evaluation_banks_cannot_change_selections():
    w = World(SEED, CELLS[0])

    def trace(i):
        return campaign(w, ARMS["hero_repeat"], 4, Bank(w, i, 5), Bank(w, i + 1, 7))

    a, b = trace(10), trace(20)
    assert a == trace(10)
    assert [r["recipe"] for r in a] == [r["recipe"] for r in b]
    assert a[-1]["selected"] != b[-1]["selected"]
    assert a[-1]["wafers"] == 96 and a[-1]["readings"] == 9600


def test_report_pairing_and_censoring(tmp_path):
    df = pd.DataFrame(
        [
            {
                "seed": s,
                "mechanism": m,
                "control": c,
                "noise": n,
                "arm": a,
                "split": i,
                "wafers": 80 + 4 * i,
                "readings": (80 + 4 * i) * 100,
                "selected": 1 + 0.1 * (a == "hero" and i >= 8),
                "archive": 1,
                "p98": 1,
                "repeats": 0,
                "physical": 0,
            }
            for s in (1, 2)
            for m, c, n in CELLS
            for a in ARMS
            for i in range(51)
        ]
    )
    data = report(df, tmp_path)
    assert (data.xs("hero", level="arm").capped_time == 8).all()
    assert (data.xs("bo", level="arm").capped_time == 50).all()
    assert (pd.read_csv(tmp_path / "effects.csv").seeds == 2).all()
    with pytest.raises(ValueError):
        report(df.iloc[1:], tmp_path)
