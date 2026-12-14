import numpy as np
import pandas as pd
import pytest

from rpd_v6.policy import ARMS as V6
from rpd_v6.policy import Model, contrasts, initial
from rpd_v6.run import campaign as baseline
from rpd_v6.world import CELLS, Bank, World
from rpd_v7.inverse import ARMS, propose
from rpd_v7.report import PRIMARY, endpoints
from rpd_v7.run import campaign

SEED = 47


def test_metric_bo_preserves_v6():
    world = World(SEED, CELLS[0])
    banks = Bank(world, 6, 12), Bank(world, 7, 32)
    reference = baseline(world, V6["metric_bo"], 5, *banks)
    new = campaign(world, "metric_bo", 5, *banks)
    for old, row in zip(reference, new, strict=True):
        assert not row["used"]
        for key in ["selected", "p98", "archive", "wafers", "selected_index"]:
            assert old[key] == row[key]


def test_single_device_target_and_placebo():
    world = World(SEED, CELLS[0])
    x = initial(SEED)
    obs = [world.fabricate(r, i, True) for i, r in enumerate(x)]
    stats = [contrasts(o, np.random.default_rng(i)) for i, o in enumerate(obs)]
    model = Model(x, np.array([np.median(o.performance) for o in obs]))
    batch, _, _ = model.batch(V6["metric_bo"], stats, np.random.default_rng(42))
    start = batch.copy()
    sources = []
    for arm in ["inverse", "placebo"]:
        q, p = propose(arm, model, obs, stats, batch[:3], np.random.default_rng(SEED))
        o = obs[p.target.wafer]
        sources.append(p.target.wafer)
        hero = o.performance[p.target.position] >= np.sort(o.performance)[-5]
        assert hero == (arm == "inverse")
        np.testing.assert_array_equal(
            p.target.state, o.metrics[o.sites == p.target.position][0]
        )
        assert 0 < np.count_nonzero(q - x[model.best]) <= 2
        assert np.linalg.norm(q - x[model.best]) <= 1.500001 and abs(q).max() <= 1
        assert np.linalg.norm(batch[:3] - q, axis=1).min() >= 0.15
        assert 0 < p.fraction <= 1
    assert sources[0] == sources[1]
    np.testing.assert_array_equal(start, batch)


def test_bank_independence():
    w = World(SEED, CELLS[-1])
    traces = [
        campaign(w, "inverse", 4, Bank(w, i, 10), Bank(w, i + 1, 17)) for i in [6, 12]
    ]
    for a, b in zip(*traces, strict=True):
        for key in ("selected_index", "target", "proposed", "used", "source"):
            assert a.get(key) == b.get(key)
    assert traces[0][-1]["selected"] != traces[1][-1]["selected"]


def test_gate_abstention(monkeypatch):
    from types import SimpleNamespace

    import rpd_v7.inverse as inv

    for support, fraction, accepted in [
        (0, 0.25, False),
        (0.1, 0.1, False),
        (0.1, 0.2, True),
    ]:
        obj = SimpleNamespace(support=support, fraction=fraction, recipe=np.zeros(24))
        monkeypatch.setattr(inv, "reconstruct", lambda *a, obj=obj, **kw: obj)
        q, _ = propose("gated", None, None, None, None, None)
        assert (q is not None) == accepted


def test_paired_early_gain():
    d = pd.DataFrame(
        [
            (
                s,
                *cell,
                a,
                i,
                80 + 4 * i,
                1 + int(a == "inverse" and 1 <= i <= 5),
                1,
                1,
                1,
            )
            for s in [1, 2]
            for cell in CELLS
            for a in ARMS
            for i in range(51)
        ],
        columns=[
            "seed",
            "mechanism",
            "control",
            "noise",
            "arm",
            "split",
            "wafers",
            "selected",
            "archive",
            "p98",
            "selected_index",
        ],
    )
    assert (endpoints(d).xs("inverse", level="arm")[PRIMARY] == 0.5).all()
    with pytest.raises(ValueError):
        endpoints(d.iloc[1:])
