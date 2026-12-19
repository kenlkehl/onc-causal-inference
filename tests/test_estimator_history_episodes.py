import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab import history_contexts as ctx
from scripts.estimator_lab import history_episodes as ep
from scripts.estimator_lab import neural_moments as data
from scripts.estimator_lab import neural_study_fit as training


def test_auxiliary_partition():
    a, b = ctx.partition(4997, 1, 1280)
    x, y = ctx.partition(4997, 1, 3840)
    np.testing.assert_array_equal(a, x[: len(a)])
    np.testing.assert_array_equal(b, y)
    assert len(set(np.r_[x, y])) == len(x) + len(y)
    with pytest.raises(ValueError):
        ctx.partition(4800, 1, 3840)


@pytest.mark.parametrize("endpoint", ["binary", "continuous", "rmst"])
def test_factual_patient_boundary(endpoint):
    rng = np.random.default_rng(51)
    x = rng.normal(size=(1024, 7))
    z = rng.normal(size=(11, 1024))
    assigned = []
    for seed in range(24):
        t = ep.observe(x, z, 512, np.random.default_rng(seed), endpoint=endpoint)
        assert set(type(t).__slots__) == {"context", "assigned", "response"}
        np.testing.assert_array_equal(t.context.x, x[:512])
        np.testing.assert_array_equal(t.context.query, x[512:])
        assert t.context.y.shape == t.response.shape == (512,)
        assert np.isfinite(t.response).all()
        assert (t.context.event is not None) == (endpoint == "rmst")
        if endpoint == "rmst":
            assert t.response.max() <= t.context.horizon
        assigned.append(t.assigned)
    coins = np.stack(assigned)
    assert 0.47 < coins.mean() < 0.53
    assert np.max(np.abs(z[:, 512:] @ (coins.mean(0) - 0.5))) / 512 < 0.03


def test_data_source_and_frozen_split(tmp_path, monkeypatch):
    # Exercise the train/validation boundary without accessing real histories.
    rng = np.random.default_rng(81)
    monkeypatch.setattr(ctx, "COUNTS", (128,))
    groups = [("x", np.arange(1200)), (ep.DEV_GROUP, np.arange(1200, 2400))]
    monkeypatch.setattr(ctx, "select", lambda _: groups)
    (tmp_path / "train").mkdir()
    np.save(tmp_path / "train" / "documented.fp64.npy", rng.normal(size=(2400, 16)))
    for i, (k, g) in enumerate(groups):
        a, b = ctx.partition(len(g), i, 128)
        f = tmp_path / f"{k}_128.npz"
        np.savez(
            f, x=rng.normal(i * 5, 1, size=(1152, 6)), rows=g[np.r_[a, b]], n=128, reader=ep.PRIMARY
        )
        f.with_suffix(".json").write_text(json.dumps({"result": ep.digest(f)}))
    panel = ep.Source(tmp_path, tmp_path)
    assert panel.draw(0, held=False).context.x.mean() < 1
    assert panel.draw(0, held=True).context.x.mean() > 4
    params = SimpleNamespace(
        path=tmp_path / "blocks",
        root=tmp_path,
        histories=tmp_path,
        refine=True,
        query=1024,
        valid=1,
        start=70,
        part=0,
        parts=1,
        max_width=128,
        shards=3,
        device="cpu",
        rows=2,
        first=0,
    )
    data.generate(params)
    train, valid, plan = training.read(params.path, 1, 3, 1, "cpu")
    assert training.cases(train) == 4 and training.cases(valid) == 2
    assert plan["history"]["validation"] == [ep.DEV_GROUP]
    with pytest.raises(ValueError):
        training.read(params.path, 1, 3, 2, "cpu")
    f.with_suffix(".json").write_text(json.dumps({"result": "changed"}))
    with pytest.raises(ValueError):
        ep.Source(tmp_path, tmp_path)
