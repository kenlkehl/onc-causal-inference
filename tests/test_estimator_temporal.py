"""A single snapshot of rotated, white Gaussian inputs cannot identify these axes."""

import numpy as np
import pytest

from oci.estimator_lab.api import Estimator
from oci.estimator_lab.temporal import Trajectory, factors, trace
from scripts.estimator_lab.trajectory_panel import geometry, learn, simulate, studies


def test_simple_temporal_model_and_read():
    _, obs, new, _ = simulate(47, 220, 6, 6, "spread", q=4)

    def record(x):
        return {"days": np.arange(1 - len(x), 1), "values": x}

    context = [record(t) for t in obs.transpose(1, 0, 2)]
    reader = Trajectory.fit(context)
    mean, proj, r = learn(obs)
    np.testing.assert_allclose(reader.center, mean, atol=1e-10)
    np.testing.assert_allclose(reader.transform, proj, atol=1e-10)
    np.testing.assert_allclose(reader.persistence, r, atol=1e-10)
    assert np.all(np.abs(r) <= 1.0 + 1e-12)
    q = [record(t[None, :]) for t in new]
    np.testing.assert_allclose(reader.read(q), (new - mean) @ proj, atol=1e-10)
    assert np.isnan(reader.read([None])).all()
    assert np.isnan(reader.read(q, summaries=("change",))).all()
    bad = [(), ("bad",), ("last", "last")]
    for summaries in bad:
        with pytest.raises(ValueError):
            reader.read(q, summaries=summaries)
    estimator = Estimator({})
    inputs = {
        "treatment": np.arange(len(context)) % 2,
        "y": np.arange(len(context)) % 3 == 0,
        "endpoint": "binary",
        "streams": context,
        "query_streams": q,
    }
    a, info = estimator.study(**inputs)
    assert info["temporal_columns"] == 6
    b, _ = estimator.study(**{**inputs, "query_streams": q[2:3]})
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_allclose(a.query[2], b.query[0])
    c, _ = estimator.study(
        **inputs,
        x=np.ones((220, 4)),
        query_x=np.ones((4, 4)),
        embedded=2,
        summaries=("last", "change"),
    )
    assert c.embedded == 2 and c.x.shape == (220, 16)
    np.testing.assert_allclose(c.x[:, 2:8], a.x)
    np.testing.assert_allclose(c.x[:, -2:], 1.0)
    with pytest.raises(ValueError):
        estimator.study(**{**inputs, "streams": context[1:]})
    with pytest.raises(ValueError):
        estimator.study(**{**inputs, "query_streams": None})


def test_invalid_series_and_ties():
    day, z = trace({"days": [0, -1, -1], "values": [[1, 2], [5, 6], [1, 0]]})
    np.testing.assert_array_equal(day, [-1, 0])
    np.testing.assert_allclose(z, [[3, 3], [1, 2]])
    for v in [
        {"days": [1], "values": [[0]]},
        {"days": [-1], "values": [[np.nan]]},
        {"days": [-1], "values": [1]},
        {"days": [-1], "values": [[1]], "target": 0},
        {"days": [], "values": []},
    ]:
        with pytest.raises(ValueError):
            trace(v)
    with pytest.raises(ValueError):
        Trajectory.fit([None, {"days": [0], "values": [[1]]}])
    with pytest.raises(ValueError):
        factors([[1], [2]], [[1], [2]], [2, 0])
    with pytest.raises(ValueError):
        factors([[1], [1]], [[1], [1]], [1, 1])
    with pytest.raises(ValueError):
        trace({"days": [0], "values": [[1, 2]]}, 1)


def test_identification_requires_temporal_contrast():
    flexible = geometry(133, 2000, 12, 6, "spread", q=256)
    tied = geometry(133, 2000, 12, 6, "tied", q=256)
    assert flexible["cosine"] > 0.96 and flexible["triple"] > 0.65
    assert tied["cosine"] < 0.8 and tied["triple"] < 0.15
    examples = list(studies(0, tiny=True))
    assert len(examples) == 9
    for e, f in zip(examples[::3], examples[1::3], strict=True):
        np.testing.assert_allclose(e.study.a, f.study.a)
        np.testing.assert_allclose(e.study.y, f.study.y)
        np.testing.assert_allclose(e.target, f.target)
        assert e.study.embedded == 12 and f.study.embedded == 0
