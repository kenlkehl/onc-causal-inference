import json

import numpy as np
import pytest

from oci.estimator_lab.api import Estimator
from oci.estimator_lab.arrangement import order, prepare
from oci.estimator_lab.irregular import Irregular, _complete, _groups
from scripts.estimator_lab.predict import prepare as ingest


def records(n):
    return [
        {
            "alpha": [[-7, i], [-20, 2 * i], [-5, i]] if i % 4 else [[-12, i + 3]],
            "beta": [[-7, 1], [-8, 3 * i]] if i % 7 else [],
            "other": [[0, i]] if i < 3 else [],
        }
        if i
        else None
        for i in range(n)
    ]


def test_estimate_missing_bins():
    x = np.array([[1.0, np.nan], [np.nan, 2.0], [0, 0], [np.nan, np.nan]])
    mean = np.array([0.0, 1.0])
    cov = np.array([[1.0, 1.0], [1.0, 4.0]])
    z, s = _complete(x, list(_groups(x)), mean, cov, moments=True)
    np.testing.assert_allclose(
        z, [[1.0, 2.0], [0.25, 2.0], [0.0, 0.0], [np.nan, np.nan]], equal_nan=True
    )
    np.testing.assert_allclose(s, np.diag([0.75, 3.0]))


def test_asynchronous_series_learned_only_in_context():
    origin = records(100)
    reader, z = Irregular.fit(origin)
    assert [c.key for c in reader.channels] == ["alpha", "beta"]
    np.testing.assert_allclose(reader.read(origin), z)
    query = records(8)
    x = reader.read(query)
    extra = {"alpha": [[-7, 6], [-5, 1]], "unseen": [[0, 99]]}
    np.testing.assert_allclose(x, reader.read(query + [extra])[:-1])
    np.testing.assert_allclose(x, reader.read(query[::-1])[::-1])
    np.testing.assert_allclose(
        reader.read([extra]), reader.read([{"alpha": [[-5, 1], [-7, 4], [-7, 8]]}])
    )
    np.testing.assert_equal(reader.read([None]), reader.read([{"ignored": [[0, 1]]}]))
    for bad in ([[1, 1]], [[-4, np.nan]], [[-1]], [[1.0, 2.0, 3.0]], [["0", 5]]):
        with pytest.raises(ValueError):
            reader.read([{"ignored": bad}])
    with pytest.raises(ValueError):
        Irregular.fit([None] * 50)
    with pytest.raises(ValueError):
        Irregular.fit([{"a": [[-1, 1]]}] * 50)
    with pytest.raises(TypeError):
        reader.read(["NA"])


def test_irregular_prediction_alignment(tmp_path):
    rows = records(100)
    w = [
        {"id": str(i), "series": v, "y": i % 2, "treatment": int(i % 3 == 1)}
        for i, v in enumerate(rows)
    ]
    q = [{"id": "q", "series": {"alpha": [[-7, 6]]}}]
    left, right = tmp_path / "x", tmp_path / "q"
    left.write_text("".join(json.dumps(v) + "\n" for v in w))
    right.write_text(json.dumps(q[0]) + "\n")
    data, ids = ingest(left, right, "binary")
    assert ids == ["q"]
    model = Estimator({})
    s, info = model.study(**data)
    assert info["series_channels"] == 2 and s.x.shape[1] == info["series_columns"]
    swap = {**data, "y": 1 - np.asarray(data["y"]), "treatment": 1 - np.asarray(data["treatment"])}
    r, _ = model.study(**swap)
    np.testing.assert_array_equal(s.x, r.x)
    x = np.arange(200).reshape(100, 2)
    with_x, _ = model.study(**{**data, "embedded": 1}, x=x, query_x=np.zeros((1, 2)))
    np.testing.assert_array_equal(with_x.x[:, 1:-1], s.x)
    np.testing.assert_array_equal(with_x.x[:, [0, -1]], x)
    identifiers = [v["id"] for v in w]
    sorted_rows = prepare(data, identifiers)
    assert sorted_rows["series"] == [rows[i] for i in order(identifiers)]
    bad = data.copy()
    bad.pop("series")
    with pytest.raises(ValueError):
        model.study(**bad)
    bad = data.copy()
    bad.update(series=rows[:45])
    with pytest.raises(ValueError):
        model.study(**bad)


def test_latent_trajectory_recovered_despite_missing_days():
    rng = np.random.default_rng(9241)
    n = 900
    signal = rng.normal(size=n)
    days = np.arange(-5, 1)
    shape = np.array([1, -1, 2, -2, -1, 1])
    histories = [
        {
            "z": [
                (t, b * amp + rng.normal(scale=0.25))
                for t, amp in zip(days, shape, strict=True)
                if rng.random() < 0.6
            ]
        }
        for b in signal
    ]
    reader, _ = Irregular.fit(histories[:700])
    scores = reader.read(histories[700:])[:, list(reader.keep).index(6)]
    keep = np.isfinite(scores)
    assert keep.sum() >= 190
    assert abs(np.corrcoef(signal[700:][keep], scores[keep])[0, 1]) > 0.94
