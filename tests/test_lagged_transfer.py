from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import lagged_inputs
from scripts.estimator_lab import lagged_transfer as transfer


def test_measurement_reader_replay():
    rng = np.random.default_rng(105)
    data = Records.from_series(
        [
            {"anything": list(zip([-4, -3, -1, 0], rng.normal(size=4), strict=True))}
            for i in range(90)
        ]
        + [{}, {"anything": [(-2, 4.0)]}]
    )
    x, _ = lagged_inputs.random_curves.features(data, 70)
    y = lagged_inputs.comparison(data, 70, x)
    assert y.shape == x.shape
    np.testing.assert_array_equal(np.isnan(y), np.isnan(x))
    with pytest.raises(AssertionError):
        lagged_inputs.comparison(data, 70, x + 1.0)


def case():
    rng = np.random.default_rng(12)
    return transfer.reader_trials.Draw(
        np.arange(180) % 2,
        rng.normal(size=180),
        None,
        None,
        rng.normal(size=(60, 2)),
        2.5,
        {"ot": "continuous", "policy": "observed", "law": "contrast", "repeat": 0},
    )


def test_estimator_only_sees_assigned_response():
    n = 180
    rng = np.random.default_rng(45)
    views = {v: rng.normal(size=(240, 11 + i)) for i, v in enumerate(transfer.METHODS)}
    x = case()
    visits = []

    def spy(s, model):
        assert model is None
        assert s.n == n and s.outcome == "continuous"
        np.testing.assert_array_equal(s.y, x.response)
        np.testing.assert_array_equal(s.a, x.treatment)
        visits.append(s)
        return s.query[:, :2]

    a = transfer.assess(views, n, 19, "continuous", x, None, spy)
    b = transfer.assess(
        views,
        n,
        31,
        "continuous",
        replace(x, unit=3.0, target=x.target * 80),
        None,
        spy,
    )
    assert a != b and len(a) == len(b) == 14
    for k, m in enumerate(transfer.METHODS):
        p, q = visits[k], visits[k + 6]
        np.testing.assert_array_equal(p.x, q.x)
        np.testing.assert_array_equal(p.query, q.query)
        np.testing.assert_array_equal(p.x, views[m][:n])
        row = next(y for y in a if y["origin"] == "external" and y["method"] == m)
        err = (views[m][n + 19 :, 0] - x.target[19:, 0]) / x.unit
        np.testing.assert_allclose(row["cmse"], (err**2).mean())


def test_unpaired_and_nonfinite_rejected(tmp_path):
    obs = case()
    z = np.random.default_rng(42).normal(size=(240, 6))
    data = {m: z for m in transfer.METHODS}

    def model(s, m):
        return np.ones((60, 2))

    a = transfer.assess(data, 180, 22, "continuous", obs, None, model)
    _, spec = transfer.marker(SimpleNamespace(out=tmp_path, frozen="A"), 3, False, obs)
    assert len(transfer.verify({"rows": a, "meta": spec}, spec)) == 14
    for wrong in (a[:-1], a + [a[0]], [{**a[0], "dvar": np.nan}, *a[1:]]):
        with pytest.raises(ValueError):
            transfer.verify({"rows": wrong, "meta": spec}, spec)
    with pytest.raises(ValueError):
        transfer.verify({"rows": a, "meta": {**spec, "sample": "X"}}, spec)
    with pytest.raises(ValueError):
        transfer.assess({**data, "bad": z}, 180, 22, "continuous", obs, None, model)
