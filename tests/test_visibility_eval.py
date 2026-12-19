from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from scripts.estimator_lab import visibility_eval as ev
from scripts.estimator_lab.development import Example


def setup():
    rng = np.random.default_rng(59081)
    x = rng.normal(size=(205, 10))
    a = rng.integers(0, 2, 182)
    y = (x[:182, 3] + rng.normal(size=182) + 0.5 * a > 0).astype(float)
    s = Study(x[:182], a, y, x[182:], "binary")
    masks = {
        m: x + rng.normal(scale=0.3, size=x.shape) for m in ev.visibility.SCENARIOS
    }
    masks["fragment"][::9] = np.nan
    return Example(s, rng.random(size=(23, 2)), 1.0, {}), masks


def test_fit_observes_only_one_outcome_per_regression_patient(monkeypatch):
    ex, z = setup()
    calls = []

    def runner(s, model):
        assert s.n == 120
        np.testing.assert_array_equal(s.y, ex.study.y[:120])
        np.testing.assert_array_equal(s.a, ex.study.a[:120])
        calls.append(len(s.query))
        return 0.4 + np.nan_to_num(s.query[:, 1:3]) * 0.07

    target = ex.target.copy()
    a = ex.study.a.copy()
    a[120:] = 1.0 - a[120:]
    y = ex.study.y.copy()
    y[120:] = 1.0 - y[120:]
    other = replace(
        ex,
        study=replace(ex.study, a=a, y=y, query=ex.study.query + 0.1),
        target=target + 33.0,
    )
    past = ev.training(ex.study, 120)
    fut = ev.training(other.study, 120)
    u, _ = ev.forecast(past, z, None, predict=runner)
    v, _ = ev.forecast(fut, z, None, predict=runner)
    assert calls == [62 * 4 + 23 * 3, 23, 23, 23] * 2
    for m in ev.visibility.SCENARIOS:
        for k in u[m]:
            np.testing.assert_array_equal(u[m][k], v[m][k])
    with pytest.raises(ValueError):
        ev.forecast(past, dict(z, lag=z["lag"][:-1]), None, predict=runner)


def test_stacked_queries_are_independent():
    ex, z = setup()
    model = network.load(Path("research_models/learned_history_large/regression.npz"))
    base = ev.training(ex.study, 120)
    other = {k: x.copy() for k, x in z.items()}
    for k, x in other.items():
        x[-22:] = 900.0
    u, info = ev.forecast(base, z, model)
    v, other_info = ev.forecast(base, other, model)
    for m in ev.visibility.SCENARIOS:
        np.testing.assert_allclose(
            list(info[m].values()), list(other_info[m].values()), rtol=1e-7, atol=1e-8
        )
        for k in u[m]:
            np.testing.assert_allclose(u[m][k][0], v[m][k][0], rtol=1e-7, atol=1e-8)


def test_redacted_only_with_partial_only_features(monkeypatch):
    ex, z = setup()
    old = ex.study
    y = old.y.copy()
    y[120:] = 1.0 - y[120:]
    other = replace(
        ex, target=ex.target + 3.0, study=replace(old, query=old.query + 0.45, y=y)
    )
    model = network.load(Path("research_models/learned_history_large/regression.npz"))
    a, _ = ev.work(ex, z, model, k=120)
    b, _ = ev.work(other, z, model, k=120)
    assert set(a) == {m + "_" + k for m in ev.visibility.SCENARIOS for k in ev.METHODS}
    for name, arr in a.items():
        assert arr.shape == (23, 2) and np.isfinite(arr).all()
        if name.endswith("complete"):
            assert not np.allclose(arr, b[name])
        else:
            np.testing.assert_allclose(arr, b[name])
