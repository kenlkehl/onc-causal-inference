from argparse import Namespace

import numpy as np
import pytest

from scripts.estimator_lab import blind_axes as orientation


def test_fit_has_no_reference_inputs():
    rng = np.random.default_rng(138)
    x = rng.uniform(-1.0, 1.0, size=(300, 13))
    q = rng.normal(size=(41, 13))
    r = orientation.learn(x)
    assert set(r) == {
        "center",
        "start",
        "rotate",
        "check",
        "low",
        "high",
        "relative",
        "chosen",
        "exact",
        "initial_loss",
        "final_loss",
    }
    for method in orientation.METHODS:
        v = orientation.apply(q, r, method)
        np.testing.assert_allclose(
            orientation.apply(q[:1], r, method), v[:1], atol=1.0e-10
        )
        np.testing.assert_allclose(
            np.linalg.norm(v[1:] - v[:1], axis=1), np.linalg.norm(q[1:] - q[:1], axis=1)
        )
    with pytest.raises(ValueError):
        orientation.apply(q, {**r, "check": np.eye(q.shape[1]) * 2}, "check")
    with pytest.raises(ValueError):
        orientation.apply(q, r, "start", merge=True)


def test_assignment_is_fitted_on_context():
    rng = np.random.default_rng(139)
    x = rng.normal(size=(1024, 9))
    p = rng.permutation(x.shape[1])
    u = rng.normal(size=(300, 9))
    match = orientation.diagnostic((x[:, p], -u[:, p], x, u))
    np.testing.assert_allclose(match, 1.0)
    missed = orientation.diagnostic((x, u[:, p], x, u))
    assert np.mean(missed) < 0.6


def test_axis_files_verify_fitted_contents(tmp_path, monkeypatch):
    rng = np.random.default_rng(88134)
    x = rng.normal(size=(235, 9))
    q = rng.normal(size=(64, 9))
    key = ("soft", 0, len(x))
    monkeypatch.setattr(orientation, "keys", lambda: iter([key]))
    monkeypatch.setattr(
        orientation, "pair", lambda root, item: (x, q, np.sign(x), np.sign(q))
    )
    a = Namespace(root=tmp_path, out=tmp_path, indices=[0], frozen="freeze")
    orientation.make(a)
    state, rows = orientation.restore(tmp_path, key, a.frozen)
    assert len(rows) == 4
    orientation.summarize(a)
    assert len((tmp_path / "summary/recovery.csv").read_text().splitlines()) == 5
    path, _ = orientation.paths(tmp_path, key)
    np.savez(path, **{**state, "low": state["low"] + 1.0})
    with pytest.raises(ValueError, match="unexpected"):
        orientation.make(a)


def test_key_coverage():
    keys = list(orientation.keys())
    assert len(keys) == len(set(keys)) == 36
    for n in (4096, 20480):
        assert ("soft", 0, n) in keys
    assert len([k for k in keys if k[0] == "artificial"]) == 24
