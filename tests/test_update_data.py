"""Check the separation of calibration patients and context fits."""

from types import SimpleNamespace

import numpy as np
import pytest

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.experts import Predictions
from oci.estimator_lab.study import Study
from scripts.estimator_lab import update_data as storage


def test_responses_have_no_path_to_prediction(monkeypatch):
    rng = np.random.default_rng(535)
    context = Study(
        rng.normal(size=(20, 4)),
        np.arange(20) % 2,
        rng.integers(2, size=20),
        rng.normal(size=(11, 4)),
        "binary",
    )
    scores = Predictions(
        np.ones(120),
        rng.random((11, 2, 14)),
        rng.random((20, 2, 14)),
        (True, True),
        (4, 6, 4),
    )
    m = {"center": np.zeros(120), "sd": np.ones(120), "names": adaptive.NAMES}
    monkeypatch.setattr(network, "channel_weights", lambda *args: np.ones((4, 14)) / 14)
    episode = SimpleNamespace(
        context=context, assigned=np.arange(11) % 2, response=rng.integers(2, size=11)
    )

    def forecast(s):
        assert s is context
        return scores

    monkeypatch.setattr(adaptive, "candidates", forecast)
    monkeypatch.setattr(storage.broad_data, "generate", lambda i, query: episode)
    a = storage.simulate(17, 11, m)
    episode.response = 1 - episode.response
    b = storage.simulate(17, 11, m)
    for name in a.keys() - {"residual"}:
        np.testing.assert_array_equal(a[name], b[name])
    assert (abs(a["residual"] - b["residual"]) > 2.49).all()


def test_blocks_only_contain_inputs_and_one_factual_residual(monkeypatch, tmp_path):
    n = 6

    def fake(i, q, base):
        if not i % 3:
            return None
        return {
            k: np.full(shape, i % 2 if k in ["assigned", "bounded"] else i)
            for k, shape in storage.shapes(q).items()
        }

    monkeypatch.setattr(storage, "simulate", fake)
    meta = {"query": n, "count": 16}
    storage.put(tmp_path / "protocol.json", meta)
    sha = storage.checksum(meta)
    for ix in [0, 8]:
        path = tmp_path / f"batch_{ix:05d}.npz"
        storage.block(path, None, sha, ix, n)
        with pytest.raises(ValueError):
            storage.read(path, "bad", ix, n)
        with pytest.raises(ValueError):
            storage.read(path, sha, ix + 8, n)
    ids, rows = storage.load(tmp_path, sha)
    assert ids.tolist() == [i for i in range(16) if i % 3]
    np.testing.assert_array_equal(rows["residual"][:, 0], ids)
    with pytest.raises(ValueError):
        storage.load(tmp_path, sha, 9)
    with np.load(path) as f:
        items = dict(f)
    np.savez(path, **items, unavailable=np.zeros(n))
    with pytest.raises(ValueError):
        storage.load(tmp_path, sha)
