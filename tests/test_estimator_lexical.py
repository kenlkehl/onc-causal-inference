"""Schematic words are invented to exercise discovery without a clinical list."""

import numpy as np
import pytest
import torch

from oci.estimator_lab.lexical import LexicalEncoder
from oci.estimator_lab.orient import Orientation
from oci.estimator_lab.tokens import Vocabulary, tokenize


def toy(text="UNFAMILIAR"):
    return [
        {"text": text + " 3.75 score.", "day_from_index": -30},
        {"text": text + " 2.05 score.", "day_from_index": -10},
    ]


def test_unknown_numeric_name():
    (wid, nid, values, ptr), _day = tokenize(toy())
    assert len(np.unique(nid)) == 4 and ptr.shape == (3, 2)
    np.testing.assert_allclose(values[:4], np.arcsinh(3.75), rtol=1e-6)
    vocab = Vocabulary(np.unique(wid), np.unique(nid), 3)
    views = vocab.transform(toy(), np.random.default_rng(17))
    assert views.shape == (3, vocab.dimension)
    full = vocab.transform(toy("unfamiliar")[::-1])
    np.testing.assert_allclose(full, views[:1], rtol=1e-5, atol=1e-6)
    nums = full[0, -24:-4].reshape(-1, 5)
    np.testing.assert_allclose(nums[:, 2], np.arcsinh(2.05), rtol=1e-6)
    np.testing.assert_allclose(nums[:, 3], np.arcsinh(2.05) - np.arcsinh(3.75), rtol=1e-6)
    with pytest.raises(ValueError):
        vocab.transform([{"text": "xx", "day_from_index": 1}])
    with pytest.raises(ValueError):
        vocab.transform([])


def test_release_roundtrip(tmp_path):
    notes = toy()
    (wid, nid, _, _), _ = tokenize(notes)
    vocab = Vocabulary(np.unique(wid), np.unique(nid), 3)
    net = LexicalEncoder(vocab, 5, 12).eval()
    z = net.encode([notes, toy("new measurement")])
    net.save(tmp_path / "net.pt")
    other = LexicalEncoder.load(tmp_path / "net.pt")
    np.testing.assert_allclose(z[:1], other.encode([notes]), atol=1.0e-6)
    assert torch.isfinite(net(torch.tensor(vocab.transform(toy("new measurement"))))).all()


def test_sparse_study_reorientation(tmp_path):
    # Orthogonal unknown directions of a spherical distribution can be
    # recovered when there is independent external information.
    rng = np.random.default_rng(3416)
    n, d = 4000, 6
    u = np.linalg.qr(rng.normal(size=(d, d)))[0]
    x = rng.normal(size=(n, d))
    source = rng.integers(0, d, size=100)
    noisy_tasks = np.sign(x[:, source] + rng.normal(size=(n, len(source))))
    model = Orientation.learn(x @ u, noisy_tasks, np.zeros(n))
    model.save(tmp_path / "axes.npz")
    q = rng.normal(size=(1200, d))
    out = Orientation.load(tmp_path / "axes.npz").apply(q @ u)
    r = np.corrcoef(q.T, out.T)[:d, d:]
    assert np.abs(r).max(1).min() > 0.94
    with pytest.raises(ValueError):
        Orientation.learn(x[:-1], noisy_tasks, np.zeros(n))
