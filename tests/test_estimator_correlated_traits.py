import numpy as np
import pytest
import torch

from oci.note_learning.correlated import dictionary, fit
from oci.note_learning.events import EventStore, read_notes
from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
from oci.note_learning.records import Histories
from scripts.estimator_lab.trial_summary import pool


def test_basis_can_recover_correlated_traits():
    rng = np.random.default_rng(92)
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    atoms = q[:4]
    atoms[1] = 0.68 * atoms[0] + np.sqrt(1 - 0.68**2) * atoms[1]
    signal = rng.choice([-1.0, 1.0], size=(500, 1)) * atoms[rng.integers(4, size=500)]
    cov = signal + rng.normal(0, 0.012, size=signal.shape)
    d, c, obj = dictionary(cov, 4)
    assert (np.diff(obj) <= 1.0e-7).all()
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1.0e-8)
    assert (np.abs(atoms @ d.T).max(1) > 0.99).all()
    assert np.mean(np.count_nonzero(c, axis=1)) < 1.2
    proj, stats = fit(np.zeros(12), np.eye(12), cov, 3500, count=4)
    assert stats["directions"] == 4 and stats["max_correlation"] > 0.61
    assert proj.transform(np.eye(12)).shape == (12, 4)
    with pytest.raises(ValueError):
        fit(np.zeros(11), np.eye(11), cov, 3500, count=3)
    with pytest.raises(ValueError):
        dictionary(np.zeros((3, 8)), 2)
    with pytest.raises(ValueError):
        dictionary(cov, 3, penalty=-0.5)


def test_cache_gives_same_network_readout():
    rng = np.random.default_rng(1391)
    torch.manual_seed(382)
    raw = Histories(
        rng.integers(2, 45, size=220, dtype=np.uint16),
        np.array([0, 19, 56, 119, 139, 172, 220]),
        np.arange(-6.0, 0.0),
        np.array([0, 1, 4, 6]),
    )
    raw.validate()
    doc = SequenceStore(raw, 45, device="cpu")
    net = FullReader(Architecture(45, dim=8)).eval()
    x = net.predict(doc, patients=2, length=32)
    obs = read_notes(net, doc, length=32, patients=1)
    y = pool(net, EventStore(obs, "cpu"), batch=2)
    np.testing.assert_allclose(x, y, atol=1.0e-5)
