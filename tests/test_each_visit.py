import numpy as np
import pytest
import torch

from oci.note_learning import full_text
from oci.note_learning.records import Histories
from oci.representation_lab import each_visit
from scripts.estimator_lab import visibility, visit_archive


def words():
    rng = np.random.default_rng(70125)
    lengths = np.array([5, 141, 28, 1000, 17, 11, 511])
    return Histories(
        rng.integers(2, 27, lengths.sum(), dtype=np.uint16),
        np.r_[0, lengths.cumsum()],
        -np.arange(7.0),
        np.array([0, 2, 2, 3, 6, 7]),
    )


def test_within_note_values_independent_of_other_visits():
    torch.manual_seed(198)
    net = full_text.FullReader(full_text.Architecture(28, dim=16, width=32)).eval()
    docs = words()
    obs = each_visit.encode(net, docs, tiles=2, patients=1)
    mask = np.array([True, False, False, True, True, False, True])
    cropped = visibility.subset(docs, mask)
    smaller = each_visit.encode(net, cropped, cache=True, patients=3, tiles=8)
    np.testing.assert_allclose(obs.select(mask).features, smaller.features, atol=2e-6)
    np.testing.assert_array_equal(obs.select(mask).patients, smaller.patients)
    owner = np.repeat(np.arange(smaller.n), np.diff(smaller.patients))
    keep = np.diff(smaller.patients) > 0
    store = full_text.SequenceStore(cropped, 28)
    expected = net.predict(store)
    actual = each_visit.pooled(
        net,
        torch.as_tensor(smaller.features),
        torch.as_tensor(smaller.dates).float(),
        torch.as_tensor(owner),
        smaller.n,
    )
    np.testing.assert_allclose(actual.detach().numpy()[keep], expected[keep], atol=1e-5)
    with pytest.raises(ValueError):
        each_visit.encode(net.train(), docs)


def test_visit_identity_and_record_order(tmp_path):
    path = tmp_path / "cache.npz"
    n = words()
    data = each_visit.Visits(np.zeros((7, 8)), n.dates, np.diff(n.ptr), n.patient)
    labels = np.arange(n.n)
    visit_archive.save(path, {"source": "x"}, labels, data)
    visit_archive.read(path, {"source": "x"}, labels)
    with pytest.raises(ValueError):
        visit_archive.read(path, {"source": "x"}, labels[::-1])
    with pytest.raises(ValueError):
        visit_archive.read(path, {"source": "y"}, labels)
    with pytest.raises(ValueError):
        data.select(np.ones(7))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        visit_archive.read(path, {"source": "x"}, labels)
