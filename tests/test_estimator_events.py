import numpy as np
import pytest
import torch

from oci.note_learning.events import (
    EventConfig,
    EventReader,
    EventStore,
    EventTasks,
    Observations,
    moments,
    read_notes,
)
from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
from oci.note_learning.records import Histories


def test_temporal_moments_match_direct_computation():
    torch.manual_seed(237)
    w = torch.randn(5, 3)
    t = torch.randn(5, 1)
    x = torch.randn(5, 3)
    owner = torch.tensor([0, 0, 0, 1, 1])
    actual = moments(w, x, t, owner, 2)
    for i in (0, 1):
        ix = owner == i
        p = torch.softmax(w[ix], 0)
        a = x[ix]
        b = t[ix]
        mu = (a * p).sum(0)
        nu = (b * p).sum(0)
        expected = torch.cat(
            [
                torch.logsumexp(w[ix], 0),
                mu,
                nu,
                ((a - mu) ** 2 * p).sum(0),
                ((b - nu) ** 2 * p).sum(0),
                ((a - mu) * (b - nu) * p).sum(0),
            ]
        )
        torch.testing.assert_close(actual[i], expected)


def test_no_time_ablation_note_reordering_and_gradient():
    torch.manual_seed(318)
    rng = np.random.default_rng(728)
    z = rng.normal(size=(12, 8)).astype(np.float32)
    times = -rng.uniform(0, 800, size=12)
    ptr = np.array([0, 5, 5, 7, 12])
    data = Observations(z, times, ptr)
    store = EventStore(data, "cpu")
    order = np.r_[4, 1, 0, 2, 3, 6, 5, 8, 9, 7, 11, 10]
    reverse = EventStore(Observations(z[order], times[order], ptr), "cpu")
    later = EventStore(Observations(z, times - 60, ptr), "cpu")
    for use in (True, False):
        config = EventConfig(8, width=12, units=16, clocks=6, dates=use)
        net = EventReader(config).eval()
        a = net.predict(store)
        b = net.predict(reverse, batch=1)
        ix = np.array([0, 2, 3])
        np.testing.assert_allclose(a, b, atol=2.0e-5, rtol=1.0e-5)
        assert np.isnan(a[1]).all() and np.isfinite(a[ix]).all()
        c = net.predict(later)
        assert np.allclose(c[ix], a[ix]) != use
        if use:
            model = EventTasks(config, 7)
            model(store, ix).square().mean().backward()
            for p in (model.reader.omega, model.reader.events[0].weight, model.heads.weight):
                assert p.grad.isfinite().all() and p.grad.norm() > 0
    with pytest.raises(ValueError):
        EventStore(Observations(z, -times, ptr), "cpu")
    with pytest.raises(ValueError):
        store.select([1])


def test_complete_notes_from_frozen_cnn_do_not_cross_patient_boundaries():
    torch.manual_seed(627)
    docs = Histories(
        np.random.default_rng(985).integers(2, 45, size=125, dtype=np.uint16),
        np.array([0, 7, 51, 62, 125]),
        np.array([-9.0, -6.0, -3.0, 0.0]),
        np.array([0, 2, 2, 3, 4]),
    )
    docs.validate()
    encoder = FullReader(Architecture(45, dim=8)).eval()
    a = read_notes(encoder, SequenceStore(docs, 45, device="cpu"), length=8, limit=2, patients=2)
    b = read_notes(encoder, SequenceStore(docs, 45, device="cpu"), length=64, limit=47, patients=4)
    np.testing.assert_allclose(a.X, b.X, atol=2e-5)
    np.testing.assert_array_equal(a.ptr, docs.patient)
    np.testing.assert_array_equal(a.days, docs.dates)
    isolated = docs.subset(np.array([3]))
    u = read_notes(encoder, SequenceStore(isolated, 45, device="cpu"), length=16)
    np.testing.assert_allclose(u.X[0], a.X[-1], atol=2.0e-5)
