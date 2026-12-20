"""Falsification controls for the isolated-change orientation."""

import numpy as np
import pytest
import torch

from oci.note_learning import full_text as ft
from oci.note_learning.records import Histories
from oci.representation_lab.evidence_direction import Changes, modify, orient, select


def tiny():
    torch.manual_seed(72)
    net = ft.FullReader(ft.Architecture(vocab=96, dim=12, width=15))
    docs = Histories(
        np.random.default_rng(3).integers(2, 96, 126),
        np.cumsum([0, 43, 23, 3, 8, 17, 32]),
        np.array([-18, -12, -10, -2, -4, 0]),
        np.array([0, 2, 4, 5, 6]),
    )
    return net.eval(), ft.SequenceStore(docs, 96)


@pytest.mark.parametrize("span", [4, 8, 16])
@torch.no_grad()
def test_spans_match_complete_rereading_across_tiles_and_note_boundaries(span):
    net, store = tiny()
    ids = np.arange(4)
    batch = store.pack(ids, 16)
    base, spans, notes = modify(net, batch, span=span, block=3)
    torch.testing.assert_close(base, net(batch))
    assert (spans.note != 2).all()
    assert (spans.start == 16).any()
    sizes = np.diff(store.ptr)
    assert len(spans.note) == sum((v + span - 1) // span for v in sizes if v > span)
    original = store.values.copy()
    for i, (note, start, owner) in enumerate(
        zip(spans.note, spans.start, spans.patient, strict=True)
    ):
        assert owner == batch.owner[note]
        first = int(store.ptr[note]) + int(start)
        store.values[first : min(first + span, store.ptr[note + 1])] = 0
        target = net(store.pack(ids, 16))[owner]
        torch.testing.assert_close(
            spans.delta[i] + base[owner], target, rtol=2e-5, atol=1e-5
        )
        store.values[:] = original
    assert notes.note.tolist() == [0, 1, 2, 3]
    for i, (note, owner) in enumerate(zip(notes.note, notes.patient, strict=True)):
        keep = batch.segment != note
        mask = torch.arange(len(batch.days)) != note
        seg = batch.segment[keep]
        packed = ft.Packed(
            batch.tokens[keep],
            seg - (seg > note).long(),
            batch.owner[mask],
            batch.days[mask],
            batch.n,
        )
        torch.testing.assert_close(notes.delta[i] + base[owner], net(packed)[owner])


def test_only_tiny_notes_and_guards():
    net, store = tiny()
    b = store.pack([1], 16)
    _, spans, notes = modify(net, b, span=8)
    assert spans.delta.shape == (0, 15)
    assert notes.delta.shape == (2, 15)
    sample, counts = select(spans, torch.eye(15), 1, 1)
    assert not len(sample) and counts.tolist() == [0]
    with pytest.raises(ValueError):
        modify(net, b, span=7)
    with pytest.raises(ValueError):
        modify(net.train(), b)


def test_largest_changes_within_patient_after_observable_projection():
    z = torch.arange(5)
    ch = Changes(
        torch.tensor([0, 0, 2, 2, 2]),
        z,
        z,
        torch.tensor([[5.0, 1.0], [1.0, 2.0], [2.0, 4.0], [0.0, 9.0], [100.0, 2.0]]),
    )
    arr, count = select(ch, torch.tensor([[0.0], [1.0]]), 3, 1)
    np.testing.assert_allclose(arr[:, 0], [2.0, 9.0])
    np.testing.assert_array_equal(count, [1, 0, 1])


def test_identifies_interventions_and_transfers_to_new_oblique_mixture():
    rng = np.random.default_rng(819)
    d = 12
    mix = np.linalg.qr(rng.normal(size=(d, d)))[0] @ np.diag(np.linspace(0.3, 2, d))
    a = rng.integers(d, size=1800)
    delta = rng.normal(size=(len(a), 1)) * mix[a]
    fit, path = orient(delta, regularization=0)
    loading = mix @ fit.matrix
    normalized = np.abs(loading) / np.linalg.norm(loading, axis=1, keepdims=True)
    assert normalized.max(1).min() > 0.999
    assert len(np.unique(normalized.argmax(1))) == d
    probe = fit.concentration(rng.normal(size=(d, 1)) * mix)
    assert probe[1] > 2 * probe[0]
    assert np.all(np.diff(path) >= -1e-10)


def test_equivariance_to_hidden_rotation_on_noisy_data():
    rng = np.random.default_rng(6645)
    x = rng.normal(size=(500, 6)) ** 3
    test = rng.normal(size=(17, 6))
    r = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    f, curve = orient(x)
    g, curve2 = orient(x @ r)
    np.testing.assert_allclose(curve, curve2, atol=1e-9)
    np.testing.assert_allclose(test @ f.matrix, test @ r @ g.matrix, atol=1e-9)
    for bad in (np.eye(2)[:1], np.zeros((6, 6)), np.full((8, 4), np.nan)):
        with pytest.raises(ValueError):
            orient(bad)


def test_splits_and_interventions_have_no_cross_patient_leakage():
    from types import SimpleNamespace

    from scripts.estimator_lab.perturb_reader import harvest, linear, pairs, sample

    groups = [("first", np.arange(500)), ("second", np.arange(500, 1100))]
    partitions = sample(groups)
    for (key, tr, va), (name, ids) in zip(partitions, groups, strict=True):
        assert key == name
        assert len(tr) == 128 and len(va) == 32 and not np.intersect1d(tr, va).size
        assert np.isin(np.r_[tr, va], ids).all()
    with pytest.raises(ValueError):
        sample(groups, test=123)
    # Compare entire sets of changes before and after reordering unrelated
    # rows, using the same two patient indices for the difference control.
    cfg = SimpleNamespace(device="cpu")
    net, docs = tiny()
    w, description = linear(cfg, "unlabeled", "toy", 15)
    np.testing.assert_array_equal(w, np.eye(15))
    assert not description
    a = harvest(cfg, net, docs_for_test(docs), np.arange(4), {"map": w}, 73)
    idx = np.array([3, 1, 0, 2])
    b = harvest(cfg, net, docs_for_test(docs), idx, {"map": w}, 73)
    for key in ("span", "note"):
        left, right = a["map", key], b["map", key]
        assert left.shape == right.shape
        for row in left:
            assert np.linalg.norm(right - row, axis=1).min() < 1e-5
    assert a["map", "patient"].shape == a["map", "span"].shape
    diffs = pairs(np.eye(4), [1, 0, 4, 2], 117)
    assert diffs.shape == (7, 4)
    np.testing.assert_allclose(np.sum(diffs**2, axis=1), 2)
    np.testing.assert_array_equal(diffs.argmin(1), [0, 2, 2, 2, 2, 3, 3])


def docs_for_test(store):
    return Histories(store.values, store.ptr, store.days, store.patient)
