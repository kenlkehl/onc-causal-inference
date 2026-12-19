"""Contracts for context-fitted objective comparisons and the PFN numeric path."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.longitudinal.note_numbers import chunk_number_mentions, days_to_event_times
from oci.representation_lab.readers import Config, Model, pool, times
from oci.representation_lab.streams import Store, read_shards
from scripts.estimator_lab.pfn_numkm import align, matrix
from scripts.estimator_lab.reader_panel import canonical, estimate


def shard(path, start=0, count=6):
    rng = np.random.default_rng(713)
    lengths = np.resize([1, 2, 3], count)
    n = lengths.sum()
    article = np.concatenate([np.arange(1 - k, 1) for k in lengths]).astype("float32")
    notes = np.repeat(np.arange(n), 2)
    # Two numbers in every note, provided in reverse note order within
    # each patient's history to exercise the stable row/mention join.
    mention = np.concatenate(
        [q[::-1] for q in np.split(notes, np.cumsum(lengths)[:-1] * 2)]
    )
    anchors = np.zeros((len(mention), 384), np.float16)
    anchors[::2, 0] = 1.0
    anchors[1::2, 1] = 1.0
    values = np.arange(len(mention), dtype=np.float32) - 5
    np.savez(
        path,
        identity=json.dumps({"block": count, "group": "develop"}),
        rows=np.arange(start, start + count),
        days=article,
        lengths=lengths,
        counts=np.column_stack([lengths * 2, lengths * 2]),
        chunks=rng.normal(size=(2 * n, 384)).astype(np.float16),
        anchors=anchors,
        values=values,
        mentions=mention,
        keys=(np.arange(len(mention)) % 2).astype("uint64"),
        pos=np.ones(len(mention), "float32"),
        chunk_note=notes,
    )


def test_block_concatenation_alignment_and_load(tmp_path):
    for i in [0, 6]:
        shard(tmp_path / f"{i:06d}.npz", i)
    blocks = list(read_shards(tmp_path, np.arange(12), "develop", block=6))
    joined = Store.concatenate(blocks)
    joined.validate()
    samples = joined.batch([10, 3, 11])
    assert tuple(samples.lengths) == (2, 1, 3)
    np.testing.assert_array_equal(samples.mention_note, np.repeat(np.arange(6), 2))
    np.testing.assert_array_equal(samples.values[:4], np.asarray([11, 12, 9, 10]))
    assert len(samples.chunks) == 12
    np.testing.assert_array_equal(
        times(samples.days, samples.lengths)[:, 2], [1, 0, 1, 1, 0, 0]
    )
    with pytest.raises(ValueError, match="order"):
        list(read_shards(tmp_path, np.arange(12)[::-1], "develop", block=6))
    with pytest.raises(ValueError):
        Store.concatenate([blocks[0], blocks[0]])
    with pytest.raises(ValueError):
        joined.batch([-1])
    joined.chunks[-1, -1] = np.nan
    with pytest.raises(ValueError, match="embedding"):
        joined.validate()


def test_original_number_semantics():
    masked, values = chunk_number_mentions(
        "Patient seen on 01/01/2026. Cr 1.38 mg/dL. Change -3.5 kg."
    )
    assert masked.count("[MASK]") == len(values)
    assert values == (1.38, -3.5)
    a, b = [-66, -29, -29, -1], [-9, 0]
    np.testing.assert_allclose(
        times(np.array(a + b), np.array([4, 2])),
        days_to_event_times(a) + days_to_event_times(b),
        rtol=1e-6,
    )
    with pytest.raises(ValueError):
        times(np.array([-2, -4]), np.array([2]))


def test_only_context_can_fit_numeric_columns(tmp_path):
    path = tmp_path / "tiny.npz"
    shard(path, count=50)
    x = Store.load(path)
    ix = np.random.default_rng(36).permutation(len(x.rows))
    original = matrix(x, ix, 40, "cpu", k=2)
    reordered = matrix(x, np.r_[ix[:40], ix[40:][::-1]], 40, "cpu", k=2)
    np.testing.assert_allclose(
        original, np.vstack([reordered[:40], reordered[40:][::-1]])
    )
    q = ix[-1]
    span = x.mention_ptr[x.patient[q : q + 2]]
    x.values[slice(*span)] = -2.0e5
    x.anchors[slice(*span)] = 0.0
    updated = matrix(x, ix, 40, "cpu", k=2)
    np.testing.assert_allclose(original[:-1], updated[:-1])
    assert np.isfinite(original).sum() >= 80
    with pytest.raises(ValueError):
        align(np.arange(3), np.array([1, 1, 2]))
    with pytest.raises(ValueError):
        x.num_km(ix[:30], ix[29:])


@pytest.mark.parametrize("kind", ["pfn", "masked", "moments"])
def test_text_model_isolation_and_gradients(tmp_path, kind):
    torch.manual_seed(19)
    path = tmp_path / "tiny.npz"
    shard(path)
    store = Store.load(path)
    b = store.batch([1, 2, 3])
    model = Model(Config(kind, width=32, slots=8, targets=4))
    y = model(b)
    y.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    model.eval()
    if kind != "moments":
        # The original summary output is initialized at zero.
        with torch.no_grad():
            model.reader.summary.output.weight.normal_(std=0.04)
    original = model(b)
    again = model(store.batch([3, 1]))
    torch.testing.assert_close(original[[2, 0]], again, rtol=1.0e-4, atol=1.0e-5)
    b.values.add_(19.0)
    changed = model(b)
    assert torch.equal(changed, original) == (kind == "masked")


def test_soft_moments_and_missingness():
    weights = torch.tensor(
        [[100.0, -10.0], [100.0, -10.0], [-200.0, 15.0]], requires_grad=True
    )
    value = torch.tensor([[1.0], [3.0], [9.0]])
    level, mean = pool(weights, (value,), torch.tensor([2, 2, 0]), 3)
    torch.testing.assert_close(mean, torch.tensor([[9.0, 9.0], [0.0, 0.0], [2.0, 2.0]]))
    assert torch.isfinite(level).all()
    mean.sum().backward()
    assert torch.isfinite(weights.grad).all()
    a = np.array([[1, np.nan], [3, 0], [np.nan, np.nan], [43, 33]])
    np.testing.assert_array_equal(canonical(a, 3)[2], [2.0, 0.0, 0.0, 0.0])


def test_panel_prediction_matches_saved_estimator():
    base = (
        Path(__file__).resolve().parents[1]
        / "research_models"
        / "learned_history_large"
    )
    model = network.load(base / "regression.npz")
    rng = np.random.default_rng(60)
    x = rng.normal(size=(100, 4))
    a = np.arange(80) % 2
    y = rng.random(80) < 0.45
    study = Study(x[:80], a, y, x[80:], "binary")
    candidate, weights = estimate(study, model)
    pred = network.predict(study, model)
    np.testing.assert_allclose(
        candidate["selected"], np.column_stack([pred["mu0"], pred["mu1"]])
    )
    assert weights.shape == (4, 14)
    np.testing.assert_allclose(weights.sum(1), 1.0)


def test_ambiguous_dates_and_measured_channels(tmp_path):
    from oci.representation_lab import pairing
    from oci.trajectory_learning.observations import Records
    from scripts.estimator_lab.match_read import audit

    path = tmp_path / "tiny.npz"
    shard(path, count=2)
    store = Store.load(path)
    # Patient 1 carries the same number on another date. Content alone
    # is insufficient to select the correct label for this observation.
    store.values[:] = [0, 1, 1, 1, 1, 9]
    ref = Records.from_series(
        [
            {"a": [(-1, 1), (0, 9)], "b": [(-1, 4)], "constant": [(-1, 1)]},
            {"a": [(0, -0.0)], "b": [(0, 0.0)], "constant": [(0, 1)]},
        ]
    )
    people = np.array([1, 0])
    key = pairing.candidate_channels([ref], [np.array([True, True])], 2)
    assert key == ("a", "b")
    flags = pairing.match(store, ref, people, key)
    np.testing.assert_array_equal(flags, [6, 1, 2, 2, 1, 2])
    # The unknown label remains legal only in the absence of a match.
    logits = torch.zeros((6, 3), requires_grad=True)
    loss = pairing.partial_loss(logits, torch.from_numpy(flags))
    np.testing.assert_allclose(loss.detach(), np.log([1.5, 3, 3, 3, 3, 3]), atol=1.0e-6)
    loss.mean().backward()
    assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        pairing.match(store, ref, [1, 1], key)
    # The same day and channel appearing twice only count once.
    matched = Records.from_series(
        [{"a": [(0, 0.0)]}, {"a": [(-1, 1), (-1, 1), (0, 9)]}]
    )
    summary = audit(pairing.Tagged(matched, None, None), store.rows, ref, people)
    assert summary == [{"key": "a", "predicted": 3, "observed": 3, "intersection": 3}]


def test_cross_record_reader_has_no_structured_inputs(tmp_path):
    from oci.representation_lab import pairing

    path = tmp_path / "store.npz"
    shard(path, count=4)
    s = Store.load(path)
    net = pairing.Tagger(["alpha"])
    with torch.no_grad():
        net.net[-1].weight.zero_()
        net.net[-1].bias.copy_(torch.tensor([0.0, 6.0]))
    first = pairing.predict(net, s, batch=2)
    s.values[:2] += 10.0
    second = pairing.predict(net, s, batch=7)
    np.testing.assert_array_equal(first.score, second.score)
    np.testing.assert_array_equal(first.records.channel, second.records.channel)
    old = pairing.summarize(first)
    new = pairing.summarize(second)
    assert old[0][0, 0] + 10 == pytest.approx(new[0][0, 0])
    for left, right in zip(old, new, strict=True):
        np.testing.assert_allclose(left[1:], right[1:], equal_nan=True)
    assert np.isnan(old[1][0, 0]) and old[1][2, 0] < 0
    # Check within-day duplicates, unknown channel, and abstention.
    np.testing.assert_allclose(old[2].ravel(), np.log1p([1, 2, 3, 1]))
    empty = pairing.predict(net, s, min_probability=1.0)
    level, change, count = pairing.summarize(empty)
    assert np.isnan(level).all() and np.isnan(change).all() and not count.any()
