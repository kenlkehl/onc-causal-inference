"""Deterministic transport fixtures independent of the optional offline weights."""

from __future__ import annotations

import numpy as np
import pytest

from oci.swarm_pipeline import phrase_transport as pt
from oci.swarm_pipeline.neural_text import FrozenClinicalNoteEmbedder
from oci.swarm_pipeline.phrase_factors import fit_sentence_factors, sentence_set
from oci.swarm_pipeline.schema import PatientHistory, PatientNote


def _sets(*texts):
    return tuple(
        sentence_set(PatientHistory(notes=(PatientNote(-2.0, "visit", text),)))
        for text in texts
    )


def _fixture():
    # Deliberately let the training-only PCA choose the orientation.
    train = _sets("alpine. ridge.", "coastal. shore.") * 24
    vectors = {
        "alpine": (1, 0.15, 0),
        "ridge": (1, -0.15, 0),
        "coastal": (-1, 0.15, 0),
        "shore": (-1, -0.15, 0),
        "peak": (1, 0, 0),
        "beach": (-1, 0, 0),
        "unrelated": (0, 0, 1),
        "blank": (0, 0, 0),
    }
    return train, vectors


def _project(train, evaluation, vectors):
    args = fit_sentence_factors(train, evaluation, return_known=True)
    return pt.project_unseen_factors(
        train, evaluation, *args, encode=vectors.__getitem__
    )


def test_transfers_sign_and_preserves_exact_evidence_and_inputs():
    train, vectors = _fixture()
    ev = _sets(
        "peak", "beach", "alpine. unencoded.", "coastal.", "peak. beach.", "", "blank"
    )
    args = fit_sentence_factors(train, ev, return_known=True)
    before = tuple(a.copy() for a in args)
    z, zq, _, known = args
    assert z.shape == (len(train), 1)
    result = pt.project_unseen_factors(train, ev, *args, encode=vectors.__getitem__)
    assert result[0, 0] * z[0, 0] > 0.5
    assert result[1, 0] * z[1, 0] > 0.5
    np.testing.assert_array_equal(result[known], zq[known])
    np.testing.assert_allclose(result[4:], 0.0, atol=1e-14)
    assert not np.shares_memory(result, zq)
    for arr, original in zip(args, before, strict=True):
        np.testing.assert_array_equal(arr, original)


def test_batch_reordering_composition_duplication_and_sign_reversal():
    train, vectors = _fixture()
    ev = _sets("peak. peak!", "beach.", "unrelated.", "peak.", "peak. beach.")
    scores = fit_sentence_factors(train, ev, return_known=True)
    z, zq, tk, qk = scores
    full = _project(train, ev, vectors)
    np.testing.assert_array_equal(full[0], full[3])
    np.testing.assert_array_equal(full[2], 0.0)
    order = [2, 0, 3, 0, 4, 2, 1]
    reordered = _project(train, tuple(ev[i] for i in order), vectors)
    np.testing.assert_array_equal(reordered, full[order])
    for i, row in enumerate(ev):
        np.testing.assert_array_equal(_project(train, (row,), vectors)[0], full[i])
    perm = np.random.default_rng(1).permutation(len(train))
    permuted = pt.project_unseen_factors(
        tuple(train[i] for i in perm),
        ev,
        z[perm],
        zq,
        tk[perm],
        qk,
        encode=vectors.__getitem__,
    )
    np.testing.assert_array_equal(permuted, full)
    reversed_sign = pt.project_unseen_factors(
        train, ev, -z, -zq, tk, qk, encode=vectors.__getitem__
    )
    np.testing.assert_array_equal(reversed_sign, -full)


def test_empty_known_rare_and_unreplicated_rows_need_no_encoder():
    train, _ = _fixture()
    with_rare = (train[0] | {"rare"},) + train[1:]
    for tr, ev in [
        ((), _sets("unknown.")),
        (train, ()),
        (train, _sets("", "alpine", "coastal. novel.")),
        (with_rare, _sets("rare.")),
        (_sets("red", "green") * 20, _sets("novel.")),
    ]:
        original = fit_sentence_factors(tr, ev)[1]
        np.testing.assert_array_equal(_project(tr, ev, {}), original)


def test_degenerate_and_invalid_encoder_results():
    train, vectors = _fixture()
    ev = _sets("peak")
    np.testing.assert_array_equal(
        _project(train, ev, dict.fromkeys(vectors, (0.5, 0.5))), 0.0
    )
    with pytest.raises(ValueError, match="dimension"):
        _project(train, ev, dict(vectors, peak=(1.0,)))
    with pytest.raises(ValueError, match="finite"):
        _project(train, ev, dict(vectors, peak=(np.nan, 0.0, 0.0)))
    args = fit_sentence_factors(train, ev, return_known=True)
    with pytest.raises(ValueError, match="Mismatched"):
        pt.project_unseen_factors(train, (), *args, encode=vectors.__getitem__)


def test_fixed_encoder_memoizes_by_content_and_copies_results(monkeypatch):
    seen = []

    def fake(texts):
        seen.extend(texts)
        return np.array([[3.0, 4.0] for s in texts])

    def factory(**kwargs):
        assert kwargs["device"] == "cpu" and kwargs["precision"] == "fp32"
        assert kwargs["batch_size"] == 1 and not kwargs["use_global_cache"]
        assert not kwargs["strip_markdown"]
        return FrozenClinicalNoteEmbedder(encode_fn=fake, **kwargs)

    monkeypatch.setattr(pt, "FrozenClinicalNoteEmbedder", factory)
    encoder = pt.SentenceEncoder()
    encoder("first")[:] = -2
    encoder("second")
    np.testing.assert_allclose(encoder("first"), (0.6, 0.8))
    assert seen == ["first", "second"]


def test_topics_do_not_vote_when_affinity_is_below_the_training_prior():
    train = (
        _sets(
            "alpine. ridge. french. spanish.",
            "alpine. ridge. finnish. swedish.",
            "coastal. shore. french. spanish.",
            "coastal. shore. finnish. swedish.",
        )
        * 24
    )
    ev = _sets("peak.", "italian.", "peak. italian.", "unknown.")
    vectors = {}
    for name in ("alpine", "ridge", "peak"):
        vectors[name] = (3, 0, 2, 0, 0)
    for name in ("coastal", "shore"):
        vectors[name] = (3, 0, -2, 0, 0)
    for name in ("french", "spanish", "italian"):
        vectors[name] = (0, 3, 0, 2, 0)
    for name in ("finnish", "swedish"):
        vectors[name] = (0, 3, 0, -2, 0)
    vectors["unknown"] = (0, 0, 0, 0, 1)
    z, *_ = fit_sentence_factors(train, ev, return_known=True)
    projected = _project(train, ev, vectors)
    assert projected.shape == (4, 2)
    assert (np.count_nonzero(projected[:2], axis=1) == 1).all()
    assert (projected[2] * z[0] > 0.3).all()
    np.testing.assert_array_equal(projected[2], projected[0] + projected[1])
    np.testing.assert_allclose(projected[3], 0.0, atol=1e-14)


def test_sentence_initialization_preserves_the_downstream_torch_stream(monkeypatch):
    torch = pytest.importorskip("torch")

    class Lazy:
        def __init__(self, **kwargs):
            self.called = False

        def encode_texts(self, texts):
            if not self.called:
                # An underlying model can initialize weights before loading
                # its frozen checkpoint for the first unseen query.
                self.called = True
                torch.rand(10)
            return np.array([[1.0, 0.5]]), None

    monkeypatch.setattr(pt, "FrozenClinicalNoteEmbedder", Lazy)
    encoder = pt.SentenceEncoder()
    state = torch.get_rng_state()
    encoder("previously unseen topic")
    assert torch.equal(torch.get_rng_state(), state)
