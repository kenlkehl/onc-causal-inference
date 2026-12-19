"""A new term can enter a representation without a training label."""

import numpy as np
import pytest

from oci.estimator_lab.phrases import (
    Background,
    PhraseBasis,
    Reader,
    local_terms,
    presence,
)
from scripts.estimator_lab.broad_data import generate
from scripts.estimator_lab.support_data import sample


def notes(text):
    return [
        {"day_from_index": -5.0, "text": text},
        {"day_from_index": -2.0, "text": "Other information"},
    ]


def test_vocabulary_only_uses_other_records_and_context(tmp_path):
    records = [notes("Orival observed") if i % 2 else notes("Local findings") for i in range(64)]
    bg = Background.learn([notes("Local findings")] * 48)
    file = tmp_path / "counts.npz"
    bg.save(file)
    bg = Background.load(file)
    read = Reader()
    corpus = [read(z) for z in records]
    words, x, s, m = local_terms(corpus, bg)
    q = presence(words, [read(notes("Local findings"))[0]])
    np.testing.assert_array_equal(q[0], x[0])
    for method in ("cluster", "contrast", "terms"):
        h = PhraseBasis.learn(words, x, s, m, width=4, method=method)
        current = h.transform([notes("Orival observed")])
        actual = h.project(x, words)
        np.testing.assert_allclose(current[0], actual[1])
        assert np.linalg.norm(current[0] - actual[0]) > 1.0
        np.testing.assert_allclose(
            h.transform([notes("Orival observed"), notes("never before seen")])[0], current[0]
        )
    with pytest.raises(ValueError):
        read([{"text": "later", "day_from_index": 1}])


def test_count_only_once_per_patient_and_once_per_note():
    read = Reader()
    keys, b = read(notes("Repeated repeated repeated"))
    assert not b.any()
    other = [{"text": "Repeated repeated", "day_from_index": -1}] * 2
    keys, b = read(other)
    assert b.all()
    assert len(keys) == len(np.unique(keys))


def test_scarce_group_training_does_not_modify_factual_answer():
    for j in [0, 1, 2]:
        e = sample(j, query=84)
        original = generate(2045358 + j, query=84)
        s = e.context
        assert s.n <= original.context.n
        assert min(s.a.sum(), s.n - s.a.sum()) <= 276
        assert s.outcome == original.context.outcome
        assert s.x.shape[1] >= original.context.x.shape[1]
        np.testing.assert_array_equal(e.assigned, original.assigned)
        np.testing.assert_array_equal(e.response, original.response)
