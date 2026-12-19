"""Hard negatives and new-patient checks for learning unlabeled indicators."""

import numpy as np
import pytest

from oci.estimator_lab.inventory import (
    WordInventory,
    candidates,
    coordinates,
    extract,
    shrink_graph,
    table,
)
from scripts.estimator_lab.hints import alignment, histories


def record(t, day=-4):
    return [{"day_from_index": day, "text": t}]


def test_unique_case_insensitive_local_presence():
    a = extract(record("First FIRST second 11.5") + record("first", -12))
    b = extract(record("second 4456 first"))
    np.testing.assert_array_equal(a, b)
    assert len(a) == 2
    words = [a, b, extract(record("FIRST")), extract(None)] * 7
    keys = candidates(words)
    assert len(keys) == 2
    assert set(keys) == set(a)
    x = table(keys, words)
    np.testing.assert_array_equal(x.sum(1), [2, 2, 1, 0] * 7)
    np.testing.assert_array_equal(keys, candidates(words[::-1]))
    with pytest.raises(ValueError, match="pretreatment"):
        extract(record("latest", 1))
    with pytest.raises(ValueError, match="pretreatment"):
        extract(record("latest", np.nan))


def test_coherence_weight_interprets_noise_as_background():
    r = np.array([[0.0, 0.6, 0], [0.6, 0, 0.1], [0, 0.1, 0]])
    d = np.full_like(r, 0.1)
    w = shrink_graph(r, d, 0.25)
    assert w[2] == 1 and 0 < w[1] < w[0] < 1
    np.testing.assert_allclose(shrink_graph(d, d, 0.25), np.ones(3))
    with pytest.raises(ValueError):
        shrink_graph(r, d, 0.0)


def test_repeated_terms_alone_cannot_create_evidence():
    # Every word in a boilerplate paragraph has the same presence.
    x = np.tile(np.arange(600).reshape(-1, 1) % 2, (1, 32))
    x[:, 16:] = 1 - x[:, 16:]
    assert coordinates(x).transform(x).shape == (600, 0)
    assert WordInventory.fit([record("stable")] * 28) is None
    with pytest.raises(ValueError):
        coordinates(np.full((50, 3), 0.5))
    with pytest.raises(ValueError):
        coordinates(x, cutoff=np.inf)
    with pytest.raises(ValueError):
        WordInventory.fit([record("not enough")] * 12)


def test_blind_cues_in_competing_documentation_blocks():
    n = 1600
    s = histories(72103, n, 0.765, q=256, themes=6, clues=10, width=160, ragged=True)
    rng = np.random.default_rng(925)
    words = [f"common{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(120)]
    nuisance = rng.binomial(1, 0.5, (n + 256, 5)).repeat(24, axis=1)
    nuisance ^= rng.binomial(1, 0.18, nuisance.shape)
    notes = [
        doc + record(" ".join(np.asarray(words)[w.astype(bool)]))
        for doc, w in zip(s.notes, nuisance, strict=True)
    ]
    model = WordInventory.fit(notes[:n])
    y = model.transform(notes)
    assert y.shape[1] <= 32
    assert np.mean(alignment(s.mean, y, n) ** 2) > 0.85
    np.testing.assert_allclose(model.transform(notes[n : n + 1]), y[n : n + 1], atol=1.0e-8)
    np.testing.assert_array_equal(model.transform([]).shape, (0, y.shape[1]))
