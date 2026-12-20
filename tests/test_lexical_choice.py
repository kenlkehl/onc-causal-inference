import numpy as np
import pytest

from oci.note_learning.records import Histories
from oci.representation_lab import lexical_choice as lex
from scripts.estimator_lab.lexical_choice import clock


def history(rows):
    docs = [z for r in rows for z in r]
    return Histories(
        np.array([x for doc in docs for x in doc], dtype=np.uint16),
        np.cumsum([0, *map(len, docs)]),
        -np.ones(len(docs)),
        np.cumsum([0, *map(len, rows)]),
    )


def test_context_ignores_query_and_boundaries():
    data = [[[3, 5, 4], [7]], [[3, 6, 4], [7]], [[3, 5, 4]], [[3, 5, 4]]]
    more = [[[3, 8, 4], [7, 3, 5, 4]], []]
    h = history(data + more)
    keys, words = lex.sample(h, 4, 9, 100, 1)
    assert len(keys) == 14 and 8 not in words
    assert list(keys[:4]) == [95, 34, 59, 99]
    m, c = lex.Dictionary.fit(h, 4, 9)
    np.testing.assert_array_equal(m.topics, [34])
    np.testing.assert_array_equal(m.choices, [[5, 6, -1, -1]])
    np.testing.assert_allclose(m.prob, [[0.75, 0.25, 0, 0]])
    np.testing.assert_equal(c[-2:], [[[1, 0, 0, 0, 2]], [[0, 0, 0, 0, 0]]])
    a, _ = lex.Dictionary.fit(history(data), 4, 9)
    np.testing.assert_allclose(m.transform(h), a.transform(h))
    np.testing.assert_allclose(m.transform(h)[-2:], m.transform(history(more)))
    np.testing.assert_allclose(m.transform(h)[-1], 6)


def test_multinomial_centering_and_residuals():
    counts = np.array([[[2, 0, 2]], [[0, 2, 2]], [[1, 1, 2]]])
    p, c = lex.train_prob(counts)
    x = lex.values(counts, p, c, condition=True) - 6
    np.testing.assert_allclose(x, [[1, -1], [-1, 1], [0, 0]])
    with pytest.raises(ValueError):
        lex.train_prob(counts + 1)
    with pytest.raises(ValueError):
        lex.values(counts, p, c * 0, condition=True)


def test_reduced_vectors_are_blind_to_query_mix():
    rng = np.random.default_rng(163021)
    base = [
        [
            [3, int(rng.integers(7, 11)), 4, int(rng.integers(7, 11)), 2]
            for j in range(3)
        ]
        for i in range(80)
    ]
    a, _ = lex.encode(history(base), 76, 12, width=3, size=10)
    b, _ = lex.encode(history(base + [[[11]] * 20]), 76, 12, width=3, size=10)
    for key in ("view_choice", "view_counts"):
        np.testing.assert_allclose(a[key], b[key][:80], atol=1e-5)
        assert np.isfinite(a[key]).all()
    with pytest.raises(ValueError):
        lex.Dictionary.fit(history(base), 76, 4)


def test_separate_calendar_does_not_use_previous_models(tmp_path):
    path = tmp_path / "c.npz"
    rng = np.random.default_rng(3211)
    x = rng.normal(size=(12, 52))
    ids = np.arange(12)
    for v in (-1, 1):
        np.savez(path, rows=ids, visits=x, scale128=v * np.ones((12, 128)))
        np.testing.assert_array_equal(clock(path, ids), x)
    with pytest.raises(AssertionError):
        clock(path, ids[::-1])
