"""Tests of blind measurement learning. Matching to latent variables is diagnostic only."""

import numpy as np
import pytest

from oci.estimator_lab.language_bridge import bridge, map_groups, signatures, strata
from oci.estimator_lab.phrase_groups import PhraseGroups, align, indicators, vocabulary
from oci.estimator_lab.shared_language import conditioned
from scripts.estimator_lab.hints import alignment
from scripts.estimator_lab.oblique import sentences, simulate


def test_measurements_from_patient_specific_styles():
    n = 1900
    a = simulate(2, n, 180, style=0.87)
    b = simulate(2, n, 180, style=0.5)
    np.testing.assert_array_equal(a.hidden, b.hidden)
    np.testing.assert_array_equal(a.estimate, b.estimate)
    assert a.changed == b.changed and a.context != b.context
    assert not (set(sentences()[:, :, :, 2].ravel()) & set(sentences()[:, :, :, :2].ravel()))
    m = PhraseGroups.fit(a.context)
    assert 1 <= len(m.model.bias) <= 32
    got = m.transform(a.context + a.usual)
    assert np.mean(alignment(a.estimate, got, n) ** 2) > 0.72
    np.testing.assert_allclose(got[n : n + 1], m.transform(a.usual[:1]), atol=1.0e-8)
    # There are no shared complete phrases at all.
    assert np.ptp(m.transform(a.changed), axis=0).max() < 1.0e-10
    other = PhraseGroups.fit(a.context)
    np.testing.assert_allclose(other.transform(a.usual), got[n:], atol=1.0e-8)
    assert m.transform([]).shape == (0, got.shape[1])


def test_exclusive_and_constant_terms_and_support_limits():
    rows = [
        {"one named phrase", "common statement"},
        {"another named phrase", "common statement"},
    ] * 18
    keys = vocabulary(rows)
    assert keys == vocabulary(list(reversed(rows))) == ["another named phrase", "one named phrase"]
    np.testing.assert_array_equal(indicators(rows, keys).toarray().sum(1), np.ones(len(rows)))
    assert PhraseGroups.learn(rows) is None
    assert PhraseGroups.fit([None] * 20) is None
    with pytest.raises(ValueError, match="constant"):
        conditioned(np.ones((20, 3)))
    with pytest.raises(ValueError, match="number of patients"):
        PhraseGroups.learn(rows[:3])
    with pytest.raises(ValueError, match="pretreatment"):
        PhraseGroups.fit([[{"text": "follow up report", "day_from_index": 2}]] + ([[]] * 21))


def test_embedding_extension_is_local_and_can_abstain():
    ref = np.eye(64)
    new = np.stack([ref[0], np.zeros(64), ref[2]])
    score = align(ref, new)
    np.testing.assert_allclose(score[:1], align(ref, new[:1]), atol=1.0e-8)
    assert score[0, 0] > 0.99 and score[1].sum() < 0.25 and score[2, 2] > 0.99
    assert np.all((0 < score.sum(1)) & (score.sum(1) < 1))
    with pytest.raises(ValueError):
        align(ref, new, reject=10)


def test_shape_safe_alignment_sign_and_permutation():
    rng = np.random.default_rng(71)
    base = rng.normal(size=(60, 256))
    first = np.zeros((60, 5))
    for j in range(5):
        first[j * 12 : (j + 1) * 12, j] = np.tile([1, -1], 6)
    order = rng.permutation(5)
    signs = rng.choice([-1.0, 1.0], size=5)
    a, b, s = map_groups(signatures(base, first), signatures(base, first[:, order] * signs))
    np.testing.assert_array_equal(a, order[b])
    np.testing.assert_array_equal(s, signs[b])
    x = rng.binomial(1, 0.4, (800, 60))
    assert strata(x) is None
    assert bridge(x, base) is None
    with pytest.raises(ValueError):
        bridge(x, base[:-1])


def test_two_disjoint_vocabs_without_trait_names():
    rng = np.random.default_rng(178)
    n = 2304
    x = rng.binomial(1, 0.5, (n, 8))
    k = np.arange(8).repeat(7)
    reports = np.where(rng.random((n, len(k))) < 0.86, x[:, k], 1 - x[:, k])
    author = rng.binomial(1, 0.5, (n, 1))
    columns = np.column_stack((author * reports, (1 - author) * reports))
    # A toy anonymous semantic representation in two wordings.
    v = rng.normal(size=(len(k), 128))
    z = np.vstack((v, v + rng.normal(scale=0.2, size=v.shape)))
    linked = bridge(columns[:1904], z)
    assert linked is not None
    measured = linked.transform(columns)
    assert np.mean(alignment(x, measured, 1904) ** 2) > 0.75
