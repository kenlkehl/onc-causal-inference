"""Unlabeled lexical groups must generalize to unseen sentences."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from oci.estimator_lab.group_words import StatementGroups, orient


def test_separate_synonyms_from_alternatives():
    signs = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0])
    edges = np.not_equal.outer(signs, signs).astype(float)
    mask = np.ones_like(edges, bool)
    p, q = orient(mask, edges, signs)
    assert (np.sign(p) == signs).all()
    assert q.min() > 0.9
    # With a single mention the partition is unidentified.
    p, q = orient(mask, 1.0 - np.eye(len(signs)), signs)
    np.testing.assert_allclose(q, 0, atol=1.0e-6)
    np.testing.assert_allclose(p, np.tile(signs, (len(signs), 1)), atol=1.0e-6)


def test_context_only_and_empty():
    r = np.random.default_rng(19355)
    z = r.normal(size=(67, 17))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    x = csr_matrix((r.random((128, len(z))) < 0.19).astype(np.float32))
    cues = (np.zeros(17), np.ones(17))
    m = StatementGroups.fit(x[:100, :60], z[:60], np.ones(60), cues, width=7)
    assert len(m.mask) == 7
    changes = m.transform(x[100:], z)
    np.testing.assert_allclose(m.transform(x[104:105], z)[0], changes[4], atol=1.0e-6)
    # Restrict the vocabulary to only those phrases present for this patient.
    s = x[104].indices
    np.testing.assert_allclose(m.transform(x[104:105, s], z[s])[0], changes[4], atol=1.0e-6)
    np.testing.assert_allclose(m.transform(csr_matrix((1, 0)), z[:0]), 0.0)
    with pytest.raises(ValueError):
        m.transform(x, z[:50])
    with pytest.raises(ValueError):
        StatementGroups.fit(x, z, np.ones(len(z)), cues, fraction=1.01)
