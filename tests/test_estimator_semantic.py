"""Sentence feature fitting has no interface for a response or a clinical label."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from oci.estimator_lab.meaning import anchors
from oci.estimator_lab.semantic import Neighborhood


def test_opposite_statements_and_unseen_phrasing():
    # Two topics with a generic affirmation direction. Every patient
    # reports the first finding. The second is incidental.
    z = np.array([[1, 0.2, 0], [1, -0.2, 0], [0, 0.2, 1], [0, -0.2, 1]], dtype=float)
    c = np.zeros(3)
    b = np.array([0.0, 6.0, 0.0])
    x = csr_matrix(np.tile([[1, 0, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 0, 1]], (24, 1)))
    model = Neighborhood.fit(x, z, np.ones(4), method="direction", polarity=(c, b), width=2)
    old = model.transform(x, z)
    assert old.shape == (96, 2)
    q = np.array([[0.9, 0.15, 0.1], [0.9, -0.15, 0.1], [0.1, 0.15, 1.0]])
    a = csr_matrix([[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]])
    new = model.transform(a, q)
    assert np.max(abs(new[0])) > 0.8
    np.testing.assert_allclose(new[1], -new[0], atol=1.0e-9)
    np.testing.assert_allclose(new[2], 0.0)
    np.testing.assert_allclose(new[:1], model.transform(a[:1, :1], q[:1]))
    np.testing.assert_allclose(old, model.transform(x, z))
    with pytest.raises(ValueError):
        Neighborhood.fit(x, z, np.ones(4), method="direction")


def test_language_templates_are_paired():
    for big in [True, False]:
        words = anchors(expanded=big)
        assert len(words) % 2 == 0
        assert all(x != y for x, y in zip(words[::2], words[1::2]))
