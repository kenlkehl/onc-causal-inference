"""Development alternatives under wording shift must also work on singletons."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from oci.estimator_lab.agreement import Agreement, smooth


def test_occurrence_smoothing():
    x = csr_matrix(np.eye(4))
    prior = np.arange(8).reshape(4, 2) / 8
    np.testing.assert_allclose(smooth(x, np.ones((4, 2)), prior), prior)
    z = np.eye(4)
    z[0, 1] = 1.0
    q = smooth(csr_matrix(z), np.ones((4, 2)), prior)
    assert (q[0] > prior[0]).all() and (q[1] < prior[1]).all()
    np.testing.assert_allclose(q[2:], prior[2:])


def test_unlabeled_semantic_alternative():
    r = np.random.default_rng(31998)
    x = csr_matrix((r.random((120, 40)) < 0.13).astype(float))
    z = r.normal(size=(40, 16))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    cue = (z.mean(0), np.ones(16))
    for j in (0, 2):
        m = Agreement.fit(
            x[:90, :32],
            z[:32],
            np.ones(32),
            cue,
            width=8,
            iteration=j,
            refine=0.2,
            center_score=0.5,
        )
        assert len(m.origin) > 0
        new = m.transform(x[90:], z[32:])
        np.testing.assert_allclose(m.transform(x[90:91], z[32:])[0], new[0])
        with pytest.raises(ValueError):
            m.transform(x[90:91], z)
