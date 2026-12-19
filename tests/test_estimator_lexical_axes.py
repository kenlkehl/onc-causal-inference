import numpy as np
import pytest
from scipy import sparse

from oci.estimator_lab.lexical_axes import TermBasis, pivots


def test_pivots_drop_duplicate_phrases():
    x = np.array([[1.0, 2.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    assert np.array_equal(pivots(x, 4), [1, 3])


@pytest.mark.parametrize("method", ["direct", "pivot", "pca", "rotated", "factors", "narrow"])
@pytest.mark.parametrize("mode", ["count", "presence"])
def test_query_never_changes_the_axes(method, mode):
    rng = np.random.default_rng(731)
    n = 247
    x = sparse.csr_matrix(rng.poisson(0.38, (n + 5, 60)).astype(np.float32))
    h = rng.normal(size=(n + 5, 4))
    keys = rng.permutation(60)
    prior = np.full(len(keys), 0.002)
    fit = TermBasis.learn(
        x[:n], keys, prior, width=12, limit=36, background=h[:n], method=method, mode=mode
    )
    assert fit is not None
    matrix = fit.project(x, keys, h)
    assert matrix.shape == (n + 5, 12)
    np.testing.assert_allclose(matrix[-1:], fit.project(x[-1:], keys, h[-1:]), atol=2.0e-5)
    order = rng.permutation(len(keys))
    np.testing.assert_allclose(matrix, fit.project(x[:, order], keys[order], h), atol=2.0e-5)
    empty = sparse.csr_matrix((1, len(keys)))
    np.testing.assert_allclose(
        fit.project(empty, keys, h[:1]), fit.project(empty[:, :0], [], h[:1])
    )
    with pytest.raises(ValueError, match="background"):
        fit.project(x, keys)


def test_no_available_feature():
    assert (
        TermBasis.learn(sparse.csr_matrix(np.ones((50, 9))), np.arange(9), np.full(9, 0.1)) is None
    )
    with pytest.raises(ValueError):
        TermBasis.learn(sparse.csr_matrix(np.ones((50, 9))), np.arange(9), np.full(9, -0.1))
