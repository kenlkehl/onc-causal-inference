import numpy as np
import pytest

from oci.learned_axes import task_orientation as axes
from oci.note_learning.directions import Projection


def observations(seed=819):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2048, 9))
    a = rng.integers(2, size=(2048, 52), dtype=np.uint8)
    b = np.zeros((9, 52))
    b[rng.integers(0, 9, 52), np.arange(52)] = rng.normal(size=52)
    y = x @ b + rng.normal(size=a.shape) + (2.0 * a - 1.0) * x[:, rng.integers(0, 9, 52)]
    return rng, x, a, y, np.arange(len(x)) % 6, np.arange(len(x)) < 81


def test_arbitrary_injective_mapping_preserves_transferred_inputs(tmp_path):
    rng, x, a, y, c, r = observations()
    perm = rng.normal(size=(9, 53)) * np.geomspace(0.3, 2.1, 9)[:, None]
    shift = rng.normal(size=53)
    end = rng.normal(size=(50, 9))
    one, info = axes.estimate(x, a, y, c, r, count=7, steps=14)
    two, status = axes.estimate(x @ perm + shift, a, y, c, r, count=7, steps=14)
    assert info["rank"] == status["rank"] == 9
    assert status["directions"] >= 5
    path = tmp_path / "basis.npz"
    two.save(path, "second")
    result = Projection.load(path, "second")
    np.testing.assert_allclose(
        one.transform(end), result.transform(end @ perm + shift), rtol=1e-7, atol=1.0e-7
    )


def test_anchor_invariant_to_input_basis_even_with_tied_leading_singular_values():
    rng = np.random.default_rng(450)
    u = np.linalg.qr(rng.normal(size=(192, 8)))[0]
    z = u * np.array([5, 5, 5, 5, 2, 1.5, 1.0, 0.1])
    q = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    seed = 8231
    np.testing.assert_allclose(
        axes.canonical_seed(z, 4, seed), axes.canonical_seed(z @ q, 4, seed) @ q.T, atol=1e-7
    )
    with pytest.raises(ValueError, match="ambiguous"):
        axes.canonical_seed(z, 3, seed)


def test_invalid_study_and_assignment():
    _, x, a, y, c, r = observations()
    with pytest.raises(ValueError):
        axes.estimate(x, a[:, :-1], y, c, r, count=4)
    a[0, 0] = 3
    with pytest.raises(ValueError):
        axes.estimate(x, a, y, c, r, count=4)
    with pytest.raises(ValueError):
        axes.estimate(x, np.zeros_like(a), y, c, ~r & False, count=4)
