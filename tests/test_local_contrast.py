import numpy as np
import pytest

from oci.representation_lab.local_contrast import fit


def test_known_factor_from_single_occurrence_with_rare_background():
    rng = np.random.default_rng(5420814)
    words = rng.integers(0, 2, size=(200, 110)).astype("f")
    background = np.ones(110)
    latent = rng.integers(0, 2, (200, 3))
    words[:, :12] = np.repeat(latent, 4, axis=1)
    background[:12] = 0.0
    models = fit(words[:150], background, width=3)
    projections = []
    for model in models.values():
        x = model.apply(words)
        projections.append(x @ x.T)
        np.testing.assert_allclose(x[:150].mean(0), 0.0, atol=1.0e-5)
        np.testing.assert_allclose(x[:150].T @ x[:150] / 150, np.eye(3), atol=1.0e-4)
        y = np.column_stack([np.ones(len(x)), x])
        w = np.linalg.lstsq(y[:150], latent[:150], rcond=None)[0]
        assert np.mean((y[150:] @ w - latent[150:]) ** 2) < 0.001
        changed = words.copy()
        changed[-1] = 1 - changed[-1]
        np.testing.assert_allclose(model.apply(changed)[:-1], x[:-1], atol=1.0e-5)
    np.testing.assert_allclose(*projections, atol=1.0e-4)


def test_no_variation_or_invalid_reference():
    with pytest.raises(ValueError):
        fit(np.zeros((50, 20)), np.ones(20), width=3)
    with pytest.raises(ValueError):
        fit(np.zeros((50, 20)), np.ones(19), width=3)
