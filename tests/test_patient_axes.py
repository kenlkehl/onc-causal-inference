import numpy as np
import pytest

from oci.representation_lab import patient_axes
from scripts.estimator_lab.scramble_axes import fixed_rotation


def problem():
    rng = np.random.default_rng(20927)
    x = rng.normal(size=(1730, 10)) + np.arange(10)
    x[:, 2] += 0.35 * x[:, 1]
    h = np.column_stack([x[:, 1], x[:, 1], x[:, 2], rng.normal(size=(len(x), 7))])
    h[:, :2] += rng.normal(size=(len(x), 1)) * 0.02
    h[:, 2] += rng.normal(size=len(x)) * 0.2
    site = np.arange(len(x)) % 3
    return x, h, site, np.arange(1300), np.arange(1300, 1650)


def test_selection_preserves_information_and_is_rotation_invariant():
    x, h, site, tr, va = problem()
    rotation = fixed_rotation(10, 571)
    a = patient_axes.fit(x, h, site, tr, va, width=10)
    b = patient_axes.fit(x @ rotation, h, site, tr, va, width=10, batch=4)
    assert a.cue.tolist() == [0, 2]
    np.testing.assert_array_equal(a.cue, b.cue)
    np.testing.assert_allclose(a.residual, b.residual, atol=1e-10)
    np.testing.assert_allclose(
        a.transform(x)[:, :2], b.transform(x @ rotation)[:, :2], atol=1e-10
    )
    np.testing.assert_allclose(
        np.abs(a.transform(x)), np.abs(b.transform(x @ rotation)), atol=1e-9
    )
    v = a.transform(x)
    recovered = v @ np.linalg.inv(a.coefficients) + a.location
    np.testing.assert_allclose(recovered, x, atol=1e-9)
    assert np.corrcoef(v[1650:, 0], h[1650:, 0])[0, 1] > 0.99


def test_exclude_patients_and_allow_missing_signal():
    x, h, site, tr, va = problem()
    m = patient_axes.fit(x, h, site, tr, va, width=5)
    initial = m.transform(x[:10])
    x[1650:] = 1e7
    h[1650:] = -1e8
    same = patient_axes.fit(x, h, site, tr, va, width=5)
    np.testing.assert_allclose(initial, same.transform(x[:10]), atol=1e-10)
    constant = patient_axes.fit(x, np.ones_like(h), site, tr, va, width=5)
    assert len(constant.cue) == 0
    assert np.linalg.matrix_rank(constant.coefficients) == 5
    with pytest.raises(ValueError, match="overlap"):
        patient_axes.fit(x, h, site, tr, tr, width=5)
    with pytest.raises(ValueError, match="rank"):
        patient_axes.fit(np.tile(x[:, :1], (1, 10)), h, site, tr, va, width=5)


def test_pivoting_respects_coverage():
    vectors = np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.01]]
    )
    scores = np.array([0.7, 0.9, 0.6, 0.5])
    kept, weights = patient_axes.pivots(vectors, scores, 3, 0.02)
    assert kept.tolist() == [1, 2]
    np.testing.assert_allclose(weights, [0.9, 0.6])
