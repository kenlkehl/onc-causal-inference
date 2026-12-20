import numpy as np
import pytest

from scripts.estimator_lab.context_word_check import reconstruction


def test_recovers_two_events_ignores_missing_and_new_patients():
    x = np.tile(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float), (50, 1))
    y = np.column_stack([x[:, 0], 2 * x[:, 0] - x[:, 1]])
    y[40:52, 1] = np.nan
    out = reconstruction(x, y[:140], 140, "cpu", sizes=(1, 2))
    np.testing.assert_allclose(out[1][:, 0], y[140:, 0], atol=1e-6)
    np.testing.assert_allclose(out[2], y[140:], atol=1e-6)
    small = reconstruction(x[:142], y[:140], 140, "cpu", sizes=(2,))
    np.testing.assert_allclose(out[2][:2], small[2])
    with pytest.raises(ValueError):
        reconstruction(x, y, 140, "cpu")


def test_constant_terms_make_no_change():
    x = np.ones((55, 3))
    y = np.arange(45)[:, None]
    out = reconstruction(x, y, 45, "cpu")
    np.testing.assert_allclose(out[1], 22.0)
    np.testing.assert_allclose(out[16], 22.0)
