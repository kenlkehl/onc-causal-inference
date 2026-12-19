"""Selective shrinkage tests."""

import numpy as np

from oci.estimator_lab.information import attenuation


def test_optional_width_guard_only_changes_under_supported_effects():
    x = np.zeros((3, 120))
    x[:, 0] = 1
    x[:, 4] = np.log([5, 500, 500])
    x[:, 6] = [0.10, 0.10, 0.5]
    x[:, 7] = np.log([30, 30, 8000])
    x[:, 76:90] = 0.04
    less = attenuation(x, scale=[1.0, 0.0, 0.0], overlap=True, wide=True, residual=True)
    more = attenuation(x, scale=[1.0, 0.0, 0.0], overlap=True, residual=True)
    np.testing.assert_array_equal(less[[0, 2]], np.ones((2, 14)))
    assert (less >= more).all()
    assert less[1, 8] < 0.05
    assert more[0, 8] < 1.0
    np.testing.assert_array_equal(less[:, 2], np.ones(3))
