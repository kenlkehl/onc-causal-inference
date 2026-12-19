"""A relabelling can change representation, never the underlying case."""

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab.invariance import transform


@pytest.mark.parametrize("outcome", ["binary", "continuous", "rmst"])
def test_transform_reversible(outcome):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(80, 5))
    a = rng.binomial(1, 0.8, 80)
    y = rng.binomial(1, 0.4, 80)
    kwargs = {}
    if outcome == "rmst":
        kwargs = {"horizon": 720, "event": rng.binomial(1, 0.75, 80)}
        y = rng.uniform(2.0, 940.0, 80)
    test = Study(x, a, y, x[:3], outcome, embedded=3, **kwargs)
    swapped, back = transform(test, "arms")
    np.testing.assert_array_equal(swapped.a, 1 - test.a)
    np.testing.assert_array_equal(swapped.x, test.x)
    np.testing.assert_array_equal(back(np.array([[0.0, 1.0]])), [[1.0, 0.0]])
    changed, inverse = transform(test, "endpoint")
    np.testing.assert_allclose(test.y, inverse(changed.y), atol=1.0e-12)
    if outcome == "rmst":
        np.testing.assert_allclose(test.horizon, inverse(changed.horizon))
        np.testing.assert_array_equal(test.event, changed.event)
    row, _ = transform(test, "context")
    ix = np.argsort(row.x[:, 0])[np.argsort(np.argsort(test.x[:, 0]))]
    for k in ("a", "y", "x"):
        np.testing.assert_array_equal(getattr(row, k)[ix], getattr(test, k))
    if outcome == "rmst":
        np.testing.assert_array_equal(row.event[ix], test.event)
    col, _ = transform(test, "columns")
    for sl in (slice(2), slice(2, None)):
        np.testing.assert_array_equal(np.sort(col.x[:, sl]), np.sort(test.x[:, sl]))
    np.testing.assert_array_equal(col.x[:3], col.query)
