import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab.blind_rotation import alignment, mark
from scripts.estimator_lab.scramble_axes import fixed_rotation


def test_marker_preserves_patient_records_and_is_exact_on_a_small_embedding():
    rng = np.random.default_rng(8732)
    x = rng.laplace(size=(2080, 11))
    n = 2000
    s = Study(x[:n], rng.integers(2, size=n), rng.normal(size=n), x[n:], "continuous")
    marked = mark(s, 6)
    assert marked.embedded == 6
    for old, new in [(s.x, marked.x), (s.query, marked.query)]:
        np.testing.assert_array_equal(new[:, :5], old[:, 6:])
        np.testing.assert_array_equal(new[:, 5:], old[:, :6])
    np.testing.assert_array_equal(marked.y, s.y)
    np.testing.assert_array_equal(marked.a, s.a)
    with pytest.raises(ValueError):
        mark(marked, 6)
    audit = alignment(x[:, :6], x[:, :6] @ fixed_rotation(6, 871), n)
    assert audit["worst_alignment"] > 0.99999
    assert audit["query_difference"] < 1e-7
