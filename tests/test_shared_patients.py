import numpy as np
import pytest

from scripts.estimator_lab.reader_complements import PAIRS, alternatives
from scripts.estimator_lab.shared_patients import restrict


def test_true_subset_in_its_requested_order():
    people = np.array([625, 552, 61, 702])
    subset = np.array([702, 61, 625])
    assert np.array_equal(people[restrict(people, subset)], subset)
    for bad in [
        np.array([551, 702]),
        np.array([625, 625]),
        np.array([-1, 6000]),
        np.array([]),
    ]:
        with pytest.raises(ValueError):
            restrict(people, bad)


def test_only_matched_cnn_used_in_joint_conditions():
    n = 20
    original = np.ones((n, 128))
    larger = np.full_like(original, 2.0)
    neighbors = {key: np.full_like(original, i + 3.0) for i, key in enumerate(PAIRS)}
    options = alternatives(original, larger, neighbors)
    assert np.array_equal(options["fullcnn"], larger)
    for k in PAIRS:
        values = options["with_" + k]
        np.testing.assert_array_equal(values[:, :128], original)
        np.testing.assert_array_equal(values[:, 128:], neighbors[k])
    with pytest.raises(ValueError):
        alternatives(original, larger[:2], neighbors)
