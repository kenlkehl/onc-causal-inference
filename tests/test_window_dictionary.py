import numpy as np
import pytest

from oci.representation_lab import window_evidence as match
from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import window_dictionary as vocab


def test_fixed_vocabulary_matches_recomputing_with_historical_keys():
    keys = ("a", "b", "c", "d")
    desired = ("d", "a", "b")
    rows = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    days = np.array([-4.0, -4.0, -5.0, -2.0, -7.0, -2.0, -3.0])
    vals = np.array([1.0, 2.0, 1.98, 0.12, 2.0, 1.0, 3.0])
    channel = np.array([0, 1, 2, 3, 1, 2, 3], dtype=np.int32)
    record = Records(2, keys, rows, channel, days, vals)

    def reference(columns):
        freq = match.cdf(record, np.array([True, False]), columns)
        return match.aligned(rows, days, vals, record, columns, freq, match.Window())

    base = (np.ones((len(rows), 3)), rows + 1, *reference(keys))
    fixed = vocab.restrict(keys, desired, base)
    for x, y in zip(fixed[2:], reference(desired), strict=True):
        np.testing.assert_array_equal(x, y)
    result = vocab.counts(fixed, "test")
    assert result[0]["mentions"] == 4 and result[1]["mentions"] == 3
    assert result[0]["exact"] == 3 and result[1]["exact"] == 2
    for invalid in [("a", "e"), (), ("b", "b")]:
        with pytest.raises(ValueError, match="vocabulary"):
            vocab.restrict(keys, invalid, base)
