"""Common observation transformations must use only context statistics."""

import numpy as np
import pytest

from oci.trajectory_learning.observations import Records
from scripts.estimator_lab.paired_modalities import join, recent


def test_general_summary_does_not_select_channels_or_impute_on_query_rows():
    c = [
        {"a": [[-1, 4], [-3, 9], [-1, 2]], "b": [[-1, 1], [-2, 1]]},
        {"a": [[0, 5]], "b": [[-2, 1]]},
        {},
    ]
    q = [{"a": [[-1, 900]], "c": [[0, 2]]}, {"c": [[-2, 3]]}, {"c": [[0, 9]], "b": [[0, 95]]}]
    x, cols = recent(Records.from_series(c + q), 3, 2)
    y, others = recent(Records.from_series(c), 3, 2)
    np.testing.assert_allclose(x[:3], y)
    assert cols == others == ["a", "b"]
    np.testing.assert_allclose(x[:, 0], [3, 5, 4, 900, 4, 4])
    np.testing.assert_allclose(x[:3, 2], np.log([3.0, 2.0, 1.0]))
    assert x[1, 1] == 1 and x[-1, 1] == 0 and x[0, 1] > 0
    with pytest.raises(ValueError):
        recent(Records.from_series(q), 1, 1)


def test_checked_join_needs_identical_records(tmp_path):
    path = tmp_path / "develop"
    path.mkdir()
    rows = np.arange(8)
    np.savez(path / "x.npz", group="develop", rows=rows, learned_fusion=np.ones((8, 2)))
    assert join(tmp_path, "develop", "x", rows)[0].shape == (8, 2)
    with pytest.raises(AssertionError):
        join(tmp_path, "develop", "x", rows[::-1])
