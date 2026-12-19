"""Order averaging only uses observed covariates and stable IDs to arrange a study."""

import numpy as np
import pytest

from oci.estimator_lab.arrangement import columns, order, permute, prepare
from oci.estimator_lab.study import Study


def test_order_keys_reorder_whole_context_and_nothing_else():
    keys = ["t", "s", "a", "zz"]
    x = {
        "treatment": [0, 1, 1, 0],
        "y": [3, 5, 7, 11],
        "event": [1, 0, 1, 1],
        "x": [[4], [1], [0], [0]],
        "notes": [[q] for q in keys],
        "streams": list(keys),
        "query_x": [[222]],
        "query_notes": [[1]],
        "query_streams": [4],
    }
    changed = prepare(x, keys)
    for k, value in x.items():
        if k.startswith("query"):
            assert value is changed[k]
        else:
            assert changed[k] == [value[j] for j in order(keys)]
    for bad in ([1, 2, 3, 4], ["a"] * 4, ["a", "b"], None):
        with pytest.raises(ValueError):
            prepare(x, bad)


def test_no_column_ordering_by_query_values_and_preserve_block_and_followup():
    rng = np.random.default_rng(811)
    x = rng.normal(size=(128, 8))
    x[:, 5:] += 12.0
    x[:, 0] = x[:, 1]
    x[4:17, 1:3] = np.nan
    x[:, 0] = x[:, 1]
    a = np.arange(len(x)) % 2
    y = np.arange(len(x)) + 1.0
    e = y % 3 == 0
    s = Study(x, a, y, x[:7], "rmst", e, 144.0, 3)
    c, k = columns(s)
    assert k == 1
    second = Study(x, a, y, rng.normal(size=(1, 8)), "rmst", e, 144.0, 3)
    np.testing.assert_array_equal(columns(second)[0], c)
    p = permute(s, c, 2)
    assert (p.x[:, 5:] > 5.0).all()
    np.testing.assert_array_equal(p.a, (p.y - 1) % 2)
    np.testing.assert_array_equal(p.event, (p.y % 3 == 0))
    assert set(p.y) == set(y)
    assert not np.array_equal(p.y, y)
    np.testing.assert_allclose(p.query, permute(s, c, 2).query, equal_nan=True)
    np.testing.assert_allclose(np.sort(p.query), np.sort(s.query), equal_nan=True)
    assert p.embedded == s.embedded
