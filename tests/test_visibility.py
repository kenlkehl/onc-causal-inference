import numpy as np
import pytest

from oci.note_learning.records import Histories
from scripts.estimator_lab import visibility


def docs():
    # Four patients. The third has a blank chart.
    return Histories(
        np.arange(2, 14, dtype=np.uint16),
        np.r_[0, 2, 3, 6, 9, 10, 12],
        np.array([-91.0, -90.0, -14.0, -10.0, -50.0, -2.0]),
        np.r_[0, 3, 4, 4, 6],
    )


def test_visibility_never_invents_visits():
    data = docs()
    ids = np.arange(4)
    recent = visibility.visible(data, "recent", ids)
    np.testing.assert_array_equal(recent.dates, data.dates[1:])
    np.testing.assert_array_equal(recent.tokens, data.tokens[2:])
    lag = visibility.visible(data, "lag", ids)
    np.testing.assert_array_equal(lag.dates, [-91, -90, -50])
    np.testing.assert_array_equal(lag.patient, [0, 2, 2, 2, 3])
    np.testing.assert_array_equal(lag.tokens, [2, 3, 4, 11])
    fragment = visibility.visible(data, "fragment", ids)
    order = np.array([3, 2, 0, 1])
    again = visibility.visible(data.subset(order), "fragment", ids[order])
    np.testing.assert_array_equal(
        fragment.tokens, again.subset(np.argsort(order)).tokens
    )
    with pytest.raises(ValueError):
        visibility.visible(data, "lag", np.ones(4, int))


def test_only_complete_context_learns_the_map():
    calls = []

    class Fake:
        def fit_context(self, h):
            calls.append(h.tokens.copy())
            return self, self.transform(h)

        def transform(self, h):
            return np.repeat(np.diff(h.patient)[:, None], 3, axis=1)

        def diagnostics(self):
            return {"shared_columns": 2, "local_columns": 1}

    f = Fake()
    x, c = visibility.encode(f, docs(), np.arange(4), 2)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], np.arange(2, 11))
    for k in visibility.MODES:
        assert np.isnan(x[k][2]).all()
        np.testing.assert_array_equal(x[k][c[k] > 0, 0], c[k][c[k] > 0])
