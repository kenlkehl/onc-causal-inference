import numpy as np
import pytest

from scripts.estimator_lab.reader_panel import canonical
from scripts.estimator_lab.visibility_probe import schemes


def test_measured_visibility_changes():
    x = np.arange(128, dtype=float).reshape(16, 8)
    data = {"full": x, "recent": x + 9.0, "lag": x + 4.0, "fragment": x + 8.0}
    data["fragment"][[4, 13]] = np.nan
    views = schemes(data, 12)
    assert len(views) == 7
    np.testing.assert_array_equal(views["fragment_shift"][:12], x[:12])
    np.testing.assert_array_equal(views["fragment_shift"][12:], views["fragment"][12:])
    z = canonical(views["fragment_shift"], 12)
    np.testing.assert_allclose(z[13], x[:12].mean(0))
    data["lag"][0, 1] = np.nan
    with pytest.raises(ValueError):
        schemes(data, 12)
