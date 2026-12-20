import numpy as np
import pytest

from scripts.estimator_lab import rank_resolution as r


def test_uniform_score_and_miscalibration():
    v = {row["metric"]: row for row in r.simulation(500, 0.12, 3)}
    assert v["rank"]["true"] == pytest.approx(4 * (1 - 1 / 500**2))
    assert v["fifth_allocation"]["true"] == pytest.approx(1.92)
    assert v["fifth_contrast"]["true"] == pytest.approx(19.2)
    assert v["half_contrast"]["true"] == pytest.approx(12.0)
    for row in v.values():
        assert row["true"] == pytest.approx(2 * row["prediction"])
        assert np.isfinite(row["se"]) and row["se"] > 0


def test_vanishing_effect():
    for v in r.simulation(200, 0.0, 5):
        assert abs(v["true"]) < 1.0e-10
        assert v["prediction"] > 0.0
        assert v["expected_sign"] == pytest.approx(0.5)
