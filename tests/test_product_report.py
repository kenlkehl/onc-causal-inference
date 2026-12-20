import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import product_report as reports


def test_resampling_preserves_the_range_of_effect_sizes():
    m = reports.boot_counts(100)
    assert (m.sum(1) == 96).all()
    for i in range(4):
        assert (m[:, i::4].sum(1) == 24).all()


def fake():
    frame = pd.DataFrame({"seed": np.repeat(np.arange(96), 2)})
    errors = np.tile([0.01, 0.04], 96)
    for k in ("dmse", "dave", "dcmse", "cmse", "tmse", "ccalsq", "tcalsq"):
        frame[k] = errors
    frame["dvar"] = 0.04
    return frame


def test_identical_distributions_across_repetitions():
    frame = fake()
    stats = reports.resample(frame, reports.boot_counts(10) / 96.0)
    np.testing.assert_allclose(stats["arm"], 100 * np.sqrt(0.025))
    np.testing.assert_allclose(stats["gain"], 37.5)
    with pytest.raises(ValueError):
        reports.aggregate(frame.iloc[1:])


def test_no_gain_statistic_for_constant_effect():
    result = reports.resample(fake().assign(dvar=0.0), reports.boot_counts(5) / 96.0)
    assert "gain" not in result
    assert reports.category("zero") == "constant"
    assert reports.category("smooth") == "shifted"
    assert reports.category("pair") == "matched"
