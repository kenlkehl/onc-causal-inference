import numpy as np
import pytest

from scripts.estimator_lab import reader_precision as control


def test_switch_components():
    rng = np.random.default_rng(6283)
    prior = rng.normal(size=(12, 288))
    latest = rng.normal(size=(12, 288))
    variants = control.variants(prior, latest)
    np.testing.assert_allclose(variants["shared"][:, :80], latest[:, :80])
    np.testing.assert_allclose(variants["others"][:, :80], prior[:, :80])
    np.testing.assert_allclose(variants["shared"][:, 80:], prior[:, 80:])
    np.testing.assert_allclose(variants["others"][:, 80:], latest[:, 80:])
    prior[10, 233] = np.nan
    with pytest.raises(ValueError):
        control.variants(prior, latest)


def test_single_precision_agreement():
    x = np.ones((23, 80))
    series = {
        "archive": x,
        "replay": x + 1,
        "historical": x,
        "low": x + 0.2,
        "single": x + 1,
    }
    scores = control.summary(series)
    assert scores[0]["rms"] == 0
    assert scores[1]["rms"] == pytest.approx(0.2)
    assert scores[-1]["rms"] == 0
    with pytest.raises(ValueError):
        control.summary({**series, "low": x[:, :79]})
