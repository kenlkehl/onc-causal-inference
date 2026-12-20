import numpy as np
import pytest

from scripts.estimator_lab.history_products import decode, definitions, study


def test_no_query_fitting_and_every_product():
    g = np.random.default_rng(1123)
    z = g.normal(size=(150, 5, 4))
    features = g.normal(size=(150, 42))
    features[::3, 1] = np.nan
    n = 100
    targets = definitions(z, n)
    fitted = decode(features, targets, n)
    actual = {k: v[n:] for k, v in targets.items()}
    result = {r["measure"]: r for r in study(actual, fitted)}
    assert result["change_fluctuation"]["products"] == 20
    assert result["three_steps"]["products"] == 5 * 4 * 3 * 3**3
    z[n:] *= -1.0
    features[n + 1 :] += 445
    fitted2 = decode(features, definitions(z, n), n)
    for name, v in fitted.items():
        np.testing.assert_allclose(v[0], fitted2[name][0])
    for r in study(actual, actual):
        assert r["observed"] == pytest.approx(1.0)
        assert r["independent"] == pytest.approx(1.0)
