from math import sqrt

import numpy as np
import pytest
from scipy.special import expit

from scripts.estimator_lab import direction_bound as b
from scripts.estimator_lab import direction_examples as s


def test_known_continuous_fisher():
    for rho in (0.0, 0.4, 1.0):
        for spread in (0.1, 0.5):
            k = b.law("continuous", spread, rho**2)
            gamma = (spread / 2) ** 2
            assert k.available == pytest.approx(spread**2 * rho**2)
            assert k.info == pytest.approx(gamma * rho**2 / (1 + gamma * (1 - rho**2)))
            assert k.ceiling(0, 500) == pytest.approx(0.0)
            assert k.ceiling(10**13, 500) == pytest.approx(rho**2, abs=1.0e-7)


def test_symmetric_binary_information():
    k = b.law("binary", 0.12)
    assert k.intercept == 0.0
    assert k.available == pytest.approx(k.spread**2)
    assert k.linear == pytest.approx(k.coefficient * (1 - k.spread**2))
    assert k.info == pytest.approx(k.coefficient**2 * (1 - k.spread**2))
    lost = b.law("binary", 0.12, 0.0)
    assert lost.info == pytest.approx(0.0)
    assert lost.ceiling(20000, 500) == pytest.approx(0.0)
    assert np.isinf(lost.necessary(500))


def test_censoring_and_prevalence():
    full = b.law("binary", 0.14, 0.6, incidence=0.2)
    survival = b.law("rmst", 0.8 * 0.14, 0.6, incidence=0.2, observed=0.7)
    assert survival.info == pytest.approx(0.7 * full.info)
    assert survival.available == pytest.approx(0.8**2 * full.available)
    assert survival.ceiling(10000, 40) == pytest.approx(full.ceiling(7000, 40))
    z, w = b.nodes(168)
    prob = expit(full.intercept + 2 * full.coefficient * z)
    assert w @ prob == pytest.approx(0.2)
    assert sqrt(w @ ((prob - prob[::-1]) ** 2)) == pytest.approx(0.14)
    assert full.excess > 0.0


def test_all_settings_and_thresholds():
    laws = list(b.catalog())
    assert len(laws) == 150
    for t in laws:
        assert t.linear**2 <= t.available + 1.0e-12
        for p in (5, 500):
            for n in (50, 20000):
                upper = t.ceiling(n, p)
                assert 0 <= t.attainable(n, p) <= upper <= 1.0 + 1.0e-9
                assert upper <= t.ceiling(n * 2, p)
            minimum = t.necessary(p)
            if np.isfinite(minimum):
                assert t.ceiling(minimum, p) == pytest.approx(0.5)
            else:
                assert t.available <= 0.5 * t.spread**2 + 1.0e-12


def test_moment_integration_and_estimator_rotation():
    rng = np.random.default_rng(202612)
    p, n = 20, 200
    k = b.law("binary", 0.18, 0.65, incidence=0.20)
    first = rng.normal(size=(n, p))
    measurement = rng.normal(size=(n, p))
    z = np.sqrt(k.retained) * first + np.sqrt(1.0 - k.retained) * measurement
    coeff = 2 * rng.integers(2, size=n) - 1
    a = 2 * rng.integers(2, size=n) - 1
    y = rng.random(n) < expit(k.intercept + 2 * k.coefficient * a * coeff * first[:, 0])
    h = s.linear_fit(z, a, coeff, y)
    u = np.linalg.qr(rng.normal(size=(p, p)))[0]
    new = s.linear_fit(z @ u, a, coeff, y)
    np.testing.assert_allclose(h, u @ new, atol=1.0e-10)
    np.testing.assert_allclose(h, s.linear_fit(z, -a, coeff, ~y), atol=1.0e-10)
    with pytest.raises(ValueError, match="no observations"):
        s.linear_fit(z, a, coeff, np.full(n, np.nan))


def test_conditional_reduction_against_entire_matrix():
    # Direct Monte Carlo in the original coordinates. Compare the conditional
    # reduction, the fixed-rule calculation and the information ceiling.
    n, p = 128, 9
    k = b.law("rmst", 0.14, 0.7, incidence=0.2, observed=0.7)
    rng = np.random.default_rng(48281)
    scores = []
    fixed = []
    alpha = 2 * k.linear**2 / (4 * (p * k.variance + k.excess) + (n - 1) * k.linear**2)
    for j in range(1000):
        h = rng.normal(size=n)
        x = rng.normal(size=(n, p))
        x[:, 0] = np.sqrt(k.retained) * h + np.sqrt(1 - k.retained) * x[:, 0]
        a = 2 * rng.integers(2, size=n) - 1
        f = 2 * rng.integers(2, size=n) - 1
        y = 0.2 + 0.8 * (
            rng.random(n) < expit(k.intercept + 2 * k.coefficient * h * a * f)
        )
        y[rng.random(n) > k.observed] = np.nan
        z = np.nan_to_num(y - 0.2 - 0.8 * k.incidence) * a * f / k.observed
        v = alpha * x.T @ z
        w = s.linear_fit(x, a, f, y)
        for values, beta in ((fixed, v), (scores, w)):
            values.append((2 * beta[0] * k.linear - beta @ beta) / k.spread**2)
    got, se = s.check(k, n, p, 5000, rng)
    assert abs(np.mean(scores) - got) < 5 * (np.std(scores) ** 2 / 1000 + se**2) ** 0.5
    assert abs(np.mean(fixed) - k.attainable(n, p)) < 5 * np.std(fixed) / np.sqrt(1000)
    assert got < k.ceiling(n, p) + 5 * se


@pytest.mark.parametrize(
    "args", [("bad", 0.1, 1.0), ("rmst", -0.1, 1.0), ("binary", 0.13, 1.2)]
)
def test_invalid_models(args):
    with pytest.raises(ValueError):
        b.law(*args)


def test_calculator_is_complete_and_rejects_damaged_input(tmp_path):
    from dataclasses import asdict

    import pandas as pd

    from scripts.estimator_lab import direction_widget as w

    data = pd.DataFrame([asdict(law) for law in b.catalog()])
    path = tmp_path / "laws.csv"
    data.to_csv(path, index=False)
    page = w.render(path)
    assert page.count('"retained":') == len(set(w.keys())) == 150
    assert "__LAWS__" not in page and "https://" not in page
    for damaged in (
        data.iloc[1:],
        pd.concat([data, data.head(1)]),
        data.assign(info=float("inf")),
        data.assign(linear=1.0),
        data.assign(ot="</script>"),
    ):
        damaged.to_csv(path, index=False)
        with pytest.raises(ValueError):
            w.render(path)
