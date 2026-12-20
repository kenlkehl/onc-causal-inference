from itertools import combinations, product
from math import comb

import numpy as np
import pytest
from scipy.special import logsumexp

from oci.representation_lab import sign_search
from scripts.estimator_lab import sign_efficiency as sign


def words(p):
    return np.array(list(product([-1.0, 1.0], repeat=p)))


def terms(x, k):
    return np.column_stack(
        [np.prod(x[:, j], axis=1) for j in combinations(range(x.shape[1]), k)]
    )


def exact(n, p, k, delta, rate):
    # Enumerate all observed records and contrast signs under the reference
    # law. Alternate products are dependent, including within a single row.
    cases = words(p + 1)
    records = cases[np.array(list(product(range(len(cases)), repeat=n)))]
    shape = records.shape
    x = records[:, :, :-1].reshape(-1, p)
    r = records[:, :, -1]
    scores = [
        np.sum(terms(x, j).reshape(*shape[:2], -1) * r[:, :, None], axis=1)
        for j in range(1, min(3, p) + 1)
    ]
    h = delta * (1.0 - 2.0 * rate) ** k
    matrix = terms(x, k).reshape(*shape[:2], -1) * r[:, :, None]
    plus = np.prod(1.0 + h * matrix, axis=1)
    minus = np.prod(1.0 - h * matrix, axis=1)
    posterior = (plus - minus) / (plus + minus).sum(1, keepdims=True)
    law = (plus + minus).mean(1) / 2.0
    assert law.mean() == pytest.approx(1.0)
    gain = (h / delta) ** 2 * np.mean(law * (posterior**2).sum(1))
    # Fix the first product with a positive sign for the constructive check.
    total = np.zeros(len(matrix))
    for j, v in enumerate(scores, 1):
        w = sign_search.weights(v, n, p)[j]
        total += (w**2).sum(1)
        if j == k:
            total -= 2.0 * h * w[:, 0]
    realized = -np.mean(plus[:, 0] * total) / delta**2
    return gain, realized


@pytest.mark.parametrize(
    "p,n,k",
    [(1, 5, 1), (2, 4, 1), (2, 4, 2), (3, 3, 1), (3, 3, 2), (3, 3, 3), (4, 2, 2)],
)
def test_enumerate_every_possible_record(p, n, k):
    for delta, rate in ((0.67, 0.0), (0.34, 0.10), (0.16, 0.5)):
        optimal, rule = exact(n, p, k, delta, rate)
        record = sign.performance(n, p, k, delta, rate)
        assert record["lower"] - 1.0e-12 <= optimal <= record["upper"] + 1.0e-12
        if comb(p, k) <= 2:
            assert record["upper"] - record["lower"] < 1.0e-12
        assert record["fixed"] == pytest.approx(rule, abs=1.0e-11)


def test_bounds_for_dependent_fair_products():
    # For four independent primitive signs the fifteen nonconstant products
    # are pairwise independent. All higher moments need not factor.
    x = words(4)
    z = np.column_stack([terms(x, k) for k in range(1, 5)])
    values = np.array([0.16, 1.84])
    sample = values[(z > 0).astype(int)]
    c = np.array([0.01, 0.32, 3.0, 40.0])
    low, high = sign.fraction_bounds(
        np.log(c), np.log(values), np.log(np.array([0.5, 0.5])), z.shape[1]
    )
    actual = np.mean(c / (c + sample.sum(1, keepdims=True)), axis=0)
    assert (actual >= low - 1.0e-14).all() and (actual <= high + 1.0e-14).all()


def test_tail_threshold_with_skewed_likelihood_and_large_counts():
    for n, m, e in [
        (4096, 2, 0.1),
        (20000, 20708500, 0.05),
        (20000, 4960, 0.15),
        (50000, 20000, 0.4),
    ]:
        _, lp = sign.fair(n)
        logw, _, _ = sign.tilted(n, e)
        h = sign.threshold(logw, np.exp(lp), lp + logw, m)
        assert h == pytest.approx(
            np.log(m) + logsumexp(lp + np.minimum(logw, h)), abs=1.0e-7
        )
        a, b = sign.optimal(n, m + 1, e)
        assert -1.0e-10 <= a <= b + 1.0e-10 <= 1.0 + 2.0e-10


def test_predict_from_factual_outcomes_matches_direct_products():
    rng = np.random.default_rng(8241)
    n = 101
    for p in (1, 2, 7):
        x = rng.choice([-1.0, 1.0], size=(n, p))
        a = rng.binomial(1, 0.5, n)
        y = rng.binomial(1, 0.4, n)
        q = words(p)
        result = sign_search.predict(x, a, y, q, clip=False)
        manual = np.zeros(len(q))
        for k in range(1, min(p, 3) + 1):
            score = terms(x, k).T @ ((2 * a - 1) * (2 * y - 1))
            manual += terms(q, k) @ sign_search.weights(score, n, p)[k]
        np.testing.assert_allclose(result, manual, atol=1.0e-13)
        np.testing.assert_allclose(
            sign_search.predict(x, 1 - a, y, q), -result.clip(-1, 1), atol=1.0e-13
        )
        assert result.mean() == pytest.approx(0.0, abs=1.0e-12)
    with pytest.raises(ValueError):
        sign_search.predict(2 * x, a, y, q)
    with pytest.raises(ValueError):
        sign_search.predict(x, a, y, q[:, :-1])


def test_no_information_or_strong_attenuation():
    entry = sign.performance(4096, 500, 3, 0.05, 0.50)
    assert entry["upper"] == entry["lower"] == entry["retained"] == 0.0
    assert entry["fixed"] < 0.0
    strong = sign.performance(20000, 500, 3, 0.05, 0.0)
    assert 0.89 < strong["lower"] < strong["upper"] < 0.92
    noisy = sign.performance(20000, 500, 3, 0.05, 0.10)
    assert noisy["retained"] == pytest.approx(0.8**6)
    assert noisy["upper"] < 0.001
    assert noisy["fixed"] <= noisy["upper"]
    assert noisy["null_sd"] == strong["null_sd"]


def test_actual_rule_with_reported_gaps():
    rng = np.random.default_rng(912)
    n, p = 47, 5
    x = rng.choice([-1.0, 1.0, np.nan], size=(n, p))
    a = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.4, n)
    q = words(p)
    q[1, 1:] = np.nan
    x[:, 0] = np.nan
    z = sign_search.predict(x, a, y, q, clip=False)
    reference = np.zeros(len(q))
    for k in range(1, 4):
        for cols in combinations(range(p), k):
            h = np.prod(x[:, cols], axis=1)
            valid = np.isfinite(h)
            if not valid.any():
                continue
            v = h[valid] @ ((2 * a[valid] - 1) * (2 * y[valid] - 1))
            reference += (
                np.nan_to_num(np.prod(q[:, cols], axis=1))
                * sign_search.weights(v, valid.sum(), p)[k]
            )
    np.testing.assert_allclose(z, reference, atol=1.0e-14)


@pytest.mark.parametrize(
    "n,p,order,strength,error",
    [(6, 3, 1, 0.55, 0.04), (14, 10, 2, 0.2, 0.21), (43, 30, 3, 0.4, 0.1)],
)
def test_independently_sum_over_valid_counts(n, p, order, strength, error):
    from scipy.stats import binom

    from scripts.estimator_lab import missing_clues as missing

    result = missing.expected(n, p, order, strength, error)
    total = 0.0
    for k in range(1, min(3, p) + 1):
        prob = (1 - 2 * error) ** k
        for m in range(1, n + 1):
            count_mass = binom.pmf(m, n, prob)
            j = np.arange(m + 1)
            c = sign_search.weights(2 * j - m, m, p)[k]
            fair = binom.pmf(j, m, 0.5)
            signal = binom.pmf(j, m, (1 + strength) / 2.0)
            total -= count_mass * (comb(p, k) - (order == k)) * prob * (fair @ (c * c))
            if k == order:
                total += count_mass * prob * (signal @ (2 * strength * c - c * c))
    assert result["fixed"] == pytest.approx(total / strength**2, abs=1.0e-12)
    measured = sign.performance(n, p, order, strength, 0.0)
    assert missing.expected(n, p, order, strength, 0.0)["fixed"] == pytest.approx(
        measured["fixed"], abs=1.0e-11
    )
    assert missing.expected(n, p, order, strength, 0.5)["fixed"] == 0.0
