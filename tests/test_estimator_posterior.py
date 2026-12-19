"""Check treatment conditioning and factual-only interaction fitting."""

from itertools import combinations, product

import numpy as np
import pytest

from oci.estimator_lab.posterior import (
    Observations,
    Selection,
    correction,
    predict,
    products,
)
from oci.estimator_lab.study import Study


def test_conditioning_product_identity():
    rng = np.random.default_rng(196312)
    signs = np.asarray(list(product((-1.0, 1.0), repeat=6)))
    m = rng.uniform(-0.84, 0.84, (20, 6))
    terms = [s for d in (1, 2, 3) for s in combinations(range(6), d)]
    ids = [0, 3, 7, 28, 40]
    used = [terms[i] for i in ids]
    beta = np.array([0.11, -0.035, 0.08, 0.05, 0.062])
    offsets = correction(m, terms, used, beta)
    propensity = 0.42 + products(m, used) @ beta
    e = 0.42 + products(signs, used) @ beta
    bank = products(signs, terms)
    center = products(m, terms)
    for i, k in enumerate(m):
        a = np.prod((1.0 + k * signs) / 2.0, axis=1)
        np.testing.assert_allclose(a @ bank, center[i], atol=1e-12)
        assert abs(a @ e - propensity[i]) < 1.0e-12
        for share in (0.0, 0.3, 1.0):
            choice = share * e + (1.0 - share) * propensity[i]
            for t in (0, 1):
                w = (choice if t else 1.0 - choice) * a
                truth = (w @ bank) / w.sum()
                calculated = center[i] + share * offsets[i] / (
                    propensity[i] if t else propensity[i] - 1.0
                )
                np.testing.assert_allclose(calculated, truth, atol=1e-12)


def test_visible_traits_have_zero_correction_and_triples_are_recoverable():
    x = np.tile(list(product((-1.0, 1.0), repeat=4)), (100, 1)).astype(float)
    a = np.repeat([0, 1], len(x) // 2)
    y = x[:, 3] + (a - 0.5) * np.prod(x[:, :3], axis=1)
    case = Study(x, a, y, x[:33], "continuous")
    out, w = predict(case)
    for value in out.values():
        np.testing.assert_allclose(
            np.diff(value, axis=1)[:, 0], np.prod(x[:33, :3], axis=1), atol=1.0e-10
        )
    np.testing.assert_allclose(w, 0.2)
    q, _ = predict(Study(x, a, y, x[:1], "continuous"))
    np.testing.assert_allclose(q["adaptive"], out["adaptive"][:1])


def test_flat_responses_and_input_contract():
    x = np.zeros((40, 2))
    a = np.arange(40) % 2
    s = Study(x, a, np.ones(40), x[:1], "binary")
    out, w = predict(s)
    np.testing.assert_allclose(out["adaptive"], 1.0)
    np.testing.assert_allclose(w.sum(), 1.0)
    with pytest.raises(ValueError):
        Observations.from_means(x + 1.07)
    with pytest.raises(ValueError):
        predict(s, prepared=Observations.from_means(x + 0.2))
    with pytest.raises(ValueError):
        Selection.fit(Observations.from_means(x), np.ones(len(x)))
