"""Tests of confounding adjustment with three-way products."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab import balancing, common_product, joint_balance


def example(seed=91, n=999):
    rng = np.random.default_rng(seed)
    x = rng.choice([-1.0, 1.0], size=(n, 14))
    # No individual factor carries population information.
    value = x[:, 3] * x[:, 6] * x[:, 11]
    arm = (rng.random(n) < (0.5 + 0.23 * value)).astype(float)
    response = 1.3 * value + rng.normal(size=n)
    return Study(x, arm, response, rng.normal(size=(9, 14)), "continuous")


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("block", [3, 128])
def test_search_equals_enumeration(degree, block):
    rng = np.random.default_rng(160)
    x = rng.normal(size=(95, 9)) + 0.3
    raw = rng.normal(size=(95, 2))
    raw[:, 0] = raw[:, 0] > 0
    s = common_product.contrasts(*raw.T)
    np.testing.assert_allclose(s.T @ s / len(x), np.eye(2), atol=1e-10)
    actual = common_product.ranked(x, s, degree, keep=8, block=block, precise=True)
    expected = [[], []]
    for ids in combinations(range(9), degree):
        v = x[:, ids].prod(1)
        v -= v.mean()
        z = ((v @ s) ** 2) / (v @ v + len(v) * 0.01)
        for k, score in enumerate((z.min(), z.mean())):
            expected[k].append((ids, score))
    for a, b in zip(actual, expected, strict=True):
        best = sorted(b, key=lambda r: -r[1])[:8]
        assert [r[0] for r in a] == [r[0] for r in best]
        np.testing.assert_allclose([r[1] for r in a], [r[1] for r in best], atol=1e-11)


def test_basis_and_scores_do_not_use_held_observations():
    study = example()
    train, held = study.x[:800].copy(), study.x[800:].copy()
    train[2:5, 0] = np.nan
    train[:, 1] = np.nan
    train[:, 2] = 4.0
    search = common_product.screen(train, held, study.a[:800], study.y[:800])
    modified = held.copy()
    modified[0] = 600.0
    again = common_product.screen(train, modified, study.a[:800], study.y[:800])
    assert search.signature == again.signature
    np.testing.assert_array_equal(search.terms[:800], again.terms[:800])
    np.testing.assert_array_equal(search.shared, again.shared)
    np.testing.assert_array_equal(search.terms[801:], again.terms[801:])
    assert all(1 not in ids and 2 not in ids for _, ids in search.signature)
    assert any(
        ids == (3, 6, 11) and s > 0.99
        for (_, ids), s in zip(search.signature, search.shared, strict=True)
    )
    assert np.isfinite(common_product.priority(search, 800)).all()


def test_absent_terms_and_rejections():
    x = np.zeros((10, 3))
    a = np.arange(10) % 2
    results = common_product.screen(x, x, a, np.ones(10))
    assert results.terms.shape == (20, 0)
    assert common_product.priority(results, 10).shape == (10, 0)
    assert common_product.ranked(x[:, :2], np.zeros((10, 2)), 3) == ((), ())
    with pytest.raises(ValueError):
        common_product.ranked(x, np.ones((10, 2)), 2)
    with pytest.raises(ValueError):
        common_product.contrasts(a, np.full(10, np.nan))
    with pytest.raises(ValueError):
        common_product.screen(x, x, a[:-1], a[:-1])


def test_identical_reference_and_blinded_recovery():
    data = example()
    previous = balancing.estimate(data)
    new = joint_balance.estimate(data)
    for key, value in previous.levels.items():
        np.testing.assert_allclose(new["pair"].levels[key], value, atol=1.0e-11)
    np.testing.assert_array_equal(
        new["pair"].predictions, new["balance_more"].predictions
    )

    def bias(name):
        return abs(np.diff(new[name].levels["balance"]).item())

    assert bias("pair") > 0.6
    assert bias("balance_more") < 0.20 and bias("refit_more") < 0.20
    for estimate in new.values():
        np.testing.assert_allclose(estimate.weights["balance"].sum(0), 1.0, atol=1e-10)
        assert np.all(estimate.weights["balance"] >= 0.0)


def test_conditional_on_fixed_split_held_outcomes_have_no_effect():
    s = example(n=221)
    t = s.y.copy()
    t[170:] += 125
    args = np.arange(170), np.arange(170, 221)
    f = joint_balance.compare(s, *args)
    g = joint_balance.compare(replace(s, y=t), *args)
    for tag in joint_balance.VARIANTS:
        for name in ["p", "mu", "features"]:
            np.testing.assert_array_equal(getattr(f[tag], name), getattr(g[tag], name))


def test_matched_scores_need_all_methods_and_unchanged_reference():
    from scripts.estimator_lab.joint_factors import validate

    ref = {
        "law": "zero",
        "endpoint": "binary",
        "policy": "selected",
        "reader": "both",
        "method": "balance",
        "common": 2,
        "ate": 0.5,
    }
    rows = [{**ref, "fit": k} for k in joint_balance.VARIANTS]
    rows[-1]["ate"] = 0.1
    assert validate(rows, [ref]) == rows
    with pytest.raises(ValueError, match="incomplete"):
        validate(rows[:-1], [ref])
    with pytest.raises(ValueError, match="repeated"):
        validate(rows + rows, [ref])
    with pytest.raises(ValueError, match="baseline"):
        validate([{**rows[0], "ate": 0.3}, *rows[1:]], [ref])
    with pytest.raises(ValueError, match="patient setting"):
        validate([{**rows[0], "common": 1}, *rows[1:]], [ref])
