from itertools import combinations
from math import comb

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import source_prior as new


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_search_is_exhaustive_ranking(d, device):
    if device == "cuda":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("no CUDA")
    rng = np.random.default_rng(50)
    x = rng.normal(size=(134, 23))
    s = rng.normal(size=len(x))
    q = new.nominees(x, s, d, keep=11, device=device)
    expected = sorted(
        combinations(range(x.shape[1]), d), key=lambda ix: -abs(np.prod(x[:, ix], axis=1) @ s)
    )
    np.testing.assert_array_equal(q, np.array(expected[:11]))


def test_tile_order_has_no_missing_or_repeated_terms():
    p = 67
    from collections import Counter

    v = Counter(
        (int(l), int(m), k)
        for i, j, r in new._chunks(p, 22000, 3)
        for l, m in zip(i, j)
        for k in range(r, p)
        if k > m
    )
    assert len(v) == comb(p, 3) and set(v.values()) == {1} and all(i < j < k for i, j, k in v)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_group_mixture_preserves_search_price_for_cross_source_terms(d):
    groups = np.repeat([1, 2, 4, 5], [2, 5, 7, 9])
    ix = np.array(list(combinations(range(len(groups)), d)))
    flat, within = new.prior(ix, groups)
    for m in flat, within:
        assert m.sum() == pytest.approx(1.0)
    assert np.all((flat + within) / 2 >= flat / 2)
    n = 3 if d == 3 else 4
    for g in (2, 4, 5):
        mask = (groups[ix] == g).all(1)
        assert within[mask].sum() == pytest.approx(1.0 / n)


def test_unobserved_queries_cannot_change_the_estimator():
    from dataclasses import replace

    rng = np.random.default_rng(1)
    x = rng.choice([-1.0, 1.0], (1312, 14))
    x[:, 0] = 1.0
    x[::3, 1] = np.nan
    a = rng.integers(2, size=1280)
    b = np.prod(x[:, 7:10], axis=1)
    y = (a - 0.5) * b[:1280] + rng.normal(size=len(a)) * 0.5
    data = Study(x[:1280], a, y, x[1280:], "continuous")
    features = np.repeat([0, 1], [7, 7])
    ev = new.discover(data, features)
    levels = np.zeros((len(data.query), 2))
    pred, mass = new.replace_variation(levels, levels[:, 0], data, ev)
    assert mass[2] > 0.95
    assert np.mean((pred[:, 1] - pred[:, 0] - b[1280:]) ** 2) < 0.025
    solo = new.discover(replace(data, query=data.query[:1]), features)
    change, o = new.combine(solo)
    np.testing.assert_allclose(change, pred[:1, 1] - pred[:1, 0], atol=1.0e-9)
    np.testing.assert_allclose(o, mass, atol=1.0e-9)
    ev2 = new.discover(replace(data, a=1 - data.a), features)
    change2, o2 = new.combine(ev2)
    np.testing.assert_allclose(change2, pred[:, 0] - pred[:, 1], atol=1.0e-8)
    np.testing.assert_allclose(o2, mass, atol=1.0e-8)
    with pytest.raises(ValueError):
        new.discover(data, features[:-1])


def test_constants_drop_and_zero_response_is_finite():
    x = np.random.default_rng(17).normal(size=(80, 5))
    x[:, 2:] = np.nan
    a = np.arange(80) % 2
    data = Study(x, a, np.zeros(80), x[:4], "binary")
    r = new.discover(data, np.arange(5))
    change, o = new.replace_variation(np.zeros((4, 2)), np.zeros(4), data, r)
    np.testing.assert_allclose(change, 0.0)
    assert np.isfinite(o).all()
    empty = Study(np.zeros_like(x), a, (np.arange(80) % 3 == 0).astype(float), x[:4], "binary")
    assert new.discover(empty, np.arange(5)) is None
