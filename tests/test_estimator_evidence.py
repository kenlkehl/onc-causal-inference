"""Interactions, query isolation, and the randomized factual loss."""

from itertools import combinations, product

import numpy as np
import pytest
import torch

from oci.estimator_lab.study import Study
from oci.learned_study import evidence, search


@pytest.mark.parametrize("degree", [2, 3])
def test_search_agrees_with_exhaustive_centered_products(degree):
    g = torch.Generator().manual_seed(13252)
    x = torch.randn(93, 8, dtype=torch.float64, generator=g)
    t = torch.randn(93, 4, dtype=x.dtype, generator=g)
    t -= t.mean(0, keepdim=True)
    candidates = list(combinations(range(x.size(1)), degree))
    merits = []
    for indices in candidates:
        z = x[:, indices].prod(1)
        merits.append(((z @ t).abs().max() / z.std(correction=0).clamp_min(0.1)).item())
    for k in (1, 17, 63):
        idx = search.search(x, t, degree, k, cells=2 * len(x))
        expected = [list(candidates[j]) for j in np.argsort(merits)[::-1][:k]]
        assert idx.T.tolist() == expected


@pytest.mark.parametrize("d", [2, 3])
def test_parity_invisible_to_every_main_effect(d):
    grid = torch.tensor(list(product((-1.0, 1.0), repeat=7)))
    a = 0.5 * (grid[:, 0] + 1)
    x = grid[:, 1:]
    v = x[:, -d:].prod(dim=1)
    y = (2 * a - 1) * v
    torch.testing.assert_close(x.T @ y, torch.zeros(6))
    torch.testing.assert_close(x.T @ v, torch.zeros(6))
    t = search.contrasts(x, a, y)
    idx = search.search(x, t, d, 1, cells=len(x))
    assert idx.flatten().tolist() == list(range(6 - d, 6))
    # None of these variables needs to survive the main-effect budget.
    col, tags = search.library(
        torch.cat([x, x[:1]]), torch.zeros(len(x) + 1, 1), a, y, search.Budget(1, 1, 1, 1)
    )
    torch.testing.assert_close(col[:-1, d], v)
    assert tags[d, 0] == d


def test_unchanged_context_and_query_when_other_queries_change():
    g = np.random.default_rng(15)
    x = g.normal(size=(325, 10))
    x[::5, 3] = np.nan
    a = g.binomial(1, 0.35, size=310)
    y = g.normal(size=310)

    def prepare(q):
        s = Study(x[:310], a, y, q, "continuous", embedded=3)
        return evidence.prepare(s)

    first = prepare(x[310:311])
    second = prepare(np.r_[x[310:], g.normal(size=(4, 10)) * 1000])
    for k, v in first.context.items():
        torch.testing.assert_close(v, second.context[k])
    torch.testing.assert_close(first.query[0], second.query[0])


def test_no_features_or_one_unvarying_arm():
    x = np.ones((96, 2))
    a = np.arange(len(x)) % 2
    y = np.zeros(len(x))
    s = Study(x, a, y, x[:2], "binary")
    prepared = evidence.prepare(s)
    assert (prepared.context["tags"][:, 0] < 0).all()
    assert torch.count_nonzero(prepared.query) == 0
    assert all(torch.isfinite(z).all() for z in prepared.context.values())
    assert prepared.bounded
    with pytest.raises(evidence.Unsupported):
        evidence.prepare(Study(x, (np.arange(len(x)) < 4), y, x[:2], "binary"))


def test_randomized_empirical_risk_matches_squared_loss_in_expectation():
    # Exhaust every fair factual assignment for this toy training population.
    # The predictor never sees this paired table.
    dtype = torch.float64
    g = torch.Generator().manual_seed(2155)
    q, p = 4, 9
    c, s, h = 0.6, 0.31, 365.0
    x = torch.randn(q, p, dtype=dtype, generator=g)
    b = torch.randn(1, 2, dtype=dtype, generator=g, requires_grad=True)
    w = torch.randn(1, 2, p, dtype=dtype, generator=g, requires_grad=True)
    prep = evidence.Evidence({"level": torch.tensor([-4.0, 2.0], dtype=dtype)}, x, c, s, h, True)
    complete = torch.rand(q, 2, dtype=dtype, generator=g) * h
    fits = []
    for mask in product((0, 1), repeat=q):
        response = complete[torch.arange(q), list(mask)].numpy()
        target = evidence.randomized(prep, np.array(mask), response)
        fits.append(evidence.risk(b, w, {k: v[None] for k, v in target.items()})[0])
    estimate = torch.stack(fits).mean(0)

    def mp(a):
        return torch.stack((a.mean(1), a[:, 1] - a[:, 0]), dim=1)

    pred = mp(b + x @ w[0].T)
    truth = mp((complete / h - c) / s)
    row = pred * (pred - 2 * truth)
    means = pred.mean(0) * (pred.mean(0) - 2 * truth.mean(0))
    expected = torch.cat((row.mean(0), means))
    torch.testing.assert_close(estimate, expected)
    for observed, wanted in zip(
        torch.autograd.grad(estimate.sum(), (b, w)), torch.autograd.grad(expected.sum(), (b, w))
    ):
        torch.testing.assert_close(observed, wanted)
    constrained = prep.apply(b[0], w[0])
    assert constrained.min() >= 0 and constrained.max() <= h
