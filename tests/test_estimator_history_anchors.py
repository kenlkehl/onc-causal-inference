"""Inputs to the post-encoder fit must be historical and factual."""

from itertools import permutations, product

import numpy as np
import pytest
from scipy import sparse

from oci.learned_axes.limited import History, associations
from scripts.estimator_lab.orientation_budget import allocation


def test_exact_permutation_centering():
    z = np.array([[-2.0, 1.0], [1.0, 2.0], [1.0, -3.0], [2.0, 3.0], [1.0, -2.0], [-3.0, -1.0]])
    v = np.column_stack(([1, 0, 0, 0, 1, 2], [2, 0, 2, 5, 2, 0], [0, 0, 0, 8, 8, 8]))
    group = np.repeat([0, 1], 3)
    pairs = list(product(permutations(range(3)), permutations(range(3, 6))))
    scores = []
    for l, r in pairs:
        ix = np.array(l + r)
        m, score = associations(z, sparse.csr_matrix(v[ix]), group)
        scores.append(score)
        if np.array_equal(ix, np.arange(6)):
            centered = np.vstack((v[:3] - v[:3].mean(0), v[3:] - v[3:].mean(0)))
            direct = (centered[:, :2] / centered[:, :2].std(0)).T @ z / len(v)
            np.testing.assert_allclose(m[:2], direct, atol=1e-10)
            assert np.all(m[-1] == 0)
    np.testing.assert_allclose(np.mean(scores, 0), np.zeros(3), atol=1e-10)


def test_repeated_question_budget():
    c = np.arange(384) % 3
    ref = np.arange(384) < 96
    ranks = allocation(c, ref, 16)
    for k in [1, 3, 8, 16]:
        select = ranks < k
        assert np.all(select.sum(1) == k)
        for i in range(3):
            for r in [ref, ~ref]:
                assert np.ptp(select[(c == i) & r].sum(0)) == 0
    assert np.array_equal(ranks, allocation(c, ref, 16))


def test_one_observation_per_person_and_no_assignment_in_anchor_fit():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(2400, 9))
    project = rng.normal(size=(9, 46))
    g = np.arange(2400) % 4
    ref = np.arange(2400) < 320
    a = rng.integers(0, 2, size=(2400, 16))
    one = allocation(g, ref, 16) < 1
    y = x @ rng.normal(size=(9, 16)) + rng.normal(size=a.shape)
    a, y = [np.where(one, v, np.nan) for v in (a, y)]
    data = [v[ix] for ix in (~ref, ref) for v in (a, y)]
    z = sparse.csr_matrix((x[~ref] @ rng.normal(size=(9, 100)) > 1).astype(float))
    out = []
    for xx in [x, x @ project]:
        d = History.prepare(xx[~ref], g[~ref])
        p, stats = d.from_observations(*data, count=7, steps=7)
        assert stats["responses"] == 2080 and stats["minimum"] > 100
        q, _ = d.from_anchors(z, count=7, steps=7)
        out.append((p.transform(xx[ref]), q.transform(xx[ref])))
    for v, w in zip(*out, strict=True):
        np.testing.assert_allclose(v, w, atol=1.0e-7)
    with pytest.raises(ValueError):
        d.from_observations(np.nan_to_num(data[0]), *data[1:])
    with pytest.raises(ValueError):
        d.from_anchors(z[:16])
    with pytest.raises(ValueError):
        d.from_anchors(z * 0, count=3)
