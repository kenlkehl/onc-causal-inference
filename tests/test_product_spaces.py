from itertools import combinations, product

import numpy as np
import pytest

from oci.representation_lab import product_spaces as spaces


def brute(x, r, d, count):
    n, p, m = x.shape
    rankings = [{}, {}]
    for support in combinations(range(p), d):
        stats = []
        sizes = []
        for f in product(range(m), repeat=d):
            z = x[:, support, f].prod(axis=1)
            ss = ((z - z.mean()) ** 2).sum()
            stats.append((z @ r) ** 2 / (ss + 0.0225 * n))
            sizes.append(ss / (ss + 0.0225 * n))
        scale = max(1, sum(sizes))
        for i, v in enumerate((stats[0], (np.sum(stats, 0) - scale) / scale**0.5)):
            rankings[i][support] = np.r_[v, min(v[0], v[1])]

    def choices(scores):
        return tuple(
            sorted(
                set().union(
                    *(
                        sorted(scores, key=lambda k, j=j: scores[k][j], reverse=True)[
                            :count
                        ]
                        for j in range(4)
                    )
                )
            )
        )

    return tuple(choices(z) for z in rankings)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("r", [1, 2])
def test_exact_support_scan(d, r):
    rng = np.random.default_rng(871)
    x = rng.normal(size=(121, 9, r))
    a = rng.choice([0, 1], len(x))
    v = spaces.signals(a, rng.normal(size=len(x)))
    np.testing.assert_allclose(v.T @ v / len(x), np.eye(3), atol=1e-12)
    expected = brute(x, v, d, 4)
    for batch in (1, 9, 40):
        assert spaces.scan(x, v, d, keep=4, precise=True, batch=batch) == expected
        assert spaces.scan(x, v, d, keep=4, batch=batch) == expected


def test_context_transform_and_query_separation():
    rng = np.random.default_rng(89)
    x = rng.normal(size=(610, 8))
    x[:, 0] = 7
    x[::5, 4] = np.nan
    x[:, 1] = np.arange(len(x)) % 2
    q = rng.normal(size=(20, 8))
    z, b, indices = spaces.coordinates(x, q)
    assert 0 not in indices and z.shape == (630, 8, 2)
    np.testing.assert_allclose(z[:610].mean(0), 0.0, atol=1e-10)
    np.testing.assert_allclose((z[:610, :, 0] * z[:610, :, 1]).mean(0), 0.0, atol=1e-10)
    np.testing.assert_allclose(z[:, indices.index(1), 1], 0.0)
    keep = ((0, 2, 3), (3, 5, 7))
    grouped = spaces.project(z, keep, len(x))
    assert grouped.shape == (630, 2, 8)
    partial = spaces.coordinates(x, np.vstack([q[:1], np.full((1, 8), np.nan)]))[0]
    np.testing.assert_allclose(
        grouped[:611], spaces.project(partial, keep, len(x))[:611]
    )
    assert np.isfinite(b).all()


def test_curvature_without_marginal_effects():
    rng = np.random.default_rng(901)
    x = rng.normal(size=(4000, 26))
    z, _, _ = spaces.coordinates(x, x[:1])
    z = z[: len(x)]
    y = z[:, 1, 0] * z[:, 4, 1] * z[:, 13, 1] + rng.normal(size=len(x)) * 0.7
    r = spaces.signals(rng.integers(0, 2, len(x)), y)
    rank, joint = spaces.scan(z, r, 3, keep=3)
    assert (1, 4, 13) in joint
    assert (1, 4, 13) not in rank
