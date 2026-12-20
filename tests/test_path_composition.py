from itertools import permutations, product

import numpy as np
import pytest

from scripts.estimator_lab.path_composition import evaluate, independent, product_mean


@pytest.mark.parametrize("factors", [1, 2, 3])
def test_exact_against_every_combination(factors):
    g = np.random.default_rng(927)
    n = 9
    k = 4
    x = [g.normal(size=(n, k, h)) + 0.3 for h in (2, 3, 2)[:factors]]
    y = [g.normal(size=v.shape) - 0.5 for v in x]
    moments = []
    for a in permutations(range(k), factors):
        for b in product(*(range(v.shape[2]) for v in x)):

            def pick(side, a=a, b=b):
                return [side[j][:, a[j], b[j]] for j in range(factors)]

            left, right = pick(x), pick(y)
            u, v = np.prod(left, axis=0), np.prod(right, axis=0)
            joined = np.mean(u * v)
            separate = np.prod(np.mean(np.asarray(left) * np.asarray(right), axis=1))
            moments.append(
                [
                    joined,
                    joined - u.mean() * v.mean(),
                    separate,
                    separate
                    - np.prod(np.mean(left, axis=1)) * np.prod(np.mean(right, axis=1)),
                ]
            )
    m = product_mean(x, y, block=4)
    v = independent(x, y)
    np.testing.assert_allclose(
        [m.total, m.centered, v.total, v.centered], np.mean(moments, 0), atol=2.0e-13
    )


def test_identity_and_absence():
    g = np.random.default_rng(135)
    parts = [g.normal(size=(16, 6, 3)) for _ in range(3)]
    for k in ("observed", "independent"):
        assert evaluate(parts, parts)[k] == pytest.approx(1.0)
        assert evaluate(parts, [np.zeros_like(v) for v in parts])[k] == pytest.approx(
            0.0
        )
    with pytest.raises(ValueError):
        product_mean(parts[:2], parts)
