"""Direct enumeration is small enough to audit all signs and prior factors."""

from itertools import combinations, product
from math import comb

import numpy as np
import pytest
from scipy.special import logsumexp

from oci.representation_lab import thresholds as scan


def enumerate_cells(x, q, a, r, u, unit):
    grids = scan.splits(x, q)
    width = grids[3].shape[1]
    n = len(a)
    w = r * r
    score = r * (u - r * (r @ u / w.sum()))
    noise = score**2
    common = noise.sum() / w.sum()
    terms = []
    prior = np.array(scan.ORDER[:width])
    for size, p in enumerate(prior, 1):
        bins = len(scan.GRIDS[size])
        denom = comb(width, size) * bins**size
        for ids in combinations(range(width), size):
            for qs in product(range(bins), repeat=size):
                values = grids[size][:, np.asarray(ids) * bins + np.asarray(qs)]
                options = [(values[:, 0], 1.0)]
                if size > 1:
                    options = [
                        ((values == bits).all(1), 0.65 / 2**size)
                        for bits in product([False, True], repeat=size)
                    ]
                    options.append((((~values).sum(1) % 2) == 0, 0.35))
                for member, share in options:
                    b = member[:n]
                    f = w[b].sum() / w.sum()
                    energy = w.sum() * f * (1 - f)
                    wt = p / prior.sum() * share * scan.ACTIVE / denom
                    if (
                        energy <= 0.5
                        or min(
                            np.sum(a[b]),
                            np.sum(a[~b]),
                            np.sum(1 - a[b]),
                            np.sum(1 - a[~b]),
                        )
                        < 5
                    ):
                        terms.append((np.log(wt), 0, np.zeros(len(q))))
                        continue
                    local = (noise * (b - f) ** 2).sum()
                    s = score[b].sum()
                    v = max(0.5 * common, (local + 8 * common) / (energy + 8))
                    vals = []
                    for h in np.asarray(scan.SCALES) * unit:
                        gauss = h**-2 + energy / v
                        beta = s / (v * gauss)
                        lbf = 0.5 * (-np.log(gauss * h * h) + gauss * beta**2)
                        vals.append((lbf, beta))
                    z = logsumexp([ll for ll, _ in vals])
                    b = sum(beta * np.exp(ll - z) for ll, beta in vals)
                    terms.append((np.log(wt / len(vals)) + z, size, member[n:] * b))
    terms.append((np.log(1 - scan.ACTIVE), 0, np.zeros(len(q))))
    z = logsumexp([ll for ll, _, _ in terms])
    changes = np.zeros(len(q))
    masses = np.zeros(4)
    for ll, size, delta in terms:
        changes += np.exp(ll - z) * delta
        masses[size] += np.exp(ll - z)
    return masses, changes, len(terms) - 1


def fixture(n=512, p=4):
    rng = np.random.default_rng(1234)
    x = rng.normal(size=(n + 31, p))
    if p >= 2:
        x[:54, 1] = np.nan
        x[-4:, 1] = np.nan
    if p >= 3:
        x[:, 2] = (x[:, 2] > 0.9).astype(float)
    e = 0.5 + 0.3 * np.tanh(x[:n, 0])
    a = (rng.uniform(size=n) < e).astype(float)
    r = a - e
    u = r * (0.23 + 0.49 * (x[:n, 0] > 0)) + rng.normal(size=n) * 0.45
    return x[:n], x[n:], a, r, u, 0.51


@pytest.mark.parametrize("p,size", [(1, 7), (2, 5), (4, 12), (6, 2048)])
def test_agrees_with_direct_enumeration(p, size):
    data = fixture(p=p)
    prob, change, candidates = enumerate_cells(*data)
    result = scan.scan(*data, size=size, double=True)
    assert result.contrast_count == candidates
    np.testing.assert_allclose(result.probabilities, prob, atol=2e-11)
    np.testing.assert_allclose(result.change, change, atol=2e-11)
    approx = scan.scan(*data, size=size)
    np.testing.assert_allclose(approx.probabilities, prob, atol=4e-5)
    np.testing.assert_allclose(approx.change, change, atol=4e-5)


def test_rows_columns_and_query_isolation():
    x, q, a, r, u, unit = fixture(p=8)
    b = scan.scan(x, q, a, r, u, unit, double=True)
    order = np.random.default_rng(45).permutation(len(a))
    c = scan.scan(
        x[order, ::-1], q[:1, ::-1], a[order], r[order], u[order], unit, double=True
    )
    np.testing.assert_allclose(c.change, b.change[:1], atol=1.0e-12)
    np.testing.assert_allclose(c.probabilities, b.probabilities, atol=1.0e-12)
    # The forecast reference level is irrelevant. Reversing arms negates
    # all centered predictions, changing units scales them accordingly.
    d = scan.scan(x, q, 1 - a, -r, 7 * (u + 2 * r), unit * 7, double=True)
    np.testing.assert_allclose(d.change, -7 * b.change, atol=1.0e-11)
    np.testing.assert_allclose(d.probabilities, b.probabilities, atol=1.0e-11)


@pytest.mark.parametrize("mode", ["cell", "parity"])
def test_recovers_triple_with_strong_signal(mode):
    rng = np.random.default_rng(192)
    x = rng.normal(size=(4608, 12))
    group = (x[:, :3] > 0).all(1) if mode == "cell" else (x[:, :3].prod(1) > 0)
    n = 4096
    r = rng.choice([-0.5, 0.5], n)
    a = r + 0.5
    u = r * (0.4 + 1.7 * group[:n]) + rng.normal(size=n) * 0.5
    got = scan.scan(x[:n], x[n:], a, r, u, 1.0, size=71)
    test = group[n:]
    assert got.probabilities[3] > 0.995
    assert got.change[test].mean() - got.change[~test].mean() > 1.35
    assert np.corrcoef(got.change, test)[0, 1] > 0.92


def test_missingness_null_and_invalid():
    x, q, a, r, u, unit = fixture()
    q[:] = 3.0
    x[:, :] = np.nan
    x[:, 0] = 2.0
    out = scan.scan(x, q, a, r, u, unit)
    assert out.columns == 0 and not out.change.any()
    x[3, 0] = np.nan
    out = scan.scan(x, q, a, r, u, unit)
    assert out.columns == 1 and out.contrast_count == 7
    np.testing.assert_allclose(out.probabilities, [1.0, 0.0, 0.0, 0.0])
    assert not out.change.any()
    with pytest.raises(ValueError):
        scan.scan(x, q, a, r, u, 0.0)
    with pytest.raises(ValueError):
        scan.scan(x, q, a, r * 8, u, unit)
    with pytest.raises(ValueError):
        scan.scan(x, q[:, 1:], a, r, u, unit)
    with pytest.raises(ValueError):
        scan.scan(x, q, a, r, u[:-1], unit)
