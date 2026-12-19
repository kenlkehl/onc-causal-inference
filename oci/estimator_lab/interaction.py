"""Context-dependent nominations for a joint two-arm regression.

The raw screen can miss a response modifier when prognosis is strong or
when assignment and baseline risk cancel its marginal association. Add
products suggested by those nuisance terms and allocate a separate search
budget after removing them. Only the observed study is used.
"""

from dataclasses import replace
from math import comb

import numpy as np

from .basis import standard
from .candidates import search


def augment(lib, values, prior, degree, n, mass):
    if not len(values):
        return lib
    x = np.column_stack(values)
    probability = np.concatenate(prior)
    d = np.concatenate(degree)
    std = x[:n].std(0)
    active = (std > 1.0e-8) & np.isfinite(std)
    if not active.any():
        return lib
    x = standard(x[:, active], n, 4.0)
    if x.shape[1] != active.sum() or not 0 < mass < 1 or len(probability) != len(active):
        raise ValueError("inconsistent additional candidates")
    return replace(
        lib,
        terms=np.column_stack([lib.terms, x]),
        prior=np.r_[lib.prior * (1.0 - mass), probability[active] * mass],
        degree=np.r_[lib.degree, d[active]],
    )


def coupled(lib, a, y, max_sources=5, mass=0.08):
    """Products of strongly predictive assignment and prognostic factors.

    These are nonlinear features, potentially involving more observed
    columns than underlying traits. Repeated balanced signs cancel exactly.
    """
    n = len(a)
    f = lib.terms[:n]
    if f.shape[1] == 0:
        return lib
    cost = np.sqrt(2.0 * np.log(1.0 / lib.prior))

    def select(v):
        v = v - v.mean()
        score = abs(f.T @ v) / max(np.linalg.norm(v), 1.0e-8)
        excess = score - cost
        top = np.argsort(-excess, kind="stable")[:max_sources]
        return top[excess[top] > 0.75]

    left = select(a)
    right = select(y)
    pairs = sorted({tuple(sorted((i, j))) for i in left for j in right if i != j})
    if not pairs:
        return lib
    i, j = np.array(pairs).T
    x = lib.terms[:, i] * lib.terms[:, j]
    count = len(i)
    return augment(lib, [x], [np.full(count, 1.0 / count)], [np.zeros(count, dtype=int)], n, mass)


def scores(r, u):
    """Residualized effect with the in-sample constant removed."""
    tau = (r @ u) / max(1.0e-10, r @ r)
    s = r * (u - r * tau)
    s -= s.mean()
    if not np.isfinite(s).all():
        raise ValueError("nonfinite score")
    return s / max(1.0e-10, np.linalg.norm(s))


def focused(lib, a, y, r, u, *, keep=24, triples=84, mass=0.25):
    """Screen for effect modification after adjusting for treatment and prognosis."""
    n = len(a)
    signal = scores(r, u)
    if not np.any(signal):
        return lib
    # The first block of terms contains the univariate coordinates including
    # learned axes. Use the same columns for all patients.
    total = lib.scanned[0]
    x = lib.terms[:, :total]
    if total < 2:
        return lib
    parts = []
    probs = []
    degrees = []
    q = np.minimum(3.0, np.maximum(-3.0, x))
    cut = np.median(q[:n], axis=0)
    sign = np.sign(q - cut)
    views = [q, sign] if ((abs(q[:n]) < 0.75).mean(0) > 0.15).any() else [q]
    for raw in views:
        # Keep the count and prior mass for *all* screened combinations.
        # A term is not privileged just because it won the first pass.
        for d, budget in [(2, 0.7), (3, 0.3)]:
            if total < d:
                continue
            if d == 3 and triples and total > triples:
                continue
            m = raw[:n].clip(-2.0, 2.0)
            m = m / np.maximum(1.0e-5, np.sqrt((m * m).mean(0)))
            sig = np.column_stack([signal, np.zeros(n), np.zeros(n)])
            ids = search(m, sig, d, keep)
            terms = raw[:, ids[0]] * raw[:, ids[1]]
            if d == 3:
                terms *= raw[:, ids[2]]
            parts.append(terms)
            probs.append(np.full(terms.shape[1], budget / (len(views) * comb(total, d))))
            degrees.append(np.full(terms.shape[1], d, dtype=int))
    return augment(lib, parts, probs, degrees, n, mass)
