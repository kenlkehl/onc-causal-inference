"""Exact posterior mean under the randomized, balanced sign model.

Only for that theoretical experiment. Intentionally does not estimate
confounding, unequal assignment or arm means. The fit receives no latent
variables, target values, or specification of the actual interacting subset.
"""

from dataclasses import dataclass
from math import comb

import numpy as np
from numba import njit
from scipy.special import logsumexp

from oci.estimator_lab.signs import bits, population

from .risk_limits import Model, evidence


@njit(cache=True)
def _matches(x, h, n, k, m):
    p, width = x.shape
    out = np.empty(m, np.int32)
    w = np.empty(width, np.uint64)
    v = np.empty(width, np.uint64)
    r = 0
    for i in range(p):
        for a in range(width):
            v[a] = h[a] ^ x[i, a]
        if k == 1:
            b = 0
            for a in range(width):
                b += population(v[a])
            out[r] = n - b
            r += 1
            continue
        for j in range(i + 1, p):
            for a in range(width):
                w[a] = v[a] ^ x[j, a]
            if k == 2:
                b = 0
                for a in range(width):
                    b += population(w[a])
                out[r] = n - b
                r += 1
                continue
            for l in range(j + 1, p):
                b = 0
                for a in range(width):
                    b += population(w[a] ^ x[l, a])
                out[r] = n - b
                r += 1
    if r != m:
        raise ArithmeticError("incomplete sign search")
    return out


@njit(cache=True)
def _accumulate(k, counts, coefficient, x, out, tol):
    """Contract one monomial degree with query rows in lexicographic order."""
    p = x.shape[1]
    loss = 0.0
    r = 0
    for i in range(p):
        if k == 1:
            w = coefficient[counts[r]]
            if abs(w) > tol:
                for a in range(len(out)):
                    out[a] += w * x[a, i]
            else:
                loss += abs(w)
            r += 1
            continue
        for j in range(i + 1, p):
            if k == 2:
                w = coefficient[counts[r]]
                if abs(w) > tol:
                    for a in range(len(out)):
                        out[a] += w * x[a, i] * x[a, j]
                else:
                    loss += abs(w)
                r += 1
                continue
            for l in range(j + 1, p):
                w = coefficient[counts[r]]
                if abs(w) > tol:
                    for a in range(len(out)):
                        out[a] += w * x[a, i] * x[a, j] * x[a, l]
                else:
                    loss += abs(w)
                r += 1
    return loss


def valid(x, p):
    z = np.asarray(x)
    if z.ndim != 2 or not len(z) or z.shape[1] != p or not np.isin(z, [-1, 1]).all():
        raise ValueError("expected a nonempty sign matrix")
    return np.ascontiguousarray(z, dtype=np.int8)


@dataclass
class Fit:
    p: int
    null: float
    posterior: dict
    counts: dict
    coefficient: dict

    def predict(self, query, *, tolerance=0.0):
        """Second result bounds absolute error due to omitted coefficients."""
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        q = valid(query, self.p)
        y = np.zeros(len(q))
        denom = sum(len(x) for x in self.counts.values())
        loss = sum(
            _accumulate(k, h, self.coefficient[k], q, y, tolerance / denom)
            for k, h in self.counts.items()
        )
        return y, loss

    def variation(self):
        """Exact variance among fresh people with independent fair signs."""
        return sum(
            np.bincount(self.counts[k], minlength=len(v)) @ (v * v)
            for k, v in self.coefficient.items()
        )

    def component(self, subset):
        """Coefficient of an arbitrary subset, for outside scoring only."""
        ix = sorted(subset)
        if not ix or len(set(ix)) != len(ix) or ix[0] < 0 or ix[-1] >= self.p:
            raise ValueError("invalid subset")
        k = len(ix)
        if k not in self.counts:
            return 0.0
        start = 0
        rank = 0
        for j, l in enumerate(ix):
            rank += comb(self.p - start, k - j) - comb(self.p - l, k - j)
            start = l + 1
        return float(self.coefficient[k][self.counts[k][rank]])


def fit(x, treatment, y, *, prior=None):
    """Compute all posterior coefficients from observed assignments and outcomes."""
    if np.ndim(x) != 2:
        raise ValueError("need patient rows")
    m = Model(np.shape(x)[1]) if prior is None else prior
    z = valid(x, m.p)
    n = len(z)
    a = np.asarray(treatment)
    r = np.asarray(y)
    if (
        a.shape != (n,)
        or r.shape != a.shape
        or n > np.iinfo(np.int32).max
        or not np.isin(a, [0, 1]).all()
        or not np.isin(r, [0, 1]).all()
    ):
        raise ValueError("expected aligned binary treatment and outcome")
    packed = bits(z < 0)
    h = bits((a != r)[:, None])[0]
    null = np.log(m.null) if m.null > 0 else -np.inf
    logs = {}
    matches = {}
    values = {}
    priors = {}
    for k in m.orders:
        tab = _matches(packed, h, n, k, m.count(k))
        hits = np.bincount(tab, minlength=n + 1)
        lr, v = evidence(n, 2 * np.arange(n + 1) - n, m.effective(k))
        ll = lr + np.log(m.mass(k))
        populated = hits > 0
        logs[k] = logsumexp(np.log(hits[populated]) + ll[populated])
        matches[k] = tab
        values[k] = v
        priors[k] = np.where(populated, ll, -np.inf)
    total = logsumexp([null, *logs.values()])
    beta = {k: values[k] * np.exp(priors[k] - total) for k in m.orders}
    post = {k: float(np.exp(w - total)) for k, w in logs.items()}
    return Fit(m.p, float(np.exp(null - total)), post, matches, beta)
