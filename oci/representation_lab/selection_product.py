"""Look for a shared source of treatment assignment and prognosis.

The search consumes covariates and assignment only. Its spherical reference
is an approximation after learning an embedding. It does not support an
inferential p-value, a claim of exchangeability, or a patient-level interval.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import betaincc

from . import residual_block as base

DEFAULT_LIMIT = 0.05


def columns(x, n):
    """Scale columns using their context only. Discard degenerate ones."""
    z = x - x[:n].mean(0)
    width = z[:n].std(0)
    keep = width > 1.0e-9
    return z[:, keep] / width[keep]


def span(x, n):
    """An orthonormal basis in training patients, with the same map on queries."""
    # Cholesky would fail with duplicate or redundant clinical variables.
    eig, v = np.linalg.eigh(x[:n].T @ x[:n])
    keep = eig > 1.0e-10 * max(eig[-1], 1.0)
    return x @ (v[:, keep] / np.sqrt(eig[keep]))


def _wishart(rng, d, df, repeats):
    """Draw standard Wishart matrices from triangular Gaussian factors."""
    if df < d or d < 1:
        raise ValueError("not enough dimensions for this null reference")
    factor = np.tril(rng.normal(size=(repeats, d, d)), -1)
    ix = np.arange(d)
    factor[:, ix, ix] = np.sqrt(rng.chisquare(df - ix, size=(repeats, d)))
    return factor @ factor.transpose(0, 2, 1)


@lru_cache(maxsize=64)
def largest_roots(rank, p, total, repeats=511):
    """Sample the largest squared projection of a fixed rank-dimensional space."""
    if not (rank > 0 and min(p, total - p) >= rank and repeats >= 1):
        raise ValueError("reference ranks out of bounds")
    rng = np.random.default_rng([260520, rank, p, total, repeats])
    a = _wishart(rng, rank, p, repeats)
    f = np.linalg.cholesky(a + _wishart(rng, rank, total - p, repeats))
    x = np.linalg.solve(f, a)
    q = np.linalg.solve(f, x.transpose(0, 2, 1))
    scores = np.sort(np.linalg.eigvalsh(q)[:, -1])
    scores.setflags(write=False)
    return scores


@dataclass(frozen=True)
class Choice:
    modulation: np.ndarray
    source: str
    degree: int
    score: float
    tail: float


def dense(features, q, z, r, total, label):
    """Search over all linear combinations of one set of activations."""
    n = len(r)
    u = r[:, None] * features[:n]
    u -= q @ (q.T @ u)
    eig, v = np.linalg.eigh(u.T @ u)
    keep = eig > 1.0e-9 * max(1.0, eig[-1])
    k = int(keep.sum())
    p = z.shape[1]
    if k == 0 or k > min(p, total - p):
        return None
    whitening = v[:, keep] / np.sqrt(eig[keep])
    cross = z[:n].T @ (u @ whitening)
    roots, directions = np.linalg.eigh(cross.T @ cross / n)
    score = np.clip(roots[-1], 0.0, 1.0)
    table = largest_roots(k, p, total)
    prob = (1 + np.sum(table >= score)) / (1.0 + len(table))
    coeff = whitening @ directions[:, -1]
    return Choice(features @ coeff, label, 2, float(score), float(prob))


def fixed(features, q, z, r, total, label, *, step=64):
    """Search individual coordinates and coordinate products, with a union bound."""
    n, p = len(r), z.shape[1]
    ix, jx = np.triu_indices(features.shape[1], 1)
    best = -1.0
    choice = None
    for size, first in ((2, np.arange(features.shape[1])), (3, ix)):
        for start in range(0, len(first), step):
            selected = first[start : start + step]
            h = features[:, selected]
            if size == 3:
                h = h * features[:, jx[start : start + step]]
            u = r[:, None] * h[:n]
            u -= q @ (q.T @ u)
            norm = (u * u).sum(0)
            proj = ((z[:n].T @ u) ** 2).sum(0) / n
            scores = np.divide(proj, norm, out=np.zeros_like(norm), where=norm > 1.0e-9)
            j = int(np.argmax(scores))
            if scores[j] > best:
                best = float(scores[j])
                choice = h[:, j].copy(), size
    if choice is None or best <= 0:
        return None
    score = min(1.0, best)
    p_null = betaincc(p / 2, (total - p) / 2, score)
    return Choice(
        choice[0],
        label,
        choice[1],
        score,
        min(1.0, float(p_null) * (features.shape[1] + len(ix))),
    )


def select(leading, z, treatment):
    """Maximize residual treatment imbalance. No response enters this function."""
    n = len(treatment)
    if (
        leading.ndim != 2
        or z.ndim != 2
        or not 2 <= leading.shape[1] <= 64
        or len(leading) != len(z)
        or n >= len(z)
        or treatment.shape != (n,)
        or not np.isin(treatment, [0.0, 1.0]).all()
        or not np.isfinite(leading).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("invalid columns or treatment")
    x = columns(leading, n)
    major = span(np.column_stack([np.ones(len(x)), x]), n)
    total = n - major.shape[1]
    p = z.shape[1]
    if p < 1 or total <= 2 * p + 5 or x.shape[1] < 1:
        raise ValueError("not enough observations for two residual blocks")
    if (
        np.abs(z[:n].T @ z[:n] / n - np.eye(p)).max() > 1.0e-5
        or np.abs(major[:n].T @ z[:n] / np.sqrt(n)).max() > 1.0e-5
    ):
        raise ValueError("expected a whitened complement of the leading features")
    r = treatment - major[:n] @ (major[:n].T @ treatment)
    norm = np.linalg.norm(r)
    if norm < 1.0e-6:
        raise ValueError("no independent treatment variation")
    q = np.column_stack([major[:n], r / norm])
    candidates = []
    for name, features in (("linear", x), ("sign", np.sign(x))):
        candidates.extend(
            [
                dense(features, q, z, r, total, "dense_" + name),
                fixed(features, q, z, r, total, "coordinate_" + name),
            ]
        )
    candidates = [c for c in candidates if c is not None]
    if not candidates:
        raise ValueError("no variable product direction")
    best = min(candidates, key=lambda c: c.tail)
    # Control multiplicity over the four working families even if some
    # have insufficient rank. No claim of validity for fitted clinical features.
    h = columns(best.modulation[:, None], n)
    if not h.shape[1]:
        raise ValueError("constant modulation")
    return Choice(
        h[:, 0], best.source, best.degree, best.score, min(1.0, 4.0 * best.tail)
    ), major


@dataclass(frozen=True)
class Update:
    crude: float
    regular: float
    standard: float
    prognosis: np.ndarray
    size: int
    association: float


@dataclass(frozen=True)
class Projection:
    """A selected product space after removing lower order regressors."""

    design: np.ndarray
    product: np.ndarray
    a: np.ndarray
    r: np.ndarray
    coordinate: np.ndarray
    choice: Choice

    @classmethod
    def fit(cls, leading, z, treatment):
        a = np.asarray(treatment, float)
        n = len(a)
        choice, major = select(leading, z, a)
        design = np.column_stack([major, z / np.sqrt(n)])
        raw = z * choice.modulation[:, None]
        orthogonal = raw - design @ (design[:n].T @ raw[:n])
        product = span(orthogonal, n)
        r = a - design[:n] @ (design[:n].T @ a)
        coordinate = product[:n].T @ r
        if (
            not product.shape[1]
            or n - design.shape[1] - product.shape[1] < 3
            or r @ r - coordinate @ coordinate <= max(0.01 * (r @ r), 1.0e-6)
        ):
            raise ValueError("no independent residual variation or treatment support")
        return cls(design, product, a.copy(), r, coordinate, choice)

    def adjust(self, y):
        """Change in an adjusted treatment coefficient when adding this space.

        The model can only correct information in measured covariates. Neither
        partial regression nor the variance estimate removes selection bias due
        to an unobserved common cause.
        """
        n = len(self.a)
        if y.shape != (n,) or not np.isfinite(y).all():
            raise ValueError("unaligned factual outcome")
        r = self.r
        v = self.coordinate
        u = y - self.design[:n] @ (self.design[:n].T @ y)
        w = self.product[:n].T @ u
        size = len(v)
        a0 = r @ r
        a1 = a0 - v @ v
        c = (r @ u - v @ w) / a1
        b = w - v * c
        delta = -(v @ b) / a0
        rank = n - self.design.shape[1] - size - 1
        e = u - r * c - self.product[:n] @ b
        variance = (e @ e) / rank
        deviation = np.sqrt(variance * (v @ v) / (a1 * a0))
        # In an orthonormal basis coefficient uncertainty is inflated along
        # the direction aligned with assignment. Separate that one dimension.
        direction = v / max(np.linalg.norm(v), 1.0e-20)
        common = (b @ direction) * direction
        remainder = b - common
        gain = max(0.0, 1.0 - deviation**2 / max(delta**2, 1.0e-40))
        residual = max(
            0.0, 1.0 - max(1, size - 3) * variance / max(remainder @ remainder, 1.0e-40)
        )
        prediction = self.product[n:] @ (gain * common + residual * remainder)
        return Update(
            float(delta),
            float(gain * delta),
            float(deviation),
            prediction,
            size,
            float((v @ v) / a0),
        )


METHODS = ("joint", "ungated", "shift", "prognosis")


def alternatives(s, reference, projection, *, limit=DEFAULT_LIMIT):
    """Apply corrections to one matched base. Work in fractions for RMST."""
    if (
        not np.array_equal(s.a, projection.a)
        or reference.shape != (len(s.query), 2)
        or len(projection.product) != s.n + len(s.query)
        or not np.isfinite(reference).all()
        or not 0.0 <= limit <= 1.0
    ):
        raise ValueError("mismatched study or threshold")
    y, ok, _ = base.adaptive._signal(s)
    if not all(ok):
        raise ValueError("unsupported follow-up")
    fit = projection.adjust(y)
    enabled = projection.choice.tail <= limit
    contrast = np.arange(2, dtype=float) - s.a.mean()
    shift = fit.regular * contrast
    updates = {
        "joint": 0.0,
        "ungated": fit.crude * contrast,
        "shift": shift if enabled else 0.0,
        "prognosis": shift + fit.prognosis[:, None] if enabled else 0.0,
    }
    out = base.corrected(s, reference, updates)
    return out, {
        "basis": projection.choice.source,
        "degree": projection.choice.degree,
        "selected": int(enabled),
        "criterion": projection.choice.tail,
        "strength": projection.choice.score,
        "r2": fit.association,
        "dimension": fit.size,
        "shift_before": fit.crude * s.unit,
        "shift_after": fit.regular * s.unit * enabled,
        "working_scale": fit.standard * s.unit,
    }
