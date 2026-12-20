"""Mean calibration with randomly linked pretreatment histories.

Only one binary outcome is observed per patient. The optional second record
is supplied on a random subset of each fold, in the same anonymous order as
the continuous scores from the text. At prediction, only text is available.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np
import torch
from scipy.stats import chi2

from .trial_products import Dictionary


def signs(a, y):
    """Orthogonal directions for assignment and responses in each arm."""
    a = np.asarray(a, float)
    y = np.asarray(y, float)
    if (
        a.ndim != 1
        or y.shape != a.shape
        or set(a) != {0.0, 1.0}
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("observed binary outcomes and both treatments required")
    residuals = [np.where(a == j, y - y[a == j].mean(), 0.0) for j in range(2)]
    z = np.stack([a - a.mean(), *residuals])
    return z / np.maximum(1e-6, np.sqrt((z * z).mean(1, keepdims=True)))


@lru_cache(maxsize=1024)
def cutoff(count):
    # A conservative screening rule under an independent sampling
    # approximation. No inferential interpretation of the cutoff is used.
    return float(chi2.isf(0.05 / (3 * count), 3))


def unpack(model, order, indices):
    """Map positions from Dictionary.project to measured columns."""
    if order == 1:
        return indices[:, None]
    if order == 2:
        return torch.stack([model.j[indices], model.k[indices]], 1)
    loc = model.pick[indices]
    j = loc // model.p
    return torch.stack([model.j[j], model.k[j], loc % model.p], 1)


@torch.no_grad()
def choose(x, a, y, device, limit=12):
    """Search every distinct product for explanatory power in the observed data."""
    z = signs(a, y)
    model = Dictionary(x, device=device, dtype=torch.float32, chunk=1024)
    if model.n != z.shape[1] or limit < 1:
        raise ValueError("invalid score search")
    power = torch.zeros_like(model.energy)
    for v in z:
        v = torch.as_tensor(v, **model.options)
        power.add_(model.project(v - v.mean()).square())
    power /= model.energy + 0.01 * model.n
    selected = []
    for d, group in enumerate(power.split(model.counts), 1):
        m = comb(model.p, d)
        if m:
            value, which = torch.topk(group, min(m, limit))
            terms = unpack(model, d, which).cpu().numpy()
            selected.extend(tuple(r) for r in terms[value.cpu().numpy() >= cutoff(m)])
    return tuple(selected)


def design(x, terms):
    """The same raw product basis applies to measured and predicted signs."""
    z = np.asarray(x, float)
    return (
        np.column_stack([np.prod(z[:, k], axis=1) for k in terms])
        if terms
        else np.zeros((len(z), 0))
    )


@dataclass(frozen=True)
class Regression:
    terms: tuple
    center: np.ndarray
    propensity: np.ndarray
    arms: np.ndarray

    def predict(self, x):
        z = np.column_stack([np.ones(len(x)), design(x, self.terms) - self.center])
        e = (z @ self.propensity).clip(0.045, 0.955)
        return e, (z @ self.arms).clip(0.0, 1.0)


def regress(x, a, y, device):
    terms = choose(x, a, y, device)
    z = design(x, terms)
    center = z.mean(0)
    z = np.column_stack([np.ones(len(z)), z - center])
    # The linear fit targets probabilities on their original scale. Neither
    # the propensity nor either arm intercept is penalized.
    p = z.shape[1]
    penalty = np.diag(np.r_[0.0, np.ones(p - 1)])
    propensity = np.linalg.solve(z.T @ z + 10.0 * penalty, z.T @ a)
    outcome = np.column_stack([z, z * (a[:, None] - 0.5)])
    ridge = np.kron(np.diag([20.0, 80.0]), penalty)
    base, delta = np.linalg.solve(outcome.T @ outcome + ridge, outcome.T @ y).reshape(
        2, p
    )
    return Regression(
        terms,
        center,
        propensity,
        np.column_stack([base - 0.5 * delta, base + 0.5 * delta]),
    )


def augment(a, y, e, m):
    """One score for each arm, from a single realized treatment and response."""
    if (
        e.shape != a.shape
        or y.shape != a.shape
        or m.shape != (len(a), 2)
        or not np.isin(a, [0, 1]).all()
        or not np.isin(y, [0, 1]).all()
        or not ((e > 0.0) & (e < 1.0)).all()
        or not ((m >= 0) & (m <= 1)).all()
    ):
        raise ValueError("invalid observed scores")
    w = np.column_stack([(1 - a) / (1 - e), a / e])
    return m + w * (y[:, None] - m)


def correction(proxy, linked, rows):
    """Simple random sampling with the same inclusion fraction in each fold."""
    rows = np.asarray(rows)
    if (
        proxy.ndim != 2
        or proxy.shape[1] != 2
        or linked.shape != (len(rows), 2)
        or rows.ndim != 1
        or not np.issubdtype(rows.dtype, np.integer)
        or not len(rows)
        or rows.min() < 0
        or rows.max() >= len(proxy)
        or len(np.unique(rows)) != len(rows)
        or not np.isfinite(proxy).all()
        or not np.isfinite(linked).all()
    ):
        raise ValueError(
            "expected exactly one linked score per measured context patient"
        )
    return proxy.mean(0) + (linked - proxy[rows]).mean(0)


@dataclass(frozen=True)
class Forecast:
    predictions: np.ndarray
    target: np.ndarray


@dataclass(frozen=True)
class Sample:
    """A linked sample contains no unmeasured history rows."""

    indices: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class Predictions:
    held: np.ndarray
    queries: np.ndarray
    scores: np.ndarray
    n_terms: tuple


def folds(n, seed):
    if n < 64 or n % 32:
        raise ValueError(
            "expected at least 64 context patients in complete blocks of 32"
        )
    return np.random.default_rng(seed).permutation(n).reshape(4, -1)


def draw(records, blocks, denominator):
    if denominator not in (1, 4, 8) or blocks.shape[1] % denominator:
        raise ValueError("expected equal sampling fractions")
    rows = blocks[:, : blocks.shape[1] // denominator].flatten()
    return Sample(rows, records[rows].copy())


def validate(x, a, y, query, blocks, sample):
    n = len(x)
    if (
        x.ndim != 2
        or not 1 <= x.shape[1] <= 512
        or query.ndim != 2
        or not len(query)
        or query.shape[1] != x.shape[1]
        or blocks.shape != (4, n // 4)
        or not np.issubdtype(blocks.dtype, np.integer)
        or not np.array_equal(np.sort(blocks.ravel()), np.arange(n))
        or not np.isfinite(x).all()
        or not np.isfinite(query).all()
        or max(np.max(abs(x)), np.max(abs(query))) > 1.00001
    ):
        raise ValueError("invalid measurements or folds")
    if (
        a.shape != (n,)
        or y.shape != (n,)
        or not np.isin(y, [0, 1]).all()
        or not np.isin(a, [0, 1]).all()
    ):
        raise ValueError("one observation per context patient required")
    if sample is None:
        return
    rows = sample.indices
    if (
        rows.ndim != 1
        or not len(rows)
        or not np.issubdtype(rows.dtype, np.integer)
        or sample.values.shape != (len(rows), x.shape[1])
        or not np.isin(sample.values, [-1, 0, 1]).all()
        or len(np.unique(rows)) != len(rows)
        or rows.min() < 0
        or rows.max() >= n
        or not np.all(4 * np.isin(blocks, rows).sum(1) == len(rows))
    ):
        raise ValueError("expected a balanced linked sample of recorded signs")


def fit(x, a, y, query, blocks, *, sample=None, device="cpu"):
    """Cross-fitted scores and estimates of risk given text.

    In linked fits the learned coefficients on the measured signs are also
    evaluated on proxy scores. This optional projection of the *shape* is
    approximate and distinct from the score used to anchor the level.
    """
    validate(x, a, y, query, blocks, sample)
    rows, records = (
        (np.arange(len(x)), x) if sample is None else (sample.indices, sample.values)
    )
    preds = np.empty((len(x), 2))
    scores = np.empty((len(rows), 2))
    queries, counts = [], []
    for held in blocks:
        held_link = np.isin(rows, held)
        train = ~held_link
        chosen = rows[train]
        model = regress(records[train], a[chosen], y[chosen], device)
        counts.append(len(model.terms))
        # At prediction, only proxy histories. No held outcome or linked
        # observation enters the fold's selection or regression fits.
        preds[held] = model.predict(x[held])[1]
        queries.append(model.predict(query)[1])
        j = rows[held_link]
        scores[held_link] = augment(a[j], y[j], *model.predict(records[held_link]))
    return Predictions(preds, np.stack(queries), scores, tuple(counts))


def center(shape, target):
    """Apply a shift learned on context patients only."""
    target = np.clip(target, 0.0, 1.0)
    shift = target - shape.held.mean(0)
    for j, values in enumerate(shape.held.T):
        if target[j] == 0.0 or target[j] == 1.0:
            shift[j] = 2 * target[j] - 1.0
        elif values.min() + shift[j] < 0.0 or values.max() + shift[j] > 1.0:
            lo, hi = -1.0, 1.0
            for _ in range(34):
                mid = (lo + hi) / 2.0
                if (values + mid).clip(0, 1).mean() < target[j]:
                    lo = mid
                else:
                    hi = mid
            shift[j] = (lo + hi) / 2.0
    return Forecast((shape.queries + shift).clip(0, 1).mean(0), target)


def compare(note, measured, sample):
    if (
        note.held.shape != measured.held.shape
        or note.queries.shape != measured.queries.shape
    ):
        raise ValueError("different study or queries")
    d = measured.scores.mean(0)
    g = note.scores.mean(0)
    revised = correction(note.scores, measured.scores, sample.indices)
    return {
        "notes": center(note, g),
        "measured": center(note, d),
        "augmented": center(note, revised),
        "half": center(note, 0.5 * (revised + g)),
        "transfer": center(measured, revised),
        "subset": center(measured, d),
    }
