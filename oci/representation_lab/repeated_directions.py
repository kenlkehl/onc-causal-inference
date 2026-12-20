"""Discover nonlinear directions and compare repeated measurements on fresh rows.

All labels are observed. Separate columns denote separate studies on the same
matrix. Scores are fitted to each study independently. The estimator returns
common linear treatment coefficients over the context population.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from . import moment_balance

METHODS = ("linear", "pair", "pair_corrected", "triple", "triple_corrected", "adaptive")
SEED = 8704306
STEPS = 8
HEAD = 20


def split(n):
    if n < 24:
        raise ValueError("too few patients")
    return tuple(np.array_split(np.random.default_rng(SEED).permutation(n), 3))


def span(x):
    """Fit and return a basis for the main-effect controls, with intercept."""
    z = x - x.mean(0)
    val, vec = np.linalg.eigh(z.T @ z)
    keep = val > max(1.0e-10, 1.0e-8 * val[-1])
    if keep.sum() + 6 >= len(z):
        raise ValueError("not enough degrees of freedom for adjustment")
    basis = z @ vec[:, keep] / np.sqrt(val[keep])
    return np.column_stack([np.full(len(x), 1.0 / np.sqrt(len(x))), basis])


def residual(q, x):
    return x - q @ (q.T @ x)


def guidance(q, a, y):
    """Sum and difference of scaled residual treatment and response."""
    t = residual(q, a)
    u = residual(q, y)
    outcome = u - t * ((t * u).sum(0) / np.maximum(np.square(t).sum(0), 1.0e-10))

    def standardize(v):
        z = (v / np.sqrt(np.maximum(np.mean(v * v, 0), 1.0e-10))).clip(-3.0, 3.0)
        return z - z.mean(0)

    h = standardize(t)
    z = standardize(outcome)
    return np.stack((h + z, h - z), axis=2)


def pair_axes(m):
    """Return the two projected inputs from opposite eigenvectors of a symmetric matrix."""
    if m.ndim != 3 or m.shape[1] != m.shape[2] or m.shape[1] < 2:
        raise ValueError("expected square contrast matrices")
    _, v = torch.linalg.eigh(0.5 * (m + m.transpose(-1, -2)))
    return torch.stack((v[:, :, -1] + v[:, :, 0], v[:, :, -1] - v[:, :, 0]), dim=2) / (
        2.0**0.5
    )


def starts(x, r, k):
    """Learn a pair and a triple from labeled rows. First k axes are leading."""
    if x.ndim != 2 or r.ndim != 2 or len(x) != len(r) or not 2 <= k < x.shape[1]:
        raise ValueError("incompatible spectral inputs")
    high = x[:, :k]
    low = x[:, k:]
    full = x.T @ (r.T[:, :, None] * x[None, :, :]) / len(x)
    pair = pair_axes(full)
    # A slice of each empirical third moment suffices. Avoid allocating p^3 entries.
    hh = (high.unsqueeze(-1) * high.unsqueeze(1)).flatten(1)
    tensor = hh.T @ (r.T[:, :, None] * low[None, :, :]) / len(x)
    # Compute the smaller of the two covariance matrices.
    if k * k < low.shape[1]:
        _, v = torch.linalg.eigh(tensor @ tensor.transpose(-1, -2))
        right = F.normalize(tensor.transpose(-1, -2) @ v[:, :, -1:], dim=1)
    else:
        _, v = torch.linalg.eigh(tensor.transpose(-1, -2) @ tensor)
        right = v[:, :, -1:]
    upper = pair_axes((tensor @ right).reshape(-1, k, k))
    return pair, torch.cat((F.pad(upper, (0, 1)), F.pad(right, (2, 0))), dim=1)


def activate(x, weights):
    v = x @ weights.transpose(0, 1).flatten(1)
    return (1.2 * v.reshape(len(x), len(weights), -1)).tanh()


def value(g, r):
    h = g.prod(dim=2)
    centered = h - h.mean(dim=0)
    normalizer = torch.sqrt(torch.square(centered).sum(0)).clamp_min(1.0e-7)
    score = centered / normalizer
    label = F.normalize(r - r.mean(dim=0), dim=0)
    return score, (score * label).sum(dim=0), normalizer


def gradient(x, g, r):
    """Analytic derivative of the sum of squared correlations, independent by head."""
    p, c, scale = value(g, r)
    label = F.normalize(r - r.mean(dim=0), dim=0)
    unit = label - p * c * (scale > 1.0e-7)
    dy = 2 * c * (unit - unit.mean(0)) / scale
    joint = torch.stack([g.roll(j, dims=2) for j in range(1, g.shape[2])]).prod(0)
    du = dy.unsqueeze(2) * joint * (1 - g.square()) * 1.2
    return (x.T @ du.flatten(1)).reshape(x.shape[1], *g.shape[1:]).transpose(0, 1)


def refine(x, r, theta, steps):
    """Projected gradient ascent with a decreasing angular step. Retain the best iterate."""
    best = theta.clone()
    best_score = value(activate(x, best), r)[1].abs()
    for j in range(steps):
        g = activate(x, theta)
        step = 0.30 / (1 + 0.2 * j)
        v = gradient(x, g, r)
        delta = F.normalize(v - theta * (theta * v).sum(1, keepdim=True), dim=1)
        theta = F.normalize(theta + step * delta, dim=1)
        criterion = value(activate(x, theta), r)[1].abs()
        best = torch.where((criterion > best_score)[:, None, None], theta, best)
        best_score = torch.maximum(criterion, best_score)
    # Select between sum and difference supervision for this outcome only.
    n = len(best) // 2
    idx = 2 * torch.arange(n, device=best.device) + best_score.view(n, 2).argmax(1)
    return best[idx]


@torch.no_grad()
def discover(x, q, treatment, response, head, *, device="cpu", steps=STEPS, batch=6):
    """Returns two sets of networks, with two and three hidden units respectively."""
    if (
        treatment.ndim != 2
        or treatment.shape != response.shape
        or len(x) != len(response)
        or len(q) != len(x)
        or steps < 0
        or batch < 1
    ):
        raise ValueError("missing or unpaired labels")
    labels = guidance(q, treatment, response)
    if not np.isfinite(labels).all():
        raise ValueError("nonfinite supervision")
    dtype = torch.float32 if torch.device(device).type == "cuda" else torch.float64
    z = torch.as_tensor(x, device=device, dtype=dtype)
    y = torch.as_tensor(labels, device=device, dtype=dtype)
    parts = [[], []]
    for j in range(0, y.shape[1], batch):
        r = y[:, j : j + batch].flatten(1)
        for idx, theta in enumerate(starts(z, r, head)):
            parts[idx].append(refine(z, r, theta, steps))
    return tuple(torch.cat(p).cpu().double().numpy() for p in parts)


def scores(x, model):
    # Each score sees only its own frozen projections, even in a batched fit.
    v = (x @ model.transpose(1, 0, 2).reshape(x.shape[1], -1)).reshape(
        len(x), len(model), -1
    )
    return np.tanh(1.2 * v).prod(2)


def normalized(x):
    return x / np.maximum(np.sqrt((x * x).sum(0)), 1.0e-12)


@dataclass(frozen=True)
class Adjustment:
    regression: np.ndarray
    corrected: np.ndarray
    correlation: np.ndarray
    weight: np.ndarray


def inner(x, y):
    return (x * y).sum(0)


def adjustment(a, y, g1, g2, df):
    """Covariance removed from A'Y and A'A. Inputs already residualized."""
    if (
        not a.ndim == 2
        or not all(z.shape == a.shape for z in (y, g1, g2))
        or not 3 < df <= len(a)
    ):
        raise ValueError("incompatible held-out scores")
    u, v = normalized(g1), normalized(g2)
    r = inner(u, v).clip(-1.0, 1.0)
    b = v - u * r
    b = normalized(b) * (np.abs(r) < 1.0 - 1.0e-8)
    x1, x2, z1, z2 = inner(a, u), inner(a, v), inner(y, u), inner(y, v)
    xx = inner(a, b)
    reg = np.stack((x1 * z1 + xx * inner(y, b), x1 * x1 + xx * xx))
    # Avoid a discontinuity at zero correlation. A stable sign flip in
    # either representation leaves the estimate invariant.
    strength = (df - 1) * r * r
    confidence = np.maximum(0.0, 1.0 - 9.0 / np.maximum(1.0, strength))
    cov = np.stack((0.5 * (x1 * z2 + x2 * z1), x1 * x2)) / np.where(
        strength > 9.0, r, 1.0
    )
    # Bound high-leverage changes to the residual treatment information.
    cap = 0.70 * inner(a, a)
    weight = confidence * np.minimum(1.0, cap / np.maximum(np.abs(cov[1]), 1.0e-12))
    return Adjustment(reg, cov * weight, np.abs(r), weight)


def evaluate(q, a, y, x, first, second):
    """Held-out estimates. Only these rows enter this fold's estimating equation."""
    t, u = residual(q, a), residual(q, y)
    base = np.stack((inner(t, u), inner(t, t)))
    adj = []
    for w, z in zip(first, second, strict=True):
        left, right = (residual(q, scores(x, m)) for m in (w, z))
        adj.append(adjustment(t, u, left, right, len(t) - q.shape[1]))
    pair, triple = adj
    selected = np.where(
        pair.correlation >= triple.correlation, pair.corrected, triple.corrected
    )
    values = (
        base,
        base - pair.regression,
        base - pair.corrected,
        base - triple.regression,
        base - triple.corrected,
        base - selected,
    )
    return np.stack(values), np.stack(
        [np.stack([z.correlation, z.weight]) for z in adj]
    )


@dataclass(frozen=True)
class Result:
    arm: dict
    correlation: np.ndarray
    weight: np.ndarray


def fit(x, a, y, *, standardize=False, device="cpu", steps=STEPS):
    """Three-fold common effects. For survival, supply fold-local pseudo outcomes."""
    n = len(x)
    if not (
        a.shape == y.shape
        and a.ndim == 2
        and len(a) == n
        and a.shape[1] > 0
        and np.isfinite(y).all()
        and np.isin(a, [0, 1]).all()
        and np.all((0.0 < a.mean(0)) & (a.mean(0) < 1.0))
    ):
        raise ValueError("invalid observations")
    high, low = moment_balance.directions(x, head=HEAD, standardize=standardize)
    data = np.column_stack([high, low])
    indices = split(n)
    qs = [span(data[ix]) for ix in indices]
    models = [
        discover(data[ix], q, a[ix], y[ix], high.shape[1], device=device, steps=steps)
        for ix, q in zip(indices, qs, strict=True)
    ]
    terms = []
    stability = []
    for i, ix in enumerate(indices):
        val, diag = evaluate(
            qs[i], a[ix], y[ix], data[ix], models[(i + 1) % 3], models[(i + 2) % 3]
        )
        terms.append(val)
        stability.append(diag)
    equations = np.sum(terms, axis=0)
    if (equations[:, 1] < 1.0e-7).any():
        raise ValueError("no residual treatment information")
    beta = equations[:, 0] / equations[:, 1]
    mu = y.mean(0) - a.mean(0) * beta
    arm = {
        name: np.column_stack((u, u + v))
        for name, u, v in zip(METHODS, mu, beta, strict=True)
    }
    diag = np.mean(stability, axis=0)
    return Result(arm, diag[:, 0], diag[:, 1])
