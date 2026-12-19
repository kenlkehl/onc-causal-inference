"""Extract sparse text patterns in the presence of broad wording variation.

These diagnostics estimate shared directions from relative frequencies
of wordings alone. A direction covering many unrelated statements might
reflect documentation style, or a patient condition affecting many systems.
It is not assumed to be causally irrelevant.
"""

import numpy as np

from .incidence import Incidence, _array, association, refine, sparse_axes
from .inventory import shrink_graph


def shared(x, p, sd):
    y = (x - p) / sd
    corr = y.T @ y / len(x)
    value, v = np.linalg.eigh(corr)
    support = 1.0 / np.sum(v**4, axis=0)
    edge = (1.0 + np.sqrt(x.shape[1] / len(x))) ** 2
    use = (support >= max(x.shape[1] * 0.18, 40)) & (value > 4.0 * edge)
    # Noise and within-group variation make a diagonal contribution.
    basis = v[:, use]
    return (basis * (value[use] - 1.0)) @ basis.T, basis


def adjusted(x, p, sd, background, *, cutoff=1.2, level=1.0):
    n = len(x)
    together = x.T @ x / n
    baseline = np.outer(p, p)
    scale = np.outer(sd, sd)
    expected = baseline + background * scale
    rate = np.clip(expected / baseline, 0.25, 4.0)
    raw = (together - expected) / scale
    np.fill_diagonal(raw, 0.0)
    raw[(together == 0) & (n * expected >= 5.0)] = 0.0
    raw[abs(raw) > 0.93] = 0.0
    strength = np.maximum(0.0, 1.0 - (cutoff**2 / n) * rate / np.maximum(1.0e-10, raw**2))
    return strength * raw / rate**level


def pooled(x, p, r, coeff):
    """Merge alternatives whose observations carry evidence in the same direction.

    Use associations to the *other* questions to infer an orientation.
    Collapse reports separately for each possible measurement. Each row of G
    indexes an alternative. All observed entries in each G column are
    mutually exclusive. Nothing specifies how many answers a question has.
    """
    from .incidence import categorical_groups, dichotomy

    g = categorical_groups(x)
    membership = g.argmax(1)
    r = r.copy()
    r[membership[:, None] == membership[None, :]] = 0.0
    strengths = g.T @ (coeff * coeff)
    orientation = r @ coeff
    out = np.zeros_like(coeff)
    bias = np.zeros(coeff.shape[1])
    for j in range(coeff.shape[1]):
        active = (strengths[:, j] > 0.065 * strengths[:, j].max())[membership]
        ids = np.flatnonzero(active)
        if not len(ids):
            continue
        target = membership[ids] * 2 + (orientation[ids, j] > 0)
        _, k = np.unique(target, return_inverse=True)
        m = np.eye(k.max() + 1)[k]
        values = x[:, ids] @ m
        direction = m.T @ orientation[ids, j] / m.sum(0)
        init = (values - values.mean(0)) @ direction
        beta, q = dichotomy(values, init / max(1.0e-8, init.std()))
        out[ids, j] = m @ beta
        bias[j] = q + p[ids] @ out[ids, j]
    return out, bias


def conditioned(
    x,
    *,
    level=1.0,
    regularization=0.25,
    seed=7719,
    limit=32,
    cutoff=1.2,
    estimator="categorical",
    recover_dense=False,
):
    x = _array(x)
    n, m = x.shape
    if (
        n < 16
        or not 1 <= m <= 4096
        or not 1 <= limit <= 128
        or not 0 <= cutoff <= 6
        or not 0 <= level <= 1
    ):
        raise ValueError("invalid size or settings")
    p = x.mean(0)
    if (p == 0).any() or (p == 1).any():
        raise ValueError("constant statement")
    sd = np.sqrt(p * (1.0 - p)).clip(0.05)
    background, basis = shared(x, p, sd)
    r = adjusted(x, p, sd, background, cutoff=cutoff, level=level)
    d = association(np.random.default_rng(seed).permuted(x, axis=0), p, sd, cutoff)
    w = shrink_graph(r, d, regularization)
    noise = max(1.0e-8, float(np.linalg.eigvalsh(w[:, None] * d * w[None, :])[-1]))
    value, v = np.linalg.eigh(w[:, None] * r * w[None, :])
    rank = min(limit, int((value > 1.1 * noise).sum()))
    vectors = v[:, ::-1][:, :rank]
    active = sparse_axes(vectors)
    # The median loading estimates noise only if most indicators
    # are unrelated to a given factor. In a small homogeneous vocabulary
    # all indicators can carry the very same signal. Retain a strongly
    # separated leading component if sparsity eliminated every loading.
    if recover_dense and rank and not active.shape[1] and value[-1] > 2.0 * noise and m >= 3:
        candidate = vectors[:, :1]
        if (np.abs(candidate) > 0.30 * np.abs(candidate).max()).sum() >= 3:
            active = candidate
    coeff = active * w[:, None] / sd[:, None]
    scale = ((x - p) @ coeff).std(0).clip(1.0e-9)
    if estimator == "categorical":
        coeff, bias = refine(x, coeff, scale, p)
    elif estimator == "pool":
        coeff, bias = pooled(x, p, r, coeff)
    elif estimator == "linear":
        coeff = 2.0 * coeff / scale
        bias = np.zeros_like(scale)
    else:
        raise ValueError("unknown update rule")
    return Incidence(
        p, coeff, np.ones_like(scale), np.full_like(scale, 0.5), noise, bias
    ), basis.shape[1]
