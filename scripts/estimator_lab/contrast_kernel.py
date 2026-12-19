"""Study-level, continuous shrinkage of patient-specific contrast functions.

The working likelihood is a model for a residual moment on observed data.
There is no noise-free treatment contrast for any training patient.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class Projection:
    log_ratio: float  # Working marginal log evidence versus a constant contrast
    coefficient: np.ndarray  # Conditional on there being a varying effect
    size: float  # Mean of the prior signal scale, in units of residual SD


def components(gram, score, ss, df, variance):
    """Whole-block evidence for one scale per grid point.

    Orthogonalize the treatment intercept before calling this function.
    The prior covariance is sigma^2 * variance * I. Integrating the unknown
    sigma^2 with d(sigma^2)/sigma^2 leaves a power of the residual sum of
    squares. This calculation also works for rank-deficient designs.
    """
    ev, basis = np.linalg.eigh(gram)
    lam = np.maximum(ev, 0.0)
    strength = variance[:, None]
    direction = basis.T @ score
    shrink = strength / (1 + strength * lam)
    change = shrink @ (direction * direction)
    ratio = np.clip(change / ss, 0.0, 1.0 - 1.0e-14)
    logs = -0.5 * (np.log1p(strength * lam).sum(1) + df * np.log1p(-ratio))
    return logs, (shrink * direction) @ basis.T


def _sum(logs, coefficients, sizes):
    normalizer = logsumexp(logs)
    p = np.exp(logs - normalizer)
    return Projection(float(normalizer - np.log(logs.size)), p @ coefficients, float(p @ sizes))


def dense(x, r, u, scales, *, whiten=None):
    """Dense effect, with optional soft whitening of the unweighted features."""
    n, p = x.shape
    if p == 0:
        return Projection(0.0, np.zeros(p), 0.0)
    w = r * r
    z = x - (w @ x) / w.sum()
    d = r[:, None] * z
    gram = d.T @ d
    score = d.T @ u
    s = u - r * ((r @ u) / w.sum())
    ss = s @ s
    if ss < 1e-20:
        return Projection(0.0, np.zeros(p), 0.0)
    if whiten is None:
        var = np.mean(np.sum(x * x, axis=1))
        logbf, coefs = components(gram, score, ss, n - 1, scales**2 / max(var, 1.0e-14))
    else:
        # E ||x B||^2 determines the prior scale. Its empirical estimate
        # avoids giving broad channels a larger prior contrast variance.
        if not np.isfinite(whiten) or whiten <= 0.0:
            raise ValueError("positive regularizer required")
        lam, v = np.linalg.eigh(x.T @ x / n)
        lam = np.maximum(lam, 0.0)
        b = v / np.sqrt(lam + whiten)
        var = (lam / (lam + whiten)).sum()
        logbf, coefs = components(
            b.T @ gram @ b, b.T @ score, ss, n - 1, scales**2 / max(var, 1.0e-14)
        )
        coefs = coefs @ b.T
    return _sum(logbf, coefs, scales)


def one_axis(x, r, u, scales):
    """Average independent one-column fits with equal mass on the columns."""
    n, p = x.shape
    if p == 0:
        return Projection(0.0, np.zeros(0), 0.0)
    w = r * r
    s = u - r * ((r @ u) / w.sum())
    ss = s @ s
    if ss < 1.0e-20:
        return Projection(0.0, np.zeros(p), 0.0)
    z = x - w @ x / w.sum()
    score = z.T @ (r * u)
    gram = w @ (z * z)
    var = scales[:, None] ** 2 / np.maximum(np.mean(x * x, axis=0), 1.0e-14)
    shrink = var / (1 + var * gram)
    ratio = np.clip(shrink * (score * score / ss), 0.0, 1.0 - 1.0e-14)
    logs = -0.5 * (np.log1p(var * gram) + (n - 1) * np.log1p(-ratio))
    norm = logsumexp(logs)
    p = np.exp(logs - norm)
    return Projection(
        float(norm - np.log(logs.size)), (p * shrink).sum(0) * score, float(p.sum(1) @ scales)
    )


def mix(parts, weights=None):
    """Model averaging with masses specified before looking at outcomes."""
    if weights is None:
        weights = np.ones(len(parts))
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(parts),) or not np.all(w > 0) or not np.isfinite(w).all() or not parts:
        raise ValueError("need one positive mass per component")
    logs = np.array([part.log_ratio for part in parts]) + np.log(w / w.sum())
    total = logsumexp(logs)
    prob = np.exp(logs - total)
    return Projection(
        float(total),
        prob @ np.stack([p.coefficient for p in parts]),
        float(prob @ np.array([p.size for p in parts])),
    )


def fit(x, r, u, groups=None, scales=(0.05, 0.10, 0.20, 0.35, 0.6, 1.0)):
    """Fit using only context patients. Input columns are centered on context.

    The two dense priors share attention between replicated and isolated
    directions. The axis prior allows a short list, even if provided as
    a subspace of a much wider observed feature matrix.
    """
    x, r, u, scales = [np.asarray(k, dtype=float) for k in (x, r, u, scales)]
    if (
        x.ndim != 2
        or r.shape != (len(x),)
        or u.shape != r.shape
        or scales.ndim != 1
        or len(x) < 5
        or not len(scales)
        or np.any(scales <= 0)
        or not all(np.isfinite(v).all() for v in (x, r, u, scales))
        or r @ r < 1.0e-10
    ):
        raise ValueError("expected finite aligned covariates and residuals")
    p = x.shape[1]
    x = x - x.mean(0)
    if groups is None:
        groups = np.zeros(p, int)
    groups = np.asarray(groups)
    if groups.shape != (p,) or groups.dtype.kind not in "iu":
        raise ValueError("one source per coordinate")

    def block(where):
        z = x[:, where]
        plain = dense(z, r, u, scales)
        soft = dense(z, r, u, scales, whiten=0.10)
        axis = one_axis(z, r, u, scales)

        def expand(part):
            coef = np.zeros(p)
            coef[where] = part.coefficient
            return Projection(part.log_ratio, coef, part.size)

        return [expand(part) for part in (plain, soft, axis)]

    names = ("dense", "whitened", "axis")
    flat = block(np.arange(p))
    grouped = flat
    if len(np.unique(groups)) > 1:
        by = [block(np.flatnonzero(groups == k)) for k in np.unique(groups)]
        grouped = [
            mix([base, mix(local)]) for base, local in zip(flat, zip(*by, strict=True), strict=True)
        ]
    both = mix(grouped[:2])
    return {
        **dict(zip(names, flat, strict=True)),
        "dense_source": both,
        "source": mix([both, grouped[2]]),
    }


def _features(x, q, groups):
    n, p = x.shape
    if q.ndim != 2 or q.shape[1] != p or len(q) < 1:
        raise ValueError("supply context and query with a shared feature space")
    if groups is None:
        groups = np.zeros(p, dtype=int)
    groups = np.asarray(groups)
    if groups.shape != (p,) or groups.dtype.kind not in "iu":
        raise ValueError("supply an integer source ID for every coordinate")
    values = np.vstack([x, q])
    if np.isinf(values).any():
        raise ValueError("infinite inputs")
    miss = np.isnan(values)
    avg = np.nansum(x, axis=0) / np.maximum(1, (~miss[:n]).sum(0))
    joint = np.column_stack([np.nan_to_num(values - avg, nan=0.0), miss.astype(float)])
    joint -= joint[:n].mean(0)
    sd = joint[:n].std(0)
    mask = sd > 1.0e-8
    out = (joint[:, mask] / sd[mask]).clip(-5.0, 5.0)
    out -= out[:n].mean(0)
    return out, np.tile(groups, 2)[mask]


def estimate(study, residuals, groups=None):
    x, g = _features(study.x, study.query, groups)
    parts = fit(x[: study.n], residuals.r, residuals.u, g)
    return {
        k: Projection(z.log_ratio, (x @ z.coefficient) * study.unit, z.size)
        for k, z in parts.items()
    }


def update(study, current, alternative, *, odds=0.2, exponent=1.0, assignment=None):
    """Working evidence softens the replacement of within-study variation.

    Keep the original predictor's mean over the context. Optionally preserve
    conditional factual means instead of the arm midpoint at each x.
    """
    from scipy.special import expit

    n = study.n
    m = n + len(study.query)
    if (
        current.shape != (m, 2)
        or alternative.coefficient.shape != (m,)
        or not np.isfinite(current).all()
        or not np.isfinite(odds)
        or odds <= 0.0
        or not 0 < exponent <= 1.0
        or not np.isfinite(alternative.log_ratio)
        or not np.isfinite(alternative.coefficient).all()
    ):
        raise ValueError("invalid prediction or blending settings")
    if assignment is None:
        assignment = np.full(m, 0.5)
    if (
        assignment.shape != (m,)
        or not np.isfinite(assignment).all()
        or (assignment < 0).any()
        or (assignment > 1).any()
    ):
        raise ValueError("invalid assignment probabilities")
    tau = current[:, 1] - current[:, 0]
    p = float(expit(np.log(odds) + exponent * alternative.log_ratio))
    diff = alternative.coefficient - tau
    change = p * (diff - diff[:n].mean())
    prediction = current + change[:, None] * (np.array([0.0, 1.0]) - assignment[:, None])
    if study.outcome != "continuous":
        prediction = prediction.clip(0.0, study.unit)
    return prediction, p
