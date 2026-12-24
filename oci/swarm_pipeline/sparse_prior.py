"""A training-only sparse effect expert with additional prognostic adjustment.

The effect dictionary uses the same directly screened products as sparse_score.
Marginal treatment and within-arm outcome evidence modifies prior odds, with
substantial mass retained on all eligible columns. A small regularized common
regression adjusts the outcome and the effect design together. This is a
prediction heuristic. Neither the support scores nor its working posterior
have an inferential interpretation.
"""

from __future__ import annotations

import numpy as np

from oci.swarm_pipeline.sparse_score import _score_dictionary, _strongest


def _auxiliary_support(x, treatment, outcome):
    """Measure common structure without requiring either factor to have main effects."""
    n, p = x.shape
    a = treatment - np.mean(treatment)
    y = outcome - np.mean(outcome)
    y = y - a * ((a @ y) / max(float(a @ a), 1e-12))
    response = np.column_stack((a, y))
    response /= np.maximum(np.linalg.norm(response, axis=0), 1e-12)

    def score(z):
        z = z - np.mean(z, axis=0)
        norms = np.maximum(np.linalg.norm(z, axis=0), 1e-10)
        return n * ((z.T @ response) / norms[:, None]) ** 2

    joint = np.maximum(score(x), 0.65 * score(x * x)).sum(axis=1)
    above = np.maximum(0.0, 1.0 - 2.0 * np.log(max(p, 2)) / np.maximum(joint, 1e-10))
    total = float(above.sum())
    side = above / total if total else np.full(p, 1.0 / p)
    strength = 0.50 * total / (total + 2.0)
    chosen = _strongest(above, min(24, n // 12))
    common = x[:, chosen[above[chosen] > 0.0]]

    # Include a few shared nonlinear terms. Screen products directly on the
    # residual treatment and outcome channels after fitting the common mains.
    cap = min(12, n // 30)
    if cap == 0:
        return common, side, strength
    if common.shape[1]:
        gram = common.T @ common + (0.005 * n) * np.eye(common.shape[1])
        response -= common @ np.linalg.solve(gram, common.T @ response)
    response -= response.mean(axis=0)
    response /= np.maximum(np.linalg.norm(response, axis=0), 1e-10)
    scan = _strongest(joint, 384) if p > 384 else np.arange(p)
    if not len(scan):
        return common, side, strength
    z = x[:, scan]
    z2 = z * z
    denom = z2.T @ z2 - (z.T @ z) ** 2 / n
    numerator = sum((z.T @ (g[:, None] * z)) ** 2 for g in response.T)
    i, j = np.triu_indices(len(scan))
    scores = n * numerator[i, j] / np.maximum(denom[i, j], 1e-12)
    scores[denom[i, j] < 1e-7 * n] = 0.0
    hits = _strongest(scores, cap)
    hits = hits[scores[hits] > 2.0 * np.log(2.0 * p * (p + 1))]
    products = z[:, i[hits]] * z[:, j[hits]]
    return np.column_stack((common, products)), side, strength


def _residual_weight(common, treatment, propensity):
    """Keep the residual assignment when propensity predicts beyond the controls.

    The ridge toward one is the variance of one fair Bernoulli observation.
    This is a predictive choice for one candidate only. The propensity used
    for the causal scores and outer validation remains unchanged.
    """
    centered = common - common.mean(axis=0)
    a = treatment - treatment.mean()
    q = propensity - propensity.mean()
    if centered.shape[1]:
        gram = centered.T @ centered + (0.005 * len(a)) * np.eye(centered.shape[1])
        values = np.column_stack((a, q))
        residual = values - centered @ np.linalg.solve(gram, centered.T @ values)
        a, q = residual.T
    return float(np.clip((q @ a + 0.25) / (q @ q + 0.25), 0.0, 1.0))


def _prior(main, i, j, masses, side, strength):
    """Mix uniform and shared support. Keep the full multiplicity after screening."""
    p = len(side)
    prior = masses.copy()
    # Partial redistribution leaves some mass on the original dictionary.
    retain = 1.0 - 0.7 * strength
    prior[: len(main)] = (
        retain * masses[: len(main)] + (2.0 / 3.0) * strength * side[main]
    )
    both = side[i] * side[j] * np.where(i == j, 1.0, 2.0)
    either = (side[i] + side[j]) / (p + 1.0)
    mixed = retain * masses[len(main) :] + (strength / 6.0) * (both + either)
    # Quadratic terms constitute a p-sized family in addition to ordinary pairs.
    prior[len(main) :] = 0.85 * mixed + 0.15 * (i == j) / (3.0 * p)
    return prior


def _fit_adaptive(design, target, prior):
    """Single-effect sweeps with a regularized posterior update of the noise scale.

    Unlike the fixed-variance sparse_score helper, accumulate second moments
    for both the residual and the nonzero prior components on each sweep.
    """
    n, p = design.shape
    initial = float(target @ target / n)
    if p == 0 or initial <= 1e-18:
        return np.zeros(p)
    variance = initial
    g = n * np.array([0.006, 0.035, 0.2])
    shrink = g / (1.0 + g)
    log_mass = np.log(0.55 * prior[:, None] / len(g)) - 0.5 * np.log1p(g)
    log_zero = np.log(1.0 - 0.55 * prior.sum())
    k = min(8, p)
    parts = np.zeros((k, p))
    fitted = np.zeros((k, n))
    error = target.copy()
    for _ in range(6):
        change = 0.0
        extra = 0.0
        active = 0.0
        for part in range(k):
            error += fitted[part]
            inner = design.T @ error
            logits = log_mass + 0.5 * (inner[:, None] ** 2 / variance) * shrink
            shift = max(log_zero, float(np.max(logits)))
            prob = np.exp(logits - shift)
            prob /= np.exp(log_zero - shift) + prob.sum()
            update = inner * (prob @ shrink)
            change += np.sum((update - parts[part]) ** 2)
            parts[part] = update
            fitted[part] = design @ update
            error -= fitted[part]
            second = prob * (shrink * variance + (inner[:, None] * shrink) ** 2)
            extra += second.sum() - fitted[part] @ fitted[part] + (second / g).sum()
            active += prob.sum()
        estimate = (error @ error + extra) / (n + active)
        variance = 0.1 * initial + 0.9 * np.clip(estimate, 0.3 * initial, 1.2 * initial)
        if change <= 1e-6 * variance:
            break
    return parts.sum(axis=0)


def sparse_prior_effect(
    x_train,
    x_valid,
    x_query,
    treatment_residual,
    outcome_residual,
    precision,
    *,
    treatment,
    outcome,
):
    """Return training-centered deviations on fit, validation and optional query rows.

    All inputs except x_valid and x_query must belong to the same training
    complement. treatment and outcome are the factual values in the units
    used for the supplied residuals.
    """
    n = len(x_train)

    def zeros():
        return tuple(
            None if x is None else np.zeros(len(x)) for x in (x_train, x_valid, x_query)
        )

    if n < 24 or not x_train.shape[1]:
        return zeros()
    center = np.mean(x_train, axis=0)
    scale = np.std(x_train, axis=0)
    keep = (np.ptp(x_train, axis=0) > 0) & (scale > 1e-10)
    if not np.any(keep):
        return zeros()

    def standardize(z):
        return np.clip((z[:, keep] - center[keep]) / scale[keep], -6.0, 6.0)

    x = standardize(x_train)
    a = np.asarray(treatment, dtype=float)
    y = np.asarray(outcome, dtype=float)
    e = a - treatment_residual
    m = y - outcome_residual
    common, side, strength = _auxiliary_support(x, a, y)
    if np.ptp(a) == 0 or np.ptp(y) == 0:
        return zeros()
    sw = np.sqrt(precision)
    if np.sum(precision * treatment_residual**2) <= 1e-10:
        return zeros()
    weight = _residual_weight(common, a, e)
    v = sw * (weight * treatment_residual + (1.0 - weight) * (a - a.mean()))
    v2 = float(v @ v)
    if v2 <= 1e-10:
        return zeros()
    u = sw * outcome_residual
    u = u - v * ((v @ u) / v2)

    # A modest ridge regression of the residual outcome and effect columns on
    # the same prognostic controls. The constant contrast remains unpenalized.
    z = np.column_stack((common, e, m))
    z -= np.mean(z, axis=0)
    z /= np.maximum(np.std(z, axis=0), 1e-7)
    z = sw[:, None] * np.column_stack((np.ones(n), z))
    z -= v[:, None] * ((v @ z) / v2)
    gram = z.T @ z + (0.005 * (sw @ sw)) * np.eye(z.shape[1])
    project = np.linalg.solve(gram, z.T)
    u -= z @ (project @ u)
    if float(u @ u) <= 1e-18:
        return zeros()
    main, i, j, mass = _score_dictionary(x, v, u)
    if not len(main):
        return zeros()
    prior = _prior(main, i, j, mass, side, strength)

    def expand(b):
        return np.column_stack((b[:, main], b[:, i] * b[:, j]))

    features = expand(x)
    design = v[:, None] * (features - ((v * v) @ features) / v2)
    design -= z @ (project @ design)
    norms = np.linalg.norm(design, axis=0)
    valid = norms > 1e-8 * np.sqrt(v2)
    if not np.any(valid):
        return zeros()
    beta = (
        _fit_adaptive(design[:, valid] / norms[valid], u, prior[valid]) / norms[valid]
    )
    train = features[:, valid] @ beta
    offset = np.mean(train)

    def apply(b):
        if b is None:
            return None
        return expand(standardize(b))[:, valid] @ beta - offset

    return train - offset, apply(x_valid), apply(x_query)
