"""A fold-local sparse expert for residual-on-residual regression.

Use a sum of single-effect regressions on centered main effects and products.
Only fit rows determine the dictionary, scores, priors and intercept. The
normal likelihood is a working regression loss. Posterior weights here are
predictive shrinkage devices and should not be used for inference.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from oci.swarm_pipeline.observed_variation import scale_observed


def augment_sparse_view(compact, extra):
    """Append the fold's phrase measurements to the original compact view.

    When an extra column reproduces a compact training column up to sign
    and scale, prefer the compact predictor. New patients can disagree
    without affecting that decision. Never screen by treatment here.
    """
    if extra is None:
        return compact
    for x, b in zip(compact, extra, strict=True):
        if (x is None) != (b is None) or (x is not None and len(x) != len(b)):
            raise ValueError("Compact and phrase rows must align on every split")

    def keys(raw):
        train = np.asarray(raw, float)
        if not np.isfinite(train).all():
            raise ValueError("Expected finite fitted features")
        centered = train - train.mean(axis=0)
        z = centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-12)
        # The first largest absolute loading fixes sign. Quantization only
        # absorbs floating arithmetic from training standardization.
        sign = np.sign(z[np.argmax(np.abs(z), axis=0), np.arange(z.shape[1])])
        for column in np.rint(1e12 * (z * sign)).astype(np.int64).T:
            yield column.tobytes()

    represented = set(keys(compact[0]))
    append = [j for j, key in enumerate(keys(extra[0])) if key not in represented]
    return tuple(
        None if x is None else np.column_stack((x, b[:, append]))
        for x, b in zip(compact, extra, strict=True)
    )


def _strongest(scores, cap):
    """Do not use column order to split equal-score groups at the budget."""
    values = np.round(scores, 10)
    ids = np.argsort(-values, kind="stable")
    k = min(cap, len(ids))
    while 0 < k < len(ids) and values[ids[k - 1]] == values[ids[k]]:
        k -= 1
    return ids[:k]


def _score_dictionary(x, v, u, *, main_cap=384, product_cap=96):
    """Screen products directly against the score within the retained features.

    v is the precision-weighted residual assignment. The residual u is
    orthogonal to v. Normalise every product by its *weighted* centered norm.
    Count the full eligible dictionary in the penalty even after screening.
    Above main_cap use only the strongest marginal terms to bound cost.
    """
    u = u / max(np.linalg.norm(u), 1e-12)
    norm = float(v @ v)
    w = v**2
    ux = (u * v) @ x
    sums = w @ x
    norms = np.sqrt(np.maximum(w @ (x * x) - sums * sums / norm, 0.0))
    valid = np.flatnonzero(norms > 1e-5 * np.sqrt(norm))
    cols = valid[_strongest(np.abs(ux[valid]) / norms[valid], main_cap)]
    z = x[:, cols]
    if not len(cols):
        return cols, cols, cols, np.zeros(0)
    pair_score = z.T @ ((u * v)[:, None] * z)
    pair_sum = z.T @ (w[:, None] * z)
    zz = z * z
    second = zz.T @ (w[:, None] * zz)
    ii, jj = np.triu_indices(len(cols))
    denom2 = np.maximum(second[ii, jj] - pair_sum[ii, jj] ** 2 / norm, 0.0)
    which = np.flatnonzero(denom2 > 1e-8 * norm)
    stat = np.abs(pair_score[ii[which], jj[which]]) / np.sqrt(denom2[which])
    hits = which[_strongest(stat, product_cap)]
    k = len(valid)
    masses = np.concatenate(
        (np.full(len(cols), 2.0 / (3 * k)), np.full(len(hits), 2.0 / (3 * k * (k + 1))))
    )
    return cols, cols[ii[hits]], cols[jj[hits]], masses


def _fit_effects(dictionary, target, masses):
    """Approximate Gaussian backfitting with a spike and a scale mixture.

    Each component has a point mass on zero and otherwise selects one
    direction and one scale. Missing prior mass after screening goes to zero.
    The columns have unit Euclidean norm. For scale g in noise-variance units,
    the posterior shrinkage is g/(1+g) and the marginal log likelihood ratio
    is (shrinkage * z^2 - log(1+g)) / 2.
    """
    n, p = dictionary.shape
    if p == 0 or np.dot(target, target) <= 1e-24:
        return np.zeros(p)
    n_components = min(8, p)
    variance = float(np.dot(target, target) / n)
    g = n * np.array([0.006, 0.035, 0.2])
    shrink = g / (1 + g)
    log_mass = np.log(0.55 * masses[:, None] / len(g)) - 0.5 * np.log1p(g)
    log_zero = np.log(1 - 0.55 * np.sum(masses))
    parts = np.zeros((n_components, p))
    error = target.copy()
    for _ in range(6):
        change = 0.0
        for component in parts:
            error += dictionary @ component
            inner = dictionary.T @ error
            z2 = inner**2 / variance
            logits = log_mass + 0.5 * z2[:, None] * shrink
            normalizer = np.logaddexp(log_zero, logsumexp(logits))
            update = inner * (np.exp(logits - normalizer) @ shrink)
            change += np.sum((update - component) ** 2)
            component[:] = update
            error -= dictionary @ component
        if change <= 1e-6 * variance:
            break
    return parts.sum(axis=0)


def sparse_effect(
    x_train, x_valid, x_query, treatment_residual, outcome_residual, precision
):
    """Centered fitted effects on training, validation and optional query rows."""

    def zero(a):
        return None if a is None else np.zeros(len(a))

    matrices = x_train, x_valid, x_query
    v = np.sqrt(precision) * treatment_residual
    norm2 = float(v @ v)
    if norm2 <= 1e-10 or len(v) < 24 or not x_train.shape[1]:
        return tuple(zero(a) for a in matrices)
    u = np.sqrt(precision) * outcome_residual
    u = u - v * ((u @ v) / norm2)
    if float(u @ u) < 1e-18:
        return tuple(zero(a) for a in matrices)
    x, valid_x, query_x = scale_observed(x_train, x_valid, x_query)
    if not x.shape[1]:
        return tuple(zero(a) for a in matrices)
    main, i, j, prior = _score_dictionary(x, v, u)
    if not len(main):
        return tuple(zero(a) for a in matrices)

    def expand(z):
        return np.column_stack((z[:, main], z[:, i] * z[:, j]))

    z = expand(x)
    # Remove the weighted constant contrast before sparse regression.
    design = v[:, None] * (z - ((v * v) @ z) / norm2)
    norms = np.linalg.norm(design, axis=0)
    cols = norms > 1e-8 * np.sqrt(norm2)
    design = design[:, cols] / norms[cols]
    coef = _fit_effects(design, u, prior[cols]) / norms[cols]
    tr = z[:, cols] @ coef
    offset = float(np.mean(tr))

    def apply(a):
        if a is None:
            return None
        return expand(a)[:, cols] @ coef - offset

    return tr - offset, apply(valid_x), apply(query_x)
