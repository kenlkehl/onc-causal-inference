"""Grouped empirical Bayes working regression for two treatment arms.

The observations supplied to a fit contain one factual response per person.
The prior is a mixture over sets of up to three variables. The coefficients
for a set may vary together. Each update integrates a Gaussian working
likelihood, conditional on the other posterior mean components. Screening,
empirical scaling and the iterative approximation limit the interpretation
of posterior weights.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from oci.estimator_lab import adaptive

from . import product_spaces

PRIOR_MODES = (
    ("prognosis", 0.65, np.array([[1.0], [1.0]])),
    ("difference", 0.15, np.array([[-0.5], [0.5]])),
    ("both", 0.20, np.array([[1.0, -0.5], [1.0, 0.5]])),
)
SCALES = (0.08, 0.22, 0.55)
BASIS_WEIGHTS = {"rank": 0.30, "sign": 0.30, "space": 0.40}
ORDER_WEIGHTS = {1: 0.47, 2: 0.31, 3: 0.22}


def kernels(gram, arm_map, effective, scales=SCALES):
    """Integrated normal regression for multiple blocks of the same width.

    With coefficient b=F z, z standard normal and Gram H, V=F(I+F' H F)^-1 F'.
    The score is X'Wr. Return V and the log determinant term, independent of r.
    """
    g, arms, d, k = gram.shape
    if (
        k != d
        or np.shape(effective) != (g,)
        or np.min(effective) < 1
        or arm_map.shape[0] != arms
    ):
        raise ValueError("different block sizes")
    transform = np.kron(arm_map, np.eye(d)).reshape(arms, d, -1)
    scaled = np.asarray(scales)[:, None] ** 2 / effective[None, :]
    reduced = np.einsum("adu,gadk,akv->guv", transform, gram, transform, optimize=True)
    lhs = np.eye(reduced.shape[-1]) + scaled[:, :, None, None] * reduced[None]
    sign, logdet = np.linalg.slogdet(lhs)
    if np.min(sign) <= 0 or not np.isfinite(logdet).all():
        raise ArithmeticError("posterior covariance is not positive definite")
    f = transform.reshape(arms * d, -1)
    return (f @ np.linalg.inv(lhs) @ f.T) * scaled[:, :, None, None], -0.5 * logdet


@dataclass(frozen=True)
class Block:
    size: int
    mass: np.ndarray
    energy: np.ndarray
    gram: np.ndarray
    balancing: np.ndarray
    design: np.ndarray


def membership(groups, active, wide):
    """Keep the mass of searched but unretained supports in the prior."""
    weights = BASIS_WEIGHTS if wide else {"rank": 0.5, "sign": 0.5}
    total = sum(ORDER_WEIGHTS[d] for d in active)
    return [
        np.full(
            len(v.support),
            weights[v.name] * ORDER_WEIGHTS[v.order] / total / v.population,
        )
        for v in groups
    ]


def block(items, masses, a):
    n = len(a)
    z = np.concatenate([v.values for v in items], axis=1)
    d = z.shape[2]
    x = z[:n]
    g = z.shape[1]

    def cross(m):
        b = np.ascontiguousarray(m.transpose(1, 0, 2))
        return b.transpose(0, 2, 1) @ b

    full = cross(x)
    info = np.stack([cross(x[a == j] - x[a == j].mean(0)) for j in range(2)], axis=1)
    # Expected prior signal size per measured group is roughly constant.
    energy = np.maximum(1.0, full.trace(axis1=-2, axis2=-1) / n)
    # Assignment evidence affects the prior on shared slopes only.
    A = (a - a.mean()) / a.std()
    u = (A @ x.reshape(n, -1)).reshape(g, d)
    v, base = kernels(full[:, None], np.ones((1, 1)), energy)
    ev = base + 0.5 * np.einsum("gi,sgij,gj->sg", u, v, u)
    balance = logsumexp(ev, axis=0) - np.log(len(ev))
    return Block(
        d, np.concatenate(masses), energy, info, balance, z.reshape(len(z), -1)
    )


def blocks(library, a, wide):
    parts = [v for v in library if wide or v.name != "space"]
    mass = membership(parts, {v.order for v in parts}, wide)
    result = []
    for width in sorted({f.values.shape[2] for f in parts}):
        items = [
            (f, p)
            for f, p in zip(parts, mass, strict=True)
            if f.values.shape[2] == width
        ]
        values, q = zip(*items, strict=True)
        result.append(block(values, q, a))
    return result


def prior(parts, variances, share=0.2):
    """Prepare coefficient maps and mixture probabilities for a sweep."""
    if not 0 <= share <= 1 or np.min(variances) <= 0:
        raise ValueError("invalid prior")
    mass = sum(part.mass.sum() for part in parts)
    if not 0 < mass < 1.0 + 1e-9:
        raise ValueError("missing or excess prior mass")
    lz = logsumexp(np.concatenate([np.log(b.mass) + b.balancing for b in parts]))
    normalizer = np.logaddexp(lz, np.log(max(1.0 - mass, 1.0e-20)))
    result = []
    assigned = 0.0
    for part in parts:
        gram = part.gram / variances[None, :, None, None]
        tilt = np.exp(np.log(part.mass) + part.balancing - normalizer)
        logs = []
        transforms = []
        for label, fraction, mode in PRIOR_MODES:
            q = part.mass
            if label == "prognosis":
                q = (1 - share) * q + share * tilt
            assigned += fraction * q.sum()
            V, const = kernels(gram, mode, part.energy)
            transforms.append(V)
            logs.append(const + np.log(fraction / len(SCALES) * q.clip(1.0e-300))[None])
        result.append((part.size, np.concatenate(transforms), np.concatenate(logs)))
    # Prior absent:present odds are 1:1. Unsearched terms have neutral
    # evidence and no coefficient in this truncated update.
    return result, float(np.log(2.0 - min(assigned, 1.0)))


def update(posterior, dot):
    blocks, background = posterior
    totals = [background]
    candidates = []
    offset = 0
    for d, V, logp in blocks:
        g = V.shape[1]
        length = g * d
        score = (
            dot[:, offset : offset + length]
            .reshape(2, g, d)
            .transpose(1, 0, 2)
            .reshape(g, 2 * d)
        )
        offset += length
        effects = np.einsum("sgij,gj->sgi", V, score)
        logweight = logp + 0.5 * np.einsum("sgi,gi->sg", effects, score)
        candidates.append((effects, logweight, d))
        totals.append(logsumexp(logweight))
    if offset != dot.shape[1]:
        raise ValueError("score geometry differs")
    denominator = logsumexp(totals)
    coefficients = []
    for values, logweight, d in candidates:
        coef = np.einsum("sg,sgi->gi", np.exp(logweight - denominator), values)
        coefficients.append(
            coef.reshape(len(coef), 2, d).transpose(1, 0, 2).reshape(2, -1)
        )
    return np.concatenate(coefficients, axis=1)


def regress(groups, a, y, *, wide=True, share=0.2, slots=8, sweeps=3):
    """Fit to one factual outcome per subject. Arm intercepts are unpenalized."""
    n = len(a)
    if min(sweeps, slots) < 1 or np.shape(y) != (n,) or set(a) != {0.0, 1.0}:
        raise ValueError("incorrect response")
    mask = [a == j for j in range(2)]
    level = np.array([y[m].mean() for m in mask])
    n_all = len(groups[0].values)
    residual = y - level[a.astype(int)]
    scale = residual.std()
    if scale < 1.0e-10:
        return np.broadcast_to(level, (n_all - n, 2)).copy()
    residual = residual / scale
    parts = blocks(groups, a, wide)
    dim = sum(b.design.shape[1] for b in parts)
    z = np.column_stack([b.design for b in parts])
    means = np.stack([z[:n][m].mean(0) for m in mask])
    x = [np.ascontiguousarray(z[:n][m] - means[t]) for t, m in enumerate(mask)]
    effect = np.zeros((slots, 2, dim))
    total = np.zeros((n, slots))
    for _ in range(sweeps):
        # Estimate a common working variance for each arm, with modest
        # shrinkage toward the pooled scale and a floor for near separation.
        noise = np.asarray(
            [((residual[m] @ residual[m]) + 20.0) / (m.sum() + 20.0) for m in mask]
        )
        noise = noise.clip(min=0.18)
        conditional = prior(parts, noise, share)
        for j in range(slots):
            residual += total[:, j]
            score = np.stack(
                [x[t].T @ residual[m] / noise[t] for t, m in enumerate(mask)]
            )
            beta = update(conditional, score)
            for t, m in enumerate(mask):
                total[m, j] = x[t] @ beta[t]
            residual -= total[:, j]
            effect[j] = beta
    beta = effect.sum(0)
    predictions = (z[n:] @ beta.T) - (means * beta).sum(1)
    return level + scale * predictions


def predict(study, *, device="cpu", keep=12, slots=8, sweeps=3):
    """Control and extended fits differ by allowing curved product subspaces."""
    y, support, _ = adaptive._signal(study)
    if not all(support):
        raise ValueError("insufficient follow-up")
    groups = product_spaces.library(study, y, device=device, keep=keep)
    out = {}
    for key, wide in [("narrow", False), ("curved", True)]:
        if groups:
            means = regress(groups, study.a, y, wide=wide, slots=slots, sweeps=sweeps)
        else:
            levels = [y[study.a == j].mean() for j in range(2)]
            means = np.broadcast_to(levels, (len(study.query), 2)).copy()
        if study.outcome != "continuous":
            means = np.clip(means, 0.0, 1.0)
        out[key] = study.unit * means
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("invalid predictions")
    return out
