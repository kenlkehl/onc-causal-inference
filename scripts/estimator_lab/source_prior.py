"""Context-only search for conditional treatment contrasts in learned features.

Research extension, separate from the locked prediction model. A source is
an input channel such as the dated-note encoder, a measurement reader, or
a structured table. It supplies neither names nor supervised clinical labels.
"""

from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.special import logsumexp

from oci.estimator_lab.adaptive import _signal
from oci.estimator_lab.adjustment import crossfit
from oci.estimator_lab.interaction import scores
from oci.estimator_lab.packed import cutpoints


def _chunks(p, n, order):
    """Yield products of two columns and the minimum remaining third index."""
    # Bound each float32 work array by about 16 MiB, excluding inputs.
    limit = max(4, 4194304 // max(n, p))
    if order == 2:
        yield np.arange(p), None, 1
        return
    i, j = np.triu_indices(p - 1, 1)
    # Ascending *second* column. Later blocks need fewer final columns.
    order_j = np.argsort(j, kind="stable")
    for start in range(0, len(j), limit):
        ids = order_j[start : start + limit]
        yield i[ids], j[ids], int(j[ids[0]]) + 1


def nominees(values, target, d, keep=72, device="cpu"):
    """Evaluate every distinct product of d coordinates against one score.

    The floating point first pass ranks raw moments. Only shortlisted terms
    get the slower centered sandwich variance calculation. Nomination is
    approximate even with an exhaustive first pass.
    """
    n, p = values.shape
    if d not in (2, 3) or target.shape != (n,) or not len(target) or keep < 1:
        raise ValueError("invalid interaction search")
    if p < d:
        return np.zeros((0, d), dtype=np.int64)
    if comb(p, d) <= keep:
        from itertools import combinations

        return np.array(list(combinations(range(p), d)), dtype=np.int64)
    cpu = str(device) == "cpu"
    x = np.ascontiguousarray(values.T, dtype=np.float32)
    y = np.ascontiguousarray(target, dtype=np.float32)
    if not cpu:
        import torch

        x = torch.as_tensor(x, device=device)
        y = torch.as_tensor(y, device=device)
    right = (x * y).T
    choices = []
    for i, j, lo in _chunks(p, n, d):
        if cpu:
            v = x if d == 2 else (x[i] * x[j])
            s = np.abs(v @ right[:, lo:])
            s[np.arange(lo, p) <= (i if d == 2 else j)[:, None]] = -1
            s = s.ravel()
            k = min(keep, len(s))
            idx = np.argpartition(s, -k)[-k:]
            chosen = s[idx]
        else:

            def tensor(a):
                return torch.as_tensor(a, device=device, dtype=torch.long)

            a = tensor(i)
            b = a if d == 2 else tensor(j)
            v = x if d == 2 else x[a] * x[b]
            s = (v @ right[:, lo:]).abs_()
            s.masked_fill_(torch.arange(lo, p, device=device) <= b[:, None], -1)
            chosen, idx = torch.topk(s.flatten(), min(keep, s.numel()), sorted=False)
            chosen = chosen.cpu().numpy()
            idx = idx.cpu().numpy()
        ok = chosen >= 0
        row, col = divmod(idx[ok], p - lo)
        select = [i[row], col + lo] if d == 2 else [i[row], j[row], col + lo]
        choices.append((np.column_stack(select), chosen[ok]))
    result = np.concatenate([v for v, s in choices])
    strength = np.concatenate([s for v, s in choices])
    return result[np.argsort(-strength, kind="stable")[:keep]]


def coordinates(ctx, query, blocks):
    """Linear, bounded and signed readings. Drop training constants only."""
    n, p = ctx.shape
    blocks = np.asarray(blocks)
    if blocks.shape != (p,) or blocks.dtype.kind not in "iu":
        raise ValueError("provide one integer source index per column")
    count = np.isfinite(ctx).sum(0)
    mean = np.nansum(ctx, axis=0) / np.maximum(1, count)
    values = np.vstack([ctx, query]) - mean
    values = np.nan_to_num(values, nan=0.0)
    sd = np.sqrt(np.mean(values[:n] ** 2, axis=0))
    ix = sd > 1.0e-10
    z = values[:, ix] / sd[ix]
    midpoint = cutpoints(z[:n])
    readings = []
    for x in (z.clip(-2.5, 2.5), np.tanh(1.5 * z), np.sign(z - midpoint)):
        x = x - x[:n].mean(0)
        x = (x / np.maximum(x[:n].std(0), 1.0e-9)).clip(-3, 3)
        readings.append(x)
    return readings, blocks[ix]


def prior(ids, blocks):
    """Mass per possible set, before screening or selecting transformations."""
    n, d = ids.shape
    base = np.full(n, 1.0 / comb(len(blocks), d))
    # Equal source mass over all sources large enough for degree d.
    # Also retain a full-table pass so cross-source signals are eligible.
    _, index, count = np.unique(blocks, return_inverse=True, return_counts=True)
    positions = index[ids[:, 0]]
    eligible = (count >= d).sum()
    if not eligible:
        return base, base.copy()
    inside = np.all(index[ids] == positions[:, None], axis=1)
    masses = np.array([1.0 / (eligible * comb(int(k), d)) if k >= d else 0.0 for k in count])
    return base, inside * masses[positions]


def projections(x, blocks, target, d, device):
    n = len(target)
    if d == 1:
        ids = np.arange(x.shape[1])[:, None]
    else:
        all_sets = [nominees(x[:n], target, d, device=device)]
        if len(np.unique(blocks)) > 1:
            for b in np.unique(blocks):
                ix = np.flatnonzero(blocks == b)
                if len(ix) >= d:
                    # Use only measurements in this source for a second search.
                    inside = nominees(x[:n, ix], target, d, keep=28, device=device)
                    all_sets.append(ix[inside])
        ids = np.unique(np.concatenate(all_sets), axis=0)
    mass = np.stack(prior(ids, blocks))
    v = x[:, ids[:, 0]].copy()
    for j in range(1, d):
        v *= x[:, ids[:, j]]
    return v, mass


@dataclass(frozen=True)
class Evidence:
    log_ratio: np.ndarray
    slope: np.ndarray
    terms: np.ndarray
    weights: np.ndarray
    degree: np.ndarray


def evidence(x, r, u):
    """Working score evidence with an overlap-weighted unpenalized intercept."""
    n = len(r)
    z = x - x[:n].mean(0)
    z = (z / np.maximum(z[:n].std(0), 1.0e-6)).clip(-4, 4)
    z -= z[:n].mean(0)
    w = r * r
    level = (r @ u) / max(1.0e-12, w.sum())
    residual = u - r * level
    design = r[:, None] * (z[:n] - (w @ z[:n]) / max(1.0e-12, w.sum()))
    score = design.T @ residual
    info = (design**2).sum(0)
    scale2 = max(1.0e-12, np.mean(residual**2))
    meat = np.maximum((residual**2) @ (design**2), scale2 * info)
    variance = meat / np.maximum(info**2, 1.0e-18)
    estimate = score / np.maximum(info, 1.0e-12)
    bad = (info < 1.0e-8) | (variance <= 1.0e-14 * scale2)
    variance[bad] = 1.0e12 * scale2
    estimate[bad] = 0.0
    scales = scale2 * (np.array([0.08, 0.2, 0.5, 1.0])[:, None] ** 2)
    gain = scales / (scales + variance)
    logratio = 0.5 * (gain * (estimate**2 / variance) - np.log1p(scales / variance))
    slope = estimate * np.sum(gain * np.exp(logratio - logsumexp(logratio, axis=0)), axis=0)
    return logsumexp(logratio, axis=0) - np.log(len(scales)), slope, z[n:]


def discover(study, blocks, device="cpu"):
    if study.embedded:
        raise ValueError("provide learned coordinates, pre-separate dense directions first")
    y, support, _ = _signal(study)
    if not all(support):
        raise ValueError("unsupported horizon")
    # Shrunk, fold-specific nuisance levels can vary even with identical
    # responses. The data supply no within-arm contrasts in that case.
    if all(np.ptp(y[study.a == a]) == 0.0 for a in (0, 1)):
        return None
    adjust = crossfit(study, y)
    r, u = adjust.r, adjust.u
    z, groups = coordinates(study.x, study.query, blocks)
    target = scores(r, u)
    parts = []
    for x in z:
        for d, budget in enumerate((0.50, 0.30, 0.20), 1):
            if x.shape[1] < d:
                continue
            raw, mass = projections(x, groups, target, d, device)
            ratio, coef, terms = evidence(raw, r, u)
            parts.append(
                Evidence(
                    ratio, coef * study.unit, terms, mass * budget / len(z), np.full(len(coef), d)
                )
            )
    if not parts:
        return None
    return Evidence(
        *(
            np.concatenate([getattr(part, k) for part in parts], axis=-1)
            for k in Evidence.__annotations__
        )
    )


def combine(ev, source_mass=0.5, odds=0.2):
    """Single-effect update relative to the baseline. Unretained proposals vote to keep it."""
    if not 0 <= source_mass <= 1 or odds <= 0 or not np.isfinite(odds):
        raise ValueError("invalid prior")
    mass = np.array([1 - source_mass, source_mass]) @ ev.weights
    unselected = max(0.0, 1.0 - mass.sum())
    select = mass > 0.0
    logits = np.full(len(mass), -np.inf)
    logits[select] = ev.log_ratio[select] + np.log(mass[select]) + np.log(odds)
    base = np.log1p(odds * unselected)
    p = np.exp(logits - np.logaddexp(logsumexp(logits), base))
    return ev.terms @ (p * ev.slope), np.bincount(ev.degree, weights=p, minlength=4)[1:]


def replace_variation(mean, contrast, study, ev, **kw):
    if ev is None:
        return mean, np.zeros(3)
    update, mass = combine(ev, **kw)
    change = update - contrast * mass.sum()
    arms = mean + change[:, None] * np.array([-0.5, 0.5])
    if study.outcome != "continuous":
        arms = arms.clip(0.0, study.unit)
    return arms, mass
