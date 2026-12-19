"""All-product treatment search with soft prognostic and assignment priors.

No feature can be eliminated by a weak marginal association. Query features
are used only for final predictions. The evidence scores are approximate.
"""

from dataclasses import dataclass
from math import comb, log

import numpy as np
import torch
from scipy.special import expit, logsumexp

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.adjustment import crossfit
from oci.estimator_lab.basis import basis

from .contrast import spans

PRIORS = ("uniform", "guided")
TRANSFORMS = ("continuous", "rank", "sign")


def main_prior(x, arm, response, *, ambient=0.25):
    """One importance distribution shared by all interaction orders."""
    if (
        len(arm) != len(response)
        or arm.ndim != 1
        or response.ndim != 1
        or x.ndim != 2
        or x.shape[0] != len(arm)
        or not x.shape[1]
        or not 0.0 < ambient <= 1.0
        or not np.isfinite(x).all()
        or not np.isfinite(arm).all()
        or not np.isfinite(response).all()
    ):
        raise ValueError("misaligned inputs")
    y = np.column_stack((arm, response)).astype(float)
    y -= y.mean(0)
    z = x - x.mean(0)
    y /= np.maximum(np.linalg.norm(y, axis=0), 1.0e-12)
    z /= np.maximum(np.sqrt(np.mean(z * z, axis=0)), 1.0e-12)
    overlap = np.mean((z.T @ y) ** 2, axis=1)
    excess = np.clip(overlap - 1.0, 0.0, 100.0)
    if excess.sum() < 1.0e-12:
        return np.full(x.shape[1], 1.0 / x.shape[1])
    return ambient / x.shape[1] + (1.0 - ambient) * (excess / excess.sum())


def symmetric(q, order):
    """Sum of distinct unordered products including no repeated coordinate."""
    if (
        order not in (1, 2, 3)
        or len(q) < order
        or np.min(q) <= 0
        or not np.isfinite(q).all()
    ):
        raise ValueError("invalid order or prior")
    s = np.zeros(order + 1)
    s[0] = 1.0
    for value in q:
        s[1:] += value * s[:-1]
    return s[order]


def ranked(x, n):
    """Context mid-distributional ranks. Ties share a score."""
    if x.ndim != 2 or not 0 < n < len(x) or not np.isfinite(x).all():
        raise ValueError("need finite columns, context and queries")
    out = np.zeros_like(x, dtype=np.float64)
    for j, v in enumerate(x.T):
        tr = np.sort(v[:n])
        out[:, j] = (0.5 / n) * (
            np.searchsorted(tr, v, "left") + np.searchsorted(tr, v, "right")
        )
    return out


def transformations(x, n):
    for tag, u in zip(
        TRANSFORMS,
        (x.clip(-2.5, 2.5), ranked(x, n), np.sign(x - np.median(x[:n], 0))),
        strict=True,
    ):
        v = u - u[:n].mean(0)
        v /= np.maximum(v[:n].std(0), 1.0e-5)
        yield tag, v.clip(-4.0, 4.0)


@dataclass(frozen=True)
class Search:
    delta: np.ndarray
    evidence: float
    peak: float
    size: int


def mix(parts, weights):
    coefficients = np.asarray(weights)
    if (
        coefficients.shape != (len(parts),)
        or not len(parts)
        or (coefficients <= 0).any()
        or not np.isclose(coefficients.sum(), 1.0)
    ):
        raise ValueError("invalid mixture proportions")
    raw = np.array([z.evidence for z in parts]) + np.log(coefficients)
    normal = float(logsumexp(raw))
    delta = np.exp(raw - normal) @ np.stack([z.delta for z in parts])
    return Search(delta, normal, max(z.peak for z in parts), sum(z.size for z in parts))


@torch.no_grad()
def integrate(x, score, weight, prior, degree, *, device="cpu", block=768, fp64=False):
    """Average a Gaussian one-term update over all products for each prior.

    The input includes the fixed reference patients followed by new patients.
    The score and weight vectors refer only to the original study rows. The
    output also includes predictions for the study rows to allow centering.
    """
    n = len(score)
    if (
        x.ndim != 2
        or not 2 <= n < len(x)
        or score.shape != (n,)
        or weight.shape != (n,)
        or prior.shape != (x.shape[1],)
        or not np.isclose(prior.sum(), 1.0)
        or (prior <= 0).any()
        or not all(np.isfinite(v).all() for v in (x, score, weight, prior))
        or weight.min() < 0
        or weight.sum() <= 0
        or block < 1
        or degree not in (1, 2, 3)
    ):
        raise ValueError("invalid data for a product search")
    d = x.shape[1]
    signal = score - weight * (score.sum() / weight.sum())
    sigma = np.sqrt((signal @ signal) / weight.sum())
    if d < degree or sigma < 1.0e-12:
        return {
            tag: Search(np.zeros(len(x)), 0.0, 0.0, comb(d, degree)) for tag in PRIORS
        }

    def tensor(v):
        return torch.as_tensor(
            v, device=device, dtype=torch.float64 if fp64 else torch.float32
        )

    values = tensor(x).contiguous()
    design = values[:n]
    qt = values.T.contiguous()
    s = tensor(signal / sigma)
    w = tensor(weight)
    v = s.square()
    total = w.sum()
    one = torch.cat([design * z[:, None] for z in (s, w, v)], dim=1)
    two = torch.cat([design.square() * z[:, None] for z in (w, v)], dim=1)
    indices, size = spans(d, degree)
    idx = torch.as_tensor(indices, device=device, dtype=torch.long)
    suffix = torch.arange(d, device=device)
    log_prior = tensor(np.stack([np.full(d, -log(d)), np.log(prior)]))
    constant = tensor([log(size) - degree * log(d), log(symmetric(prior, degree))])
    g = tensor([1.5, 4.0, 10.0]).square() * (n / 4096.0)
    factor = g / (1.0 + g)
    margin = -0.5 * torch.log1p(g)
    pieces = []
    clumps = []
    peaks = []
    for group in idx.split(block):
        active = group[:, -1, None] < suffix
        if degree == 1:
            left = values.new_ones((1, len(values)))
            mass = log_prior[:, None, :]
        else:
            left = qt.index_select(0, group[:, 0])
            if degree == 3:
                left = left * qt.index_select(0, group[:, 1])
            mass = log_prior[:, group].sum(2, keepdim=True) + log_prior[:, None, :]
        mass = mass - constant[:, None, None]
        part = left[:, :n]
        score_sum, moment, local = (part @ one).chunk(3, 1)
        second, spread = (part.square() @ two).chunk(2, 1)
        avg = moment / total
        info = (second - moment * avg).clamp_min(0.0)
        var = torch.maximum(
            spread - 2 * local * avg + v.sum() * avg.square(), 0.65 * info
        )
        good = active & (info > 0.025 * total)
        z2 = torch.where(good, score_sum.square() / var.clamp_min(1.0e-12), 0.0)
        peaks.append(z2.max())
        ratio = margin + 0.5 * z2.unsqueeze(-1) * factor
        ratio = torch.where(good[:, :, None], ratio, 0.0)
        joint = (mass[:, :, :, None] + ratio[None, :, :, :]).masked_fill(
            ~active[None, :, :, None], -torch.inf
        )
        maximum = joint.amax((1, 2, 3))
        likelihood = torch.exp(joint - maximum[:, None, None, None])
        normal = likelihood.sum((1, 2, 3))
        slope = torch.where(good, score_sum / info.clamp_min(1.0e-12), 0.0)
        beta = (likelihood * factor).sum(3) * slope / normal[:, None, None]

        # Matrix operations for reference and query rows stay separate so a
        # new patient's presence cannot affect any centering constraint.
        def apply(matrix, prefix, beta=beta):
            return ((matrix @ beta.transpose(1, 2)) * prefix.T).sum(2)

        aa = apply(values[:n], left[:, :n])
        bb = apply(values[n:], left[:, n:])
        predictions = torch.cat((aa, bb), dim=1) - (beta * avg).sum((1, 2))[:, None]
        pieces.append(maximum + torch.log(normal))
        clumps.append(predictions)
    factors = torch.stack(pieces)
    aggregate = (factors.softmax(dim=0)[:, :, None] * torch.stack(clumps)).sum(0)
    evidence = (factors.logsumexp(0) - log(len(g))).cpu().numpy()
    effect = (sigma * aggregate).cpu().double().numpy()
    if not np.isfinite(effect).all() or not np.isfinite(evidence).all():
        raise ArithmeticError("non-finite scan")
    peak = float(torch.stack(peaks).amax().sqrt())
    return {
        k: Search(effect[i], float(evidence[i]), peak, size)
        for i, k in enumerate(PRIORS)
    }


def draw(study, *, device="cpu", block=768):
    """Contrast scores are cross-fitted. Only the scalar offset is removed."""
    y, support, _ = adaptive._signal(study)
    if not all(support):
        raise ValueError("cannot support horizon")
    common = crossfit(study, y)
    r, u = common.r, common.u
    score = r * u
    weight = r * r
    expected = score.sum() / weight.sum()
    # Favor variables related to prognosis and to assignment. These signals
    # are observable. They need not be independent of the contrast scores.
    b = basis(study)
    raw = np.column_stack((b.raw, b.sources, b.missing))
    p = raw.shape[1]
    if p < 1:
        empty = Search(np.zeros(study.n + len(study.query)), 0.0, 0.0, 0)
        return {k: empty for k in (*PRIORS, "mixture")}, {}
    pool = {k: [] for k in PRIORS}
    stats = {}
    for tag, x in transformations(raw, study.n):
        prior = main_prior(x[: study.n], study.a, y - study.a * expected)
        degree = []
        for j in (1, 2, 3):
            answers = integrate(x, score, weight, prior, j, device=device, block=block)
            degree.append(answers)
            for k, res in answers.items():
                stats[f"{tag}_{j}_{k}"] = res.evidence
            stats[f"{tag}_{j}_peak"] = answers["uniform"].peak
        stats[tag + "_effective"] = float(1.0 / (prior @ prior))
        for k in PRIORS:
            pool[k].append(mix([part[k] for part in degree], [0.25, 0.4, 0.35]))
    post = {k: mix(v, [0.4, 0.4, 0.2]) for k, v in pool.items()}
    post["mixture"] = mix(list(post.values()), [0.5, 0.5])
    return post, stats


def recenter(reference, correction, anchors, *, upper=None):
    """Preserve each original arm mean on the original reference patients."""
    if (
        reference.ndim != 2
        or reference.shape[1] != 2
        or len(reference) != len(correction)
        or correction.shape != (len(reference),)
        or not 0 < anchors < len(reference)
        or not np.isfinite(reference).all()
        or not np.isfinite(correction).all()
    ):
        raise ValueError("invalid mean correction")
    moved = reference + correction[:, None] * np.array([-0.5, 0.5])
    target = reference[:anchors].mean(0)
    if upper is None:
        return moved + (target - moved[:anchors].mean(0))
    if (
        not np.isfinite(upper)
        or upper <= 0.0
        or (reference < 0).any()
        or (reference > upper).any()
    ):
        raise ValueError("invalid arm bounds")
    middle = moved[:anchors]
    left = -middle.max(0)
    right = upper - middle.min(0)
    for _ in range(55):
        shift = (left + right) * 0.5
        under = (middle + shift).clip(0.0, upper).mean(0) < target
        left = np.where(under, shift, left)
        right = np.where(under, right, shift)
    offset = 0.5 * (left + right)
    return (moved + offset).clip(0.0, upper)


def anchor_predictions(study, model):
    bank = adaptive.candidates(study)
    if not all(bank.support):
        raise ValueError("insufficient support")
    gates = network.channel_weights(bank.features, model)
    ref = network.combine(study, bank, gates)
    # Same subset of context as adaptive.candidates. Keep those rows
    # separate to avoid using new patients to determine an arm level.
    from dataclasses import replace

    center = network.combine(study, replace(bank, output=bank.anchors), gates)
    ix = np.linspace(0, study.n - 1, len(center), dtype=int)
    return np.vstack((center, ref)), ix


def predict(study, model, *, device="cpu", block=768):
    """Keep the fitted means and borrow heterogeneity from the search."""
    reference, ix = anchor_predictions(study, model)
    size = len(ix)
    fits, stats = draw(study, device=device, block=block)
    output = {"locked": reference[size:]}
    for name, fit in fits.items():
        alternative = np.r_[fit.delta[ix], fit.delta[study.n :]] * study.unit
        # Working prior odds of a one-product model are 1:9. Remove
        # the no-information contribution before mixing with the baseline.
        posterior = float(expit(fit.evidence - log(9.0)))
        strength = max(0.0, (posterior - 0.10) / 0.90)
        delta = alternative - (reference[:, 1] - reference[:, 0])
        if fit.size:
            updated = recenter(
                reference,
                delta * strength,
                size,
                upper=None if study.outcome == "continuous" else study.unit,
            )
        else:
            updated = reference
        stats[name + "_mass"] = strength
        stats[name + "_evidence"] = fit.evidence
        output[name] = updated[size:]
        # Average the two predictions at the arm level to guarantee bounds.
        if name == "mixture":
            output["half"] = (updated[size:] + reference[size:]) * 0.5
    return output, stats
