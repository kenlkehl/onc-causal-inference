"""A residual treatment-contrast model with all pairs and all triples.

The dense search enumerates indices in blocks. The normal approximation and
prior describe a predictive procedure. Its weights are not confidence levels
or posterior probabilities about the real study mechanism.
"""

from dataclasses import dataclass
from math import comb, log

import numpy as np
import torch
from scipy.special import logsumexp

from oci.estimator_lab import adaptive
from oci.estimator_lab.adjustment import crossfit
from oci.estimator_lab.basis import basis
from oci.estimator_lab.candidates import make_library
from oci.estimator_lab.joint import Options, mean_prediction
from oci.estimator_lab.orthogonal import regress


@dataclass(frozen=True)
class Update:
    value: np.ndarray
    log_evidence: float
    maximum: float
    terms: int
    informative: int


def mixture(parts, masses, *, null=0.0):
    """The null has neutral evidence and contributes a zero correction."""
    m = np.asarray(masses, dtype=float)
    if (
        len(parts) == 0
        or m.shape != (len(parts),)
        or not np.isclose(m.sum(), 1.0)
        or min(m) <= 0
        or not 0 <= null < 1
    ):
        raise ValueError("invalid prior masses")
    ratios = (
        np.array([item.log_evidence for item in parts]) + np.log(m) + np.log1p(-null)
    )
    den = float(logsumexp(ratios))
    if null > 0:
        den = float(np.logaddexp(den, log(null)))
    out = np.stack([item.value for item in parts]).T @ np.exp(ratios - den)
    return Update(
        out,
        den,
        max(x.maximum for x in parts),
        sum(x.terms for x in parts),
        sum(x.informative for x in parts),
    )


def spans(p, degree):
    if degree == 1:
        return np.array([[-1]]), p
    if degree == 2:
        return np.arange(p - 1)[:, None], comb(p, 2)
    if degree == 3:
        return np.column_stack(np.triu_indices(p - 1, 1)), comb(p, 3)
    raise ValueError("the supported interaction orders are 1, 2 and 3")


@torch.no_grad()
def scan(x, score, weight, degree, *, device="cpu", block=1024, fp64=False):
    """Average over a whole order using matrix products.

    x is the concatenation of context and new rows. Only the context
    determines centering, evidence and coefficients. Query rows participate
    in a final multiplication. Storage is quadratic in width, not cubic.
    """
    n = len(score)
    if (
        x.ndim != 2
        or score.shape != (n,)
        or weight.shape != (n,)
        or not 2 <= n < len(x)
        or degree not in (1, 2, 3)
        or block < 1
        or min(weight) < 0.0
        or weight.sum() <= 0.0
        or not all(np.isfinite(v).all() for v in (x, score, weight))
    ):
        raise ValueError("invalid search inputs")
    p = x.shape[1]
    if p < degree or np.max(np.abs(score)) == 0.0:
        return Update(np.zeros(len(x) - n), 0.0, 0.0, comb(p, degree), 0)
    score = score - weight * (score.sum() / weight.sum())
    noise = (score @ score) / weight.sum()
    if noise <= 1.0e-26:
        return Update(np.zeros(len(x) - n), 0.0, 0.0, comb(p, degree), 0)
    dtype = torch.float64 if fp64 else torch.float32

    def put(v):
        return torch.as_tensor(v, device=device, dtype=dtype)

    # Normalize the score to stabilize the moment calculation for arbitrary
    # units. The fitted slopes are converted back on the way out.
    scale = np.sqrt(noise)
    s = put(score / scale)
    w = put(weight)
    ww = w.sum()
    v = s.square()
    raw = put(x).contiguous()
    z, q = raw[:n], raw[n:]
    one = torch.cat((s[:, None] * z, w[:, None] * z, v[:, None] * z), 1)
    two = torch.cat((w[:, None] * z.square(), v[:, None] * z.square()), 1)
    idx, num = spans(p, degree)
    ids = torch.as_tensor(idx, dtype=torch.long, device=device)
    g = put([1.5, 4.0, 10.0]).square() * (n / 4096.0)
    adjust = g / (1.0 + g)
    margin = -0.5 * torch.log1p(g)
    right = torch.arange(p, device=device)
    totals = []
    predictions = []
    maxima = []
    counts = []
    tr = raw.T.contiguous()
    for pairs in ids.split(block):
        # Each prefix is followed only by strictly larger column indices.
        active = pairs[:, -1, None] < right
        if degree == 1:
            h = raw.new_ones((1, len(raw)))
        elif degree == 2:
            h = tr.index_select(0, pairs[:, 0])
        else:
            h = tr.index_select(0, pairs[:, 0]) * tr.index_select(0, pairs[:, 1])
        proj, first, local = (h[:, :n] @ one).chunk(3, dim=1)
        norm, variance = (h[:, :n].square() @ two).chunk(2, dim=1)
        shift = first / ww
        info = (norm - first * shift).clamp_min(0.0)
        var = variance - 2.0 * shift * local + shift.square() * v.sum()
        var = torch.maximum(var, 0.65 * info)
        good = (info > 0.025 * ww) & active
        counts.append(good.sum())
        squared = proj.square() / var.clamp_min(1.0e-12)
        strength = torch.where(good, squared, 0.0)
        maxima.append(strength.amax())
        # Include every term in normalization, also those with no update.
        log_b = margin + (0.5 * strength).unsqueeze(-1) * adjust
        log_b = torch.where(good.unsqueeze(-1), log_b, 0.0)
        log_b = log_b.masked_fill(~active.unsqueeze(-1), -torch.inf)
        peak = log_b.amax()
        mass = torch.exp(log_b - peak)
        total = mass.sum()
        aa = (mass * adjust).sum(2) / total
        coeff = torch.where(good, aa * proj / info.clamp_min(1.0e-12), 0.0)
        # Avoid a query-by-all-products matrix.
        pred = ((h[:, n:].T) * (q @ coeff.T)).sum(1) - (shift * coeff).sum()
        predictions.append(pred)
        totals.append(peak + torch.log(total))
    logz = torch.stack(totals)
    pred = logz.softmax(0) @ torch.stack(predictions)
    evidence = float(logz.logsumexp(0)) - log(num * len(g))
    result = Update(
        (scale * pred).cpu().numpy().astype(float),
        evidence,
        float(torch.stack(maxima).amax().sqrt()),
        num,
        int(torch.stack(counts).sum()),
    )
    if (
        not np.isfinite(result.value).all()
        or not np.isfinite(evidence)
        or result.informative > num
    ):
        raise ArithmeticError("nonfinite posterior update")
    return result


def columns(study):
    b = basis(study)
    x = np.column_stack((b.raw, b.sources))
    for use_sign in (False, True):
        z = x.clip(-2.5, 2.5)
        if use_sign:
            z = np.sign(z - np.median(z[: study.n], axis=0))
        z -= z[: study.n].mean(0)
        z /= np.maximum(z[: study.n].std(0), 1.0e-5)
        yield z.clip(-4.0, 4.0)


def fit(study, *, device="cpu", block=1024):
    """Fit a paired regression on the original outcome scale."""
    y, support, _ = adaptive._signal(study)
    if not all(support):
        raise ValueError("arm without sufficient follow-up")
    nuisance = crossfit(study, y)
    cfg = Options(
        nonlinear=study.outcome != "continuous",
        effect_odds=0.35,
        prior_precision=18,
        sweeps=3,
        effects=8,
    )
    base = make_library(study, y, order=2, limit=24)
    pair = mean_prediction(base, study.a, y, cfg)
    probability = regress(base.terms, study.a, base.prior, group=base.block).clip(
        0.035, 0.965
    )
    observed = nuisance.out_of_fold[np.arange(study.n), study.a.astype(int)]
    s = nuisance.r * (y - observed)
    w = nuisance.r**2
    results = {}
    tables = list(columns(study))
    for order in (1, 2, 3):
        raw, sign = [scan(x, s, w, order, device=device, block=block) for x in tables]
        results[f"linear{order}"] = raw
        results[f"sign{order}"] = sign
        results[f"mixed{order}"] = mixture([raw, sign], [0.5, 0.5])
    results["triple"] = mixture([results["mixed3"]], [1.0], null=0.5)
    results["joint"] = mixture(
        [results[f"mixed{j}"] for j in (1, 2, 3)], [0.25, 0.40, 0.35], null=0.5
    )
    if probability.shape != (len(pair),):
        raise ValueError("mismatched query rows")
    output = {"pair": pair}
    for name in ("triple", "joint"):
        out = pair + results[name].value[:, None] * np.column_stack(
            (-probability, 1.0 - probability)
        )
        output[name] = out if study.outcome == "continuous" else out.clip(0.0, 1.0)
    return {k: q * study.unit for k, q in output.items()}, results
