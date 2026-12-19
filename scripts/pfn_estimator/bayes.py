"""Multiplicity-aware, two-arm working posterior for the pilot's candidate pairs.

The Gaussian likelihood is approximate, conditional on the estimated nuisance
residuals. Per-pair hypotheses compete locally. The original all-pairs search
still screens candidates, so the prior odds use the full pair count.
"""

import math

import torch


def arm_slopes(x1, x2, product, residual, observed):
    """Return a product coefficient and robust sampling variance per column.

    Intercept and both lower-order covariates are included in each arm.
    All N x J arrays are bounded by the selected J, never the full P choose 2.
    """
    w = observed.to(product.dtype)
    n = w.sum(0)
    denom = n.clamp_min(1.0)

    def center(z):
        return (z - (w * z).sum(0) / denom) * w

    a, b, q, r = map(center, (x1, x2, product, residual[:, None]))
    # Invert the two by two lower-order Gram matrix. Use a scale-relative
    # ridge only for the nuisance projection, including duplicate columns.
    aa, ab, bb = a.square().sum(0), (a * b).sum(0), b.square().sum(0)
    rid = 1e-5 * (aa + bb).clamp_min(1.0)
    aa, bb = aa + rid, bb + rid
    det = (aa * bb - ab.square()).clamp_min(rid.square())
    left = (bb * a - ab * b) / det
    right = (aa * b - ab * a) / det

    def adjust(z):
        return z - left * (z * a).sum(0) - right * (z * b).sum(0)

    q, r = adjust(q), adjust(r)
    q2 = q.square()
    info = q2.sum(0).clamp_min(1e-7)
    beta = (q * r).sum(0) / info
    error = r - beta * q
    leverage = (1 / denom + a * left + b * right + q2 / info).clamp(0.0, 0.9999)
    hc3 = (q2 * (error / (1.0 - leverage)).square()).sum(0) / info.square()
    # Four pseudo-observations at unit residual variance regularize nearly
    # noiseless/rare strata. HC3 can raise the variance above this floor.
    floor = (4 + error.square().sum(0)) / (denom * info)
    var = torch.maximum(hc3, floor)
    eff = info.square() / q2.square().sum(0).clamp_min(1e-10)
    usable = (n >= 16) & (eff >= 8) & (info > 1e-4 * denom)
    return beta, var, usable


def log_factors(b0, b1, v0, v1):
    """Log marginal likelihood ratios against the point null.

    beta=(slope in arm 0, slope in arm 1). Under P both slopes share
    one coefficient, under A0/A1 only one arm gets the product, under S
    they have both a common midpoint and a separate treatment contrast.
    Slab scales are fractions of the pooled residual standard deviation.
    """

    def bf(a, b, c):
        # Slab covariance [[a,b],[b,c]] added to diag(v0,v1).
        d = v0 * v1 + a * v1 + c * v0 + (a * c - b * b)
        quad = ((v1 + c) * b0.square() + (v0 + a) * b1.square() - 2 * b * b0 * b1) / d
        return 0.5 * (
            v0.log() + v1.log() - d.log() + b0.square() / v0 + b1.square() / v1 - quad
        )

    common = 0.5**2

    def mix(terms):
        return torch.logsumexp(torch.stack(terms), dim=0) - math.log(len(terms))

    slabs = [s**2 for s in (0.15, 0.4, 0.8)]
    return torch.stack(
        [
            torch.zeros_like(b0),
            bf(common, common, common),
            mix([bf(v, 0.0, 0.0) for v in slabs]),
            mix([bf(0.0, 0.0, v) for v in slabs]),
            mix([bf(common + v / 4, common - v / 4, common + v / 4) for v in slabs]),
        ],
        dim=-1,
    )


def posterior(b0, b1, v0, v1, width):
    """Posterior over no pair, prognostic only, arm 0, arm 1 and shared."""
    if width < 2:
        raise ValueError("at least two columns are needed")
    m = width * (width - 1) // 2
    logits = log_factors(b0, b1, v0, v1)
    # Set odds before seeing outcomes. Expected prior number of treatment
    # pairs approaches .35 in a wide study. Reuse the odds on all candidates.
    odds = logits.new_tensor([1.0, 0.75 / m, 0.125 / m, 0.125 / m, 0.10 / m])
    return (logits + odds.log()).softmax(-1)


@torch.no_grad()
def bayes_gate(x, mask, treatment, t_res, y_res, pairs, a, b, minimum_penalty):
    """Calibrate the ridge multiplier to a conservative retention target."""
    valid = (mask[:, a] == 0) & (mask[:, b] == 0)
    r = y_res - y_res.mean()
    r = r / r.square().mean().sqrt().clamp_min(1.0e-5)
    treated = treatment[:, None] > 0.5
    u, v = x[:, a], x[:, b]
    b0, v0, ok0 = arm_slopes(u, v, pairs, r, valid & ~treated)
    b1, v1, ok1 = arm_slopes(u, v, pairs, r, valid & treated)
    probs = posterior(b0, b1, v0, v1, x.shape[1])
    ok = ok0 & ok1
    prob = probs[:, 2:].sum(-1) * ok
    info = (pairs * t_res[:, None]).square().sum(0)
    # For an orthogonal column D*g^2/(D*g^2+lambda) is its ridge
    # retention. Invert at the smallest penalty. Larger penalties shrink
    # more. The multivariate CV fit is not an exact posterior mean.
    odds = prob / (1.0 - prob).clamp_min(1.0e-7)
    gate = (minimum_penalty * odds / info.clamp_min(1.0e-6)).sqrt().clamp_max(1.0)
    gate = torch.where((info > 1.0e-5) & ok, gate, 0.0)
    return gate, probs, ok
