"""Two-arm regression candidates for the second cross-study fit."""

from dataclasses import replace

import numpy as np

from .adjustment import common_ridge, crossfit
from .candidates import make_library
from .censor import conditional
from .experts import Predictions, diagnostics, project_library
from .interaction import coupled, focused
from .joint import Options, mean_prediction
from .orthogonal import heterogeneous
from .packed import supplement
from .pseudo import working_response

NAMES = (
    "pooled",
    "unadjusted",
    "common",
    "varying",
    "strong",
    "conservative",
    "response_link",
    "projected",
    "orthogonal",
    "dense",
    "standardized",
    "targeted",
    "null_effect",
    "selective",
)


def _signal(s):
    if s.outcome != "rmst":
        y, support = working_response(s)
        return y, support, [0.0, 0.0]
    f = conditional(s)
    return f.signal, f.support, [f.low_followup, np.log(f.max_weight)]


def candidates(study, *, triples=84, packed=True):
    """Inputs are study observations and query features only.

    The dense, sparse and marginal candidates all predict in the same
    physical units. The additional anchor sample comes from the context.
    """
    if min(study.a.sum(), study.n - study.a.sum()) < 5:
        raise ValueError("cross-fitting requires at least five observations per arm")
    anchors = min(study.n, 512)
    idx = np.linspace(0, study.n - 1, anchors, dtype=int)
    s = replace(study, query=np.vstack([study.x[idx], study.query]))
    y, support, restriction = _signal(s)
    a = s.a
    binary = s.outcome == "binary"
    continuous = s.outcome == "continuous"
    base = make_library(s, y, triples=triples)
    adjust = crossfit(s, y)
    r, u = adjust.r, adjust.u
    focused_terms = focused(base, a, y, r, u, triples=triples)
    complete = packed and triples and base.scanned[0] > triples
    broad = supplement(focused_terms, a, y, r, u) if complete else focused_terms
    lib = coupled(broad, a, y)
    # Explicitly allow shared decision link, shared risk difference and
    # signed treatment-specific slopes. New predictions never see y.
    by = np.array([y[a == g].mean() for g in (0, 1)])
    simple = np.broadcast_to(by, (len(s.query), 2))
    pooled = np.full_like(simple, y.mean())
    common = mean_prediction(
        base, a, y, Options(nonlinear=binary, effect_odds=0.0, prior_precision=22.0, sweeps=3)
    )
    varying = mean_prediction(base, a, y, Options(sweeps=3))
    conservative = mean_prediction(
        lib,
        a,
        y,
        Options(
            nonlinear=not continuous,
            effect_odds=0.055,
            effect_scale=0.75,
            prior_precision=48.0,
            temper=1.15,
            sweeps=4,
            effects=9,
        ),
    )
    strong = mean_prediction(
        lib, a, y, Options(prior_precision=6.0, effect_odds=0.65, sweeps=4, effects=12)
    )
    link = mean_prediction(
        lib,
        a,
        y,
        Options(
            nonlinear=not continuous,
            effect_odds=0.7,
            effect_scale=1.0,
            prior_precision=18.0,
            sweeps=5,
            effects=12,
        ),
    )
    extra = project_library(lib, s)
    projected = (
        strong
        if extra is lib
        else mean_prediction(
            extra,
            a,
            y,
            Options(nonlinear=not continuous, prior_precision=15.0, sweeps=4, effects=10),
        )
    )
    dense = common_ridge(lib, a, y)
    tau = heterogeneous(lib, r, u)
    guide = (link + strong) * 0.5
    midpoint = guide.mean(1, keepdims=True)
    orthogonal = midpoint + tau[:, None] * np.array([-0.5, 0.5])
    standardized = guide - guide[:anchors].mean(0) + adjust.target
    # Recenter both arms together using a robust correction of the contrast.
    # This preserves the patient's prognostic score on the original scale.
    target = adjust.target[1] - adjust.target[0]
    cap = 3.0 * max(1.0e-6, y.std()) / np.sqrt(len(y) * max(0.03, np.mean(r * r)))
    offset = np.clip(target - tau[:anchors].mean(), -cap, cap)
    targeted = orthogonal + np.array([-0.5, 0.5]) * offset
    null = np.repeat(link.mean(1, keepdims=True), 2, axis=1)
    selective = mean_prediction(
        lib,
        a,
        y,
        Options(
            nonlinear=not continuous,
            effect_odds=0.015,
            effect_scale=0.65,
            prior_precision=1.0,
            temper=1.1,
            sweeps=5,
            effects=14,
        ),
    )
    preds = [
        pooled,
        simple,
        common,
        varying,
        strong,
        conservative,
        link,
        projected,
        orthogonal,
        dense,
        standardized,
        targeted,
        null,
        selective,
    ]
    stack = np.stack(preds, axis=-1)
    if stack.shape != (len(s.query), 2, len(NAMES)) or not np.isfinite(stack).all():
        raise ValueError("invalid predictions")
    if continuous:
        center = y.mean()
        stack = stack.clip(center - 7.0 * y.std(), center + 7.0 * y.std())
    else:
        stack = stack.clip(0.0, 1.0)
    diag = diagnostics(s, extra, y, r, u, stack[:anchors])
    # Additional signed and nuisance evidence is summarized without an
    # outcome, observed treatment, or diagnostic for any query patient.
    score = r * (u - r * ((r @ u) / max(1.0e-8, r @ r)))
    score -= score.mean()
    norm = max(np.linalg.norm(score), 1.0e-7)
    order = lib.degree
    evidence = np.abs(lib.terms[: s.n].T @ score) / norm
    tail = [np.log1p(evidence[order == j].max(initial=0.0)) for j in range(4)]
    features = np.r_[
        diag, adjust.diagnostics, restriction, tail, float(broad is not lib), float(bool(complete))
    ]
    if not np.isfinite(features).all():
        raise ValueError("invalid diagnostics")
    counts = list(base.scanned)
    if complete:
        from math import comb

        counts[2] = comb(base.scanned[0], 3)
    return Predictions(
        np.clip(features, -15.0, 15.0),
        stack[anchors:] * s.unit,
        stack[:anchors] * s.unit,
        tuple(support),
        tuple(counts),
    )


def variants(study, **kw):
    bank = candidates(study, **kw)
    return {k: bank.output[:, :, i] for i, k in enumerate(NAMES)}
