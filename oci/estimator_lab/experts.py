"""Factual study in, two-arm predictions and observable study diagnostics out."""

from dataclasses import dataclass, replace

import numpy as np

from .candidates import make_library
from .joint import Options, mean_prediction
from .orthogonal import predict as residual_predict
from .projections import folds, grow
from .pseudo import working_response
from .pursuit import moments as pursue
from .study import ENDPOINTS

NAMES = (
    "pooled",
    "unadjusted",
    "common",
    "varying",
    "weak_penalty",
    "conservative",
    "response_link",
    "projected",
    "orthogonal",
)


@dataclass(frozen=True)
class Predictions:
    features: np.ndarray
    output: np.ndarray
    anchors: np.ndarray
    support: tuple
    scanned: tuple

    def design(self):
        """Four channels. Arm midpoint, effect and both within-study changes."""
        midpoint = self.output.mean(axis=1)
        contrast = self.output[:, 1] - self.output[:, 0]
        avg = self.anchors.mean(axis=0)
        m = avg.mean(axis=0)
        delta = avg[1] - avg[0]
        return np.stack(
            [
                np.broadcast_to(m, midpoint.shape),
                midpoint - m,
                np.broadcast_to(delta, midpoint.shape),
                contrast - delta,
            ],
            axis=1,
        )


def project_library(lib, s):
    if not lib.block.shape[1]:
        return lib
    b = lib.block
    if lib.native.shape[1] <= 12:
        b = np.column_stack([lib.native, b])
    z = folds(s, b, mapping=pursue)
    return grow(lib, s, z)


def diagnostics(s, lib, y, r, u, anchors):
    n = s.n
    group = s.a
    rate = group.mean()
    ng = min(rate, 1.0 - rate)
    measured = s.outcome != "continuous"
    by = [y[group == a] for a in (0, 1)]
    level = np.array([m.mean() for m in by])
    sd = np.array([m.std() for m in by])
    ref = max(1.0e-6, y.std())
    norm = max(0.07 if measured else 1.0e-7, ref)
    missing = np.isnan(s.x)
    scores = [int(s.outcome == k) for k in ENDPOINTS]
    scores.extend(
        [
            np.log(n),
            np.log(s.x.shape[1]),
            np.log1p(s.embedded),
            ng,
            np.log(n * ng),
            min(y.mean(), 1.0 - y.mean()) if measured else 0.0,
            ref if measured else 1.0,
            abs(level[1] - level[0]) / norm,
            sd.min() / norm,
            sd.max() / norm,
            missing.mean(),
            np.mean(missing.any(axis=0)),
            np.mean(s.event) if s.event is not None else 1.0,
            1.0 - (r @ r) / max(1.0e-9, n * rate * (1.0 - rate)),
            1.0 - (u @ u) / (n * norm**2),
            np.mean(abs(group - r - 0.5)),
            min(abs(r).mean(), 0.5),
            np.mean(np.abs(u) > 2.0 * norm),
            np.mean(np.abs(u) > 3.0 * norm),
        ]
    )
    # Exercise exactly the same computations if treatment labels are swapped.
    signals = np.column_stack([group - rate, y - y.mean(), r * u])
    signals /= np.maximum(1.0e-9, np.linalg.norm(signals, axis=0))
    assoc = abs(lib.terms[:n].T @ signals)
    for d in (0, 1, 2, 3):
        vals = assoc[lib.degree == d]
        scores.extend(np.log1p(vals.max(0, initial=0.0)))
    # No query row, response or target participates in these statistics.
    average = anchors.mean(axis=0)
    m = anchors.mean(axis=1)
    t = anchors[:, 1] - anchors[:, 0]
    a, b = average
    scores.extend(np.abs(a - b) / norm)
    scores.extend(np.abs(0.5 * (a + b) - y.mean()) / norm)
    scores.extend(m.std(0) / norm)
    scores.extend(t.std(0) / norm)
    scores.extend(np.abs((b - a) - (level[1] - level[0])) / norm)
    z = np.asarray(scores)
    if not np.isfinite(z).all():
        raise ValueError("invalid diagnostics")
    return np.clip(z, -15.0, 15.0)


def predict_all(study, *, triples=84):
    # Anchor levels are computed only on fixed context covariates. Predictions
    # for a single patient do not depend on the other query patients.
    anchors = min(study.n, 384)
    idx = np.linspace(0, study.n - 1, anchors, dtype=int)
    s = replace(study, query=np.vstack([study.x[idx], study.query]))
    y, support = working_response(s)
    lib = make_library(s, y, triples=triples)
    ybar = np.array([y[s.a == a].mean() for a in [0, 1]])
    linear = s.outcome == "continuous"
    binary = s.outcome == "binary"
    models = [np.full((len(s.query), 2), y.mean()), np.tile(ybar, (len(s.query), 1))]
    specs = [
        Options(nonlinear=binary, effect_odds=0.0, prior_precision=30.0, sweeps=3),
        Options(sweeps=3),
        Options(effect_odds=1.0, effect_scale=1.0, prior_precision=1.0, sweeps=3),
        Options(
            nonlinear=binary,
            effect_odds=0.04,
            effect_scale=0.70,
            prior_precision=54.0,
            temper=1.12,
            sweeps=4,
        ),
        Options(
            nonlinear=not linear,
            effect_odds=0.85,
            effect_scale=1.0,
            prior_precision=12.0,
            sweeps=4,
            effects=10,
        ),
    ]
    for cfg in specs:
        models.append(mean_prediction(lib, s.a, y, cfg))
    extra = project_library(lib, s)
    if extra is lib:
        models.append(models[3])
    else:
        models.append(mean_prediction(extra, s.a, y, Options(prior_precision=15.0)))
    orth, r, u = residual_predict(s, lib)
    models.append(orth)
    stack = np.stack(models, axis=-1)
    if stack.shape[-1] != len(NAMES) or not np.isfinite(stack).all():
        raise ValueError("invalid predictions")
    if linear:
        center = y.mean()
        radius = 7.0 * y.std()
        stack = np.clip(stack, center - radius, center + radius)
    else:
        stack = stack.clip(0.0, 1.0)
    anchor = stack[:anchors]
    features = diagnostics(s, extra, y, r, u, anchor)
    return Predictions(
        features, stack[anchors:] * s.unit, anchor * s.unit, tuple(support), lib.scanned
    )
