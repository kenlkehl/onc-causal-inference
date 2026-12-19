"""Outcome-labeled context moments and an independent randomized training loss.

The network only receives context moments. Targets are stored separately.
Neither candidate choice nor prediction depends on another query patient.
"""

from dataclasses import dataclass

import numpy as np
import torch

from oci.estimator_lab.basis import basis
from oci.estimator_lab.censor import conditional
from oci.estimator_lab.study import ENDPOINTS

from .search import DEFAULT, library


class Unsupported(ValueError):
    """Not enough follow-up to estimate the requested restricted mean."""


@dataclass
class Evidence:
    context: dict
    query: torch.Tensor
    location: float
    scale: float
    unit: float
    bounded: bool

    def apply(self, intercept, slopes):
        if slopes.shape != (2, self.query.shape[1]) or intercept.shape != (2,):
            raise ValueError("expected two arms in library coordinates")
        values = (self.query @ slopes.T + intercept) * self.scale + self.location
        return (values.clip(0, 1) if self.bounded else values) * self.unit


@torch.no_grad()
def moments(x, a, y, tags):
    arm = torch.stack([1 - a, a])
    n = arm.sum(1)
    weight = arm / n[:, None]
    level = weight @ y
    response = y - arm.T @ level
    variance = weight @ response.square()
    mean = weight @ x
    z = x - arm.T @ mean
    g = torch.stack([(z.T * w) @ z for w in weight])
    moment = (weight * response) @ z
    energy = (weight * response.square()) @ z.square()
    return {
        "n": n,
        "level": level,
        "variance": variance,
        "mean": mean,
        "gram": g,
        "rhs": moment,
        "robust": energy,
        "fourth": x.pow(4).mean(0),
        "tags": tags,
    }


@torch.no_grad()
def prepare(study, *, budget=DEFAULT, device="cpu", refine=False):
    if min(study.a.sum(), len(study.a) - study.a.sum()) < 5:
        raise Unsupported("need at least five factual observations per arm")
    bounded = study.outcome != "continuous"
    if study.outcome == "rmst":
        adj = conditional(study)
        if not all(adj.support):
            raise Unsupported("horizon lacks support")
        y = adj.signal
        follow = [adj.low_followup, np.log(adj.max_weight)]
    else:
        y = study.y
        follow = [0.0, 0.0]
    c = float(y.mean())
    s = float(max(y.std(), 0.05 if bounded else 1.0e-8))
    n = study.n
    b = basis(study, iterations=24 if study.embedded else 0)
    raw = np.column_stack([b.raw, b.sources])

    def tensor(data):
        return torch.tensor(data, device=device, dtype=torch.float32)

    a = tensor(study.a)
    response = tensor((y - c) / s)
    full, meta = library(tensor(raw), tensor(b.missing), a, response, budget, refine=refine)
    ctx = moments(full[:n], a, response, meta)
    # The raw outcome level and units should not encode prior information
    # about a continuous response. Endpoints with a known range can use it.
    ctx["study"] = tensor(
        [
            *(float(study.outcome == k) for k in ENDPOINTS),
            c if bounded else 0.0,
            s if bounded else 1.0,
            np.log1p(raw.shape[1]),
            *follow,
        ]
    )
    return Evidence(ctx, full[n:], c, s, study.unit, bounded)


@torch.no_grad()
def randomized(evidence, assigned, response):
    """Compress factual randomized observations to a quadratic loss.

    Each conditional mean appears in expectation over the randomized
    observation. The unit for this loss is one context response SD.
    """
    x = evidence.query
    a = torch.tensor(assigned, device=x.device, dtype=x.dtype)
    y = torch.tensor(response, device=x.device, dtype=x.dtype)
    if (
        a.shape != (len(x),)
        or y.shape != a.shape
        or not ((a == 0) | (a == 1)).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("need a factual outcome and a fair assignment for every training query")
    y = (y / evidence.unit - evidence.location) / evidence.scale
    b = evidence.context["level"]
    r = y - b[a.long()]
    work = torch.stack([b.mean() + r, (b[1] - b[0]) + 2 * (2 * a - 1) * r])
    return {
        "mean": x.mean(0),
        "gram": x.T @ x / len(x),
        "moment": work @ x / len(x),
        "average": work.mean(1),
    }


def risk(intercept, slopes, labels):
    """Return patient and population risks, up to constants independent of the fit.

    Columns are midpoint, contrast, average midpoint, average contrast.
    Inputs are B x 2 intercepts and B x 2 x terms arm slopes.
    """
    b = torch.stack((intercept.mean(1), intercept[:, 1] - intercept[:, 0]), dim=1)
    w = torch.stack((slopes.mean(1), slopes[:, 1] - slopes[:, 0]), dim=1)
    h = (w * labels["mean"][:, None]).sum(-1)
    mean = b + h
    patient = b * (b + 2 * h - 2 * labels["average"])
    patient = patient + ((w @ labels["gram"] - 2 * labels["moment"]) * w).sum(-1)
    average = mean * (mean - 2 * labels["average"])
    return torch.cat([patient, average], dim=1)
