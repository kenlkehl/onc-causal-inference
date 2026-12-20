"""Learn small adjustments to how the study model combines estimators.

Prediction takes only the base model, its expert forecasts and observed
study information. No estimated quantity pools across query patients.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn

from oci.estimator_lab import adaptive, network

METHODS = len(adaptive.NAMES)
DESCRIPTORS = 120
CONTEXT = DESCRIPTORS + METHODS * 4
CONFIGS = ("study", "individual")
LIMIT = 1.25


@dataclass(frozen=True)
class Encoded:
    stats: np.ndarray
    # Midpoint and contrast deviations of each method about its anchors.
    dev: np.ndarray
    # Two arms of the baseline predictor, centered and normalized.
    base: np.ndarray
    bounded: bool
    center: float
    unit: float

    def arrays(self):
        return {
            "stats": self.stats,
            "dev": self.dev,
            "base": self.base,
            "bounded": self.bounded,
        }


def encode(study, bank, model):
    if (
        tuple(model["names"]) != adaptive.NAMES
        or bank.features.shape != (DESCRIPTORS,)
        or not all(bank.support)
        or bank.output.shape != (len(study.query), 2, METHODS)
    ):
        raise ValueError("expected a complete supported study and a compatible model")
    weights = network.channel_weights(bank.features, model)
    ref = network.combine(study, bank, weights)
    bounded = study.outcome != "continuous"
    center = 0.5 * study.unit if bounded else float(study.y.mean())
    unit = 0.4 * study.unit if bounded else max(1.0e-5, float(study.y.std()))
    # Use the frozen reference model's context-only scaling. Coefficients
    # controlling each of the four channels are also known at inference.
    z = (bank.features - model["center"]) / np.maximum(1.0e-4, model["sd"])
    stats = np.r_[np.clip(z, -4.0, 4.0), weights.ravel()]
    dev = bank.design()[:, (1, 3), :] / unit
    base = (ref - center) / unit
    if not all(np.isfinite(x).all() for x in (dev, base, stats)):
        raise ValueError("nonfinite study information")
    return Encoded(stats, dev, base, bounded, center, unit)


class Update(nn.Module):
    """Use identical predictors with or without patient-dependent mixing.

    Inputs have a leading dimension of studies, then patients (except for
    study summaries and bounds). Swapping the arms negates only contrast
    deviations. The weights, which use magnitudes, are left unchanged.
    """

    def __init__(self, kind, hidden=48):
        super().__init__()
        if kind not in CONFIGS or hidden < 2:
            raise ValueError("invalid adjustment")
        self.kind = kind
        self.hidden = hidden
        self.study = nn.Sequential(
            nn.Linear(CONTEXT, hidden), nn.Tanh(), nn.Dropout(0.1)
        )
        if kind == "individual":
            self.local = nn.Linear(4 * METHODS + 4, hidden, bias=False)
        self.combine = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
        self.output = nn.Linear(hidden, 2 * METHODS)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, stats, dev, base, bounded):
        b, n = base.shape[:2]
        if (
            stats.shape != (b, CONTEXT)
            or dev.shape != (b, n, 2, METHODS)
            or base.shape != (b, n, 2)
            or bounded.shape != (b,)
        ):
            raise ValueError("incompatible study and candidate dimensions")
        weights = stats[:, DESCRIPTORS:].reshape(b, 4, METHODS)[:, 1::2]
        average = (dev * weights[:, None]).sum(-1)
        relative = dev - average[..., None]
        z = self.study(stats)[:, None, :]
        if self.kind == "individual":
            location = torch.stack((base.mean(-1), base[..., 1] - base[..., 0]), dim=-1)
            inputs = torch.cat(
                (dev.flatten(2), relative.flatten(2), average, location), dim=-1
            )
            local = torch.asinh(4.0 * inputs.abs())
            z = z + torch.tanh(self.local(local))
        coefficients = torch.tanh(self.output(self.combine(z))).reshape(
            b, -1, 2, METHODS
        )
        shift = (coefficients * relative).sum(-1) / sqrt(METHODS)
        mid, contrast = (0.35 * torch.tanh(shift / 0.35)).unbind(-1)
        proposal = base + torch.stack(
            (mid - 0.5 * contrast, mid + 0.5 * contrast), dim=-1
        )
        return torch.where(
            bounded[:, None, None], proposal.clamp(-LIMIT, LIMIT), proposal
        )


def one_observation(encoding, assigned, response):
    """Residual of one assigned arm in the independent randomized sample."""
    a = np.asarray(assigned)
    y = np.asarray(response, float)
    n = len(encoding.base)
    if (
        a.shape != (n,)
        or not np.isin(a, [0, 1]).all()
        or y.shape != (n,)
        or not np.isfinite(y).all()
    ):
        raise ValueError("one observation per calibration patient required")
    y = (y - encoding.center) / encoding.unit
    if encoding.bounded and np.max(np.abs(y)) > LIMIT + 1e-6:
        raise ValueError("outcome outside declared support")
    return y - encoding.base[np.arange(n), a.astype(int)]


def excess(out, base, a, residual):
    """Unbiased excess loss in a separate fair randomized patient sample.

    For each channel report the individual and study-average errors relative
    to the starting estimate. All four may legitimately be negative.
    """
    if (
        out.shape != base.shape
        or out.ndim != 3
        or out.shape[2] != 2
        or a.shape != out.shape[:2]
        or residual.shape != a.shape
    ):
        raise ValueError("inconsistent randomized sample")
    change = out - base
    p = torch.stack((change.mean(-1), change[..., 1] - change[..., 0]), dim=-1)
    r = torch.stack((residual, 2.0 * (2.0 * a.float() - 1.0) * residual), dim=-1)
    features = p * (p - 2 * r)
    mean = p.mean(1)
    levels = mean * (mean - 2.0 * r.mean(1))
    return torch.cat((features.mean(1), levels), dim=-1)


def tensor(data, device):
    return {
        k: torch.as_tensor(
            v, dtype=torch.bool if k == "bounded" else torch.float32, device=device
        )
        for k, v in data.items()
    }


@torch.no_grad()
def predict(z, estimators, *, device="cpu"):
    if not estimators or any(m.training for m in estimators):
        raise ValueError("frozen adjustments required")
    x = tensor({k: np.asarray(v)[None] for k, v in z.arrays().items()}, device)
    forecasts = [m(**x)[0].double().cpu().numpy() for m in estimators]
    arr = z.center + z.unit * np.mean(forecasts, axis=0)
    if z.bounded:
        arr = arr.clip(0.0, 2 * z.center)
    return arr
