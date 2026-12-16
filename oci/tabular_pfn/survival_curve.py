"""Experimental two-arm survival curves for the tabular PFN.

The time unit inside this module is the day. The network outputs positive
rates per year to keep their numerical scale near one. The context has only
observed follow-up. Neither the Cox nor the RMST imputation routines are used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model import SparseTabularCausalPFN

DAYS_PER_UNIT = {"days": 1.0, "weeks": 7.0, "months": 365.0 / 12.0, "years": 365.0}
# Each interval is open at the left and closed at the right. An absorbing
# event exactly at an edge belongs to the interval that ends there.
ENDS = (
    30,
    60,
    90,
    120,
    150,
    180,
    225,
    270,
    315,
    365,
    420,
    480,
    540,
    600,
    660,
    730,
    820,
    910,
    1000,
    1095,
    1185,
    1275,
    1365,
    1460,
    1550,
    1640,
    1730,
    1825,
)
LANDMARKS = (180, 365, 730, 1095, 1460, 1825)
LANDMARK_IDX = tuple(ENDS.index(day) for day in LANDMARKS)
PILOT_SCHEMA = "tabular_curve_pilot_v1"


def as_days(values, unit: str) -> np.ndarray:
    """Convert source units. Calendar dates should first be differenced in days."""
    if unit not in DAYS_PER_UNIT:
        raise ValueError(f"Unknown time unit {unit!r}. Choose from {tuple(DAYS_PER_UNIT)}")
    result = np.asarray(values, dtype=float) * DAYS_PER_UNIT[unit]
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("Times must be finite and nonnegative")
    return result


def interval_data(days: Tensor, event: Tensor) -> tuple[Tensor, Tensor]:
    """Observed days and event indicators by interval for any patient shape."""
    if days.shape != event.shape or days.numel() == 0:
        raise ValueError("Supply one time and one event flag per patient")
    if not torch.all(torch.isfinite(days) & (days > 0)):
        raise ValueError("Observed follow-up must be finite and positive")
    if not torch.all((event == 0) | (event == 1)):
        raise ValueError("Events must be coded 0 or 1")
    u = days.float().unsqueeze(-1)
    ends = u.new_tensor(ENDS)
    start = F.pad(ends[:-1], (1, 0))
    exposure = (torch.minimum(u, ends) - start).clamp_min(0)
    failure = ((u > start) & (u <= ends) & event.bool().unsqueeze(-1)).float()
    return exposure, failure


def observed_nll(rates: Tensor, treatment: Tensor, days: Tensor, event: Tensor) -> Tensor:
    """Negative log likelihood per patient on the factual arm, in days.

    The event-time likelihood conditions on the recorded baseline and arm.
    It presumes independent censoring given this information. Censor times
    need no likelihood contribution beyond the time at risk.
    """
    if rates.shape != (*days.shape, 2, len(ENDS)) or treatment.shape != days.shape:
        raise ValueError("Expected two rate curves and an assigned arm per patient")
    if not torch.all((treatment == 0) | (treatment == 1)):
        raise ValueError("Treatment must be coded 0 or 1")
    exposure, failure = interval_data(days, event)
    take = treatment.long()[..., None, None].expand(*days.shape, 1, len(ENDS))
    hazard = rates.float().gather(-2, take).squeeze(-2) / 365.0
    if not torch.all(torch.isfinite(hazard) & (hazard > 0)):
        raise ValueError("Rates must be finite and positive")
    return (hazard * exposure - failure * hazard.log()).sum(-1)


def _integral(z: Tensor) -> Tensor:
    # [1 - exp(-z)] / z. The series keeps the zero-rate limit differentiable.
    return torch.where(
        z < 1e-4, 1.0 - z / 2.0 + z.square() / 6.0, -torch.expm1(-z) / z.clamp_min(1e-8)
    )


def curve_values(rates: Tensor, days: Sequence[float] | Tensor = ENDS) -> tuple[Tensor, Tensor]:
    """Survival probability and restricted mean in days at arbitrary times.

    Rates have shape (..., arms, intervals). The returned tensors replace
    their final axis with the requested days, preserving the query order.
    """
    if rates.ndim < 1 or rates.shape[-1] != len(ENDS):
        raise ValueError(f"Expected {len(ENDS)} rates per curve")
    hazard = rates.float() / 365.0
    times = torch.as_tensor(days, device=hazard.device, dtype=hazard.dtype)
    if (
        times.ndim != 1
        or not len(times)
        or not torch.all(torch.isfinite(times) & (times >= 0) & (times <= ENDS[-1]))
    ):
        raise ValueError(f"Landmarks must lie between 0 and {ENDS[-1]} days")
    if not torch.all(torch.isfinite(hazard) & (hazard >= 0)):
        raise ValueError("Rates must be finite and nonnegative")
    ends = hazard.new_tensor(ENDS)
    start = F.pad(ends[:-1], (1, 0))
    width = ends - start
    inc = hazard * width
    survival = (-inc.cumsum(-1)).exp()
    prev = F.pad(survival[..., :-1], (1, 0), value=1.0)
    areas = (prev * width * _integral(inc)).cumsum(-1)
    if days is ENDS:
        return survival, areas
    i = torch.searchsorted(ends, times.contiguous())
    partial = times - start[i]
    z = hazard.index_select(-1, i) * partial
    level = prev.index_select(-1, i)
    area0 = F.pad(areas[..., :-1], (1, 0)).index_select(-1, i)
    return level * (-z).exp(), area0 + level * partial * _integral(z)


def curve_losses(
    rates: Tensor,
    treatment: Tensor,
    days: Tensor,
    event: Tensor,
    oracle_survival: Tensor,
    oracle_rmst: Tensor,
) -> dict[str, Tensor]:
    """Score fresh query patients only. Oracle data are synthetic training labels."""
    s, m = curve_values(rates)
    if s.shape != oracle_survival.shape or m.shape != oracle_rmst.shape:
        raise ValueError("Oracle curves must cover both arms and all interval ends")
    return {
        "observed": observed_nll(rates, treatment, days, event).mean(),
        "survival": F.mse_loss(s, oracle_survival),
        **mean_losses(m, oracle_rmst),
    }


def mean_losses(estimated: Tensor, truth: Tensor) -> dict[str, Tensor]:
    """RMST losses give equal weight to six prespecified clinical horizons."""
    idx = list(LANDMARK_IDX)
    error = (estimated[..., idx] - truth[..., idx]) / estimated.new_tensor(LANDMARKS)
    return {
        "arm_rmst": error.square().mean(),
        "benefit": (error[..., 1, :] - error[..., 0, :]).square().mean(),
    }


@dataclass
class CurveInputs:
    """Only observed data. There are no query treatments or outcomes here."""

    x: np.ndarray
    treatment: np.ndarray
    days: np.ndarray
    event: np.ndarray
    query: np.ndarray
    missing: np.ndarray | None = None
    query_missing: np.ndarray | None = None

    def checked(self) -> CurveInputs:
        x, q = (np.asarray(v, np.float32) for v in (self.x, self.query))
        if (
            x.ndim != 2
            or q.ndim != 2
            or x.shape[1] != q.shape[1]
            or not min(*x.shape, len(q))
            or np.isinf(x).any()
            or np.isinf(q).any()
        ):
            raise ValueError("Expected compatible nonempty context and query feature matrices")
        a, t, d = (np.asarray(v, float) for v in (self.treatment, self.days, self.event))
        if any(v.shape != (len(x),) for v in (a, t, d)):
            raise ValueError("Expected aligned one-dimensional context labels")
        if not np.isin(a, (0.0, 1.0)).all() or len(np.unique(a)) != 2:
            raise ValueError("Both binary treatment arms must be present")

        def mask(v, m):
            if m is None:
                return np.isnan(v).astype(np.float32)
            m = np.asarray(m)
            if m.shape != v.shape or not np.isin(m, (0, 1)).all():
                raise ValueError("Invalid covariate missingness mask")
            return np.where(np.isnan(v), 1.0, m).astype(np.float32)

        if not np.isin(d, (0.0, 1.0)).all() or not np.isfinite(t).all() or (t <= 0).any():
            raise ValueError("Supply positive times and binary event indicators")
        d = np.where(t <= ENDS[-1], d, 0.0)
        m, mq = mask(x, self.missing), mask(q, self.query_missing)
        return CurveInputs(
            np.where(m > 0, np.nan, x),
            a.astype(np.float32),
            np.minimum(t, ENDS[-1]).astype(np.float32),
            d.astype(np.float32),
            np.where(mq > 0, np.nan, q),
            m,
            mq,
        )


def _standardize(x, q):
    ok = np.isfinite(x)
    den = ok.sum(0).clip(1)
    center = np.where(ok, x, 0.0).sum(0, dtype=np.float64) / den
    z = np.where(ok, x - center, 0.0)
    sd = np.sqrt((z * z).sum(0) / den)
    inv = np.where(sd < 1e-7, 0.0, 1.0 / np.maximum(sd, 1e-7))
    return (z * inv).clip(-5.0, 5.0), (np.where(np.isfinite(q), q - center, 0.0) * inv).clip(
        -5.0, 5.0
    )


def _basis(c: CurveInputs, residual: np.ndarray):
    """Context-only screening. Sorting uses observed risk and assignment scores."""
    v, w = _standardize(c.x, c.query)
    m, mq = _standardize(c.missing.astype(float), c.query_missing.astype(float))
    z2, z2q = _standardize(v**2, w**2)
    x, q = np.column_stack((v, m, z2)), np.column_stack((w, mq, z2q))
    arm = c.treatment.astype(float) - c.treatment.mean(dtype=float)
    t = np.column_stack(
        (arm, residual.sum(1), residual, arm[:, None] * residual, arm * residual.sum(1))
    )
    scale = np.linalg.norm(t, axis=0).clip(0.1)
    score = (np.abs(x.T @ t) / scale).max(1)
    idx = np.argsort(-score, kind="stable")[:32]
    return x[:, idx], q[:, idx]


def _summaries(weights, exposure, failure, exits, widths):
    """Aggregate events and person-time for each query's observed risk set."""
    weights = weights / weights.mean(axis=1, keepdims=True).clip(1e-12)
    n = weights.shape[1]
    days = weights @ exposure
    events = weights @ failure
    active = weights @ (exposure > 0)
    censors = weights @ exits
    effective_n = active**2 / ((weights**2) @ (exposure > 0)).clip(1e-8)
    # Finite low-count rate feature. Zero exposure is separately identifiable.
    overall = (events.sum(1, keepdims=True) + 1.0) / (days.sum(1, keepdims=True) / 365.0 + 1.0)
    rate = (events + 1.0) / (days / 365.0 + 1.0 / overall)
    return np.stack(
        (
            np.log1p(effective_n) / 6.0,
            active / n,
            days / (n * widths),
            np.log1p(events) / 4.0,
            censors / active.clip(1.0),
            np.log(rate).clip(-6.0, 6.0) / 3.0,
            np.broadcast_to(np.log(overall).clip(-6.0, 6.0) / 3.0, days.shape),
        ),
        axis=-1,
    )


def _arm_features(x, q, days, events, exits, widths):
    """Marginal and query-local risk sets plus interval-specific ridge scores."""
    k = min(5, x.shape[1])
    distances = ((q[:, None, :k] - x[None, :, :k]) ** 2).sum(-1)
    logw = -2.0 * distances / math.sqrt(k)
    weights = np.exp(logw - logw.max(axis=1, keepdims=True))
    local = _summaries(weights, days, events, exits, widths)
    overall = _summaries(np.ones((1, len(x))), days, events, exits, widths)
    # One set of slopes per interval, with two regularization strengths.
    z = x - x.mean(0)
    zq = q - x.mean(0)
    gram = z.T @ z
    score = events - days * ((events.sum(0) + 0.5) / (days.sum(0) + 365.0 * 0.5))
    cross = z.T @ score
    components = [np.broadcast_to(overall, local.shape), local]
    for penalty in (4.0, 64.0):
        fitted = zq @ np.linalg.solve(gram + penalty * np.eye(len(gram)), cross)
        components.append(
            np.stack((fitted * 5.0, np.cumsum(fitted, axis=1)), axis=-1).clip(-5.0, 5.0)
        )
    return np.concatenate(components, axis=-1)


@torch.no_grad()
def _shared_features(model: SparseTabularCausalPFN, c: CurveInputs, residual):
    """Use the frozen mixed PFN's continuous channel for observed event residuals.

    The residual is observed failures minus the pooled rate times observed
    exposure, summed over bins. It is not a completed time or an RMST target.
    Average both treatment codings so an arbitrary arm label cannot determine
    which direction of the contrast is preferred.
    """
    device = next(model.parameters()).device

    def put(v):
        return torch.as_tensor(v, device=device, dtype=torch.float32)

    signal = residual.sum(1)
    if np.std(signal) < 1e-6:
        features = np.zeros((len(c.query), 2, 3), dtype=np.float32)
        features[:, :, 2] = [1.0 - c.treatment.mean(), c.treatment.mean()]
        return features
    x, m, q, mq, y, t = map(put, (c.x, c.missing, c.query, c.query_missing, signal, c.treatment))
    result = []
    for reverse in (False, True):
        logits, propensity, scale, memory = model(
            x, 1.0 - t if reverse else t, y, q, M_ctx=m, M_q=mq, outcome_type="continuous"
        )
        mu, sd = model.risk_stats(logits, scale)
        prop = propensity.float().sigmoid()
        row = torch.stack((mu, sd, torch.stack((1.0 - prop, prop), dim=1)), dim=-1)
        result.append(row.flip(1) if reverse else row)
        del memory, logits, scale
    return torch.stack(result).mean(0).cpu().numpy()


# 3 temporal channels, 18 risk-set channels and 3 frozen PFN channels.
N_INPUTS = 24


def encode_study(model: SparseTabularCausalPFN, data: CurveInputs) -> np.ndarray:
    """Return (queries, arms, intervals, features). All fitting is context-only."""
    if model.training:
        raise ValueError("The shared PFN must be in evaluation mode")
    c = data.checked()
    exposure, failure = interval_data(torch.as_tensor(c.days), torch.as_tensor(c.event))
    e = exposure.numpy().astype(float)
    d = failure.numpy().astype(float)
    exits = ((c.days[:, None] <= np.asarray(ENDS)) & (e > 0) & (c.event[:, None] == 0)).astype(
        float
    )
    residual = d - e * (d.sum(0) / e.sum(0).clip(1e-8))
    x, q = _basis(c, residual)
    widths = np.diff((0, *ENDS))
    tim = np.stack(
        (np.asarray(ENDS) / 365.0, np.log(np.asarray(ENDS) / 365.0), widths / 90.0), axis=-1
    )
    arm = []
    for a in (0, 1):
        use = c.treatment == a
        arm.append(_arm_features(x[use], q, e[use], d[use], exits[use], widths))
    enc = np.stack(arm, axis=1)
    shared = _shared_features(model, c, residual)
    shape = (*enc.shape[:-1], 3)
    result = np.concatenate(
        (np.broadcast_to(tim, shape), enc, np.broadcast_to(shared[:, :, None, :], shape)), axis=-1
    ).astype(np.float32)
    if not np.isfinite(result).all() or result.shape != (len(q), 2, len(ENDS), N_INPUTS):
        raise FloatingPointError("Invalid encoded survival study")
    return result


class CurveHead(nn.Module):
    """A shared time-dependent prediction head with an arm-exchange symmetry.

    Information moves across intervals by attention. Inputs all refer to the
    context cohort as of the data cutoff. No query follow-up enters the head.
    Direct mode is the matched RMST-only comparator with the same architecture.
    """

    def __init__(self, *, direct: bool = False, width: int = 48):
        super().__init__()
        self.direct = direct
        self.width = width
        self.project = nn.Sequential(nn.Linear(2 * N_INPUTS, width), nn.LayerNorm(width), nn.SiLU())
        self.temporal = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0.0, batch_first=True, activation="gelu", norm_first=True
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
        )
        self.register_buffer("horizons", torch.tensor(ENDS, dtype=torch.float32))

    def forward(self, features: Tensor) -> Tensor:
        if features.shape[-3:] != (2, len(ENDS), N_INPUTS):
            raise ValueError("Expected two arms of interval features")
        pair = torch.cat((features, features.flip(-3)), dim=-1)
        flat = pair.reshape(-1, len(ENDS), 2 * N_INPUTS)
        z = self.readout(self.temporal(self.project(flat))).float().reshape(features.shape[:-1])
        if self.direct:
            return self.horizons * torch.sigmoid(z)
        # Log rate per year. Each interval has its own value, with no PH tie.
        return z.clamp(-10.0, 6.0).exp()


@dataclass
class CurvePrediction:
    days: Tensor
    survival: Tensor
    restricted_mean: Tensor
    at_risk: Tensor
    extrapolated: Tensor

    @property
    def survival_difference(self):
        return self.survival[:, 1] - self.survival[:, 0]

    @property
    def days_gained(self):
        return self.restricted_mean[:, 1] - self.restricted_mean[:, 0]


def followup_support(c: CurveInputs, horizons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Arm-wide counts and a conservative flag beyond any observed follow-up.

    A learned curve can extrapolate even if the last observed time is an
    event. Nonempty risk sets do not guarantee support for a patient's X.
    """
    # Checked records store days in float32, as does the curve head. A
    # float64 landmark at exactly one month (365/12 days) can otherwise be
    # a fraction of a second later than the same recorded follow-up.
    if c.days.dtype == np.float32:
        horizons = np.asarray(horizons, dtype=np.float32)
    counts, flags = [], []
    for a in (0, 1):
        select = c.treatment == a
        u = c.days[select]
        n = (u[:, None] >= horizons[None, :]).sum(0)
        counts.append(n)
        flags.append(n == 0)
    return np.stack(counts), np.stack(flags)


class CurvePilotPFN(nn.Module):
    """One frozen tabular PFN with an experimental survival-specific path.

    Binary and continuous calls return the original PFN tuple. For curves,
    use predict_curve or outcome_type="curve" and supply times in days.
    """

    def __init__(self, backbone: SparseTabularCausalPFN, head: CurveHead):
        super().__init__()
        if head.direct or not backbone.cfg.enable_multi_outcome:
            raise ValueError("Expected a mixed PFN and a rate head")
        self.backbone = backbone.eval()
        self.head = head.eval()

    @torch.inference_mode()
    def predict_curve(self, data: CurveInputs, horizons: Sequence[float] = ENDS) -> CurvePrediction:
        c = data.checked()
        times = np.asarray(horizons, dtype=float)
        if (
            times.ndim != 1
            or not len(times)
            or not np.isfinite(times).all()
            or ((times < 0) | (times > ENDS[-1])).any()
        ):
            raise ValueError(f"Expected landmarks in [0, {ENDS[-1]}] days")
        features = torch.from_numpy(encode_study(self.backbone, c)).to(self.head.horizons.device)
        rates = self.head(features)
        t = rates.new_tensor(times)
        s, m = curve_values(rates, t)
        n, outside = followup_support(c, times)
        return CurvePrediction(
            t, s, m, torch.as_tensor(n, device=t.device), torch.as_tensor(outside, device=t.device)
        )

    def forward(
        self,
        X_ctx,
        t_ctx,
        y_ctx,
        X_q,
        *,
        outcome_type,
        M_ctx=None,
        M_q=None,
        event_ctx=None,
        horizons=None,
        role_hints=None,
    ):
        if outcome_type in ("binary", "continuous"):
            if horizons is not None:
                raise ValueError("Horizons require curve prediction")
            return self.backbone(
                X_ctx,
                t_ctx,
                y_ctx,
                X_q,
                outcome_type=outcome_type,
                M_ctx=M_ctx,
                M_q=M_q,
                event_ctx=event_ctx,
                role_hints=role_hints,
            )
        if outcome_type != "curve" or event_ctx is None:
            raise ValueError("Use binary, continuous, or curve with event indicators")
        if role_hints is not None:
            raise ValueError("Curve pilot does not use variable-role hints")

        def array(v):
            return v.detach().cpu().numpy() if isinstance(v, Tensor) else v

        data = CurveInputs(*map(array, (X_ctx, t_ctx, y_ctx, event_ctx, X_q, M_ctx, M_q)))
        return self.predict_curve(data, ENDS if horizons is None else horizons)
