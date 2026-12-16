"""One-pass, prefix-causal survival readout for the mixed tabular PFN.

All variants share the same patient representations, learned patient matching,
observed interval statistics and recurrent network. Only the interpretation of
the final residual and the supervised objective differ. This research module
is opt-in. It adds no weights to the production scalar checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import SparseTabularCausalPFN, TabularMemory
from oci.longitudinal.model import ArmScale
from .survival_curve import (
    ENDS,
    CurveInputs,
    CurvePrediction,
    curve_values,
    followup_support,
    interval_data,
)

MODES = ("scalar_rmst", "direct_multi_rmst", "curve_rmst_only", "curve_rmst_plus_nll")
CURVE_MODES = MODES[2:]


def _orientation(c: CurveInputs) -> tuple[bool, bool]:
    """Return a canonical coding and whether the first-bin samples tie exactly.

    Treatment counts usually suffice. Ties use unordered multisets of recorded
    baseline rows and follow-up capped at the first boundary. If even these
    coincide, the backbone inputs are identical up to row order. Share the
    paired states in that case. No later event or query affects orientation.
    """
    a = c.treatment.astype(bool)
    n1 = a.sum()
    if 2 * n1 != len(a):
        return bool(2 * n1 > len(a)), False
    table = np.column_stack(
        (
            np.nan_to_num(c.x),
            c.missing,
            np.minimum(c.days, ENDS[0]),
            c.event * (c.days <= ENDS[0]),
        )
    ).astype("<f4", copy=False)
    rows = (
        np.ascontiguousarray(table)
        .view(np.dtype((np.void, table.shape[1] * 4)))
        .ravel()
    )
    left, right = (np.sort(rows[a == arm]).tobytes() for arm in (False, True))
    return left > right, left == right


def observed_bins(treatment: Tensor, days: Tensor, event: Tensor) -> Tensor:
    """N x 2 x intervals x (at risk, years exposed, failures, interior censorings).

    An administrative survivor at a right endpoint contributes the full
    exposure but no dropout in that interval. Future risk sets contain only
    patients still observed. Events exactly on a boundary count to its left.
    """
    exposure, failure = interval_data(days, event)
    ends = exposure.new_tensor(ENDS)
    starts = F.pad(ends[:-1], (1, 0))
    interior = (event[:, None] == 0) & (days[:, None] > starts) & (days[:, None] < ends)
    per_person = torch.stack((exposure > 0, exposure / 365.0, failure, interior), -1)
    arms = torch.stack((1.0 - treatment, treatment), -1)
    return per_person[:, None] * arms[:, :, None, None]


def risk_sets(bins: Tensor, weights: Tensor) -> Tensor:
    """Scale each arm's local contributions to the effective *current* risk set.

    With W = sum(w R) and Q = sum(w² R), multiplication by W/Q gives at-risk
    mass W²/Q. Common rescaling of a patient's attention row has no effect.
    """
    n, a, k, _ = bins.shape
    weighted = (weights @ bins.reshape(n, -1)).reshape(-1, a, k, 4)
    square = (weights.square() @ bins[..., 0].reshape(n, -1)).reshape(-1, a, k)
    factor = weighted[..., 0] / square.clamp_min(1e-20)
    return weighted * factor[..., None]


def _evidence(stats: Tensor) -> tuple[Tensor, Tensor]:
    count, years, deaths, dropout = stats.unbind(-1)
    # The common offset is one event/year at zero exposure. The head sees
    # the denominators separately, including empty and thinly observed bins.
    rate = (deaths + 0.25) / (years + 0.25)
    return rate, torch.stack(
        (
            rate.log(),
            count.log1p(),
            years.log1p(),
            deaths.log1p(),
            dropout / count.clamp_min(1.0),
            (count > 0).float(),
        ),
        -1,
    )


class IntervalReadout(nn.Module):
    """Integrate native query-arm states and observed risk sets in time order."""

    def __init__(self, study_width: int, width: int = 64):
        super().__init__()
        self.similarity = nn.Sequential(
            nn.LayerNorm(study_width), nn.Linear(study_width, 8)
        )
        self.arm = nn.Sequential(nn.LayerNorm(study_width), nn.Linear(study_width, 16))
        # Both arms' local/global evidence, arm states, early RMSTs,
        # propensities, elapsed time and interval width.
        self.inputs = nn.Sequential(
            nn.Linear(2 * (6 * 2 + 16 + 2) + 2, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.sequence = nn.GRU(width, width, batch_first=True)
        self.residual = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        nn.init.normal_(self.residual[-1].weight, std=0.005)
        nn.init.zeros_(self.residual[-1].bias)

    def _weights(self, context: Tensor, query: Tensor) -> Tensor:
        # Shared projections of the PFN's gated covariate slots. Center
        # within context to remove column embeddings common to all patients.
        x = self.similarity(context.float()).flatten(1)
        q = self.similarity(query.float()).flatten(1)
        center = x.mean(0)
        # A unit floor avoids unstable gradients for constant covariates.
        x, q = (F.normalize(v - center, eps=1.0) for v in (x, q))
        return (4.0 * (q @ x.T)).exp()

    def forward(
        self,
        mem: TabularMemory,
        bins: Tensor,
        mu: Tensor,
        prop: Tensor,
        *,
        tied: bool,
        curve: bool,
    ) -> Tensor:
        weights = self._weights(mem.interval_context, mem.interval_query)
        local = risk_sets(bins, weights)
        global_ = bins.sum(0, keepdim=True)
        arm_rate, broad = _evidence(global_)
        _, nearby = _evidence(local)
        # A common reference curve removes the trivial task of learning
        # the population time scale. Local evidence enters the trainable path.
        n, _, k = local.shape[:3]
        state = self.arm(mem.interval_arms.float())
        prob = torch.stack((1.0 - prop, prop), dim=1)
        patient = torch.cat((state, mu[..., None], prob[..., None]), dim=-1)
        if tied:
            patient = patient.mean(1, keepdim=True).expand_as(patient)
        features = torch.cat(
            (
                broad.expand(n, -1, -1, -1),
                nearby,
                patient[:, :, None].expand(-1, -1, k, -1),
            ),
            dim=-1,
        )
        ends = mu.new_tensor(ENDS)
        widths = ends - F.pad(ends[:-1], (1, 0))
        clock = torch.stack((ends / 365.0, widths / 365.0), -1).expand(n, 2, -1, -1)
        seq = torch.cat((features, features.flip(1), clock), dim=-1).flatten(0, 1)
        hidden, _ = self.sequence(self.inputs(seq))
        delta = self.residual(hidden).reshape(n, 2, k)
        if curve:
            return arm_rate * delta.clamp(-8.0, 8.0).exp()
        anchor = curve_values(arm_rate)[1] / ends
        # An independent bounded fraction at each horizon. A positive
        # residual raises hazard in curve mode and shortens direct RMST.
        return ends * torch.sigmoid(torch.logit(anchor, eps=1e-6) - delta)


@dataclass
class NativeOutput:
    prediction: Tensor
    logits: Tensor
    propensity_logits: Tensor
    memory: TabularMemory
    scale: ArmScale
    reversed: bool


class NativeSurvivalPFN(nn.Module):
    """One native survival extension. Binary and continuous use the shared backbone."""

    def __init__(self, backbone: SparseTabularCausalPFN, mode: str):
        super().__init__()
        if mode not in MODES or not backbone.cfg.enable_rmst:
            raise ValueError("Expected a native mode and a mixed RMST backbone")
        self.backbone = backbone
        self.mode = mode
        self.head = IntervalReadout(backbone.cfg.study_width).to(
            next(backbone.parameters()).device
        )

    def forward(
        self, data: CurveInputs, role_hints=None, *, bootstrap_rows=None
    ) -> NativeOutput:
        c = data.checked()
        reverse, tied = _orientation(c)
        device = next(self.backbone.parameters()).device

        def put(v):
            return torch.as_tensor(v, device=device, dtype=torch.float32)

        t = put(1.0 - c.treatment if reverse else c.treatment)
        days, event = put(c.days), put(c.event)
        # Screening, query representations and propensity estimates may inform
        # even the first interval. They can therefore see only this prefix.
        first = ENDS[0]
        mem, scale = self.backbone.condition(
            put(c.x),
            t,
            days.clamp_max(first) / first,
            M_ctx=put(c.missing),
            event_ctx=event * (days <= first),
            outcome_type="rmst",
            role_hints=role_hints,
            bootstrap_rows=bootstrap_rows,
            interval_conditioning=True,
        )
        logits, prop = self.backbone.query(
            put(c.query), mem, scale, M_q=put(c.query_missing)
        )
        mu = self.backbone.risk_stats(logits, scale)[0]
        raw = self.head(
            mem,
            observed_bins(t, days, event),
            mu,
            prop.sigmoid(),
            tied=tied,
            curve=self.mode in CURVE_MODES,
        )
        return NativeOutput(
            raw.flip(1) if reverse else raw, logits, prop, mem, scale, reverse
        )

    def predict_means(self, data, role_hints=None):
        raw = self(data, role_hints).prediction
        return curve_values(raw) if self.mode in CURVE_MODES else (None, raw)

    @torch.inference_mode()
    def predict_curve(
        self, data, horizons=ENDS, *, bootstrap_rows=None, role_hints=None
    ):
        if self.mode not in CURVE_MODES:
            raise ValueError("Direct RMST models do not identify a survival curve")
        c = data.checked()
        rates = self(c, role_hints, bootstrap_rows=bootstrap_rows).prediction
        times = np.asarray(horizons, dtype=float)
        if not np.all(np.isfinite(times) & (times >= 0) & (times <= ENDS[-1])):
            raise ValueError("Landmarks fall outside the curve grid")
        t = rates.new_tensor(times)
        s, m = curve_values(rates, t)
        n, outside = followup_support(c, times)
        return CurvePrediction(
            t,
            s,
            m,
            torch.as_tensor(n, device=t.device),
            torch.as_tensor(outside, device=t.device),
        )
