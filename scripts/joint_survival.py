"""Joint tabular experiment. Both survival heads backpropagate through the PFN.

Each model gets the same studies. Binary and continuous episodes use the
production loss. A scalar survival prediction uses the anchor horizon.
The two temporal heads additionally use the other five oracle landmarks.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from causal_programs import rmst
from oci.tabular_pfn import training as tr
from oci.tabular_pfn.outcomes import sample_training_role_hints
from oci.tabular_pfn.survival_curve import (
    ENDS,
    CurveInputs,
    _arm_features,
    _basis,
    curve_values,
    interval_data,
)
from scripts.pilot_survival_curves import objective
from scripts.survival_curve_data import _library_source, oracle_curves

ARMS = ("scalar", "direct", "curve")
BATCH = 12
QUERY = 128


def linked_inputs(data):
    """The pilot's 21 fixed channels and its observed residual, all on CPU.

    Compute the three PFN channels inside the graph at the current weights.
    This function cannot access the simulated interventional labels.
    """
    c = data.checked()
    exposure, failure = interval_data(
        torch.from_numpy(c.days), torch.from_numpy(c.event)
    )
    e, d = exposure.numpy().astype(float), failure.numpy().astype(float)
    ends = np.array(ENDS)
    exits = ((c.days[:, None] <= ends) & (e > 0) & (c.event[:, None] == 0)).astype(
        float
    )
    residual = d - e * (d.sum(0) / e.sum(0).clip(1e-8))
    x, q = _basis(c, residual)
    widths = np.diff((0, *ENDS))
    tim = np.stack((ends / 365.0, np.log(ends / 365.0), widths / 90.0), axis=-1)
    sets = []
    for a in (0, 1):
        use = c.treatment == a
        sets.append(_arm_features(x[use], q, e[use], d[use], exits[use], widths))
    static = np.stack(sets, axis=1)
    calendar = np.broadcast_to(tim, (*static.shape[:-1], 3))
    return (
        c,
        np.concatenate([calendar, static], axis=-1).astype(np.float32),
        residual.sum(1),
    )


def shared_channels(backbone, c, signal, role_hints=None):
    device = next(backbone.parameters()).device
    if np.std(signal) < 1e-6:
        p = float(c.treatment.mean())
        prior = torch.tensor([[0.0, 0.0, 1.0 - p], [0.0, 0.0, p]], device=device)
        return prior.expand(len(c.query), 2, 3)

    def put(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    x, m, q, mq, y, t = map(
        put, (c.x, c.missing, c.query, c.query_missing, signal, c.treatment)
    )

    def forward(arms):
        logits, propensity, scale, _ = backbone(
            x,
            arms,
            y,
            q,
            M_ctx=m,
            M_q=mq,
            outcome_type="continuous",
            role_hints=role_hints,
        )
        # Keep the sqrt derivative finite for a collapsed histogram.
        p = logits.float().softmax(-1)
        values = scale.bin_values(backbone.centers).float()
        mu = (p * values).sum(-1)
        var = (p * (values - mu[..., None]).square()).sum(-1)
        sd = var.clamp_min(1e-16).sqrt()
        prop = propensity.float().sigmoid()
        return torch.stack((mu, sd, torch.stack((1.0 - prop, prop), dim=1)), dim=-1)

    rows = []
    for reverse in (False, True):
        arms = 1.0 - t if reverse else t
        if torch.is_grad_enabled() and len(arms) > 1400:
            # Each orientation retains a full PFN graph. Recompute each one
            # in backward on longer studies to bound peak activation memory.
            row = checkpoint(forward, arms, use_reentrant=False)
        else:
            row = forward(arms)
        rows.append(row.flip(1) if reverse else row)
    return torch.stack(rows).mean(0)


def linked_features(backbone, inputs, role_hints=None):
    c, static, signal = inputs
    shared = shared_channels(backbone, c, signal, role_hints)
    fixed = torch.from_numpy(static).to(shared.device)
    return torch.cat((fixed, shared[:, :, None, :].expand(-1, -1, len(ENDS), -1)), -1)


def schedule(step, seed, max_context=3200):
    """An independent train stream, six binary, three continuous and three survival."""
    if not (1 <= step <= 5000 and 0 <= seed < 100 and 160 <= max_context <= 20000):
        raise ValueError("Invalid study, replicate or context limit")
    rng = np.random.default_rng([23721, seed, step])
    order = rng.permutation(["binary"] * 6 + ["continuous"] * 3 + ["rmst"] * 3)
    tasks = []
    for j, kind in enumerate(order):
        ix = (step - 1) * BATCH + j
        study_seed = 126_000_002 + seed * 1_000_000 + 2 * ix
        n = round(np.exp(rng.uniform(np.log(160), np.log(max_context))))
        p = int(rng.choice([8, 32, 128, 500, 1000], p=[0.1, 0.15, 0.25, 0.35, 0.15]))
        tasks.append((str(kind), study_seed, n, p))
    return tasks


def generate(task, prior):
    """Draw without looking at model outputs. The same seed produces all arms."""
    kind, seed, n, p = task
    if kind != "rmst":
        config = {
            **prior,
            "design_split": "train",
            "continuous_outcome_prob": float(kind == "continuous"),
            "survival_outcome_prob": 0.0,
        }
        # A named survival program cannot serve as a binary or continuous draw.
        # Odd seeds belong to the monitoring tier. Reserve a disjoint even substream.
        for retry in range(32):
            k = seed + 200_000_000 * retry
            ep = tr._sample_episode_worker((k, n, QUERY, p, config, None))
            if ep["meta"].get("outcome_type", "binary") == kind:
                ep["seed"] = k
                return ep
        raise RuntimeError("Could not obtain requested endpoint")

    # Generate a law independent of the administrative cutoff. No patient
    # has longer observed follow-up in the curve arm than in the scalar arm.
    rng = np.random.default_rng([seed, 71710])
    ep, eta, beta = _library_source(seed, n + QUERY, p, False)
    law = rmst.draw_parameters(rng, horizon=ENDS[-1])
    law["scale_days"] = float(np.exp(rng.uniform(np.log(120.0), np.log(3800.0))))
    law["change_day"] = float(np.exp(rng.uniform(np.log(45.0), np.log(950.0))))
    if ep["meta"].get("is_null_hte", False) and np.any(beta):
        beta = np.full(n + QUERY, law["homogeneous_log_hr"])
    roles = rmst._recompute_rmst_roles(
        ep["roles"],
        constant_coefficient=np.ptp(beta) < 1e-7,
        baseline_roles=ep["meta"].get("baseline_roles"),
    )
    hints = sample_training_role_hints(
        roles, np.random.default_rng([seed, 0x48494E54]), prob=prior["role_hint_prob"]
    )
    x, m, a = (np.asarray(ep[k], np.float32) for k in ("X", "M", "t"))
    ref = np.where(m[:n] > 0, np.nan, x[:n])
    score = rmst.observed_censor_score(x, m, roles, reference=ref)
    u, d = rmst.sample_followup(eta, beta, a, law, rng, censor_score=score)
    s, means = oracle_curves(eta[n:], beta[n:], law)
    h = int(rng.choice([180, 365, 730, 1095, 1825], p=[0.05, 0.1, 0.15, 0.1, 0.6]))
    u, d = np.minimum(u, h), np.where(u <= h, d, 0).astype(np.float32)
    # Strip unused generator labels. All observed history is common across modes.
    return {
        "X": x,
        "M": m,
        "t": a,
        "y": (u / h).astype(np.float32),
        "days": u,
        "event": d,
        "true_propensity": ep["true_propensity"],
        "roles": roles,
        "role_hints": hints,
        "survival": s,
        "means": means,
        "seed": seed,
        "meta": {"outcome_type": "rmst", "horizon_days": h, "rmst": law},
    }


def signature(ep):
    """Audit the exact observed arrays, labels and hints across the three fits."""
    h = hashlib.sha256()
    for k in (
        "X",
        "M",
        "t",
        "y",
        "days",
        "event",
        "survival",
        "means",
        "true_y0",
        "true_y1",
        "true_propensity",
        "roles",
        "role_hints",
        "seed",
    ):
        if ep.get(k) is not None:
            a = np.ascontiguousarray(ep[k])
            h.update(str((k, a.shape, a.dtype.str)).encode())
            h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def time_inputs(ep, n):
    return CurveInputs(
        ep["X"][:n],
        ep["t"][:n],
        ep["days"][:n],
        ep["event"][:n],
        ep["X"][n:],
        ep["M"][:n],
        ep["M"][n:],
    )


def scalar_prediction(backbone, ep, n, *, hints=None):
    device = next(backbone.parameters()).device
    kind = ep["meta"].get("outcome_type", "binary")

    def put(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    return backbone(
        put(ep["X"][:n]),
        put(ep["t"][:n]),
        put(ep["y"][:n]),
        put(ep["X"][n:]),
        M_ctx=put(ep["M"][:n]),
        M_q=put(ep["M"][n:]),
        role_hints=hints,
        outcome_type=kind,
        event_ctx=put(ep["event"][:n]) if kind == "rmst" else None,
    )


def study_loss(net, ep):
    """One PFN gradient contribution. Query labels enter the loss only."""
    n = len(ep["t"]) - QUERY
    kind = ep["meta"].get("outcome_type", "binary")
    hints = ep.get("role_hints")
    device = next(net.parameters()).device

    def put(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    if kind == "rmst" and net.mode != "scalar":
        raw = net.temporal(time_inputs(ep, n), hints)
        labels = {
            "treatment": put(ep["t"][n:]),
            "event": put(ep["event"][n:]),
            "days": put(ep["days"][n:]),
            "survival": put(ep["survival"]),
            "rmst": put(ep["means"]),
        }
        loss, terms = objective(net.mode, raw, labels)
        return loss, terms["benefit"].detach()
    out, prop, scale, mem = scalar_prediction(net.backbone, ep, n, hints=hints)
    if kind == "rmst":
        h = ep["meta"]["horizon_days"]
        target = ep["means"][:, :, ENDS.index(h)] / h
    else:
        target = np.column_stack((ep["true_y0"][n:], ep["true_y1"][n:]))
    loss, terms = net.backbone.loss_components(
        out,
        prop,
        scale,
        put(target),
        put(ep["true_propensity"][n:]),
        role_logits=mem.role_logits,
        nuis_screen_logits=mem.nuis_screen_logits,
        mod_screen_logits=mem.mod_screen_logits,
        true_roles=torch.as_tensor(ep["roles"], device=device),
        ard_tau=mem.last_ard_tau,
    )
    return loss, terms["cate_mse_raw"]


class JointPFN(nn.Module):
    def __init__(self, backbone, mode, head=None):
        super().__init__()
        if mode not in ARMS or (head is None) != (mode == "scalar"):
            raise ValueError(
                "Specify a temporal head for the curve and direct arms only"
            )
        if head is not None and head.direct != (mode == "direct"):
            raise ValueError("Mismatched head")
        self.backbone = backbone
        self.mode = mode
        self.head = head

    def temporal(self, data, role_hints=None):
        if self.head is None:
            raise ValueError("Scalar model requires a horizon")
        return self.head(
            linked_features(self.backbone, linked_inputs(data), role_hints)
        )

    def predict_means(self, data, role_hints=None):
        z = self.temporal(data, role_hints)
        if self.mode == "direct":
            return None, z
        return curve_values(z)
