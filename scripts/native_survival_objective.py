"""Matched survival supervision and measured gradient balancing for the native pilot."""

from __future__ import annotations

import math

import numpy as np
import torch

from oci.tabular_pfn.native_survival import CURVE_MODES
from oci.tabular_pfn.survival_curve import (
    ENDS,
    LANDMARK_IDX,
    LANDMARKS,
    curve_values,
    observed_nll,
)
from scripts.joint_survival import BATCH, QUERY, time_inputs

# Relative norms are measured at the shared parameters, before averaging
# across studies, all-reduce and the regular mixed-training clipping step.
OBJECTIVE = {
    "arm": 8.0,
    "benefit": 16.0,
    "nll_to_oracle": 0.25,
    "aux_to_outcome": 1.0 / 3.0,
    "backbone_norm": 4.0,
    "landmarks": list(LANDMARKS),
    "first": ENDS[0],
}
MEASUREMENTS = (
    "survival_grad",
    "raw_oracle_grad",
    "raw_aux_grad",
    "raw_nll_grad",
    "nll_grad_fraction",
    "nll_cosine",
    "nll_weight",
    "nll",
    "arm_rmse",
    "benefit_rmse",
    "supported_horizons",
    "supervised_horizons",
    "aux_propensity",
    "aux_role",
    "aux_ard",
    "ard_supported",
)


def supported_indices(ep, n):
    # Never use a query patient's outcome to decide eligibility for supervision.
    a = np.asarray(ep["t"][:n])
    u = np.asarray(ep["days"][:n])
    limit = min(
        ep["meta"]["horizon_days"], *(u[a == arm].max(initial=0.0) for arm in (0, 1))
    )
    return [k for k in LANDMARK_IDX if ENDS[k] <= limit], bool(limit >= ENDS[0])


def objectives(net, ep):
    """Produce three separate differentiable losses from one context-only pass."""
    n = len(ep["t"]) - QUERY
    indices, ard_support = supported_indices(ep, n)
    chosen = indices[-1:] if net.mode == "scalar_rmst" else indices
    out = net(time_inputs(ep, n), ep.get("role_hints"))
    raw = out.prediction

    def put(v):
        return torch.as_tensor(v, dtype=torch.float32, device=raw.device)

    aux_y = (
        put(ep["means"][..., 0]) / ENDS[0] if ard_support else raw.new_zeros((QUERY, 2))
    )
    propensity = put(ep["true_propensity"][n:])
    if out.reversed:
        aux_y = aux_y.flip(1)
        propensity = 1.0 - propensity
    mem = out.memory
    _, parts = net.backbone.loss_components(
        out.logits,
        out.propensity_logits,
        out.scale,
        aux_y,
        propensity,
        role_logits=mem.role_logits,
        nuis_screen_logits=mem.nuis_screen_logits,
        mod_screen_logits=mem.mod_screen_logits,
        true_roles=torch.as_tensor(ep["roles"], device=raw.device),
        ard_tau=mem.last_ard_tau if ard_support else None,
        return_attached=True,
    )
    terms = parts["attached"]
    aux = terms["propensity"] + terms["role"] + terms["ard_cate"]
    oracle = nll = None
    arm = benefit = raw.new_zeros(())
    if chosen:
        means = curve_values(raw)[1] if net.mode in CURVE_MODES else raw
        # Slice before any arithmetic so undefined future labels cannot enter
        # the forward loss or poison its derivative via zero times NaN.
        err = (means[..., chosen] - put(ep["means"][..., chosen])) / put(
            [ENDS[k] for k in chosen]
        )
        arm = err.square().mean()
        benefit = (err[:, 1] - err[:, 0]).square().mean()
        oracle = OBJECTIVE["arm"] * arm + OBJECTIVE["benefit"] * benefit
        if net.mode == "curve_rmst_plus_nll":
            # Administrative follow-up is applied to the query patients too.
            u, d = put(ep["days"][n:]), put(ep["event"][n:])
            cutoff = ep["meta"]["horizon_days"]
            nll = observed_nll(
                raw, put(ep["t"][n:]), u.clamp_max(cutoff), d * (u <= cutoff)
            ).mean()
    stats = {
        "supported_horizons": len(indices),
        "supervised_horizons": len(chosen),
        "ard_supported": float(ard_support),
        "aux_propensity": float(terms["propensity"].detach()),
        "aux_role": float(terms["role"].detach()),
        "aux_ard": float(terms["ard_cate"].detach()),
        "arm_rmse": float(arm.detach().sqrt()),
        "benefit_rmse": float(benefit.detach().sqrt()),
        "nll": float(nll.detach()) if nll is not None else 0.0,
    }
    return oracle, nll, aux, stats


def _norm(grads):
    tensors = [g for g in grads if g is not None]
    norms = torch._foreach_norm(tensors) if tensors else []
    return float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.0


def _combine(main, other, scale):
    """Combine detached gradients without activating parameters unused by both."""
    result = list(main)
    left, right = [], []
    for i, b in enumerate(other):
        if b is None:
            continue
        if result[i] is None:
            result[i] = b.mul(scale)
        else:
            left.append(result[i])
            right.append(b)
    if left:
        torch._foreach_add_(left, right, alpha=scale)
    return result


def accumulate(net, ep, *, divisor=BATCH):
    """Add one study to .grad, keeping the other studies' gradients unchanged.

    The NLL weight is determined by the observed ratio of backbone gradient
    norms, independently of loss units. Apply the same factor to the head.
    This is a loss-balancing rule, not differentiation through those norms.
    """
    oracle, nll, aux, stats = objectives(net, ep)
    shared = list(net.backbone.parameters())
    parameters = shared + list(net.head.parameters())
    size = len(shared)
    for loss in (oracle, nll, aux):
        if loss is not None and not torch.isfinite(loss):
            raise FloatingPointError("Non-finite native survival objective")
    grads = [None] * len(parameters)
    a = b = ratio = cosine = 0.0
    if oracle is not None:
        grads = torch.autograd.grad(
            oracle, parameters, allow_unused=True, retain_graph=True
        )
        a = _norm(grads[:size])
    if nll is not None:
        factual = torch.autograd.grad(
            nll, parameters, allow_unused=True, retain_graph=True
        )
        b = _norm(factual[:size])
        if b > 1e-12 and a > 1e-12:
            ratio = OBJECTIVE["nll_to_oracle"] * a / b
            grads = _combine(grads, factual, ratio)
            mixed = _norm(grads[:size])
            cosine = (mixed**2 - a**2 - (ratio * b) ** 2) / (2 * a * ratio * b)
        del factual
    aux_grad = torch.autograd.grad(aux, shared, allow_unused=True)
    c = _norm(aux_grad)
    task_norm = _norm(grads[:size])
    aux_weight = (
        OBJECTIVE["aux_to_outcome"] * task_norm / c
        if c > 1e-12 and task_norm > 1e-12
        else 1.0
    )
    grads = _combine(grads, aux_grad, aux_weight)
    total = _norm(grads[:size])
    if not math.isfinite(total) or total <= 1e-12:
        raise FloatingPointError("Degenerate survival gradient")
    # Match the combined backbone gradient. Do not amplify head gradients
    # just because a particular study has a small shared gradient.
    factor = OBJECTIVE["backbone_norm"] / total
    active = [g for g in grads[:size] if g is not None]
    torch._foreach_mul_(active, factor)
    stats.update(
        survival_grad=_norm(active),
        raw_oracle_grad=a,
        raw_nll_grad=b,
        raw_aux_grad=c,
        nll_weight=ratio,
        nll_cosine=cosine,
        nll_grad_fraction=ratio * b / (a + ratio * b) if a else 0.0,
    )
    active = [g for g in grads if g is not None]
    torch._foreach_mul_(active, 1.0 / divisor)
    for p, grad in zip(parameters, grads, strict=True):
        if grad is not None:
            if p.grad is None:
                p.grad = grad
            else:
                p.grad.add_(grad)
    # Use the raw RMST objective for comparable reporting across the two
    # curve arms. The separate NLL and auxiliary terms are logged as well.
    return float(oracle.detach()) if oracle is not None else 0.0, stats
