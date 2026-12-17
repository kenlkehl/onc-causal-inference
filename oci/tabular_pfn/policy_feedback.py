"""Synthetic reward data for the tabular teaching policy.

These studies are part of training. They never read a benchmark, a cache, an
oracle directory, or the student generator. Each before/after pair shares
all its draws, including noise, censoring and query patients.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit, ndtr


def feedback_study(config, step, endpoint, case=0):
    rng = np.random.default_rng([config.seed, step, 0x46454544, case])
    n = config.context + config.queries
    widths = sorted(
        {1, min(8, config.max_width), min(32, config.max_width), config.max_width}
    )
    p = int(rng.choice(widths))
    x = rng.standard_normal((n, p)).astype(np.float32)
    active = rng.permutation(p)[: min(p, int(rng.choice([1, 1, 2, 4, 7])))]
    if rng.random() < 0.5:
        x[:, active[0]] = (x[:, active[0]] > rng.uniform(-0.7, 0.7)).astype(
            np.float32
        ) * 2 - 1
    a, b, c = x[:, np.resize(active, 3)].astype(float).T

    # A broad range of sparse and distributed signals. Randomize all
    # orientations so group order and assignment carry no fixed effect sign.
    def projection():
        w = rng.normal(size=len(active))
        return x[:, active] @ (w / np.linalg.norm(w))

    prognosis = rng.choice([-1.0, 1.0]) * (
        0.6 * projection() + 0.55 * np.sin(a) + 0.35 * np.tanh(b * c)
    )
    policy = rng.choice([-1.0, 1.0]) * (0.9 * projection() + 0.7 * a + 0.5 * (b > 0))
    intercept = rng.uniform(-0.8, 0.8)
    prop = expit(intercept + (0.0 if rng.random() < 0.25 else 1.0) * policy)
    t = (rng.random(n) < prop).astype(np.float32)
    modifier = np.tanh(projection() + rng.uniform(-0.8, 0.8))
    direction = rng.choice([-1.0, 1.0])
    kind = str(rng.choice(["zero", "constant", "smooth", "subgroup", "crossing"]))
    delta = (
        direction
        * rng.uniform(0.35, 1.0)
        * {
            "zero": np.zeros(n),
            "constant": np.ones(n),
            "smooth": 1.0 + 0.9 * modifier,
            "subgroup": 1.6 * (a > 0.1),
            "crossing": 1.6 * modifier,
        }[kind]
    )
    event = None
    if endpoint == "binary":
        baseline = rng.uniform(-1.0, 1.0) + prognosis
        if rng.random() < 0.5:
            y0 = 0.21 + 0.58 * ndtr(baseline)
            y1 = y0 + 0.1 * delta
        else:
            y0, y1 = ndtr(baseline), ndtr(baseline + 0.45 * delta)
        y = rng.random(n) < np.where(t, y1, y0)
    elif endpoint == "continuous":
        y0 = prognosis
        y1 = y0 + 0.6 * delta
        y = np.where(t, y1, y0) + rng.standard_t(5, n) * 0.7
    elif endpoint == "rmst":
        # Mixture of early events and long survivors. Calculate restricted
        # means analytically in horizon units before imposing dropout.
        early = 0.08 + 0.25 * expit(-prognosis)
        s0 = expit(prognosis)
        s1 = expit(prognosis + delta)
        y0, y1 = early + (1.0 - early) * s0, early + (1.0 - early) * s1
        time = np.where(
            rng.random(n) < np.where(t, s1, s0), 1.5, early * rng.uniform(0.4, 1.6, n)
        )
        drop = rng.exponential(
            np.exp(0.4 + direction * 0.5 * (t - 0.5) + 0.25 * np.tanh(a))
        )
        event = ((time <= 1.0) & (time <= drop)).astype(np.float32)
        y = np.minimum(1.0, np.minimum(time, drop))
    else:
        raise ValueError("unknown policy feedback endpoint")
    if p > len(active) and rng.random() < 0.5:
        mask = rng.random(x.shape) < rng.uniform(0.1, 0.45)
        mask[:, active] = False
        x[mask] = np.nan
    return {
        "x": x,
        "t": t,
        "y": y.astype(np.float32),
        "event": event,
        "kind": kind,
        "means": np.stack([y0, y1], axis=1).astype(np.float32),
    }


@torch.no_grad()
def feedback_losses(model, config, step, endpoints, device, group):
    """Return the same vector of mean losses on each rank. Use only context labels."""
    was_training = model.training
    model.eval()
    jobs = [
        (endpoint, case)
        for endpoint in endpoints
        for case in range(config.cases_per_endpoint)
    ]
    losses = dict.fromkeys(range(len(jobs)), 0.0)
    n = config.context
    try:
        for index, (endpoint, case) in enumerate(jobs):
            if index % group.size != group.rank:
                continue
            data = feedback_study(config, step, endpoint, case)
            x = torch.from_numpy(data["x"]).to(device)
            mask = torch.isnan(x).float()

            def context(key, data=data):
                return torch.from_numpy(data[key][:n]).to(device)

            logits, _, scale, _mem = model(
                x[:n],
                context("t"),
                context("y"),
                x[n:],
                M_ctx=mask[:n],
                M_q=mask[n:],
                outcome_type=endpoint,
                event_ctx=context("event") if data["event"] is not None else None,
            )
            mu = model.risk_stats(logits, scale)[0].float()
            truth = torch.from_numpy(data["means"][n:]).to(device)
            err = mu - truth
            diff = err[:, 1] - err[:, 0]
            # Both mean bias and patient-level accuracy matter. The centered
            # term also penalizes false variation when effects are constant.
            loss = (
                diff.square().mean()
                + diff.var(unbiased=False)
                + 0.25 * err.square().mean()
            )
            losses[index] = float(loss)
            del _mem
    finally:
        model.train(was_training)
    result = group.metrics(device, losses, {})
    values = np.array([result[k] for k in losses]).reshape(len(endpoints), -1)
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite teaching-policy loss")
    return values
