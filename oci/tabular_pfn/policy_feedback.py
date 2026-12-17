"""A fixed, balanced training panel for the tabular teaching policy.

Each block crosses four treatment laws with matched narrow and padded
tables. Panel draws use independent equations and seeds, never validation
or test data. Only pre-treatment inputs reach the model for query patients.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit, ndtr

LAWS = ("zero", "constant", "varying", "reversal")
CASES = tuple((law, padded) for law in LAWS for padded in (False, True))


def panel_block(config, step):
    return ((step - 1) // config.probe_every) % config.panel_blocks


def _draw_pair(config, block, endpoint, law, attempt):
    """Sample a base study. Both widths use exactly this random stream."""
    rng = np.random.default_rng(
        [config.seed, 0x46454544, block, LAWS.index(law), attempt]
    )
    n = config.context + config.queries
    width = min((1, 2, 4, 8)[(block + LAWS.index(law)) % 4], config.max_width - 1)
    x = rng.standard_normal((n, width)).astype(np.float32)
    active = rng.permutation(width)[: int(rng.choice([1, 1, 2, 4, 7]))]
    if rng.random() < 0.5:
        x[:, active[0]] = (x[:, active[0]] > rng.uniform(-0.7, 0.7)).astype(
            np.float32
        ) * 2 - 1
    a, b, c = x[:, np.resize(active, 3)].astype(float).T

    def projection():
        w = rng.normal(size=len(active))
        return x[:, active] @ (w / np.linalg.norm(w))

    prognosis = rng.choice([-1.0, 1.0]) * (
        0.6 * projection() + 0.55 * np.sin(a) + 0.35 * np.tanh(b * c)
    )
    policy = rng.choice([-1.0, 1.0]) * (0.9 * projection() + 0.7 * a + 0.5 * (b > 0))
    # Each block has observational and randomized examples in both strata.
    # Alternate every four blocks so each law is crossed with each base width.
    randomized = (block // 4 + LAWS.index(law)) % 2 == 0
    prop = expit(rng.uniform(-0.8, 0.8) + (0.0 if randomized else 1.0) * policy)
    t = (rng.random(n) < prop).astype(np.float32)
    modifier = np.tanh(projection())
    kind = "subgroup" if law == "varying" and rng.random() < 0.5 else law
    direction = rng.choice([-1.0, 1.0])
    delta = (
        direction
        * rng.uniform(0.45, 1.0)
        * {
            "zero": np.zeros(n),
            "constant": np.ones(n),
            "varying": 0.85 + 0.65 * modifier,
            "subgroup": 1.5 * (a > 0.1),
            "reversal": 1.5 * modifier,
        }[kind]
    )
    event = None
    if endpoint == "binary":
        baseline = rng.uniform(-1.0, 1.0) + prognosis
        if law in ("zero", "constant") or rng.random() < 0.5:
            y0 = 0.18 + 0.64 * ndtr(baseline)
            y1 = y0 + 0.11 * delta
        else:
            y0, y1 = ndtr(baseline), ndtr(baseline + 0.45 * delta)
        y = rng.random(n) < np.where(t, y1, y0)
    elif endpoint == "continuous":
        y0 = prognosis
        y1 = y0 + 0.6 * delta
        y = np.where(t, y1, y0) + rng.standard_t(5, n) * 0.7
    elif endpoint == "rmst":
        # Set the contrast on the restricted-mean scale. A constant shift
        # in log odds of long survival could still vary in restricted time.
        early = 0.06 + 0.14 * expit(-prognosis)
        s0 = 0.18 + 0.64 * expit(prognosis)
        s1 = s0 + 0.09 * delta / (1.0 - early)
        y0, y1 = early + (1.0 - early) * s0, early + (1.0 - early) * s1
        time = np.where(
            rng.random(n) < np.where(t, s1, s0), 1.5, early * rng.uniform(0.4, 1.6, n)
        )
        drop = rng.exponential(
            np.exp(0.4 + rng.choice([-0.5, 0.5]) * (t - 0.5) + 0.25 * np.tanh(a))
        )
        event = ((time <= 1.0) & (time <= drop)).astype(np.float32)
        y = np.minimum(1.0, np.minimum(time, drop))
    else:
        raise ValueError("unknown policy feedback endpoint")
    return {
        "x": x,
        "t": t,
        "y": y.astype(np.float32),
        "event": event,
        "propensity": prop,
        "kind": kind,
        "randomized": randomized,
        "means": np.stack([y0, y1], axis=1),
    }


def feedback_study(config, step, endpoint, case=0):
    block = panel_block(config, step)
    law, padded = CASES[case]
    q = slice(config.context, None)
    for attempt in range(64):
        d = _draw_pair(config, block, endpoint, law, attempt)
        control, treated = d["means"][q].T
        tau = treated - control
        # Check realized targets, independently of any predictions or factual outcomes.
        if control.std() < 0.03 or (
            not d["randomized"] and d["propensity"][q].std() < 0.05
        ):
            continue
        if law in ("varying", "reversal") and tau.std() < 0.01:
            continue
        if law == "reversal" and not tau.min() < 0 < tau.max():
            continue
        break
    else:
        raise ValueError(f"cannot realize {law} feedback for {endpoint} block {block}")
    if padded:
        rng = np.random.default_rng([config.seed, 0x504144, block, case // 2])
        width = min(
            config.max_width, (32, config.max_width)[(block // 8 + case // 2) % 2]
        )
        n, p = d["x"].shape
        noise = rng.standard_normal((n, width - p)).astype(np.float32)
        if rng.random() < 0.5:
            noise[rng.random(noise.shape) < rng.uniform(0.1, 0.45)] = np.nan
        d["x"] = np.column_stack((d["x"], noise))[:, rng.permutation(width)].copy()
    return d


def study_scores(mu, means, prop, true_prop):
    """Squared errors and improvement over the PFN's own study-wide means."""
    mu = np.asarray(mu, dtype=float)
    prop = np.asarray(prop, dtype=float).reshape(-1)
    tau = means[:, 1] - means[:, 0]
    pred = mu[:, 1] - mu[:, 0]
    error = pred - tau
    constant_mse = np.mean((pred.mean() - tau) ** 2)
    return {
        "baseline_mse": np.mean((mu[:, 0] - means[:, 0]) ** 2),
        "propensity_mse": np.mean((prop - true_prop) ** 2),
        "mean_effect_mse": error.mean() ** 2,
        "centered_cate_mse": error.var(),
        "predicted_variance": pred.var(),
        "true_variance": tau.var(),
        "cate_mse": np.mean(error**2),
        "constant_mse": constant_mse,
        "gain_vs_constant": constant_mse - np.mean(error**2),
        "arm_mse": np.mean((mu - means) ** 2),
    }


# One set of scores for each endpoint and case, reduced across all devices.
SCORES = (
    "baseline_mse",
    "propensity_mse",
    "mean_effect_mse",
    "centered_cate_mse",
    "predicted_variance",
    "true_variance",
    "cate_mse",
    "constant_mse",
    "gain_vs_constant",
    "arm_mse",
)


@torch.no_grad()
def feedback_losses(model, config, step, endpoints, device, group):
    """Score a deterministic block on all ranks. Use only context labels."""
    was_training = model.training
    model.eval()
    jobs = [(endpoint, case) for endpoint in endpoints for case in range(len(CASES))]
    losses = dict.fromkeys(((i, k) for i in range(len(jobs)) for k in SCORES), 0.0)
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

            logits, prop_logits, scale, _mem = model(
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
            preds = (
                torch.column_stack((mu, prop_logits.float().sigmoid().reshape(-1)))
                .cpu()
                .numpy()
            )
            scores = study_scores(
                preds[:, :2], data["means"][n:], preds[:, 2], data["propensity"][n:]
            )
            for key in SCORES:
                losses[index, key] = float(scores[key])
            del _mem
    finally:
        model.train(was_training)
    result = group.metrics(device, losses, {})
    values = np.array([result[k] for k in losses]).reshape(
        len(endpoints), len(CASES), len(SCORES)
    )
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite teaching-policy loss")
    return {k: values[:, :, i] for i, k in enumerate(SCORES)}
