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


def panel_context(config, block):
    """Deterministic coverage of study sizes. Small pilot caps remain effective."""
    sizes = [80] * 6 + [384] * 10 + [1000] * 8 + [5000] * 6 + [20000] * 2
    # Shuffle independently of the systematic link and treatment pattern cycles.
    rng = np.random.default_rng([config.seed, 0x53495A45])
    return min(config.context, int(rng.permutation(sizes)[block % len(sizes)]))


def _features(rng, block, shape):
    family = block % 4
    if family == 1:
        x = rng.standard_t(4, shape) / np.sqrt(2)
    elif family == 2:
        x = rng.poisson(2.0, shape) - 2.0
    elif family == 3:
        x = rng.exponential(1.0, shape) - 1.0
    else:
        x = rng.standard_normal(shape)
    return x.astype(np.float32)


def _width(config, block, case):
    return min((1, 2, 4, 8)[(block + case // 2) % 4], config.max_width - 1)


def _padded_width(config, block, case):
    n = panel_context(config, block) + config.queries
    return min(
        config.max_width,
        max(_width(config, block, case) + 1, 2_000_000 // n),
        (32, config.max_width)[(block // 8 + case // 2) % 2],
    )


def _job_ranks(config, block, jobs, size):
    # All jobs in a block share N. Assign wide jobs first, then fill the gaps.
    widths = [
        (_padded_width if CASES[c][1] else _width)(config, block, c) for _, c in jobs
    ]
    ranks = [0] * len(jobs)
    load = [0] * size
    for i in sorted(range(len(jobs)), key=widths.__getitem__, reverse=True):
        rank = min(range(size), key=load.__getitem__)
        ranks[i] = rank
        load[rank] += widths[i] + 8
    return ranks


def _draw_pair(config, block, endpoint, law, attempt):
    """Sample a base study. Both widths use exactly this random stream."""
    rng = np.random.default_rng(
        [config.seed, 0x46454544, block, LAWS.index(law), attempt]
    )
    n = panel_context(config, block) + config.queries
    width = _width(config, block, 2 * LAWS.index(law))
    x = _features(rng, block, (n, width))
    active = rng.permutation(width)[: int(rng.choice([1, 1, 2, 4, 7]))]
    binary_cut = rng.uniform(-0.7, 0.7) if rng.random() < 0.5 else None
    if binary_cut is not None:
        x[:, active[0]] = (x[:, active[0]] > binary_cut).astype(np.float32) * 2 - 1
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
    tail = (block // 2 + LAWS.index(law)) % 4
    if tail in (1, 3):
        # A bounded rare/common arm with treatment assignment variation.
        small = 0.06 if randomized else 0.008 + 0.19 * expit(1.8 * policy)
        prop = np.broadcast_to(small if tail == 1 else 1.0 - small, (n,)).copy()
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
    link, pattern, censoring = None, None, None
    if endpoint == "binary":
        baseline = rng.uniform(-1.0, 1.0) + prognosis
        link = (
            ("rd", "rr", "odds", "probit")[block % 4]
            if law in ("varying", "reversal")
            else "rd"
        )
        region = (block // 4 + LAWS.index(law)) % 4
        y0 = 0.18 + 0.64 * ndtr(baseline)
        if region in (1, 3):
            rare = 0.035 + 0.16 * expit(2 * baseline - 1.0)
            y0 = rare if region == 1 else 1.0 - rare
        if link == "rd":
            y1 = y0 + (0.021 if region in (1, 3) else 0.10) * delta
        elif link == "rr":
            room = np.min((1.0 - y0) / y0)
            y1 = y0 * (1.0 + min(0.22, 0.60 * room) * delta)
        elif link == "odds":
            y1 = expit(np.log(y0 / (1 - y0)) + 0.75 * delta)
        else:
            from scipy.special import ndtri

            y1 = ndtr(ndtri(y0) + 0.45 * delta)
        y = rng.random(n) < np.where(t, y1, y0)
    elif endpoint == "continuous":
        y0 = prognosis
        y1 = y0 + 0.6 * delta
        y = np.where(t, y1, y0) + rng.standard_t(5, n) * 0.7
    elif endpoint == "rmst" and law in ("varying", "reversal"):
        from causal_programs import rmst

        pattern = rmst.PATTERNS[block % 5]
        censoring = rmst.CENSORING[(block // 5 + LAWS.index(law)) % 5]
        params = rmst.draw_parameters(rng, pattern=pattern, censoring=censoring)
        h = params["horizon_days"]
        eta = 2 * np.tanh(prognosis / 2)
        y0 = rmst.arm_mean(eta, 0.0, params) / h
        y1 = rmst.arm_mean(eta, delta, params) / h
        follow, event = rmst.sample_followup(eta, delta, t, params, rng, censor_score=a)
        y = rmst.followup_fraction(follow, event, h)
        event = event.astype(np.float32)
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
        from causal_programs import rmst

        censoring = rmst.CENSORING[(block // 5 + LAWS.index(law)) % len(rmst.CENSORING)]
        scale = 0.4
        if censoring == "differential":
            scale += rng.choice([-0.7, 0.7]) * (t - 0.5)
        elif censoring == "covariate":
            scale += 0.7 * np.tanh(a)
        if censoring == "complete":
            drop = np.inf
        elif censoring == "administrative":
            drop = rng.uniform(0.5, 1.5, n)
        else:
            drop = rng.exponential(np.exp(scale), n)
        event = ((time <= 1.0) & (time <= drop)).astype(np.float32)
        y = rmst.followup_fraction(np.minimum(time, drop), event, 1.0)
    else:
        raise ValueError("unknown policy feedback endpoint")
    return {
        "x": x,
        "binary_cut": binary_cut,
        "t": t,
        "y": y.astype(np.float32),
        "event": event,
        "propensity": prop,
        "kind": kind,
        "link": link,
        "pattern": pattern,
        "censoring": censoring,
        "randomized": randomized,
        "means": np.stack([y0, y1], axis=1),
    }


def feedback_study(config, step, endpoint, case=0):
    block = panel_block(config, step)
    law, padded = CASES[case]
    n_ctx = panel_context(config, block)
    q = slice(n_ctx, None)
    for attempt in range(64):
        d = _draw_pair(config, block, endpoint, law, attempt)
        if not np.ptp(d["t"][:n_ctx]):
            continue
        control, treated = d["means"][q].T
        tau = treated - control
        # Check realized targets, independently of any predictions or factual outcomes.
        if control.std() < 0.015 or (
            not d["randomized"] and d["propensity"][q].std() < 0.015
        ):
            continue
        if law in ("varying", "reversal") and tau.std() < 0.01:
            continue
        if law == "reversal" and not tau.min() < 0 < tau.max():
            continue
        break
    else:
        raise ValueError(f"cannot realize {law} feedback for {endpoint} block {block}")
    # A paired mask on all columns. The exact same active observations
    # appear in each member of the pair, independent of padding width.
    masks = np.random.default_rng([config.seed, 0x4D41534B, block, case // 2])
    missing = (
        masks.uniform(0.1, 0.65) if (block // 16 + block // 2 + case // 4) % 2 else 0.0
    )
    d["x"][masks.random(d["x"].shape) < missing] = np.nan
    if padded:
        rng = np.random.default_rng([config.seed, 0x504144, block, case // 2])
        n, p = d["x"].shape
        # Stress large N and large P separately. Limit each paired study to
        # about two million cells to control feedback cost.
        width = _padded_width(config, block, case)
        noise = _features(rng, block, (n, width - p))
        if d["binary_cut"] is not None:
            count = max(1, round((width - p) / p))
            noise[:, :count] = 2 * (noise[:, :count] > d["binary_cut"]) - 1
        noise[masks.random(noise.shape) < missing] = np.nan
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
    ranks = _job_ranks(config, panel_block(config, step), jobs, group.size)
    losses = dict.fromkeys(((i, k) for i in range(len(jobs)) for k in SCORES), 0.0)
    n = panel_context(config, panel_block(config, step))
    try:
        for index, (endpoint, case) in enumerate(jobs):
            if ranks[index] != group.rank:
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
                **({"inference_batch_size": 512} if n > 2048 else {}),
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
