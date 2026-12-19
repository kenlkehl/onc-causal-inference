"""Synthetic contexts and independent, randomized factual observations.

Generate one outcome per patient. No counterfactual response surface,
treatment probabilities, latent variables or simulation settings are
attached to the example given to cross-study learning.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, ndtr

from oci.estimator_lab.study import ENDPOINTS, Study


@dataclass(frozen=True, slots=True)
class Episode:
    context: Study
    assigned: np.ndarray
    response: np.ndarray


def std(x):
    return (x - np.mean(x)) / max(1e-8, np.std(x))


def feature(z, rng):
    """A smooth, abrupt or bounded function of one to three variables."""
    form = rng.integers(6)
    terms = z.clip(-3, 3)
    if form == 0:
        return np.tanh(terms.sum(1))
    if form == 1:
        terms = np.tanh(terms * rng.uniform(0.4, 2.0))
    if form == 2:
        terms = np.where(terms > rng.uniform(-0.9, 0.9, size=z.shape[1]), 1.0, -1.0)
    if form == 3:
        terms = 2.0 * ndtr(terms) - 1.0
    if form == 4 and z.shape[1] == 1:
        terms = np.abs(terms)
    return terms.prod(1)


def inputs(count, p, rng):
    # Randomly mix continuous, binary, heavy-tailed and correlated variables.
    z = rng.normal(size=(count, p))
    if rng.random() < 0.33:
        linked = rng.random(p) < 0.6
        factor = rng.normal(size=(count, 5))
        load = rng.uniform(-0.85, 0.85, linked.sum())
        z[:, linked] = (
            z[:, linked] * np.sqrt(1.0 - load**2)
            + load * factor[:, rng.integers(5, size=linked.sum())]
        )
    u = rng.random(p)
    if rng.random() < 0.13:
        u.fill(0.05)
    binary = u < rng.uniform(0.1, 0.62)
    if rng.random() < 0.45:
        z[:, binary] = np.sign(z[:, binary])
    else:
        z[:, binary] = np.where(z[:, binary] < rng.uniform(-1.0, 1.0, binary.sum()), -1.0, 1.0)
    z[:, u > 0.91] = np.exp(0.55 * z[:, u > 0.91]) - 1.0
    return z


def expose(z, n, embedded, rng):
    output = z.copy()
    if embedded:
        emb = z[:, -embedded:]
        rot = np.linalg.qr(rng.normal(size=(embedded, embedded)))[0]
        mode = rng.integers(4)
        if mode:
            emb = emb @ rot
        if mode in (2, 3):
            emb = emb + rng.uniform(0.02, 0.45) * rng.normal(size=emb.shape)
            if mode == 3:
                emb = np.tanh(emb * rng.uniform(0.4, 1.8))
                emb *= np.sqrt(embedded) / np.maximum(
                    0.1, np.linalg.norm(emb, axis=1, keepdims=True)
                )
        output[:, -embedded:] = emb
    raw = output[:, : z.shape[1] - embedded]
    if raw.size and rng.random() < 0.61:
        rate = rng.uniform(0.02, 0.30)
        # Observed-predictor-dependent recording and independent omissions.
        base = rng.choice([0.0, 0.6]) * z[:, rng.integers(z.shape[1])]
        mask = rng.random(size=raw.shape) < expit(np.log(rate / (1.0 - rate)) + base[:, None])
        raw[mask] = np.nan
    return output


def make_episode(index, *, query=1024):
    """Return a study only, plus a separate randomized, fully followed sample.

    Context may be observational and censored. Randomized patients provide
    exactly one measured outcome each. The RMST label is observed restricted
    time, without any use of the conditional survival function.
    """
    rng = np.random.default_rng([51907043, index])
    n = int(np.exp(rng.uniform(np.log(850), np.log(6500))))
    p = int(
        rng.choice(
            [8, 16, 32, 40, 56, 72, 128, 260, 500],
            p=[0.08, 0.08, 0.17, 0.18, 0.14, 0.11, 0.12, 0.07, 0.05],
        )
    )
    embedded = 0
    if p >= 32 and rng.random() < 0.47:
        embedded = int(rng.choice([16, 32], p=[0.2, 0.8]))
    count = n + query
    endpoint = str(rng.choice(ENDPOINTS, p=[0.40, 0.29, 0.31]))
    z = inputs(count, p, rng)
    perm = rng.permutation(p)

    # Independent terms with occasional reuse for treatment selection,
    # prognosis and effect modification. The active indices are not exported.
    def draw(num, force=None):
        val = np.zeros(count)
        for _ in range(num):
            order = int(rng.choice([1, 2, 3], p=[0.53, 0.27, 0.20])) if force is None else force
            idx = rng.choice(perm[: min(p, 18)], size=order, replace=False)
            val += rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 1.0) * std(feature(z[:, idx], rng))
        return std(val).clip(-3.2, 3.2)

    shared = draw(rng.integers(1, 4))
    prog = draw(rng.integers(1, 7))
    if rng.random() < 0.16:
        shared = draw(1, force=int(rng.choice([2, 3])))
    direction = shared if rng.random() < 0.17 else draw(rng.choice([1, 2, 3], p=[0.75, 0.17, 0.08]))
    # Include true nulls, constant contrasts on different response scales,
    # near-null signals, and strong reversals.
    kind = rng.random()
    main = (
        0.0
        if kind < 0.20 or kind > 0.82
        else rng.choice([-1.0, 1.0]) * np.exp(rng.uniform(-2.7, 0.24))
    )
    slope = 0.0 if kind < 0.37 else rng.choice([-1.0, 1.0]) * np.exp(rng.uniform(-2.3, 0.6))
    change = main + slope * direction
    conf = rng.uniform(-1.6, 1.6) * shared if rng.random() < 0.82 else 0.0
    prognosis = conf + rng.uniform(0.0, 1.4) * prog
    if rng.random() < 0.06:
        prognosis = np.zeros(count)
    placement = rng.choice([0.0, 0.5, 1.0, rng.uniform(0.0, 1.0)], p=[0.25, 0.25, 0.15, 0.35])
    level = (
        rng.uniform(-1.2, 1.2)
        if rng.random() < 0.76
        else rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.0)
    )
    style = rng.random()
    if style < 0.32:
        propensity = np.full(n, expit(level))
    else:
        assign = rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 2.0) * shared + rng.uniform(
            0.0, 1.3
        ) * draw(rng.integers(1, 4))
        if style > 0.90:
            assign = draw(2)
        propensity = expit(level + assign[:n]).clip(0.025, 0.975)
    a = np.concatenate((rng.random(n) < propensity, rng.random(query) < 0.5)).astype(float)
    # Draw only the assigned outcome, both in and out of context.
    delta = (a - placement) * change
    offset = rng.uniform(-2.6, 2.6)
    risk = offset + prognosis
    event = horizon = None
    if endpoint == "binary":
        link = rng.integers(5)
        if link <= 1:
            mean = expit(risk + delta)
        elif link == 2:
            mean = 0.16 + 0.68 * expit(risk) + (a - placement) * 0.155 * np.tanh(change)
        elif link == 3:
            mean = ndtr(0.6 * risk + 0.5 * delta)
        else:
            mean = 0.70 * expit(risk) * (1.0 + (a - placement) * 0.4 * np.tanh(change))
        observed = (rng.random(count) < mean).astype(float)
    elif endpoint == "continuous":
        err = rng.normal(size=count)
        if rng.random() < 0.30:
            err = rng.standard_t(4, size=count) / np.sqrt(2.0)
        if rng.random() < 0.18:
            err *= 0.65 + 0.65 * expit(shared)
        observed = rng.uniform(-30.0, 30.0) + np.exp(rng.uniform(-2.0, 2.0)) * (
            prognosis + 0.64 * delta + err
        )
    else:
        horizon = float(rng.choice([90, 365, 730, 1825, 3650]))
        cut = rng.uniform(0.15, 0.80)
        early = np.exp(np.clip(0.7 * risk - delta, -4.5, 4.5))
        late = np.exp(
            np.clip(rng.uniform(0.2, 0.8) * risk + rng.uniform(-1.6, 0.8) * delta, -4.5, 4.5)
        )
        noise = rng.exponential(size=count)
        time = np.where(noise < early * cut, noise / early, cut + (noise - early * cut) / late)
        rate = rng.uniform(0.02, 1.5, 2)[a[:n].astype(int)]
        if rng.random() < 0.45:
            rate *= np.exp(np.clip(rng.uniform(0.1, 0.9) * shared[:n], -1.0, 1.0))
        cutoff = np.minimum(1.0, rng.exponential(size=n) / rate)
        event = time[:n] <= cutoff
        observed = horizon * np.minimum(time, 1.0)
        observed[:n] = np.minimum(observed[:n], horizon * cutoff)
    visible = expose(z, n, embedded, rng)
    study = Study(visible[:n], a[:n], observed[:n], visible[n:], endpoint, event, horizon, embedded)
    return Episode(study, a[n:].copy(), observed[n:].copy())
