"""Additional factual studies with one sparsely represented treatment.

Sampling on the observed treatment alone leaves conditional outcomes
given X and A unchanged. The comparison population keeps its original
distribution, testing generalization under a change in case mix.
"""

from dataclasses import replace

import numpy as np
from scipy.special import expit

from .broad_data import generate


def distractors(rng, n, d):
    """No independent outcomes or latent variables are needed to vary width."""
    h = rng.standard_t(rng.uniform(4, 15), size=(n, d))
    categorical = rng.random(d) < rng.uniform(0.0, 0.8)
    h[:, categorical] = h[:, categorical] > rng.uniform(-1.8, 1.8, size=categorical.sum())
    return h


def change_sampling(s, rng):
    keep = int(rng.integers(2))
    large, small = np.flatnonzero(s.a == keep), np.flatnonzero(s.a != keep)
    if len(large) < 300 or (rng.random() < 0.5 and len(large) < len(small)):
        large, small = small, large
    if min(len(large), len(small)) < 5:
        raise ValueError("need adequate initial arm sizes")
    n0 = int(np.exp(rng.uniform(np.log(28), np.log(276))))
    cap = int(np.exp(rng.uniform(np.log(600), np.log(5200))))
    new = np.sort(np.r_[rng.permutation(large)[:cap], rng.permutation(small)[:n0]])
    if rng.random() < 0.75:
        p = int(rng.choice([48, 96, 144, 192, 320, 480, 500]))
    else:
        p = s.x.shape[1]
    n = len(new)
    values = np.vstack([s.x[new], s.query])
    if p > values.shape[1]:
        add = distractors(rng, len(values), p - values.shape[1])
        split = values.shape[1] - s.embedded
        raw = np.column_stack([values[:, :split], add])
        values = np.column_stack([raw[:, rng.permutation(raw.shape[1])], values[:, split:]])
    if rng.random() < 0.62:
        # Coverage can be lower for some patients. Make omissions independent
        # of the assigned treatment, the response and condition after treatment.
        z = rng.normal(size=len(values))
        if rng.random() < 0.5:
            col = int(rng.integers(0, values.shape[1]))
            z = np.nan_to_num(values[:, col]).clip(-2.0, 2.0)
        prob = expit(rng.uniform(-4.5, -1.6) + rng.uniform(-0.7, 0.7) * z)
        values[rng.random(values.shape) < prob[:, None]] = np.nan
    return replace(
        s,
        x=values[:n],
        query=values[n:],
        a=s.a[new],
        y=s.y[new],
        event=None if s.event is None else s.event[new],
    )


def sample(index, query=1536):
    episode = generate(2045358 + index, query)
    rng = np.random.default_rng([9134161, index])
    return replace(episode, context=change_sampling(episode.context, rng))
