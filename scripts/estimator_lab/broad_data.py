"""A second, independent set of training laws for factual estimator weighting.

Combine the original development prior with variable-density equations,
rare traits, measurement mixtures, families of interacting selection terms,
and nonproportional and nonexponential event times. No oracle fields leave
the simulator.
"""

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import Study

from .training_data import Episode, std
from .training_data import make_episode as original


def _normalize(v):
    return np.clip(std(v), -4.0, 4.0)


def _covariates(n, p, rng):
    x = rng.normal(size=(n, p))
    if rng.random() < 0.6:
        count = int(rng.integers(2, min(12, p)))
        latent = rng.standard_t(6, (n, count)) * 0.82
        share = rng.uniform(-0.9, 0.9, p) * (rng.random(p) < 0.8)
        x = x * np.sqrt(1 - share**2) + latent[:, rng.integers(count, size=p)] * share
    which = rng.random(p)
    if rng.random() < 0.11:
        which.fill(0.1)
    binary = which < rng.uniform(0.12, 0.68)
    x[:, binary] = np.where(x[:, binary] > rng.uniform(-1.5, 1.4, binary.sum()), 1.0, -1.0)
    x[:, which > 0.90] = np.exp(np.clip(0.6 * x[:, which > 0.90], -2.0, 2.5))
    x[:, (which > 0.79) & (which <= 0.90)] = np.round(x[:, (which > 0.79) & (which <= 0.90)])
    return x


def _measures(x, rng):
    """Increasingly lossy predictors, recorded before treatment."""
    _n, p = x.shape
    seen = x.copy()
    mode = rng.integers(5)
    j = int(rng.integers(0, p + 1))
    width = min(p, int(rng.choice([12, 24, 32, 48])))
    # The embedding label only states the number of exported representation
    # columns. Some are almost readable and others are dense mixtures.
    dense = width if mode in (1, 2) or rng.random() < 0.32 else 0
    if mode in (1, 2):
        mat = np.linalg.qr(rng.normal(size=(width, width)))[0]
        seen[:, -width:] = x[:, -width:] @ mat
    if mode in (2, 3, 4):
        # Approximate clinical axes, with possible spillover into other dimensions.
        scale = rng.uniform(0.03, 0.8)
        z = seen[:, j:]
        z += scale * (rng.normal(size=z.shape) + 0.6 * x[:, rng.integers(p, size=z.shape[1])])
        if rng.random() < 0.45:
            z[:] = np.tanh(z * rng.uniform(0.3, 1.1))
    if rng.random() < 0.45:
        rate = rng.uniform(0.005, 0.27)
        mask = rng.random(x.shape) < rate
        seen[mask] = np.nan
    return seen, dense


def generate(index, query=1536):
    rng = np.random.default_rng([9170671, index])
    if rng.random() < 0.47:
        return original(706235 + index, query=query)
    endpoint = rng.choice(["binary", "continuous", "rmst"], p=[0.40, 0.29, 0.31])
    p = int(
        rng.choice(
            [8, 24, 32, 48, 64, 80, 104, 192, 340, 500],
            p=[0.06, 0.11, 0.16, 0.12, 0.19, 0.10, 0.11, 0.08, 0.04, 0.03],
        )
    )
    n = int(np.exp(rng.uniform(np.log(950), np.log(8000))))
    if p <= 80 and rng.random() < 0.07:
        n = int(rng.integers(9000, 20001))
    m = n + query
    x = _covariates(m, p, rng)
    domain = rng.permutation(p)[: rng.integers(min(5, p), p + 1)]

    def term(indices=None):
        if indices is None:
            k = rng.choice([1, 2, 3], p=[0.5, 0.26, 0.24])
            indices = rng.choice(domain, k, replace=False)
        v = x[:, indices].copy()
        v = np.clip((v - v.mean(0)) / np.maximum(0.05, v.std(0)), -3.0, 3.0)
        style = rng.integers(6)
        if style == 0:
            v = np.tanh(v * rng.uniform(0.3, 2.0))
        if style == 1:
            v = np.sign(v - rng.normal(scale=0.4, size=(1, v.shape[1])))
        if style == 2:
            v = (v > rng.uniform(-1.0, 0.5)).astype(float)
        if style == 3:
            return _normalize(v.min(1))
        if style == 4:
            return _normalize(np.sin(v.sum(1)))
        return _normalize(v.prod(1))

    def mix(k):
        return _normalize(sum(rng.uniform(-1.0, 1.0) * term() for _ in range(int(k))))

    shared = mix(rng.integers(1, 4))
    baseline = mix(rng.choice([1, 2, 3, 6, 12, 20]))
    direction = mix(rng.choice([1, 1, 1, 2, 3, 5]))
    if rng.random() < 0.26:
        direction = shared
    selection = shared + rng.uniform(0.0, 1.4) * mix(rng.integers(1, 4))
    if rng.random() < 0.16:
        # Two nuisance products may contain shared operands. Either sign
        # and partial cancellation are possible.
        i, j, k = rng.choice(domain, 3, replace=False)
        selection = term([i, j])
        baseline = term([j, k])
        direction = term([i, k])
    prognostic = rng.uniform(-1.0, 1.0) * shared + baseline * rng.uniform(0.15, 1.4)
    if rng.random() < 0.12:
        prognostic *= 0.0
    freq = rng.uniform(-1.7, 1.7)
    beta = rng.uniform(-2.0, 2.0) if rng.random() > 0.22 else 0.0
    e = expit(freq + beta * selection[:n]).clip(0.025, 0.975)
    arm = np.r_[rng.random(n) < e, rng.random(query) < 0.5].astype(float)
    style = rng.random()
    shift = 0.0 if style < 0.20 or style > 0.80 else rng.uniform(-1.4, 1.4)
    strength = 0.0 if style < 0.40 else rng.choice([-1.0, 1.0]) * np.exp(rng.uniform(-2.8, 0.58))
    contrast = shift + strength * direction
    offset = rng.choice([0.0, 1.0, 0.5, rng.random()], p=[0.2, 0.2, 0.3, 0.3])
    movement = (arm - offset) * contrast
    level = rng.uniform(-2.4, 2.4)
    event = horizon = None
    if endpoint == "binary":
        link = rng.integers(4)
        if link == 0:
            # An additive risk difference with support ensured by construction.
            mean = (
                0.18 + 0.64 * expit(level + prognostic) + (arm - offset) * 0.175 * np.tanh(contrast)
            )
        elif link == 1:
            mean = -np.expm1(-np.exp(np.clip(level - 1.0 + 0.8 * prognostic + movement, -9.0, 4.0)))
        else:
            mean = expit(level + prognostic + movement)
        y = rng.random(m) < mean
    elif endpoint == "continuous":
        noise = rng.standard_t(6, m) * np.sqrt(2.0 / 3.0)
        if rng.random() < 0.55:
            noise *= 0.55 + 0.9 * expit(shared)
        y = rng.uniform(-120.0, 120.0) + np.exp(rng.uniform(-2.0, 2.0)) * (
            prognostic + movement * 0.7 + noise
        )
    else:
        horizon = float(rng.choice([180, 270, 365, 540, 730, 1095, 1825, 3650]))
        timescale = np.exp(np.clip(0.65 * level + 0.7 * prognostic + movement, -6.0, 5.0))
        style = rng.integers(3)
        if style == 0:
            t = timescale * np.exp(rng.uniform(0.4, 1.8) * rng.normal(size=m))
        elif style == 1:
            t = timescale * rng.exponential(size=m) ** rng.uniform(0.45, 2.0)
        else:
            cut = rng.uniform(0.1, 0.8)
            water = rng.exponential(size=m)
            late = np.exp(np.clip(0.4 * prognostic + rng.uniform(-1.1, 0.9) * movement, -4.0, 4.0))
            t = np.minimum(cut, water * timescale) + np.maximum(0.0, water - cut / timescale) * late
        censoring = arm[:n] * rng.uniform(-0.95, 0.95) + rng.uniform(-2.9, -0.25)
        if rng.random() < 0.54:
            censoring += rng.uniform(-1.4, 1.4) * shared[:n] * (arm[:n] - rng.uniform(-0.3, 1.0))
        stop = np.minimum(1.0, rng.exponential(size=n) * np.exp(-censoring.clip(-6.0, 1.0)))
        event = t[:n] <= stop
        y = horizon * np.minimum(t, 1.0)
        y[:n] = np.minimum(y[:n], horizon * stop)
    visible, dense = _measures(x, rng)
    s = Study(visible[:n], arm[:n], y[:n], visible[n:], str(endpoint), event, horizon, dense)
    return Episode(s, arm[n:].copy(), y[n:].copy())
