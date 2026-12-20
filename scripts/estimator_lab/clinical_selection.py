"""Selectively assigned treatment in six unsealed synthetic clinical populations.

A documentation table creates study assignments and responses. Its alternative
permuted use as a predictor always has a separate label. None of the derived
scores, the choice of factors or the true arm surfaces enter a fitted model.
"""

import numpy as np
from scipy.special import expit

from . import reader_trials as trial

LAWS = ("pair", "triple", "separate", "one", "modifier", "link")
REPEATS = 4
DOMAINS = ("common", "timing", "unique")


def ingredients(p, order):
    """Nonlinear functions of one factor from each domain, with a disjoint reserve."""
    chosen = []
    features = []
    for group in (*order, *order):
        j = p.choose(group, exclude=chosen)
        chosen.append(j)
        value = p.component(j)
        features.append(trial.normalize(value, p.n).clip(-2.5, 2.5))
    return tuple(features)


def mechanism(u, n, site, law, rep):
    if (
        law not in LAWS
        or not 0 <= rep < REPEATS
        or u.ndim != 2
        or u.shape[1] != 78
        or not 256 <= n < len(u)
        or not np.isfinite(u).all()
        or site not in range(6)
    ):
        raise ValueError("invalid development study")
    # Pair and separate share even the outcome noise and treatment coins.
    # The assignment probabilities are the only difference between them.
    seed = (380592, site, 1, rep)
    rng = np.random.default_rng(seed)
    p = trial.Population(u, n, rng)
    order = np.roll(DOMAINS, site + rep)
    for _ in range(80):
        a, b, c, u0, v0, w0 = ingredients(p, order)
        bilinear = a * b
        trilinear = bilinear * c
        distinct = u0 * v0
        if min(x[:n].std() for x in [bilinear, trilinear, distinct]) > 0.20:
            break
    else:
        raise ValueError("no sufficiently variable products")
    common = p.centered({"one": a, "triple": trilinear}.get(law, bilinear))
    select = p.centered(distinct) if law == "separate" else common
    risk = p.centered(
        common + rng.uniform(0.15, 0.65) * w0 + rng.uniform(0.15, 0.55) * c
    ).clip(-3.0, 3.0)
    signal = p.centered(
        0.60 * p.centered(trilinear) + 0.40 * p.centered(distinct)
    ).clip(-3.0, 3.0)
    sign = rng.choice([-1.0, 1.0])
    strength = (
        rng.uniform(0.78, 1.28) if (site + rep) % 2 == 0 else rng.uniform(1.45, 2.40)
    )
    eta = (
        sign * strength * select + rng.uniform(0.2, 0.55) * p.product(1) + 0.27 * w0
    )[:n]
    rate = (0.22, 0.40, 0.61, 0.78)[(rep + site) % 4]
    pi = 0.045 + 0.91 * expit(eta + trial.intercept(eta, rate, 0.045))
    target = {"one": "common", "modifier": "triple", "link": "link"}.get(law, "zero")
    level = (
        "zero" if target == "zero" else "small" if (site + rep // 2) % 2 else "large"
    )
    return trial.Surface(n, seed, risk, signal, pi, rate, common, target, level)


def expected_bias(surface, endpoint):
    """Large-sample difference under selection minus population mean effect."""
    m, unit = trial.scaled_means(surface, endpoint)
    m = m[: surface.n] / unit
    e = surface.policy
    return float(
        np.average(m[:, 1], weights=e)
        - np.average(m[:, 0], weights=1.0 - e)
        - np.mean(m[:, 1] - m[:, 0])
    )
