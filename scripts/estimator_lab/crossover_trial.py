"""Evaluation-only studies with different sources of prognostic and treatment signal.

The scorer can access synthetic clinical characteristics and exact histories.
A predictor receives only pre-index representations and observed treatment,
response and follow-up data supplied separately through Study.
"""

from dataclasses import replace

import numpy as np
from scipy.special import expit

from . import path_study, transport_trial
from . import reader_trials as trial

MIXED = (
    "zero",
    "link",
    "recent_change",
    "static",
    "sum",
    "product",
    "thresholds",
    "graded",
)
FAMILIES = {"table": transport_trial.LAWS, "series": path_study.LAWS, "mixed": MIXED}
REPEATS = {"table": 2, "series": 1, "mixed": 1}


def design():
    """The static comparison repeats an existing exploratory exercise exactly."""
    return [
        (name, r, k)
        for name, laws in FAMILIES.items()
        for r in range(REPEATS[name])
        for k in laws
    ]


def static(x, n, site, repeat, law, endpoint, policy):
    if policy not in trial.POLICIES:
        raise ValueError("unknown assignment")
    seed = repeat * 6 + site
    study = transport_trial.make(x, n, seed, law)
    obs = transport_trial.observe(study, n, seed, endpoint, policy == "observed")
    labels = {
        "law": law,
        "ot": endpoint,
        "policy": policy,
        "repeat": repeat,
        "censor": obs.labels["censor"],
        "size": "original",
        "horizon": obs.horizon,
        "treated": float(obs.a.mean()),
    }
    return trial.Draw(
        obs.a, obs.y, obs.event, obs.horizon, obs.target, obs.unit, labels
    )


def temporal(data, site, law):
    """Keep the time summaries, redraw which clinical measurements drive them."""
    j = path_study.LAWS.index(law)
    g = np.random.default_rng([437351283, site, j])
    reordered = replace(data, z=data.z[:, g.permutation(data.z.shape[1])])
    surface = path_study.mechanism(reordered, site, law)
    return replace(surface, seed=(30152365, site, j, 0))


def mixed(x, data, site, law):
    if not 0 <= site < 6 or len(x) != len(data.z) or x.shape[1] != 70:
        raise ValueError("inconsistent transfer sample")
    index = MIXED.index(law)
    seed = (83771209, site, index, 0)
    g = np.random.default_rng(seed)
    n = data.n
    # Use a baseline characteristic, deliberately excluding the 30 columns
    # of temporal summaries in the documented table.
    z, _ = transport_trial.fractions(x[:, :40], n)
    static = g.choice(z.shape[1], size=7, replace=False)
    dates = g.choice(data.z.shape[1], size=8, replace=False)

    def standardize(a):
        return trial.normalize(trial.normalize(a, n).clip(-2.6, 2.6), n).clip(-3, 3)

    def baseline(j):
        # Random slope, direction and breakpoint even within a mechanism.
        value = z[:, static[j]]
        a = np.tanh(g.uniform(3.0, 9.0) * (value - g.uniform(0.23, 0.77)))
        return g.choice([-1.0, 1.0]) * standardize(a)

    def series(j, k):
        return data.z[:, dates[j], k] * g.choice([-1.0, 1.0])

    def step(a):
        return standardize(
            (a > np.quantile(a[:n], g.uniform(0.35, 0.65))).astype(float)
        )

    u, v, w = baseline(0), series(0, 1), series(1, 2)
    if law in ("zero", "link"):
        effect = np.zeros(len(x))
    elif law == "recent_change":
        effect = v
    elif law == "static":
        effect = u
    elif law == "sum":
        effect = g.uniform(0.35, 1.25) * u + v
    elif law == "product":
        effect = u * v
    elif law == "thresholds":
        effect = step(u) * step(v) * step(w)
    else:
        effect = np.tanh(
            u * (v + g.uniform(0.4, 1.0) * w)
            + g.uniform(0.3, 1.2) * v * w
            + g.normal() * 0.4 * u * v * w
        )
    if law not in ("zero", "link"):
        effect = standardize(effect)

    # Cross the sources of effect variation and confounding within studies.
    if law == "recent_change":
        shared = standardize(baseline(1) + g.normal() * 0.5 * baseline(2) * baseline(3))
        independent = baseline(4)
        extra = baseline(5)
        separate = baseline(6)
    elif law == "static":
        shared = standardize(
            series(2, 1) + g.normal() * 0.5 * series(3, 0) * series(4, 2)
        )
        independent = series(5, 0)
        extra = series(6, 3)
        separate = series(7, 2)
    else:
        shared = standardize(
            baseline(1)
            + g.uniform(0.35, 1.35) * series(2, 1)
            + g.normal() * 0.45 * baseline(2) * series(3, 0)
        )
        independent = baseline(3) * series(4, 3)
        extra = series(5, 2)
        separate = baseline(4)
    risk = standardize(
        g.uniform(0.4, 1.3) * shared + g.uniform(0.2, 0.9) * independent + 0.55 * extra
    )
    drive = standardize(
        g.choice([-1.0, 1.0]) * shared
        + g.normal() * 0.3 * independent
        + 0.55 * separate
    )
    rate = g.uniform(0.17, 0.83)
    eta = g.uniform(0.55, 1.85) * drive[:n]
    pi = 0.035 + 0.93 * expit(eta + trial.intercept(eta, rate, 0.035))
    tier = "small" if (index + site) % 2 == 0 else "large"
    return trial.Surface(
        n, seed, risk, effect, pi, rate, shared, law, "zero" if law == "zero" else tier
    )


def generate(name, repeat, law, site, x, paths):
    if (name, repeat, law) not in design() or not 0 <= site < 6:
        raise ValueError("unknown trial")
    if name == "series":
        surface = temporal(paths, site, law)
    if name == "mixed":
        surface = mixed(x, paths, site, law)
    for ot in trial.ENDPOINTS:
        first = None
        for policy in trial.POLICIES:
            if name == "table":
                case = static(x, paths.n, site, repeat, law, ot, policy)
            else:
                case = trial.observe(surface, ot, policy)
            if first is None:
                first = case.target
            np.testing.assert_array_equal(first, case.target)
            yield ot, policy, case
