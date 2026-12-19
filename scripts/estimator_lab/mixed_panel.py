"""Evaluate the same reader on narrative information and dispersed word clues.

Additional development diagnostic. Use no supplied feature names in estimation.
The generator has access to documented fields, the analytic posterior from
the text intervention and hidden states. Only this module uses those values.
"""

from pathlib import Path

import numpy as np

from oci.estimator_lab.study import ENDPOINTS, Study

from .clean_panel import inputs
from .clean_panel import studies as clean
from .development import Example
from .history import DEVELOP
from .mixed_inputs import N, added

LAWS = ("null", "constant", "one", "three", "joint", "shared")


def features(i, root=Path("lab/mixed_words")):
    with np.load(root / (DEVELOP[i] + ".npz"), allow_pickle=False) as data:
        with np.load(Path("lab/clean") / (DEVELOP[i] + ".npz"), allow_pickle=False) as before:
            if not np.array_equal(data["rows"], before["rows"]):
                raise ValueError("patient mismatch")
        n = int(data["width"])
        x = data["matrix"]
        if n == 0:
            raise ValueError("no factors")
        return x[:, :-n], x[:, -n:], data["plain"]


def augmented(i):
    def read(index):
        y, names, data = inputs(index)
        data["factors"] = features(index)[2]
        return y, names, data

    yield from clean(i, views=("large+pairs+visits+factors",), reader=read)


def observe(ot, rand, a, prob, means):
    n = len(a)
    p = prob[np.arange(n), a]
    if not all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in (prob, means)):
        raise ValueError("impossible response")
    unit = 1.0
    h = e = None
    if ot == "binary":
        y = rand.binomial(1, p)
    elif ot == "continuous":
        unit = rand.uniform(0.4, 6.0)
        center = rand.uniform(-1.0, 10.0)
        y = center + unit * (5.0 * (p - 0.5) + rand.normal(size=n))
        means = center + unit * 5.0 * (means - 0.5)
    elif ot == "rmst":
        h = unit = float(rand.choice([180, 365, 730, 1825]))
        early = rand.uniform(0.25, 0.50)
        late = rand.uniform(0.65, 0.94)
        event = np.where(
            rand.random(n) < p, rand.uniform(late, 1.35, n), rand.uniform(0.0, early, n)
        )
        censor = np.where(
            rand.random(n) < rand.uniform(0.12, 0.37, 2)[a], rand.uniform(0.15, 1.0, n), 1.0
        )
        y = np.minimum(censor, event) * h
        e = event <= censor
        means = h * (
            (1.0 - means) * early * 0.5 + means * (1.0 - 0.5 * (1.0 - late) ** 2 / (1.35 - late))
        )
    else:
        raise ValueError(ot)
    return y, means, unit, e, h


def population(i, law):
    record = added(i)
    raw, _names, _ = inputs(i)
    columns = raw[:, 70:]
    z = np.flatnonzero(np.isfinite(columns).all(0) & (columns[:N].std(0) > 0.1))
    rng = np.random.default_rng([190111, i, LAWS.index(law)])
    u, v, c = columns[:, rng.choice(z, 3, replace=False)].T
    if not np.isin([u, v, c], [0.0, 1.0]).all():
        raise ValueError("need binary measurements")
    u, v, c = 2 * u - 1, 2 * v - 1, 2 * c - 1
    if len(u) != len(record.mean):
        raise ValueError("inconsistent size")
    level = rng.uniform(0.28, 0.72)
    sign = rng.choice([-1.0, 1.0])
    selection = rng.uniform(0.35, 0.65)
    prognostic = rng.uniform(0.075, 0.14)
    constant = 0.0 if law == "null" else rng.uniform(-0.065, 0.065)
    size = sign * rng.uniform(0.08, 0.185)

    def surfaces(values):
        w = values.astype(float)
        # Use the same prognostic and treatment-confounding measurements
        # in each law. Interactions in 'shared' can involve both.
        base = level + prognostic * (
            0.35 * c + 0.20 * v + 0.30 * w[:, 3] + 0.15 * w[:, 4] * w[:, 5]
        )
        change = {
            "one": w[:, 0],
            "three": w[:, 0] * w[:, 1] * w[:, 2],
            "joint": u * w[:, 0] * w[:, 1],
            "shared": 0.6 * w[:, 3] * c + 0.4 * v * w[:, 4] * w[:, 5],
        }.get(law, 0.0)
        return base[:, None] + (constant + size * np.asarray(change)[..., None]) * np.array(
            [-0.5, 0.5]
        )

    # Selection based on original clinical findings and information in
    # the new documents. No unobserved state is needed by the clinician.
    w = record.mean
    e = selection + min(selection, 1.0 - selection) * (
        0.34 * c + 0.28 * w[:, 3] + 0.17 * v * w[:, 4]
    )
    a = rng.binomial(1, e[:N])
    return a, surfaces(record.truth)[:N], surfaces(w)[N:]


def studies(i):
    original, extra, _ = features(i)
    for j, law in enumerate(LAWS):
        a, prob, means = population(i, law)
        for k, ot in enumerate(ENDPOINTS):
            rng = np.random.default_rng([604096, i, j, k])
            y, truth, unit, event, horizon = observe(ot, rng, a, prob, means)
            for name, x in [
                ("default", original),
                ("augmented", np.column_stack([original, extra])),
            ]:
                s = Study(x[:N], a, y, x[N:], ot, event, horizon)
                info = {
                    "view": name,
                    "law": law,
                    "seed": i,
                    "cohort": DEVELOP[i],
                    "ot": ot,
                    "n": N,
                    "p": x.shape[1],
                }
                yield Example(s, truth, unit, info)
