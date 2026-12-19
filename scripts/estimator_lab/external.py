"""Confirmation populations reserved for a frozen model.

Only the evaluator imports this module. The response surfaces are sums of
bounded functions of at most three underlying traits. There are no imported
training generators. Return the observational interface and evaluator's
quantities separately. Negative block numbers are for software tests.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example

LAW = ("null", "constant", "one", "two", "three")
SETTINGS = ((1280, 64), (2048, 500), (5000, 96), (20000, 64))
BLOCKS = 48


def rng(i, *keys):
    return np.random.default_rng([127533948, abs(int(i)), int(i < 0), *keys])


def tensor(states, levels, source):
    """Multidimensional lookup with zero uniform margins on every axis."""
    shape = (levels,) * states.shape[1]
    value = source.uniform(-1.0, 1.0, shape)
    for k in range(len(shape)):
        value -= value.mean(axis=k, keepdims=True)
    value /= np.maximum(1.0e-7, np.max(np.abs(value)))
    return value[tuple(states.T)]


def setup(i):
    """A full factorial over size, measurement, selection and variable type."""
    row = abs(i) % BLOCKS
    n, p = SETTINGS[row % 4]
    return (
        n,
        p,
        ("binary", "ordinal", "smooth")[row // 16],
        bool((row // 4) % 2),
        bool((row // 8) % 2),
    )


@dataclass
class Fields:
    matrix: np.ndarray
    codes: np.ndarray
    levels: int
    base: np.ndarray
    preference: np.ndarray
    followup: np.ndarray


def covariates(i, n, p, kind):
    source = rng(i, 10)
    levels = {"binary": 2, "ordinal": 3, "smooth": 4}[kind]
    # Hidden and structured measurements. Conditional mechanism cells
    # are never transmitted, even for the continuous measurements.
    u = source.random((n, p))
    code = (levels * u[:, :9]).astype(int)
    if kind == "smooth":
        x = ndtri(np.clip(u, 1.0e-10, 1.0 - 1.0e-10))
    else:
        x = np.floor(levels * u) - (levels - 1) / 2.0
        x /= np.sqrt((levels**2 - 1.0) / 12.0)
    # Correlate some distractors without changing the relevant traits.
    for j in range(36, p, 4):
        x[:, j] = 0.68 * x[:, j - 1] + np.sqrt(1.0 - 0.68**2) * x[:, j]
    conf = tensor(code[:, 3:5], levels, source)
    single = tensor(code[:, 5:6], levels, source)
    clinical = tensor(code[:, 6:9], levels, source)
    components = np.column_stack([conf, single, clinical])
    base = components @ source.dirichlet([1.8, 1.4, 1.1])
    weights = source.dirichlet([2.0, 1.5, 0.6]) * source.choice([-1.0, 1.0], size=3)
    preference = components @ weights
    weight = source.uniform(0.25, 0.9)
    followup = weight * single + (1.0 - weight) * tensor(code[:, :1], levels, source)
    return Fields(x, code, levels, base, preference, followup)


def representations(fields, i, corrupt):
    source = rng(i, 20)
    x = fields.matrix
    n, p = x.shape
    # In half the cases one modifier and one source of confounding
    # are observed as ordinary table columns alongside the vector.
    spans = np.arange(32)
    if (i // 4 + i // 8 + i // 16) % 2:
        spans[[1, 4]] = [32, 33]
    other = source.permutation(np.setdiff1d(np.arange(p), spans))
    table = x[:, other].copy()
    # A positive R diagonal removes the implementation-dependent sign
    # convention of QR. The resulting orthogonal basis is Haar distributed.
    basis, tri = np.linalg.qr(source.standard_normal((32, 32)))
    basis *= np.where(np.diag(tri) < 0.0, -1.0, 1.0)
    vector = x[:, spans] @ basis
    if corrupt:
        # Same true study, different information available at prediction.
        missing = source.uniform(0.04, 0.19)
        table[source.random(table.shape) < missing] = np.nan
        sd = source.uniform(0.16, 0.46)
        vector = np.arctan(vector + source.normal(0.0, sd, vector.shape))
        vector[source.random(n) < source.uniform(0.01, 0.1)] = np.nan
    yield "typed", x[:, source.permutation(p)], 0
    yield "encoded", np.column_stack([table, vector]), 32


def surfaces(base, z, law, source):
    """Two bounded, direct response surfaces. Never clip a patient effect."""
    m = source.uniform(0.11, 0.89)
    offset = (
        0.0
        if law == "null"
        else source.choice([-1.0, 1.0]) * source.uniform(0.015, 0.62) * min(m, 1.0 - m)
    )
    intercept = np.asarray([m - 0.5 * offset, m + 0.5 * offset])
    r = min(intercept.min(), 1.0 - intercept.max())
    # Share a portion of the prognosis and treatment function in some studies.
    common = source.uniform(-0.48, 0.48)
    prog = (1.0 - abs(common)) * base + common * z
    weight = source.uniform(0.17, 0.61)
    # Mix weak and strong signals on an absolute scale. The available
    # probability mass bounds the whole surface, before drawing any outcomes.
    magnitude = source.choice([-1.0, 1.0]) * np.exp(source.uniform(np.log(0.022), np.log(0.28)))
    placement = source.uniform(0.0, 1.0)
    by_arm = np.array([-placement, 1.0 - placement])
    by_arm /= np.max(abs(by_arm))
    amp = np.sign(magnitude) * min(
        0.97 * (1.0 - weight) * r, abs(magnitude) / (by_arm[1] - by_arm[0])
    )
    risk = intercept + weight * r * prog[:, None] + amp * by_arm * z[:, None]
    if not (np.min(risk) > 0.0 and np.max(risk) < 1.0):
        raise ArithmeticError("invalid bounded law")
    return risk, prog, by_arm


def factual(ot, a, source, risk, base, by_arm, z, law, followup):
    """Draw one response only. Closed-form conditional means go to scoring."""
    n = len(a)
    idx = np.arange(n), a
    event = horizon = None
    if ot == "binary":
        target = risk
        y = source.random(n) < target[idx]
        unit = 1.0
    elif ot == "continuous":
        unit = np.exp(source.uniform(-1.7, 2.2))
        shift = 0.0 if law == "null" else source.uniform(-1.6, 1.6)
        gain = source.uniform(0.25, 1.75) * source.choice([-1.0, 1.0])
        target = source.uniform(-10.0, 26.0) + unit * (
            source.uniform(0.55, 2.25) * base[:, None]
            + shift * (np.arange(2) - 0.5)
            + gain * z[:, None] * by_arm
        )
        # Unit-variance centered skew noise with a bounded conditional multiplier.
        k = source.uniform(0.55, 4.5)
        residual = (source.gamma(k, size=n) - k) / np.sqrt(k)
        y = target[idx] + unit * (1.0 + source.uniform(-0.55, 0.55) * followup[:n]) * residual
    elif ot == "rmst":
        # A treatment changes the mixture of two time distributions. Even
        # with the same mixture mean it can change the shape within a group.
        unit = horizon = float(source.choice([120, 365, 548, 1095, 1825]))
        early, late = source.uniform(0.07, 0.32), source.uniform(0.65, 0.91)
        after = source.uniform(0.33, 0.8)
        mlate = after + (1.0 - after) * late
        target = unit * (early + (mlate - early) * risk)
        second = source.random(n) < risk[idx]
        m = np.where(second, late, early)
        precision = source.uniform(3.0, 16.0, size=2)
        if law == "null":
            precision[1] = precision[0]
        k = precision[a]
        t = source.beta(m * k, (1.0 - m) * k)
        t[second & (source.random(n) < after)] = 1.2
        flag = (
            source.uniform(-0.4, 1.4)
            + source.uniform(-1.6, 1.6) * (2 * a - 1)
            + source.uniform(-1.2, 1.2) * followup[:n]
        )
        c = np.where(
            source.random(n) < 0.15 + 0.81 * ndtr(flag), 1.0, source.beta(1.45, 1.1, size=n)
        )
        event = t <= c
        y = unit * np.minimum(t, c)
    else:
        raise ValueError("unknown endpoint")
    return y, event, horizon, target, unit


def laws(i, f, n, obs):
    for j, law in enumerate(LAW):
        source = rng(i, 30, j)
        z = np.zeros(len(f.base)) if j < 2 else tensor(f.codes[:, : j - 1], f.levels, source)
        intercept = source.uniform(-1.5, 1.5)
        treatment = intercept
        if obs:
            associated = (
                z
                if j >= 2 and source.random() < 0.5
                else tensor(f.codes[:, : source.integers(1, 4)], f.levels, source)
            )
            treatment = (
                treatment
                + source.uniform(0.45, 1.9) * f.preference[:n]
                + source.uniform(-1.0, 1.0) * associated[:n]
            )
        chance = 0.035 + 0.93 * ndtr(treatment)
        a = (source.random(n) < chance).astype(int)
        risk, base, by_arm = surfaces(f.base, z, law, source)
        for k, ot in enumerate(ENDPOINTS):
            recorded = factual(ot, a, rng(i, 40, j, k), risk, base, by_arm, z, law, f.followup)
            yield law, ot, a, recorded


def studies(i, *, q=384, small=False):
    if i >= BLOCKS or (small and i >= 0):
        raise ValueError("use negative indices for software tests")
    n, p, kind, obs, corrupt = setup(i)
    if small:
        n, p = 320, 40
    f = covariates(i, n + q, p, kind)
    views = list(representations(f, i, corrupt))
    for law, ot, a, (y, ev, h, target, unit) in laws(i, f, n, obs):
        for label, x, embedded in views:
            s = Study(x[:n], a, y, x[n:], ot, ev, h, embedded)
            yield Example(
                s,
                target[n:].copy(),
                unit,
                {
                    "block": i,
                    "n": n,
                    "p": p,
                    "law": law,
                    "ot": ot,
                    "obs": int(obs),
                    "kind": kind,
                    "distort": int(corrupt),
                    "view": label,
                },
            )
