"""Factual supervision for interpreting representations of synthetic notes.

Patient characteristics choose probabilities inside the simulation only.
The fitting pipeline receives a Study and a separate randomized response
sample from the same study. No variable name, private clinical value or
law parameter is included in that interface.
"""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

from oci.estimator_lab.study import ENDPOINTS, Study

from . import chart_trials, history_contexts
from .chart_sequences import PRIMARY
from .confirm_models import digest
from .training_data import Episode

DEV_GROUP = "pancreas_q03"


def observe(x, z, n, rng, *, endpoint):
    """Draw outcomes for just one treatment per record.

    x contains computed text features. z is private to this routine and
    is arranged measurements by patient. Trial effects can include one
    or multiple terms, each of order at most three before response links.
    """
    if not 16 <= n < len(x) or z.shape[1] != len(x) or endpoint not in ENDPOINTS:
        raise ValueError("incompatible history panel or endpoint")

    def draw():
        return chart_trials.function(z, rng)

    def signed(lo, hi):
        return rng.choice([-1.0, 1.0]) * rng.uniform(lo, hi)

    shared = draw()
    risk = signed(0.0, 1.6) * shared + signed(0.0, 1.4) * draw()
    if rng.random() < 0.08:
        risk = np.zeros(len(x))
    level = rng.uniform(-1.9, 1.9)
    mode = rng.random()
    if mode < 0.25:
        choice = np.zeros(n)
    else:
        a0 = shared if mode < 0.82 else draw()
        choice = signed(0.3, 1.7) * a0[:n] + signed(0.0, 1.0) * draw()[:n]
    p = expit(rng.uniform(-2.2, 2.2) + choice)
    # Only the context has observational assignment. Coins for the
    # separate responses are independent of everything about the patient.
    a = np.concatenate([rng.random(n) < p, rng.integers(0, 2, len(x) - n)]).astype(float)
    kind = rng.random()
    mu = 0.0 if kind < 0.20 or kind > 0.78 else signed(0.04, 1.1)
    scale = 0.0 if kind < 0.34 else signed(0.07, 1.65)
    direction = shared if rng.random() < 0.18 else draw()
    contrast = mu + scale * direction
    delta = contrast * (a - rng.choice([0.0, 0.5, 1.0, rng.uniform()]))
    h = event = None
    if endpoint == "binary":
        style = rng.integers(4)
        if style == 0:
            pr = 0.21 + 0.58 * expit(level + risk) + 0.19 * (a - 0.5) * np.tanh(contrast) * 2
        elif style == 1:
            pr = ndtr(0.6 * (level + risk + delta))
        else:
            pr = expit(level + risk + delta)
        response = (rng.random(len(x)) < pr).astype(float)
    elif endpoint == "continuous":
        noise = (
            rng.normal(size=len(x))
            if rng.random() < 0.65
            else rng.standard_t(5, len(x)) * np.sqrt(0.6)
        )
        if rng.random() < 0.3:
            noise *= 0.6 + 0.8 * expit(shared)
        response = rng.uniform(-35.0, 35.0) + np.exp(rng.uniform(-1.8, 1.8)) * (
            risk + rng.uniform(0.34, 0.95) * delta + noise * rng.uniform(0.6, 1.5)
        )
    else:
        # Piecewise exponential event distribution, optional delay or
        # reversal. The randomized responses have complete follow-up.
        h = float(rng.choice([90, 365, 730, 1095, 1825, 3650]))
        cut = rng.uniform(0.12, 0.82)
        rates = np.exp(
            np.clip(
                [
                    level + 0.67 * risk + signed(0.0, 1.2) * delta,
                    level + rng.uniform(0.18, 0.9) * risk + signed(0.1, 1.1) * delta,
                ],
                -5.0,
                5.0,
            )
        )
        t = rng.exponential(size=len(x))
        time = np.minimum(cut, t / rates[0]) + np.maximum(0.0, t - cut * rates[0]) / rates[1]
        censor = rng.uniform(0.025, 1.45, 2)[a[:n].astype(int)]
        if rng.random() < 0.45:
            censor *= np.exp(np.clip(signed(0.0, 0.75) * shared[:n], -1.0, 1.0))
        end = np.minimum(1.0, rng.exponential(size=n) / censor)
        event = (time[:n] <= end).astype(float)
        response = h * np.minimum(time, 1.0)
        response[:n] = np.minimum(response[:n], h * end)
    if min(a[:n].sum(), n - a[:n].sum()) < 5:
        return None
    study = Study(x[:n], a[:n], response[:n], x[n:], endpoint, event, h)
    return Episode(study, a[n:].copy(), response[n:].copy())


class Source:
    """Keep validation patients disjoint from all fitting study episodes."""

    def __init__(self, directory, root):
        groups = history_contexts.select(root)
        table = np.load(root / "train" / "documented.fp64.npy", mmap_mode="r", allow_pickle=False)
        self.samples = {False: [], True: []}
        self.meta = {
            "version": 1,
            "training": [],
            "validation": [],
            "implementation": {
                f.name: digest(f)
                for f in (
                    Path(__file__),
                    Path(history_contexts.__file__),
                    Path(chart_trials.__file__),
                )
            },
            "table": digest(root / "train" / "documented.fp64.npy"),
            "representations": {},
        }
        patients = set()
        for i, (name, rows) in enumerate(groups):
            if patients.intersection(rows):
                raise ValueError("overlapping patient populations")
            patients.update(rows)
            held = name == DEV_GROUP
            self.meta["validation" if held else "training"].append(name)
            for n in history_contexts.COUNTS:
                file = directory / f"{name}_{n}.npz"
                sha = digest(file)
                if json.loads(file.with_suffix(".json").read_text())["result"] != sha:
                    raise ValueError("representation hash mismatch")
                self.meta["representations"][file.name] = sha
                c, q = history_contexts.partition(len(rows), i, n)
                ids = rows[np.r_[c, q]]
                with np.load(file) as f:
                    if str(f["reader"]) != PRIMARY or int(f["n"]) != n:
                        raise ValueError("changed history representation")
                    np.testing.assert_array_equal(ids, f["rows"])
                    x = f["x"]
                    if len(x) != len(ids) or not np.isfinite(x).all():
                        raise ValueError("invalid encoder output")
                self.samples[held].append((x, chart_trials.measures(table[ids]), n))
        if not all(self.samples.values()):
            raise ValueError("both training and validation populations required")

    def draw(self, index, *, held):
        rng = np.random.default_rng([48130071, index])
        panel = self.samples[held]
        args = panel[int(rng.integers(len(panel)))]
        endpoint = str(rng.choice(ENDPOINTS, p=[0.4, 0.3, 0.3]))
        return observe(*args, rng, endpoint=endpoint)
