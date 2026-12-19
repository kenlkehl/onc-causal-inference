"""Transfer test for discovery from weak clues with imperfect factorization.

Only this evaluator can integrate over states. The estimation program sees
two shuffled word collections, an assignment and its measured outcome.
Use negative blocks for software tests.
"""

import argparse
import json
import time
import warnings
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from oci.estimator_lab.incidence import WordFactors
from oci.estimator_lab.posterior import GRID, Observations, predict
from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example
from .hints import alignment, anonymous
from .metrics import fingerprint, score

COUNT = 24
DESIGNS = ("uneven", "related", "overlap", "both")
LAWS = ("zero", "constant", "conjunction", "surface")


def source(i, *keys):
    return np.random.default_rng([88003511, abs(i), int(i < 0), *keys])


@dataclass
class Population:
    records: list
    states: np.ndarray
    index: np.ndarray
    posterior: np.ndarray
    n: int


def population(i, condition, n=4096, q=512):
    if condition not in DESIGNS:
        raise ValueError("invalid dispersion")
    gen = source(i, 1)
    k = int(gen.integers(7, 10))
    states = np.array(list(product((-1.0, 1.0), repeat=k)))
    odds = gen.uniform(-0.66, 0.66, k)
    rel = gen.uniform(0.27, 0.56, k) * gen.choice([-1, 1], k)
    # Independent but unequal prevalences or a correlated population.
    score = states @ odds
    if condition in ("related", "both"):
        score += (states * np.roll(states, 1, axis=1)) @ rel
    prior = softmax(score)
    latent = gen.choice(len(prior), size=n + q, p=prior)
    # No two factors must have the same number of clues or emission rates.
    counts = gen.integers(6, 14, size=k)
    active = np.repeat(np.arange(k), counts)
    slopes = gen.uniform(0.5, 1.85, size=len(active)) * gen.choice([-1, 1], len(active))
    baseline = gen.uniform(-1.35, 0.75, size=len(active))
    effect = states[:, active] * slopes
    side = (active + gen.integers(1, k, size=len(active))) % k
    shared = gen.random(size=len(active)) < 0.55
    nonlinear = gen.random(size=len(active)) < 0.5
    if condition in ("overlap", "both"):
        a = states[:, active]
        b = states[:, side]
        effect[:, shared] = ((0.55 * a + 0.92 * np.where(nonlinear, a * b, b)) * slopes)[:, shared]
    emit = expit(baseline + effect)
    used = gen.random((n + q, len(active))) < emit[latent]
    # Alternate spellings convey no further information once occurrence
    # is known. Marginalize analytically. Independent filler symbols and
    # shuffled order cancel in the likelihood.
    log_prob = np.log(prior) + np.log1p(-emit).sum(1) + used.astype(float) @ (baseline + effect).T
    posterior = softmax(log_prob, axis=1)
    spellings = gen.integers(1, 4, size=len(active))
    starts = np.cumsum(spellings) - spellings
    alternate = np.zeros_like(used, dtype=int)
    for j, num in enumerate(spellings):
        alternate[:, j] = starts[j] + gen.choice(
            num, size=n + q, p=gen.dirichlet(np.full(num, 1.6))
        )
    width = 512
    x = np.zeros((n + q, width), bool)
    rows, idx = np.nonzero(used)
    x[rows, alternate[rows, idx]] = True
    m = width - int(spellings.sum())
    x[:, -m:] = gen.random((n + q, m)) < gen.uniform(0.02, 0.46, m)
    vocab = anonymous(width)[gen.permutation(width)]
    records = []
    for row in x:
        terms = vocab[row]
        gen.shuffle(terms)
        j = int(gen.uniform(0.2, 0.8) * len(terms))
        records.append(
            [
                {"day_from_index": -12, "text": " ".join(terms[:j])},
                {"day_from_index": -7, "text": " ".join(terms[j:])},
            ]
        )
    return Population(records, states, latent, posterior, n)


def table(gen, z, order):
    ids = gen.choice(z.shape[1], size=order, replace=False)
    val = gen.uniform(-1.0, 1.0, size=2**order)
    val = val - val.mean()
    num = ((z[:, ids] > 0) @ (2 ** np.arange(order))).astype(int)
    return val[num] / max(1.0e-6, np.abs(val).max())


def probabilities(i, law, z):
    # Sums of small, independent random tables. Treatment can oppose
    # or align with baseline prognosis. Varying absolute effect shapes.
    g = source(i, 3, LAWS.index(law))
    b = np.column_stack([table(g, z, d) for d in (1, 1, 2, 3)]) @ g.dirichlet([1.0, 1.0, 1.0, 0.6])
    w = g.uniform(0.48, 0.97)
    b = b / max(1.0e-6, np.abs(b).max())
    r = w * g.choice([-1.0, 1.0]) * b + (1 - w) * table(g, z, int(g.integers(1, 4)))
    p = g.uniform(0.20, 0.80)
    preference = p + min(p, 1 - p) * g.uniform(0.60, 0.97) * r
    level = g.uniform(0.16, 0.84)
    scale = min(level, 1.0 - level)
    baseline = level + scale * g.uniform(0.34, 0.63) * b
    magnitude = min(0.24, scale * 0.65)
    if law == "zero":
        delta = np.zeros(len(z))
    elif law == "constant":
        delta = np.full(len(z), magnitude * g.choice([-1.0, 1.0]) * g.uniform(0.25, 1.0))
    elif law == "conjunction":
        order = 1 + abs(i) % 3
        ids = g.choice(z.shape[1], order, replace=False)
        sign = g.choice([-1.0, 1.0], size=order)
        trigger = np.all(z[:, ids] == sign, axis=1)
        delta = magnitude * g.choice([-1.0, 1.0]) * (trigger.astype(float) - g.uniform(0.10, 0.75))
    elif law == "surface":
        delta = magnitude * (
            np.column_stack([table(g, z, d) for d in (1, 2, 3)]) @ g.dirichlet([0.75, 1.0, 1.1])
        )
    else:
        raise ValueError("unknown response law")
    split = g.uniform(0.36, 0.64)
    # Guarantee valid probabilities before evaluating the response.
    delta *= min(
        1.0,
        0.99
        * scale
        * (1.0 - np.max(np.abs(baseline - level)) / scale)
        / (max(split, 1.0 - split) * max(1.0e-8, abs(delta).max())),
    )
    return preference, baseline[:, None] + delta[:, None] * (np.arange(2) - split)


def generate(i, people, law, ot, recorded):
    n = people.n
    g = source(i, 6, LAWS.index(law), ENDPOINTS.index(ot))
    e, mu = probabilities(i, law, people.states)
    p = people.posterior[:n] @ e if recorded else e[people.index[:n]]
    a = (g.random(n) < p).astype(int)
    value = mu[people.index[:n], a]
    horizon = event = None
    if ot == "binary":
        y = (g.random(n) < value).astype(float)
        unit = 1.0
    elif ot == "continuous":
        unit = float(g.uniform(0.5, 5.0))
        offset = float(g.uniform(-2.0, 4.0))
        amp = g.uniform(2.8, 6.4)
        y = offset + unit * ((value - 0.5) * amp + (g.exponential(size=n) - 1.0) * (0.50 + value))
        mu = offset + unit * (mu - 0.5) * amp
    else:
        horizon = unit = float(g.uniform(230.0, 1825.0))
        rates = np.array([g.uniform(2.0, 5.0), g.uniform(0.10, 0.8)])
        means = -np.expm1(-rates) / rates
        arm = (g.random(n) < value).astype(int)
        death = g.exponential(size=n) / rates[arm]
        stop = np.minimum(1.0, g.exponential(size=n) / g.uniform(0.08, 0.64, size=2)[a])
        event = (death <= stop).astype(int)
        y = unit * np.minimum(death, stop)
        mu = unit * (means[0] + mu * (means[1] - means[0]))
    return a, y, event, horizon, unit, people.posterior[n:] @ mu


def evaluate(i):
    for design in DESIGNS:
        people = population(i, design)
        n = people.n
        encoder = WordFactors.fit(people.records[:n], method="categorical")
        x = encoder.transform(people.records)
        width = x.shape[1]
        if not width:
            x = np.zeros((len(x), 1))
        track = alignment(people.posterior @ people.states, x, n)
        info = {
            "block": i,
            "design": design,
            "n": n,
            "width": width,
            "themes": people.states.shape[1],
            "retained": float((track**2).mean()),
        }
        basis = Observations.from_means(x[:n])
        for law, ot, report in product(LAWS, ENDPOINTS, (True, False)):
            a, y, event, h, unit, truth = generate(i, people, law, ot, report)
            s = Study(x[:n], a, y, x[n:], ot, event, h)
            outputs, weights = predict(s, prepared=basis)
            labels = dict(**info, law=law, ot=ot, obs="visible" if report else "hidden")
            ex = Example(s, truth, unit, labels)
            yield {
                "labels": labels,
                "assumed": float(weights @ GRID),
                "sha": fingerprint(ex),
                "scores": {method: score(v, ex) for method, v in outputs.items()},
            }


def run(a):
    if not 0 <= a.part < a.parts:
        raise ValueError("invalid worker")
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    for i in [-1] if a.smoke else range(a.part, COUNT, a.parts):
        out = a.out / f"block_{i}.jsonl"
        tmp = out.with_suffix(".tmp")
        if out.exists():
            raise FileExistsError(out)
        with warnings.catch_warnings(), tmp.open("x") as f:
            warnings.simplefilter("error", RuntimeWarning)
            for j, item in enumerate(evaluate(i), 1):
                f.write(json.dumps(item, allow_nan=False, default=lambda x: x.item()) + "\n")
                if not j % 24:
                    print(
                        i,
                        item["labels"]["design"],
                        item["labels"]["width"],
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
        tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--out", type=Path, default=Path("lab/word_shift"))
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
