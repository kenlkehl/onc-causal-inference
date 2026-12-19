"""Open development studies involving new disease-specific chart findings.

Use clinical variables only in the simulator and its measured reference.
The text readers never train on disease indicators or their names.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit, gamma, gammainc

from oci.estimator_lab.phrases import PhraseBasis
from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .notes_panel import BASIC


def normalize(x):
    return np.clip((x - x.mean()) / max(x.std(), 0.01), -3.0, 3.0)


def local(source, key, rows, method="contrast", width=32):
    with np.load(source / (key + ".npz"), allow_pickle=False) as d:
        if not np.array_equal(d["rows"], rows):
            raise ValueError("patient order changed")
        x = d["context"].astype(np.float32)
        fitter = PhraseBasis.learn(
            d["keys"], x, d["quality"], d["multiple"], method=method, width=width
        )
        return fitter.project(np.vstack([x, d["query"]]), d["keys"])


def observe(ot, rng, base, delta, a):
    n = len(a)
    index = np.arange(n), a.astype(int)
    h = event = None
    unit = 1.0
    response = base[:, None]
    if ot == "binary":
        truth = expit(response + delta)
        y = rng.random(n) < truth[index]
    elif ot == "continuous":
        unit = rng.uniform(0.6, 3.7)
        truth = rng.uniform(-4.0, 20.0) + unit * (response + 0.7 * delta)
        y = truth[index] + unit * rng.normal(size=n)
    else:
        h = unit = float(rng.choice([270, 730, 1825]))
        k = rng.uniform(0.8, 1.7, size=(1, 2))
        # Equal scales alone do not give equal restricted means when the
        # two Weibull shapes differ. Keep the null exactly treatment-free.
        if not np.any(delta):
            k[0, 1] = k[0, 0]
        scale = np.exp(np.clip(-0.64 * response + 0.85 * delta, -4.0, 3.0))
        truth = h * scale * gamma(1.0 / k) * gammainc(1.0 / k, (1.0 / scale) ** k) / k
        t = scale[index] * rng.exponential(size=n) ** (1.0 / k.ravel()[a.astype(int)])
        c = np.minimum(1.0, rng.exponential(size=n) * np.exp(0.5 + 0.65 * a))
        y = h * np.minimum(t, c)
        event = t <= c
    return truth, y, unit, event, h


def studies(
    i,
    views,
    root=Path("lab/rich_arrays"),
    features=Path("lab/history"),
    source=Path("lab/local"),
    *,
    inputs=None,
):
    """The local reader only needs patient histories in this cohort."""
    meta, _, _, groups = cohorts(root)
    key = DEVELOP[i]
    rows = selection(groups[key], i)
    n = 4096
    table = np.load(root / "train" / "documented.fp64.npy", mmap_mode="r")[rows]
    cols = meta["documented_columns"]
    basic = table[:, [cols.index(k) for k in BASIC]]
    flags = table[:, 70:]
    keep = np.isfinite(flags).all(0) & (flags.std(0) > 0.04)
    flags = flags[:, keep]
    if flags.shape[1] < 4:
        raise ValueError("need enough disease findings")
    output = {}
    cache = {} if inputs is None else inputs(key, rows)
    for name in views:
        blocks = []
        for token in name.split("+"):
            if token not in cache:
                if token == "table":
                    value = basic
                elif token == "recorded":
                    value = table
                elif token.startswith("phrase"):
                    _, method, width = token.split("_")
                    value = local(source, key, rows, method, int(width))
                else:
                    value = np.load(features / (token + ".npy"), mmap_mode="r")[rows]
                    if not np.isfinite(value).all():
                        raise ValueError("bad embedding")
                cache[token] = value
            blocks.append(cache[token])
        output[name] = np.column_stack(blocks)
    x = flags[:, np.random.default_rng(31722 + i).permutation(flags.shape[1])]
    z, b, c, f = [normalize(v) for v in x[:, :4].T]
    age = normalize(basic[:, 0])
    risk = normalize(basic[:, 2])
    baseline = 0.5 * age + 0.6 * risk + 0.68 * c + 0.52 * z
    selection_score = 0.38 * age + 0.65 * risk + 0.94 * z - 0.54 * f
    for j, law in enumerate(["null", "finding", "pair", "mixed", "triple"]):
        rng = np.random.default_rng([906173, i, j])
        obs = law in ("null", "pair", "mixed")
        a = rng.random(n) < expit(rng.uniform(-0.55, 0.55) + (selection_score[:n] if obs else 0.0))
        effect = [np.zeros_like(z), b, b * f, c * z * risk, b * z * f][j]
        zeta = normalize(np.tanh(0.7 * effect))
        contrast = (
            0.0 * zeta
            if j == 0
            else rng.uniform(-0.45, 0.45) + rng.choice([-1, 1]) * rng.uniform(0.6, 1.05) * zeta
        )
        delta = contrast[:, None] * (np.arange(2) - rng.uniform(0.15, 0.85))
        base = rng.uniform(-1.3, 1.3) + baseline * rng.uniform(0.75, 1.25)
        for ot in ENDPOINTS:
            target, y, unit, event, h = observe(ot, rng, base, delta, a)
            for view, matrix in output.items():
                info = {
                    "ot": ot,
                    "law": law,
                    "view": view,
                    "obs": int(obs),
                    "seed": i,
                    "cohort": key,
                    "p": matrix.shape[1],
                    "n": n,
                }
                s = Study(matrix[:n], a, y, matrix[n:], ot, event, h)
                yield Example(s, target[n:].copy(), unit, info)
