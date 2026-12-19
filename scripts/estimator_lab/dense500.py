"""Factual inputs for a separate high-dimensional generalization test.

Each source population has 500 coordinates. Compare direct measurements
with a random orthogonal rotation of the very same data. The number of
concentrated directions is used only by the experimental design.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit

from oci.estimator_lab.embedding import reduce_embedding
from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example
from .metrics import long, summary
from .mixed_panel import observe

LAWS = ("null", "constant", "one", "pair", "triple", "background")
DESIGN = tuple(product(range(2), ("sign", "normal"), (16, 40), (0, 1), (5000, 20000)))


def rng_for(index, *keys):
    return np.random.default_rng([714864, abs(index), int(index < 0), *keys])


def population(i, d=500, q=512):
    _, kind, k, obs, n = DESIGN[abs(i) % len(DESIGN)]
    if d < k + 4:
        raise ValueError("not enough variables for the planned design")
    rng = rng_for(i)
    z = rng.normal(size=(n + q, d))
    if kind == "sign":
        z[:, :k] = np.sign(z[:, :k]) + 0.16 * rng.normal(size=(n + q, k))
    z[:, :k] *= rng.uniform(1.7, 3.8, size=k)
    # Avoid conveying the list of concentrated coordinates in column order.
    direct = z[:, rng.permutation(d)]
    orth = np.linalg.qr(rng.normal(size=(d, d)))[0]
    dense = direct @ orth
    c, t, width, info = reduce_embedding(dense[:n], dense[n:], d, "auto")
    compressed = np.vstack([c, t])
    meta = {
        "block": i,
        "kind": kind,
        "obs": obs,
        "n": n,
        "original_width": d,
        "concentrated": k,
        "retained": width,
        "energy": info["variance_fraction"],
    }
    return z, meta, {"measured": (direct, 0), "rotated": (compressed, width)}


def labels(i, z, meta):
    k = meta["concentrated"]
    n = meta["n"]
    for j, law in enumerate(LAWS):
        rng = rng_for(i, j, 1)
        a, b, c, m, f, g, u = np.sign(z[:, rng.choice(k, 7, replace=False)]).T
        other = np.sign(z[:, rng.integers(k, z.shape[1])])
        term = {
            "null": 0.0,
            "constant": 0.0,
            "one": a,
            "pair": a * b,
            "triple": a * b * c,
            "background": other,
        }[law]
        shift = 0.0 if law == "null" else rng.uniform(-0.105, 0.105)
        beta = rng.choice([-1.0, 1.0]) * rng.uniform(0.051, 0.172)
        effect = shift + beta * term
        intercept = rng.uniform(0.22, 0.78)
        cap = min(intercept, 1 - intercept) - 0.5 * (abs(shift) + abs(beta))
        base = intercept + min(0.18, cap) * rng.uniform(0.55, 0.95) * (
            0.5 * f + 0.3 * m * u + 0.2 * g
        )
        tilt = rng.uniform(-1.0, 1.0)
        if meta["obs"]:
            tilt = (
                tilt
                + rng.uniform(0.7, 1.45) * f
                + rng.uniform(0.6, 1.4) * m * u
                + 0.45 * g
                - 0.22 * a
            )
        probability = 0.04 + 0.92 * expit(tilt)
        arm = rng.binomial(1, np.broadcast_to(probability, (len(z),))[:n])
        endpoints = base[:, None] + np.asarray(effect).reshape(-1, 1) * np.array([-0.5, 0.5])
        for ot in ENDPOINTS:
            y, target, unit, event, horizon = observe(ot, rng, arm, endpoints[:n], endpoints[n:])
            yield {"ot": ot, "law": law}, arm, y, event, horizon, target, unit


def studies(i):
    z, settings, inputs = population(i)
    for item, a, y, event, horizon, truth, unit in labels(i, z, settings):
        for view, (data, embedded) in inputs.items():
            n = settings["n"]
            study = Study(data[:n], a, y, data[n:], item["ot"], event, horizon, embedded)
            label = dict(**item, **settings, p=data.shape[1], view=view)
            yield Example(study, truth, unit, label)


def analyze(a):
    d = long([a.scores / f"block_{i}.jsonl" for i in range(len(DESIGN))])
    x = d[d.method == a.model].copy()
    keys = ["block", "ot", "law"]
    if (
        len(x) != len(DESIGN) * len(LAWS) * 6
        or x.duplicated(keys + ["view"]).any()
        or x.groupby(keys).size().min() != 2
    ):
        raise ValueError("unpaired cases")
    np.testing.assert_allclose(x.groupby(keys).dvar.std(), 0.0, atol=1.0e-9)
    a.out.mkdir(exist_ok=False, parents=True)
    x[["block", "obs", "kind", "n", "concentrated", "retained", "energy"]].drop_duplicates().to_csv(
        a.out / "ranks.csv", index=False
    )
    for path, frame, other in [
        ("all", x, []),
        ("size", x, ["n"]),
        ("source", x, ["kind"]),
        ("assignment", x, ["obs"]),
        ("effects", x, ["kind", "law"]),
        ("laws", x, ["law"]),
        ("detailed", x, ["kind", "law", "n"]),
        ("concentrated", x[x.law != "background"], ["kind", "n"]),
        ("three", x[x.law == "triple"], ["kind", "concentrated", "n"]),
        ("observed", x, ["block", "law"]),
    ]:
        summary(frame, keys=["ot", "view", *other]).to_csv(a.out / (path + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--scores", type=Path, default=Path("lab/dense500_bfull"))
    p.add_argument("--out", type=Path, default=Path("lab/dense500_final"))
    analyze(p.parse_args())
