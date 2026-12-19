"""Can a held-out patient's phrasing be understood in a full chart?

Context statements alone determine the factors. Test the effect of
rejecting unlikely matches and protecting exact answers to a question.
No patient besides the case itself affects any out-of-context transfer.
"""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.incidence import categorical_groups
from oci.estimator_lab.language_bridge import bridge
from oci.estimator_lab.phrase_groups import alternatives, indicators
from oci.estimator_lab.shared_language import conditioned

from .narrative_language import read, vocab
from .oblique import simulate
from .prose_dev import diagnostic
from .report_inputs import N
from .reports_local import observed


def matrices(root, raw, i, mode, *, link=False):
    folder = root / mode / str(i)
    names, docs = read(root, i)
    terms = vocab(names, docs)
    with np.load(folder / "vectors.npz") as f:
        axes = f["axes"]
        batch = int(f["batch"])
        identifier = sha256(json.dumps(terms).encode() + axes.tobytes()).hexdigest()
        if str(f["identifier"]) != identifier or len(axes) != len(names):
            raise ValueError("wrong vectors")
    v, keys = observed(i, raw)
    keep = alternatives(v[:N])
    if list(keys[keep]) != names:
        raise ValueError("vocabulary changed")
    x = v[:, keep]
    counts = indicators([set().union(*group) for group in docs], terms[len(names) :])
    model = bridge(x[:N], axes) if link else None
    if model is None:
        model, _ = conditioned(x[:N], estimator="pool")

    def stream():
        for j in range(len(names), len(terms), batch):
            z = np.load(folder / f"group_{j}.npy")
            if z.shape != (min(len(terms) - j, batch), len(names)):
                raise ValueError("size mismatch")
            k = j - len(names)
            yield counts[:, k : k + len(z)], z

    return x, model, stream


def transfer(x, model, stream, grid):
    exact = x[N:]
    baseline = model.transform(x)
    yield "exact", baseline
    # Process every query sentence, including unrelated clinical history.
    # No query-derived count or score is used for another query patient.
    groups = categorical_groups(x[:N])
    is_answered = (exact @ groups)[:, groups.argmax(1)] > 0
    changes = [np.zeros_like(exact) for _ in grid]
    for counts, z in stream():
        for total, (scale, threshold) in zip(changes, grid, strict=True):
            mass = np.exp((z.astype(float) - threshold) * scale)
            weights = mass / (1.0 + mass.sum(1, keepdims=True))
            total += counts @ weights
    for total, (scale, thresh) in zip(changes, grid, strict=True):
        for protected in (False, True):
            new = total.copy()
            if protected:
                new[is_answered] = 0.0
                new /= np.maximum(1.0, (new @ groups)[:, groups.argmax(1)])
            result = baseline.copy()
            q = np.minimum(1.0, exact + new)
            result[N:] = np.tanh(
                (((q - model.center) @ model.axes) / model.scales + model.bias) * model.temperature
            )
            yield f"scale{scale:g}_cut{thresh:g}_guard{int(protected)}", result


def run(a):
    grid = [(b, t) for b in a.scale for t in a.threshold]
    output = []
    start = time.monotonic()
    for i in a.indices:
        x, model, stream = matrices(a.root, a.raw, i, a.mode, link=a.link)
        data = list(transfer(x, model, stream, grid))
        result = list(diagnostic(simulate(i, N), data))
        for row in result:
            output.append(dict(i=i, mode=a.mode, link=a.link, **row))
        print(
            i,
            np.round([r["measured"] for r in result], 3),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    pd.DataFrame(output).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--scale", nargs="+", type=float, default=[16, 32])
    p.add_argument("--threshold", nargs="+", type=float, default=[0.35, 0.55, 0.70])
    p.add_argument("--root", type=Path, default=Path("lab/narrative_language"))
    p.add_argument("--raw", type=Path, default=Path("lab/report_inventory"))
    p.add_argument("--mode", default="small")
    p.add_argument("--link", action="store_true")
    run(p.parse_args())
