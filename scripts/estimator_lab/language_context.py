"""Test semantic transfer in long mixed histories. Only held-out cases are aligned."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.incidence import categorical_groups
from oci.estimator_lab.neighbors import affinity, evidence, layout, nearest

from .background_language import matrices
from .narrative_language import read
from .oblique import simulate
from .prose_dev import diagnostic
from .report_inputs import N


def decode(i, a):
    names, docs = read(a.root, i)
    x, model, stream = matrices(a.root, a.raw, i, a.mode, link=a.link)
    with np.load(a.root / f"neighbors_{i}.npz") as f:
        np.testing.assert_array_equal(f["names"], names)
        context = affinity(f["cov"], int(f["total"]))
    owners, which, text, unknown, idx, sim, known = layout(names, docs)
    offset = len(names)
    for _, values in stream():
        end = offset + len(values)
        idx[offset:end], sim[offset:end] = nearest(values)
        offset = end
    if offset != len(names) + len(unknown):
        raise ValueError("missing phrases")
    exact = x[N:]
    group = categorical_groups(x[:N])
    raw = model.transform(x)
    yield "exact", raw
    for scale in a.scale:
        for t in a.cutoffs:
            estimates = evidence(
                owners,
                which,
                idx[text],
                sim[text],
                known,
                exact,
                group,
                context,
                scale=scale,
                reject=t,
                weights=a.strength,
            )
            for z, b in zip(estimates, a.strength, strict=True):
                out = raw.copy()
                out[N:] = np.tanh(
                    (((z - model.center) @ model.axes) / model.scales + model.bias)
                    * model.temperature
                )
                yield f"b{scale:g}_t{t:g}_s{b:g}", out


def run(a):
    output = []
    start = time.monotonic()
    for i in a.indices:
        estimates = list(decode(i, a))
        results = list(diagnostic(simulate(i, N), estimates))
        output.extend(dict(i=i, mode=a.mode, link=a.link, **r) for r in results)
        if a.features:
            a.features.mkdir(exist_ok=True, parents=True)
            with (a.features / f"{i}.npz").open("xb") as f:
                np.savez(f, **dict(estimates))
        print(
            i,
            np.round([r["measured"] for r in results], 3),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    pd.DataFrame(output).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--scale", nargs="+", type=float, default=[32])
    p.add_argument("--cutoffs", nargs="+", type=float, default=[0.55])
    p.add_argument("--strength", nargs="+", type=float, default=[0, 0.5, 1.0, 2.0, 4.0])
    p.add_argument("--root", type=Path, default=Path("lab/narrative_language"))
    p.add_argument("--raw", type=Path, default=Path("lab/report_inventory"))
    p.add_argument("--mode", default="small")
    p.add_argument("--link", action="store_true")
    p.add_argument("--features", type=Path)
    run(p.parse_args())
