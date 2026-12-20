"""Estimating prognosis and resolving treatment interactions in the same trial."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from oci.estimator_lab.study import Study
from oci.representation_lab import ambiguity, guided, uncertain_axes, variance_axes
from oci.representation_lab import oriented_trial as trial

from . import ambiguity_study as previous
from . import metrics
from . import variance_trial as source
from .confirm_models import digest
from .development import Example
from .reader_panel import atomic

FIRST = previous.ORIGINAL
NEXT = previous.REPS
LAST = NEXT + 24
ALTERNATIVES = ("zero", "common", "ratio", "one", "interaction", "multiple")
METHODS = ("initial", "common", "q1", "q4", "q8", "measured")
SIZES = (20000,)


def observations(i):
    history, groups, mixed, x, rotation, _ = source.make_population(i, "ties")
    if i >= NEXT:
        # In the additional experiment, half of the source dimensions
        # have distinct rather than matched profiles. This only changes
        # the historical population, keeping the target distribution.
        other, *_ = source.make_population(i, "varying")
        width = rotation.shape[0] // 2
        adjust = (other - history) @ rotation[width:].T
        history = history + adjust @ rotation[width:]
    return history, groups, mixed, x


def laws(i):
    return previous.CHANGES if i < NEXT else ALTERNATIVES


def additional(i, x, law, n):
    rng = np.random.default_rng([2390087, i])
    freq = rng.uniform(0.2, 0.8)
    a = (rng.random(n) < freq).astype(float)
    error = rng.random(n)
    u, v, w, k, t = rng.choice(x.shape[1], 5, replace=False)
    level = (
        rng.uniform(-1.7, 1.7)
        + 0.65 * x[:, k]
        - 0.45 * x[:, v]
        + 0.35 * x[:, t]
        + 0.50 * np.tanh(x[:, w] * x[:, t])
    )
    delta = rng.choice([-1.0, 1.0]) * rng.uniform(0.035, 0.15)
    base = 0.11 + 0.78 * expit(level)
    if law == "zero":
        term = np.zeros(len(base))
    elif law == "common":
        term = np.ones(len(base))
    elif law == "one":
        term = np.tanh(2 * x[:, u])
    elif law == "interaction":
        term = np.sign(x[:, [u, v, w]]).prod(1)
    elif law == "multiple":
        term = (
            0.4 * np.tanh(x[:, t])
            + 0.34 * np.sign(x[:, v] * x[:, u])
            - 0.26 * np.sign(x[:, [w, k, t]]).prod(1)
        )
    elif law == "ratio":
        term = None
    else:
        raise ValueError("unknown mechanism")
    shifts = np.array([-0.5, 0.5])
    if term is None:
        means = expit(level[:, None] + (8.0 * delta) * shifts)
    else:
        means = base[:, None] + delta * term[:, None] * shifts
    y = (error < means[np.arange(n), a.astype(int)]).astype(float)
    return a, y, means[n:]


def run_population(i, device):
    h, g, mixed, x = observations(i)
    fit, _ = variance_axes.fit(h, g)
    z = mixed @ fit.basis
    pairs = ambiguity.planes(h @ fit.basis, g)
    samples = []
    end = max(SIZES)
    for law in laws(i):
        sample = previous.fresh if i < NEXT else additional
        a, y, truth = sample(i, x, law, end)
        for n in SIZES:
            s = Study(z[:n], a[:n], y[:n], z[end:], "binary")
            values = trial.estimate(s, pairs, device=device)
            values["initial"] = ambiguity.estimate(s, pairs, grids=(4,), device=device)[
                4
            ]
            observed = Study(x[:n], s.a, s.y, x[end:], "binary")
            values["measured"] = trial.estimate(
                observed, (), grids=(1,), device=device
            )["q1"]
            for name, mu in values.items():
                samples.append(
                    {
                        "ot": "binary",
                        "sample": "replay" if i < NEXT else "partial",
                        "rep": i,
                        "law": law,
                        "method": name,
                        "n": n,
                        "pairs": len(pairs),
                        **metrics.score(mu, Example(s, truth, 1.0, {})),
                    }
                )
    return samples


def identities(device):
    inputs = [
        Path(__file__),
        *[
            Path(u.__file__)
            for u in (
                ambiguity,
                trial,
                previous,
                source,
                metrics,
                uncertain_axes,
                variance_axes,
                guided,
            )
        ],
    ]
    return {
        "files": {str(p.parent.name) + "/" + p.name: digest(p) for p in inputs},
        "device": device,
    }


def verify(obj, i, spec):
    rows = obj["rows"]
    if (
        obj["spec"] != spec
        or len(rows) != len(laws(i)) * len(METHODS) * len(SIZES)
        or {(r["rep"], r["n"], r["law"], r["method"]) for r in rows}
        != set(product([i], SIZES, laws(i), METHODS))
        or not all(np.isclose(r["dmse"], r["dcmse"] + r["dave"]) for r in rows)
    ):
        raise ValueError("incompatible trial fits")


def report(a):
    import pandas as pd

    spec = identities(a.device)
    out = []
    for i in range(FIRST, LAST):
        obj = json.loads((a.out / (str(i) + ".json")).read_text())
        verify(obj, i, spec)
        out.extend(obj["rows"])
    df = pd.DataFrame(out)
    if (
        df.groupby(["rep", "n", "law"])[["cvar", "dvar", "tvar"]].std().max().max()
        > 1e-10
    ):
        raise ValueError("inconsistent outcomes")
    old = pd.read_csv(a.source / "cases.csv.gz")
    fields = ["rep", "n", "law"]
    old = old[(old["set"] == "new") & old.n.isin(SIZES) & (old.method == "inside")]
    current = df[(df["sample"] == "replay") & (df.method == "initial")]
    p, q = [t.set_index(fields).sort_index() for t in [old, current]]
    if not p.index.equals(q.index):
        raise ValueError("missing replay conditions")
    for name in ("dmse", "dcmse", "dave", "cmse", "tmse", "dcov"):
        np.testing.assert_allclose(p[name], q[name], rtol=5.0e-5, atol=5.0e-8)
    a.report.mkdir(exist_ok=True, parents=True)
    df.to_csv(a.report / "cases.csv.gz", index=False)
    for tag, fields in [("overall", []), ("law", ["law"]), ("draw", ["rep"])]:
        metrics.summary(df, ["ot", "sample", "method", "n", *fields]).to_csv(
            a.report / (tag + ".csv"), index=False
        )
    print("verified", len(df), "trial forecasts", flush=True)


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    spec = identities(a.device)
    for i in a.indices:
        path = a.out / (str(i) + ".json")
        if not path.is_file():
            obj = {"spec": spec, "rows": run_population(i, a.device)}
            verify(obj, i, spec)
            atomic(path, obj)
        data = json.loads(path.read_text())
        verify(data, i, spec)
        print(
            i,
            len(data["rows"]),
            data["rows"][0]["pairs"],
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="*", choices=range(FIRST, LAST))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--source", type=Path, default=Path("lab/reader_work/ambiguity/summary")
    )
    a = p.parse_args()
    if a.report:
        report(a)
    elif a.indices:
        run(a)
    else:
        p.error("need study numbers or report")
