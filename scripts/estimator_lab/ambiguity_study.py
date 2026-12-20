"""Can treatment information resolve uncertainty inside a learned plane?

Retain the fixed projection and all univariate, pair and triple terms.
Integrate both valid and deliberately mismatched patient representations.
Only the constructor and the last scoring step have access to true values.
"""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from oci.estimator_lab.study import Study
from oci.representation_lab import ambiguity, guided
from oci.representation_lab import uncertain_axes as axes
from oci.representation_lab import variance_axes as orient

from . import metrics
from . import variance_trial as source
from .confirm_models import digest
from .development import Example
from .reader_panel import atomic

ORIGINAL = source.REPS
REPS = ORIGINAL + 24
METHODS = ("estimated", "inside", "random", "measured")
CHANGES = ("zero", "common", "sign", "offset", "smooth")
GRID = 4


def scenarios(i):
    if i < ORIGINAL:
        return (
            "old",
            tuple(zip(("zero", "small", "sign", "big"), source.STRENGTHS, strict=True)),
        )
    return ("new", [(s, None) for s in CHANGES])


def fresh(i, x, law, n):
    """Additional randomized comparisons with variable risk and new laws."""
    rng = np.random.default_rng([8428951, i])
    rate = rng.uniform(0.24, 0.76)
    a = (rng.random(n) < rate).astype(float)
    noise = rng.random(n)
    j = rng.choice(x.shape[1], size=5, replace=False)
    base = 0.12 + 0.76 * expit(
        rng.uniform(-1.2, 1.2) + 0.8 * x[:, j[3]] - 0.5 * x[:, j[4]]
    )
    direction = rng.choice([-1.0, 1.0])
    effect = rng.uniform(0.04, 0.165) * direction
    terms = x[:, j[:3]]
    if law == "sign":
        delta = direction * 0.05 * np.sign(terms).prod(1)
    elif law == "offset":
        delta = effect * np.sign(terms - rng.uniform(-0.55, 0.55, 3)).prod(1)
    elif law == "smooth":
        delta = effect * np.tanh(rng.uniform(0.8, 2.8, 3) * terms).prod(1)
    elif law in ("common", "zero"):
        delta = np.full(len(x), effect if law == "common" else 0.0)
    else:
        raise ValueError("unknown comparison")
    means = base[:, None] + delta[:, None] * np.array([-0.5, 0.5])
    y = (noise < means[np.arange(n), a.astype(int)]).astype(float)
    return a, y, means[n:]


def scrambled(d, pairs, i):
    """Use a permutation control with the same number of angles."""
    order = np.random.default_rng([931899, i]).permutation(d)
    return tuple((int(order[j]), int(order[k])) for j, k in pairs)


def estimates(s, pairs, placebo, device):
    fitted = ambiguity.estimate(s, pairs, grids=(1, GRID), device=device)
    null = ambiguity.estimate(s, placebo, grids=(GRID,), device=device)
    return {"estimated": fitted[1], "inside": fitted[GRID], "random": null[GRID]}


def simulate(i, device):
    historical, groups, mixed, x, _, _ = source.make_population(i, "ties")
    fit, _ = orient.fit(historical, groups)
    z = mixed @ fit.basis
    pairs = ambiguity.planes(historical @ fit.basis, groups)
    placebo = scrambled(z.shape[1], pairs, i)
    main, conditions = scenarios(i)
    # Only the measured comparison receives the original covariates.
    rows = []
    end = source.SAMPLES[-1]
    for law, tau in conditions:
        if tau is None:
            a, y, truth = fresh(i, x, law, end)
        else:
            a, y, truth = source.labels(i, x, tau, end)
        for n in source.SAMPLES:
            s = Study(z[:n], a[:n], y[:n], z[end:], "binary")
            pred = estimates(s, pairs, placebo, device)
            measured = Study(x[:n], s.a, s.y, x[end:], "binary")
            pred["measured"] = source.predict(measured, device=device)
            ex = Example(s, truth, 1.0, {})
            for name, values in pred.items():
                rows.append(
                    {
                        "rep": i,
                        "set": main,
                        "law": law,
                        "n": n,
                        "ot": "binary",
                        "method": name,
                        "pairs": len(pairs),
                        "overlap": len(
                            {tuple(sorted(v)) for v in placebo} & set(pairs)
                        ),
                        **metrics.score(values, ex),
                    }
                )
    return rows


def identity(device):
    return {
        "digest": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (source, metrics, ambiguity, guided, axes, orient)
                ),
            ]
        },
        "device": device,
        "grid": GRID,
        "fits": REPS,
    }


def verify(result, spec, i):
    rows = result["scores"]
    group, laws = scenarios(i)
    if (
        result["spec"] != spec
        or len(rows) != len(laws) * len(source.SAMPLES) * len(METHODS)
        or {(r["rep"], r["set"], r["law"], r["n"], r["method"]) for r in rows}
        != set(product([i], [group], (x[0] for x in laws), source.SAMPLES, METHODS))
    ):
        raise ValueError("unmatched studies")
    if any(
        not np.isclose(r["dmse"], r["dcmse"] + r["dave"])
        or not 0 <= r["overlap"] <= r["pairs"] <= source.WIDTH // 2
        for r in rows
    ):
        raise ValueError("inconsistent scores")


def check_replay(df, original):
    import pandas as pd

    prev = pd.read_csv(original / "cases.csv.gz")
    cols = ["rep", "law", "n", "method"]
    prev = prev[
        (prev.scenario == "ties") & prev.method.isin(["historical", "measured"])
    ].copy()
    prev.loc[prev.method == "historical", "method"] = "estimated"
    prev["law"] = prev["size"].map({v: k for k, v in scenarios(0)[1]})
    current = df[(df["set"] == "old") & df.method.isin(["estimated", "measured"])]
    labels = ["dmse", "dcmse", "dave", "cmse", "tmse", "dpvar", "dvar"]
    a, b = [data.set_index(cols)[labels].sort_index() for data in [prev, current]]
    if not a.index.equals(b.index):
        raise ValueError("different replayed studies")
    np.testing.assert_allclose(a, b, rtol=5e-4, atol=1e-7)


def report(a):
    import pandas as pd

    spec = identity(a.device)
    rows = []
    for i in range(REPS):
        ob = json.loads((a.out / (str(i) + ".json")).read_text())
        verify(ob, spec, i)
        rows.extend(ob["scores"])
    df = pd.DataFrame(rows)
    if (
        df.groupby(["rep", "n", "law"])[["dvar", "cvar", "tvar"]].std().max().max()
        > 1e-10
    ):
        raise ValueError("inconsistent outcomes")
    check_replay(df, a.original)
    a.report.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.report / "cases.csv.gz", index=False)
    df[["set", "rep", "pairs", "overlap"]].drop_duplicates().to_csv(
        a.report / "matches.csv", index=False
    )
    fields = ["ot", "set", "law", "n", "method"]
    metrics.summary(df, fields).to_csv(a.report / "overall.csv", index=False)
    df["balance"] = np.where(df.rep % 2 == 0, "balanced", "other")
    metrics.summary(df[df["set"] == "old"], [*fields, "balance"]).to_csv(
        a.report / "original.csv", index=False
    )
    both = df.pivot(index=["set", "rep", "law", "n"], columns="method", values="dcmse")
    both["vs_fixed"] = both.inside - both.estimated
    both["vs_random"] = both.inside - both.random
    both.reset_index().to_csv(a.report / "paired.csv", index=False)
    print("verified", len(df), "forecasts", flush=True)


def run(a):
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)
    spec = identity(a.device)
    start = time.monotonic()
    for i in a.indices:
        path = a.out / (str(i) + ".json")
        if not path.is_file():
            result = {"spec": spec, "scores": simulate(i, a.device)}
            verify(result, spec, i)
            atomic(path, result)
        data = json.loads(path.read_text())
        verify(data, spec, i)
        print(
            i,
            len(data["scores"]),
            data["scores"][0]["pairs"],
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="*", type=int, choices=range(REPS))
    p.add_argument("--report", type=Path)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument(
        "--original", type=Path, default=Path("lab/reader_work/variance_lab/summary")
    )
    a = p.parse_args()
    if a.report:
        report(a)
    elif a.indices:
        run(a)
    else:
        p.error("specify one or more repetitions or a report")
