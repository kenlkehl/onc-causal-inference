"""What information does case mix supply about a rotated three-factor effect?

Isolate the representation problem in a randomized binary trial. The
comparison with measured inputs has access to the original coordinates,
but no effect identities or signs, and the treatment search is the same.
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
from oci.representation_lab import guided
from oci.representation_lab import uncertain_axes as axes
from oci.representation_lab import variance_axes as orient

from . import metrics
from .confirm_models import digest
from .development import Example
from .reader_panel import atomic

SETTINGS = ("same", "subtle", "varying", "ties", "drift", "oblique")
STRENGTHS = (0.0, 0.025, 0.05, 0.1)
SAMPLES = (5000, 20000)
READERS = ("rotated", "principal", "shuffle", "historical", "measured")
HISTORY = 16384
WIDTH = 32
REPS = 16
QUERY = 2048


def make_population(i, kind, *, p=WIDTH, m=HISTORY, n=SAMPLES[-1], q=QUERY):
    if kind not in SETTINGS or p % 2 or p < 4 or m % 16 or m < 160:
        raise ValueError("invalid population design")
    rng = np.random.default_rng([852099, i])
    training = rng.normal(size=(m, p))
    patients = rng.normal(size=(n + q, p))
    history = np.repeat(np.arange(16), m // 16)
    matrix = np.linalg.qr(rng.normal(size=(p, p)))[0]
    other = np.linalg.qr(rng.normal(size=(p, p)))[0]
    if kind == "oblique":
        matrix = matrix @ np.diag(np.linspace(0.62, 1.5, p)) @ other
    dst = matrix if kind != "drift" else other
    base = rng.normal(size=(16, p))
    factor = 0.11 if kind == "subtle" else 0.0 if kind == "same" else 0.55
    if kind == "ties":
        base[:, 1::2] = base[:, ::2]
    scale = np.exp(factor * base)
    scale /= scale.mean(0, keepdims=True)
    observed = (training * np.sqrt(scale[history])) @ matrix
    return observed, history, patients @ dst, patients, dst, scale


def changes(x, group):
    """Return transformations only. No therapeutic outcomes or true coordinates."""
    sites, score = orient.fit(x, group)
    shuffled, _ = orient.fit(x, group, shuffled=True)
    return {
        "rotated": np.eye(x.shape[1]),
        "principal": sites.initial,
        "shuffle": shuffled.basis,
        "historical": sites.basis,
    }, float(score[-1])


def overlap(true_map, transform):
    x = true_map @ transform
    x = x / np.linalg.norm(x, axis=0)
    best = np.max(abs(x), axis=1)
    # P(signs equal)=1-arccos(correlation)/pi for centered normal traits.
    return {
        "axis": float(np.mean(best**2)),
        "sign": float(np.mean(1.0 - np.arccos(best.clip(0.0, 1.0)) / np.pi)),
        "purity": float(np.mean(np.sum(x**4, axis=0))),
    }


def labels(i, true, tau, n):
    rng = np.random.default_rng([84214, i])
    sign = float(rng.choice([-1.0, 1.0]))
    # Half the populations match the exactly balanced theory example.
    risk = 0.5 if i % 2 == 0 else rng.uniform(0.16, 0.84)
    rate = 0.5 if i % 2 == 0 else rng.uniform(0.24, 0.76)
    j = rng.choice(true.shape[1], size=3, replace=False)
    effect = sign * tau * np.sign(true[:, j]).prod(1)
    means = risk + effect[:, None] * np.array([-0.5, 0.5])
    a = (rng.random(n) < rate).astype(float)
    y = (rng.random(n) < means[np.arange(n), a.astype(int)]).astype(float)
    return a, y, means[n:]


def predict(s, *, device="cpu"):
    """A study fit with no access to the mechanics or assignment probability."""
    if s.outcome != "binary":
        raise ValueError("binary comparison only")
    x = np.vstack([s.x, s.query])
    a = s.a
    h = np.array([s.y[a == j].mean() for j in (0, 1)])
    residual = s.y - h[a.astype(int)]
    r = a - a.mean()
    weight = r * r
    scores = residual * r
    view = axes.unit(x, s.n)
    values = [
        axes.posterior(axes.unit(u, s.n), scores, weight, device)
        for u in (
            np.clip(view, -2.5, 2.5),
            np.sign(view - np.median(view[: s.n], axis=0)),
        )
    ]
    fit = guided.mix(values, [0.5, 0.5])
    gain = expit(fit.evidence - np.log(4.0))
    variation = gain * (fit.delta[s.n :] - fit.delta[: s.n].mean())
    return (h + variation[:, None] * np.array([-0.5, 0.5])).clip(0.0, 1.0)


def identity(a):
    files = [Path(t.__file__) for t in (axes, guided, orient, metrics)]
    return {
        "code": {p.name: digest(p) for p in [*files, Path(__file__)]},
        "device": a.device,
        "replications": REPS,
        "width": WIDTH,
        "history": HISTORY,
        "q": QUERY,
        "sample": list(SAMPLES),
        "levels": list(STRENGTHS),
        "groups": list(SETTINGS),
        "methods": list(READERS),
    }


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    spec = identity(a)
    for i in a.indices:
        # Some controls are identical across settings by design.
        known = {}
        for kind in SETTINGS:
            file = a.out / str(i) / (kind + ".json")
            if file.is_file():
                verify(json.loads(file.read_text()), spec, i, kind)
                continue
            history, labels_id, target, x, model, scale = make_population(i, kind)
            maps, fit = changes(history, labels_id)
            signatures = []
            scores = []
            for name in READERS:
                if name == "measured":
                    data = x
                    stats = overlap(np.eye(WIDTH), np.eye(WIDTH))
                else:
                    data = target @ maps[name]
                    stats = overlap(model, maps[name])
                signatures.append(
                    {
                        "rep": i,
                        "scenario": kind,
                        "method": name,
                        "criterion": fit,
                        "variance_sd": float(scale.std()),
                        **stats,
                    }
                )
                for tau in STRENGTHS:
                    arms, y, truth = labels(i, x, tau, SAMPLES[-1])
                    for n in SAMPLES:
                        s = Study(
                            data[:n], arms[:n], y[:n], data[SAMPLES[-1] :], "binary"
                        )
                        ex = Example(s, truth, 1.0, {})
                        stamp = metrics.fingerprint(ex)
                        if stamp not in known:
                            out = predict(s, device=a.device)
                            known[stamp] = metrics.score(out, ex)
                        scores.append(
                            {
                                "rep": i,
                                "scenario": kind,
                                "regime": "balanced" if i % 2 == 0 else "varied",
                                "method": name,
                                "ot": "binary",
                                "size": tau,
                                "n": n,
                                **known[stamp],
                            }
                        )
            block = {"spec": spec, "covariates": signatures, "scores": scores}
            verify(block, spec, i, kind)
            atomic(file, block)
            print(i, kind, round(time.monotonic() - start, 2), flush=True)


def verify(block, spec, i, kind):
    raw = block["scores"]
    if (
        block["spec"] != spec
        or len(raw) != len(READERS) * len(STRENGTHS) * len(SAMPLES)
        or {(r["method"], r["size"], r["n"]) for r in raw}
        != set(product(READERS, STRENGTHS, SAMPLES))
        or [r["method"] for r in block["covariates"]] != list(READERS)
        or any(
            r["rep"] != i or r["scenario"] != kind for r in raw + block["covariates"]
        )
    ):
        raise ValueError("unpaired orientation scores")
    if any(not np.isclose(r["dmse"], r["dcmse"] + r["dave"]) for r in raw):
        raise ValueError("invalid prediction score")


def report(a):
    import pandas as pd

    rows = []
    directions = []
    spec = identity(a)
    for i, kind in product(range(REPS), SETTINGS):
        blob = json.loads((a.out / str(i) / (kind + ".json")).read_text())
        verify(blob, spec, i, kind)
        rows.extend(blob["scores"])
        directions.extend(blob["covariates"])
    df = pd.DataFrame(rows)
    if (
        df.groupby(["rep", "size"])[["cvar", "tvar", "dvar"]].std().max().max()
        > 1.0e-10
    ):
        raise ValueError("different treatment outcomes")
    a.report.mkdir(exist_ok=True, parents=True)
    diag = pd.DataFrame(directions)
    diag.to_csv(a.report / "axes.csv", index=False)
    diag.groupby(["scenario", "method"]).mean(numeric_only=True).to_csv(
        a.report / "agreement.csv"
    )
    df.to_csv(a.report / "cases.csv.gz", index=False)
    for tag, extra in (("performance", []), ("contrast", ["regime"])):
        metrics.summary(df, ["ot", "method", "scenario", "n", "size", *extra]).to_csv(
            a.report / (tag + ".csv"), index=False
        )
    print("verified", len(df), "fits")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="*", type=int, choices=range(REPS))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        report(args)
    elif args.indices:
        run(args)
    else:
        p.error("specify populations or report")
