"""Matched development experiment on uncertainty in 500-dimensional embeddings.

Recover the original uncompressed vectors by replaying the population draw.
Check treatment bank and compact representations against both older archives.
Factual prediction and synthetic truth scoring have separate interfaces.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.representation_lab import uncertain_axes as axes

from . import banks, dense500, metrics, shape_study
from .confirm_models import digest
from .reader_panel import atomic

APPEND = ("principal", "partial", "fraction", "union", "measured")


def replay_rotation(i, direct, meta):
    """The archived generator discarded its orthogonal map after reduction."""
    n, d = direct.shape
    rng = dense500.rng_for(i)
    rng.normal(size=(n, d))
    if meta["kind"] == "sign":
        rng.normal(size=(n, meta["concentrated"]))
    rng.uniform(1.7, 3.8, size=meta["concentrated"])
    rng.permutation(d)
    rotation = np.linalg.qr(rng.normal(size=(d, d)))[0]
    return direct @ rotation


def sources(a):
    materials = [
        Path(x.__file__)
        for x in (
            axes,
            axes.guided,
            axes.geometry,
            network,
            metrics,
            dense500,
            shape_study,
        )
    ]
    return {
        "previous": shape_study.fixed(a),
        "version": {p.name: digest(p) for p in [Path(__file__), *materials]},
        "names": list(axes.MODELS),
        "reps": axes.REPS,
        "device": a.device,
    }


def same_shape(prior, i, meta, observed, learned):
    if (
        observed.shape != learned.shape
        or prior["design"] != i
        or prior["trials"][0]["retained"] != meta["retained"]
    ):
        raise ValueError("wrong embedding")
    np.testing.assert_allclose(learned, observed, atol=2.0e-10, rtol=2.0e-10)


def previous(a, i, spec):
    path = a.prior / f"block_{i}.json"
    prior = shape_study.validated(json.loads(path.read_text()), spec["previous"], i)
    return prior, digest(path)


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.17)
    model = network.load(a.model)
    spec = sources(a)
    for i in a.indices:
        prior, signature = previous(a, i, spec)
        _, meta, inputs = dense500.population(i)
        raw = replay_rotation(i, inputs["measured"][0], meta)
        n = meta["n"]
        design = axes.Design.fit(raw[:n])
        h, z, tail = design.blocks(raw)
        same_shape(prior, i, meta, inputs["rotated"][0], h)
        if sum(prior["accepted"]) != design.axes.fixed:
            raise ValueError("changed latent component test")
        old = {(r["ot"], r["law"]): r for r in prior["trials"]}
        for ex in dense500.studies(i):
            ot = ex.study.outcome
            if ex.labels["view"] != "rotated" or ot not in a.endpoints:
                continue
            law = ex.labels["law"]
            record = old[ot, law]
            key = metrics.fingerprint(ex)
            path = a.out / str(i) / (ot + "_" + law + ".json")
            check = {"lock": spec, "archive": signature, "sha": key}
            if key != record["sha"] or not (a.banks / str(i) / (key + ".npz")).exists():
                raise ValueError("need matching original forecasts")
            if path.exists():
                previous_result = json.loads(path.read_text())
                if previous_result["spec"] != check or set(
                    previous_result["scores"]
                ) != set(axes.MODELS):
                    raise ValueError("changed study")
                continue
            np.testing.assert_allclose(h[:n], ex.study.x, atol=2.0e-10, rtol=2.0e-10)
            bank = banks.predictions(
                ex, a.banks / str(i), 84, spec["previous"]["estimators"]
            )
            base = axes.anchor_bank(ex.study, model, bank)
            prediction, diagnostic = axes.compare(
                ex.study, design, z, tail, base, device=a.device
            )
            scores = {k: metrics.score(v, ex) for k, v in prediction.items()}
            verify(scores, record["scores"]["rotated"])
            atomic(path, {"spec": check, "diagnostic": diagnostic, "scores": scores})
            print(i, law, ot, round(time.monotonic() - start, 2), flush=True)


def verify(scores, original):
    if set(scores) != set(axes.MODELS):
        raise ValueError("missing proposal")
    for k, v in scores.items():
        if set(v) != set(original) or not np.isfinite(list(v.values())).all():
            raise ValueError("incomplete comparison")
        compare = original.keys() if k == "reference" else ("dvar", "cvar", "tvar")
        for field in compare:
            if not np.isclose(v[field], original[field], rtol=1.0e-6, atol=1.0e-10):
                raise ValueError(f"changed {field} on {k}")


def report(a):
    import pandas as pd

    spec = sources(a)
    measures = []
    detail = []
    for i in range(len(dense500.DESIGN)):
        prior, signature = previous(a, i, spec)
        for entry in prior["trials"]:
            ot = entry["ot"]
            law = entry["law"]
            if ot not in a.endpoints:
                continue
            file = a.out / str(i) / (ot + "_" + law + ".json")
            item = json.loads(file.read_text())
            if item["spec"] != {
                "lock": spec,
                "archive": signature,
                "sha": entry["sha"],
            }:
                raise ValueError("unmatched prediction")
            verify(item["scores"], entry["scores"]["rotated"])
            info = {
                k: entry[k]
                for k in (
                    "ot",
                    "law",
                    "block",
                    "kind",
                    "obs",
                    "n",
                    "concentrated",
                    "retained",
                )
            }
            detail.append({**info, **item["diagnostic"]})
            sim = {k: entry["scores"][k] for k in APPEND}
            for method, stats in (item["scores"] | sim).items():
                measures.append({**info, "method": method, **stats})
    data = pd.DataFrame(measures)
    diag = pd.DataFrame(detail)
    if (
        len(diag) != len(dense500.LAWS) * len(dense500.DESIGN) * len(a.endpoints)
        or diag.duplicated(["block", "law", "ot"]).any()
    ):
        raise ValueError("missing or duplicate outcomes")
    a.report.mkdir(parents=True, exist_ok=True)
    diag.to_csv(a.report / "updates.csv", index=False)
    data.to_csv(a.report / "cases.csv.gz", index=False)
    for name, terms in [
        ("overall", []),
        ("source", ["kind"]),
        ("law", ["law"]),
        ("stratum", ["law", "kind"]),
        ("size", ["law", "kind", "n", "concentrated"]),
        ("treatment", ["obs", "kind"]),
    ]:
        metrics.summary(data, ["ot", "method", *terms]).to_csv(
            a.report / (name + ".csv"), index=False
        )
    print("verified", len(diag), "studies and", len(data), "forecasts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="*", choices=range(len(dense500.DESIGN)))
    p.add_argument("--prior", type=Path, default=Path("lab/reader_work/geometry"))
    p.add_argument("--banks", type=Path, default=Path("lab/banks2/dense500"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--endpoints",
        nargs="+",
        choices=dense500.ENDPOINTS,
        default=list(dense500.ENDPOINTS),
    )
    a = p.parse_args()
    if len(set(a.endpoints)) != len(a.endpoints):
        p.error("different endpoints required")
    if a.report and not a.indices:
        report(a)
    elif not a.report and a.indices:
        run(a)
    else:
        p.error("choose a report or indices")
