"""Paired refits on fresh latent populations for the treatment product comparison."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import product_study, selection_product

from . import extra_panel, metrics, mixed_vector_check
from . import selection_population as design
from .confirm_models import digest
from .reader_panel import atomic

METHODS = (*selection_product.METHODS, "core", "all", "reference")


def protocol(a):
    prior = mixed_vector_check.settings(a)
    obj = {
        "source": {
            file.name: digest(file)
            for file in (
                Path(__file__),
                Path(design.__file__),
                Path(product_study.__file__),
                Path(selection_product.__file__),
            )
        },
        "model": prior["model"],
        "device": a.device,
        "base": prior["sources"],
        "methods": list(METHODS),
        "width": design.P,
        "n": list(design.SIZES),
        "q": design.QUERY,
        "populations": [list(k) for k in design.BLOCKS],
        "law": list(design.LAWS),
        "policy": list(design.POLICIES),
        "endpoint": list(ENDPOINTS),
        "limit": selection_product.DEFAULT_LIMIT,
    }
    key = extra_panel.checksum(obj)
    p = a.out / "protocol.json"
    if not p.exists() and not a.frozen:
        a.out.mkdir(parents=True, exist_ok=True)
        extra_panel.put(p, obj)
    if (a.frozen and a.frozen != key) or json.loads(p.read_text()) != obj:
        raise ValueError("unmatched experiment")
    return key


def file(folder, key):
    group, n, law, policy, ot = key
    return folder / str(group) / str(n) / f"{law}_{policy}_{ot}.json"


def verify(data, key, stamp):
    label = data["labels"]
    scores = data["scores"]
    diag = data["info"]
    if (
        tuple(label[k] for k in ("block", "n", "law", "policy", "ot")) != key
        or data["version"] != stamp
        or set(scores) != set(METHODS)
        or not all(np.isfinite(v) for k, v in diag.items() if k != "basis")
        or diag["selected"] != int(diag["criterion"] <= selection_product.DEFAULT_LIMIT)
        or not (
            0 <= diag["criterion"] <= 1
            and 0 <= diag["r2"] < 1
            and 0 <= diag["strength"] <= 1
        )
        or not isinstance(data["sample"], str)
        or len(data["sample"]) != 64
    ):
        raise ValueError("different comparison or treatment search")
    for result in scores.values():
        if not np.isfinite(list(result.values())).all() or not np.isclose(
            result["dvar"], label["effect_sd"] ** 2, atol=1.0e-10
        ):
            raise ValueError("unmatched patient targets")
        for term in "ctd":
            if not np.isclose(
                result[term + "mse"],
                result[term + "ave"] + result[term + "cmse"],
                atol=1.0e-10,
            ):
                raise ValueError("invalid error decomposition")
    if not diag["selected"]:
        for candidate in ("shift", "prognosis"):
            if scores["joint"] != scores[candidate]:
                raise ValueError("predictions changed outside the selected studies")
    return data


def run(a):
    weights = network.load(a.model)
    start = monotonic()
    for i in a.indices:
        patients = design.patients(i)
        for n in design.SIZES:
            context = product_study.earlier.Context.fit(
                patients.features[:n], patients.features[patients.limit :]
            )
            for law in design.LAWS:
                original = design.surface(patients, law)
                for policy in design.POLICIES:
                    fitted = None
                    for ot in ENDPOINTS:
                        key = i, n, law, policy, ot
                        ex = design.study(patients, original, policy, ot, n)
                        target = file(a.out, key)
                        if target.exists():
                            old = verify(json.loads(target.read_text()), key, a.frozen)
                            if old["sample"] != metrics.fingerprint(ex):
                                raise ValueError("changed sample")
                            continue
                        if fitted is None:
                            fitted = product_study.Model.fit(context, ex.study.a)
                        outputs, info = fitted.estimate(
                            ex.study, weights, device=a.device
                        )
                        result = {
                            "labels": ex.labels,
                            "version": a.frozen,
                            "sample": metrics.fingerprint(ex),
                            "scores": {
                                k: metrics.score(v, ex) for k, v in outputs.items()
                            },
                            "info": info,
                        }
                        atomic(target, verify(result, key, a.frozen))
                        print(*key, round(monotonic() - start, 2), flush=True)


def collect(folder, stamp):
    rows = []
    details = []
    for key in product(
        range(len(design.BLOCKS)), design.SIZES, design.LAWS, design.POLICIES, ENDPOINTS
    ):
        record = verify(json.loads(file(folder, key).read_text()), key, stamp)
        info = record["labels"]
        rows.extend({**info, "method": k, **v} for k, v in record["scores"].items())
        details.append({**info, **record["info"]})
    frame = pd.DataFrame(rows)
    diag = pd.DataFrame(details)
    groups = frame.groupby(["block", "policy", "law", "ot", "method"])
    if (groups.size() != len(design.SIZES)).any() or (
        groups[["effect_sd", "effect_mean"]].nunique() > 1
    ).any().any():
        raise ValueError("different patients across study sizes")
    same = diag.groupby(["block", "policy", "law", "n"])
    if (same.size() != len(ENDPOINTS)).any() or (
        same[["basis", "selected", "degree"]].nunique() > 1
    ).any().any():
        raise ValueError("assignment search changed across outcomes")
    return frame, diag


def report(a):
    frame, details = collect(a.out, a.frozen)
    folder = a.out / "summary"
    folder.mkdir(exist_ok=True)
    details.to_csv(folder / "details.csv", index=False)
    decisions = details[details.ot == "binary"]
    used = decisions.groupby(["n", "law", "policy"]).agg(
        studies=("selected", "size"),
        active=("selected", "sum"),
        score=("strength", "mean"),
        r2=("r2", "mean"),
    )
    used.to_csv(folder / "choices.csv")
    mixed_vector_check.alignment(frame).to_csv(folder / "alignment.csv", index=False)
    for name, terms in (
        ("overall", []),
        ("policy", ["policy"]),
        ("law", ["law"]),
        ("count", ["n", "law", "policy"]),
        ("conditional", ["law", "policy"]),
        ("kind", ["kind", "law", "policy"]),
    ):
        metrics.summary(frame, ["ot", "method", *terms]).to_csv(
            folder / (name + ".csv"), index=False
        )
    # Only report sensitivity to the choice of population on the specified
    # primary and secondary outcome comparisons.
    focus = frame[(frame.policy == "selected") & frame.law.isin(["pair", "triple"])]
    omit = [
        metrics.summary(focus[focus.block != i], ["ot", "method", "law"]).assign(
            exclude=i
        )
        for i in range(len(design.BLOCKS))
    ]
    pd.concat(omit).to_csv(folder / "omit.csv", index=False)
    print(len(details), len(frame), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--indices", nargs="+", type=int, choices=range(len(design.BLOCKS)))
    p.add_argument("--frozen")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    token = protocol(args)
    if not args.frozen:
        if args.report or args.indices:
            p.error("freeze a protocol before fitting")
        print(token)
    elif bool(args.indices) == args.report:
        p.error("select either study indices or a report")
    elif args.report:
        report(args)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.14)
        run(args)
