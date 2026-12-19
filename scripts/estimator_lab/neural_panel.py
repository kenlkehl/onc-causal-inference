"""Measure the incremental value of a neural reader on development patients.

Clinical variables show up only on the evaluator side. The learned study
estimator is applied to the available representations and factual data in
exactly the same way as for the previous readers.
"""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import network

from . import banks
from .clean_panel import probes, studies
from .confirm_models import digest
from .history import DEVELOP
from .metrics import fingerprint, score, summary
from .remainder_panel import remainder
from .score_information import explained, gram_matrix

REFERENCE = {"develop": "large+pairs+visits", "indirect": "remaining"}


def inputs(i, group, path, extra=None):
    key = DEVELOP[i]
    y, names, features = remainder(i)
    with (
        np.load(Path("lab/clean") / (key + ".npz")) as original,
        np.load(path / group / (key + ".npz")) as f,
    ):
        np.testing.assert_array_equal(f["rows"], original["rows"])
        if str(f["group"]) != group:
            raise ValueError("wrong reading condition")
        keys = [k for k in f.files if k in ("pooled", "projected") or k.startswith("learned_")]
        if not keys:
            raise ValueError("empty learned representation")
        for k in keys:
            x = f[k]
            if len(x) != len(y) or not np.isfinite(x).all():
                raise ValueError("unexpected neural features")
            features[k] = x
        if extra:
            with np.load(extra / group / (key + ".npz")) as ext:
                np.testing.assert_array_equal(ext["rows"], f["rows"])
                if str(ext["group"]) != group or str(ext["model"]) != str(f["model"]):
                    raise ValueError("inconsistent readouts")
                for k in ext.files:
                    if k.startswith("learned_"):
                        features[k] = ext[k]
    return y, names, features


def evaluate(i, group, a):
    start = time.monotonic()
    key = DEVELOP[i]
    folder = a.out / group / key
    folder.mkdir(exist_ok=True, parents=True)
    methods = {v: v for v in a.views}
    if a.reference:
        methods["reference"] = REFERENCE[group]
    data = inputs(i, group, a.features, a.extra)
    with np.load(a.features / group / (key + ".npz")) as f:
        reader = str(f["model"])
    model = network.load(a.predictor)
    bundle = digest(a.predictor)
    # One bank is shared by all matching readers and model choices.
    _, est, dig = banks.strategy(True)
    cache = a.cache / key
    cache.mkdir(exist_ok=True, parents=True)
    for name, view in methods.items():
        dst = folder / (name + ".json")
        if dst.exists():
            results = json.loads(dst.read_text())
            if results["predictor"] != bundle or results["reader"] != reader:
                raise ValueError("unexpected model")
            continue
        rows = []
        gram = None
        for ex in studies(i, reader=lambda j: data, views=(view,)):
            # When a comparator has already run, reuse its exact checked
            # predictions and the original case hash.
            path = cache
            if name == "reference":
                path = (
                    Path("lab/banks2") / ("clean" if group == "develop" else "remainder") / str(i)
                )
            bank = banks.predictions(ex, path, 84, dig, est)
            if not all(bank.support):
                raise ValueError("unsupported outcome")
            ests = network.combine(ex.study, bank, network.channel_weights(bank.features, model))
            if gram is None:
                gram = gram_matrix(ex.study.x, ex.study.query)
            signal = explained(gram, (ex.target[:, 1] - ex.target[:, 0]) / ex.unit)
            rows.append(
                {
                    **ex.labels,
                    "variation": signal["variation"],
                    "information": signal["improvement"],
                    "group": group,
                    "method": name,
                    "sha": fingerprint(ex),
                    "responses": sha256(
                        ex.target.tobytes() + ex.study.y.tobytes() + ex.study.a.tobytes()
                    ).hexdigest(),
                    **score(ests, ex),
                }
            )
        # Decoder probes use separate rows of the score file and never
        # alter either the embeddings or the study-level predictions.
        labels = [{**e, "group": group, "method": name} for e in probes(i, *data, [view])]
        tmp = dst.with_suffix(".partial")
        tmp.write_text(
            json.dumps(
                {"cases": rows, "diagnostics": labels, "reader": reader, "predictor": bundle},
                allow_nan=False,
                default=lambda z: z.item(),
            )
        )
        tmp.replace(dst)
        print(key, group, name, len(rows), round(time.monotonic() - start, 1), flush=True)


def analyze(a):
    rows = []
    diagnostics = []
    for group in a.groups:
        for i in a.indices:
            key = DEVELOP[i]
            for name in list(a.views) + (["reference"] if a.reference else []):
                r = json.loads((a.out / group / key / (name + ".json")).read_text())
                if len(r["cases"]) != 15 or r["predictor"] != digest(a.predictor):
                    raise ValueError("incomplete fit")
                rows.extend(r["cases"])
                diagnostics.extend(r["diagnostics"])
    f = pd.DataFrame(rows)
    d = pd.DataFrame(diagnostics)
    if f.duplicated(["cohort", "group", "method", "law", "ot"]).any():
        raise ValueError("duplicate predictions")
    g = f.groupby(["cohort", "law", "ot"])
    if g["responses"].nunique().max() != 1:
        raise ValueError("mismatched patient responses")
    for k in ("dvar", "cvar", "tvar"):
        if g[k].std().max() > 1.0e-7:
            raise ValueError("different targets")
    a.report.mkdir(parents=True, exist_ok=False)
    f.to_csv(a.report / "cases.csv", index=False)
    d.to_csv(a.report / "probes.csv", index=False)
    for name, add in (("all", []), ("cancer", ["cohort"]), ("law", ["law"])):
        keys = ["ot", "group", "method", *add]
        table = summary(f, keys)
        availability = f.groupby(keys, as_index=False)[["variation", "information"]].sum()
        availability["readable_gain"] = (
            100
            * availability["information"]
            / availability.variation.where(availability.variation > 1.0e-10)
        )
        table.merge(availability, on=keys).to_csv(a.report / (name + ".csv"), index=False)
    d.groupby(["group", "method", "generic"])[["r2", "corr"]].mean().to_csv(
        a.report / "overall.csv"
    )
    d.groupby(["group", "method", "name"])[["r2", "corr"]].mean().to_csv(a.report / "trait.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--extra", type=Path)
    p.add_argument("--predictor", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--groups", nargs="+", choices=list(REFERENCE), default=list(REFERENCE))
    p.add_argument("--views", nargs="+", default=["pooled", "projected"])
    p.add_argument("--reference", action="store_true")
    p.add_argument("--report", type=Path)
    p.add_argument("--cache", type=Path, default=Path("lab/learned_banks"))
    a = p.parse_args()
    if a.report:
        analyze(a)
    else:
        for condition in a.groups:
            for j in a.indices:
                evaluate(j, condition, a)
