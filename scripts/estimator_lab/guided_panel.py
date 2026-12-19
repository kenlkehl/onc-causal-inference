"""Blind comparison of exchangeable and guided searches on fixed feature panels."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.representation_lab import guided

from . import clean_panel, contrast_panel, metrics, reader_panel
from .confirm_models import digest
from .history import DEVELOP
from .transport_eval import PROJECTION


def conditions(a, i):
    meta, ref, raw, names, x = contrast_panel.collect(a, i)
    base = Path(network.__file__).parent
    meta.update(
        {
            "scorer": digest(Path(__file__)),
            "estimation": digest(Path(guided.__file__)),
            "weights": digest(a.model),
            "files": {p.name: digest(p) for p in sorted(base.glob("*.py"))},
        }
    )
    if meta["weights"] != PROJECTION or meta["spec"]["predictor"] != PROJECTION:
        raise ValueError("different treatment estimator")
    return meta, ref, raw, names, x


def validated(row, meta, case):
    if (
        row["conditions"] != meta
        or row["key"] != case["sha"]
        or row["labels"] != case["labels"]
        or set(row["scores"]) != {"locked", "uniform", "guided", "mixture", "half"}
    ):
        raise ValueError("different comparison or observation set")
    previous = case["scores"]["selected"]
    actual = row["scores"]["locked"]
    np.testing.assert_allclose(
        [actual[k] for k in previous],
        [previous[k] for k in previous],
        rtol=1.0e-5,
        atol=2.0e-7,
    )
    return row


def file(a, i, j):
    return a.output / a.view / DEVELOP[i] / f"trial_{j:02d}.json"


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    torch.set_float32_matmul_precision("highest")
    model = network.load(a.model)
    for i in a.indices:
        meta, ref, raw, columns, x = conditions(a, i)
        trials = clean_panel.studies(
            i, ("ready",), reader=lambda _, r=raw, c=columns, m=x: (r, c, {"ready": m})
        )
        for j, (ex, old) in enumerate(zip(trials, ref, strict=True)):
            if metrics.fingerprint(ex) != old["sha"]:
                raise ValueError("different study")
            dest = file(a, i, j)
            if dest.exists():
                validated(json.loads(dest.read_text()), meta, old)
                continue
            predictions, details = guided.predict(
                ex.study, model, device=a.device, block=a.block
            )
            result = {
                "conditions": meta,
                "key": old["sha"],
                "labels": old["labels"],
                "scores": {k: metrics.score(v, ex) for k, v in predictions.items()},
                "details": details,
            }
            reader_panel.atomic(dest, validated(result, meta, old))
            print(
                i,
                j,
                ex.labels["law"],
                ex.study.outcome,
                round(details["mixture_mass"], 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )


def report(a):
    import pandas as pd

    rows = []
    evidence = []
    for i in a.indices:
        meta, ref, *_ = conditions(a, i)
        if len(ref) != 15:
            raise ValueError("missing reference study")
        for j, old in enumerate(ref):
            obj = validated(json.loads(file(a, i, j).read_text()), meta, old)
            rows.extend(
                {**obj["labels"], "method": k, **v} for k, v in obj["scores"].items()
            )
            evidence.append({**obj["labels"], **obj["details"]})
    df = pd.DataFrame(rows)
    if df.duplicated(["cohort", "law", "ot", "method"]).any():
        raise ValueError("duplicate study")
    target = a.output / a.view / "summary"
    target.mkdir(parents=True, exist_ok=True)
    df.to_csv(target / "cases.csv", index=False)
    pd.DataFrame(evidence).to_csv(target / "guide.csv", index=False)
    for name, columns in (("overall", []), ("cohort", ["cohort"]), ("law", ["law"])):
        metrics.summary(df, ["ot", "method", *columns]).to_csv(
            target / (name + ".csv"), index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(len(DEVELOP)))
    p.add_argument("--panels", type=Path, default=Path("lab/reader_work/dev"))
    p.add_argument(
        "--paths",
        type=Path,
        nargs="+",
        default=[Path("lab/neural/dirPaired/values/develop")],
    )
    p.add_argument("--view", default="learned_fusion")
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--block", type=int, default=768)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        report(args)
    else:
        run(args)
