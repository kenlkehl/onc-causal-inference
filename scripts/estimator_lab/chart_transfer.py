"""Match the portable model to the original chart experiment without refitting."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import chart_check, chart_sequences, confirm, extra_views
from .confirm_models import StudyEstimator, digest
from .history import CHECK
from .metrics import fingerprint, summary

CONTROLS = {"history": "text", "table+history": "table+text", "masked": "indirect"}
ORIGINAL = "7b0b18963595732a18b6c45dc0378c7995232b072ac2c1fe5564e060c678ab96"
VIEWS = tuple(CONTROLS)


def original(a):
    m = json.loads((a.original / "manifest.json").read_text())
    if confirm.describe(m) != ORIGINAL or m["source"] != confirm.implementation():
        raise ValueError("original protocol or implementation changed")
    if (
        digest(a.base / "model.json") != m["study"]
        or digest(a.model / "model.json") != chart_sequences.PRIMARY
    ):
        raise ValueError("different preset")
    model = json.loads((a.model / "model.json").read_text())
    if digest(a.base / "regression.npz") != model["sha256"]["regression.npz"]:
        raise ValueError("different treatment estimator")
    return m


def protocol(a):
    from oci.note_learning import inference

    original(a)
    code = {
        p.name: digest(p)
        for p in [
            Path(chart_sequences.__file__),
            Path(extra_views.__file__),
            *sorted(Path(inference.__file__).parent.glob("*.py")),
        ]
    }
    sources = {}
    for i, key in enumerate(CHECK):
        _, ids = chart_check.records(a.root, i)
        for name, condition in zip(("history", "masked"), chart_sequences.CONDITIONS, strict=True):
            src = a.features / key / (name + ".npz")
            meta = json.loads(src.with_suffix(".json").read_text())
            if (
                meta["sha"] != digest(src)
                or meta["condition"] != condition
                or meta["code"] != code
                or meta["reader"] != chart_sequences.PRIMARY
                or (meta["n"], meta["q"]) != (chart_check.N, chart_check.Q)
            ):
                raise ValueError("unexpected features")
            with np.load(src) as f:
                np.testing.assert_array_equal(ids, f["rows"])
                if (
                    set(f.files) != {"rows", name}
                    or f[name].shape != (len(ids), 128)
                    or not np.isfinite(f[name]).all()
                ):
                    raise ValueError("wrong reader output")
            sources[key + "/" + name] = {k: meta[k] for k in ("sha", "source", "tokens")}
    return {
        "reference": ORIGINAL,
        "reader": chart_sequences.PRIMARY,
        "implementation": digest(Path(__file__)),
        "code": code,
        "controls": CONTROLS,
        "sources": sources,
    }


def verify(a):
    marker = json.loads((a.out / "manifest.json").read_text())
    if confirm.describe(marker) != a.frozen or protocol(a) != marker:
        raise ValueError("changed transfer experiment")


def predict(a):
    verify(a)
    model = StudyEstimator(a.base)
    start = time.monotonic()
    for i in a.indices:
        path = a.out / (CHECK[i] + ".json")
        if path.exists():
            if json.loads(path.read_text())["protocol"] != a.frozen:
                raise ValueError("results belong to another experiment")
            continue
        rows = []
        for ex in chart_check.studies(i, a.features, VIEWS, root=a.root):
            rows.append(confirm.evaluate(model, ex))
            if len(rows) % 12 == 0:
                print(i, len(rows), round(time.monotonic() - start, 1), flush=True)
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps({"protocol": a.frozen, "results": rows}, allow_nan=False) + "\n")
        tmp.replace(path)


def matched(source, expected, ref=None):
    for row, ex in zip(source, expected, strict=True):
        if (
            row["sha"] != fingerprint(ex)
            or row["labels"] != ex.labels
            or (ref and row["experiment"] != ref)
        ):
            raise ValueError("study or pairing changed")
        if not row["scored"] or "selected" not in row["scores"]:
            raise ValueError("need complete paired results")
        yield {**row["labels"], **row["scores"]["selected"]}


def report(a):
    import pandas as pd

    verify(a)
    m = original(a)
    scores = []
    refs = ("table", *CONTROLS.values())
    for i, key in enumerate(CHECK):
        data = json.loads((a.out / (key + ".json")).read_text())
        if data["protocol"] != a.frozen:
            raise ValueError("different experiment")
        scores.extend(
            matched(data["results"], chart_check.studies(i, a.features, VIEWS, root=a.root))
        )
        confirm.verify_features(a.comparators, key, m, refs)
        path = a.original / "chart" / "study" / ("block_" + str(i) + ".jsonl")
        with path.open() as f:
            rows = [json.loads(line) for line in f]
        rows = [r for r in rows if r["labels"]["view"] in refs]
        scores.extend(
            matched(rows, chart_check.studies(i, a.comparators, refs, root=a.root), ORIGINAL)
        )
    t = pd.DataFrame(scores)
    keys = ["block", "law", "ot", "obs"]
    if (
        t.duplicated(keys + ["view"]).any()
        or len(t) != 6 * 48 * 7
        or t.groupby(keys).size().ne(7).any()
    ):
        raise ValueError("incomplete comparisons")
    if t.groupby(keys)[["cvar", "tvar", "dvar"]].std().max().max() > 1.0e-10:
        raise ValueError("different study targets")
    a.report.mkdir(exist_ok=False, parents=True)
    t.to_csv(a.report / "cases.csv", index=False)
    for tag, idx in [
        ("overall", []),
        ("cohort", ["cohort"]),
        ("mechanism", ["law"]),
        ("treatment", ["obs"]),
        ("full", ["law", "obs"]),
    ]:
        summary(t, ["ot", "view", *idx]).to_csv(a.report / (tag + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    for key, base in {
        "root": "lab/rich_arrays",
        "original": "lab/confirm",
        "base": "lab/release",
        "model": "research_models/learned_history",
        "features": "lab/seq_features",
        "comparators": "lab/confirm_features",
    }.items():
        p.add_argument("--" + key, type=Path, default=Path(base))
    p.add_argument("--frozen")
    p.add_argument("--report", type=Path)
    p.add_argument("--indices", type=int, choices=range(6), nargs="+", default=list(range(6)))
    a = p.parse_args()
    if not a.frozen:
        if a.report:
            p.error("need frozen inputs")
        spec = protocol(a)
        a.out.mkdir(exist_ok=False, parents=True)
        (a.out / "manifest.json").write_text(json.dumps(spec, sort_keys=True, indent=2) + "\n")
        print(confirm.describe(spec))
    elif a.report:
        report(a)
    else:
        predict(a)
