"""Cross reader training, study context and query writers, matching patient counts."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import network

from . import clean_panel, extra_panel, writer_populations
from .confirm_models import digest
from .metrics import score, summary
from .raw_histories import split


def strata(identity, n=4096, c=2000, q=224):
    result = {}
    for key in writer_populations.WRITERS:
        left = np.flatnonzero(identity[:n] == key)[:c]
        right = np.flatnonzero(identity[n:] == key)[:q]
        if len(left) != c or len(right) != q:
            raise ValueError("unmatched writer counts")
        result[key] = left, right
    return result


def context(study, index, query):
    return replace(
        study,
        x=study.x[index],
        a=study.a[index],
        y=study.y[index],
        event=None if study.event is None else study.event[index],
        query=study.query[query],
    )


def facts(a, j, labels):
    cancer, rows = split(a.root, "develop")[j]
    groups = strata(labels[rows])
    raw = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[rows]
    names = json.loads((a.root / "manifest.json").read_text())["documented_columns"]
    x = {}
    for source in writer_populations.SOURCES:
        folder = a.base / source / "export"
        with np.load(folder / "values" / a.group / (cancer + ".npz")) as f:
            np.testing.assert_array_equal(rows, f["rows"])
            if str(f["group"]) != a.group or str(f["model"]) != digest(folder / "basis.json"):
                raise ValueError("changed features")
            x[source] = f["learned_text"]
    # The recorded table is a privileged benchmark with unlabelled columns.
    x["recorded"] = raw[:, np.random.default_rng([41190, j]).permutation(raw.shape[1])]
    return (raw, names, x), groups


def setup(a):
    return {
        "group": a.group,
        "estimator": digest(a.model),
        "prediction": digest(Path(__file__)),
        "panel": digest(Path(clean_panel.__file__)),
        "records": digest(a.corpus / "manifest.json"),
        "readers": {
            x: digest(a.base / x / "export" / "basis.json") for x in writer_populations.SOURCES
        },
    }


def run(a):
    start = time.monotonic()
    label = writer_populations.origin(a.root, a.corpus)
    alg = network.load(a.model)
    spec = setup(a)
    a.out.mkdir(exist_ok=True, parents=True)
    for i in a.indices:
        output = a.out / f"{i}.json"
        if output.exists():
            if json.loads(output.read_text())["setup"] != spec:
                raise ValueError("conditions changed")
            continue
        data, groups = facts(a, i, label)
        query = np.concatenate([v[1] for v in groups.values()])
        reports = []
        arms = len(groups)
        # Every historical reader sees the same context assignments, responses,
        # follow-up and query patients. Only the representations differ.
        for ex in clean_panel.studies(i, views=tuple(data[2]), reader=lambda j, d=data: d):
            reader = ex.labels["view"]
            for key, (idx, _) in groups.items():
                trial = context(ex.study, idx, query)
                pred = {reader: extra_panel.predict(trial, alg)}
                if reader == "recorded":
                    pred["means"] = extra_panel.means(trial)
                for method, values in pred.items():
                    for (name, (_, q)), part in zip(
                        groups.items(), np.split(values, arms), strict=True
                    ):
                        live = replace(
                            ex, study=replace(trial, query=ex.study.query[q]), target=ex.target[q]
                        )
                        reports.append(
                            dict(
                                index=i,
                                context=key,
                                query=name,
                                reader=method,
                                group=a.group,
                                cancer=ex.labels["cohort"],
                                ot=ex.labels["ot"],
                                law=ex.labels["law"],
                                **score(part, live),
                            )
                        )
            if len(reports) % 60 == 0:
                print(a.group, i, len(reports), round(time.monotonic() - start, 1), flush=True)
        temp = output.with_suffix(".tmp")
        temp.write_text(
            json.dumps(
                {"setup": spec, "cases": reports}, allow_nan=False, default=lambda x: x.item()
            )
        )
        temp.replace(output)


def analyze(df):
    keys = ["index", "context", "query", "ot", "law", "group"]
    expected = {"means", "recorded", *writer_populations.SOURCES}
    if (
        df.duplicated(keys + ["reader"]).any()
        or set(df.reader) != expected
        or df.groupby(keys).size().ne(len(expected)).any()
        or df.groupby(keys)[["dvar", "cvar", "tvar"]].std().max().max() > 1e-10
        or df.groupby(["index", "group"]).size().ne(300).any()
    ):
        raise ValueError("incomplete crossed writer comparison")
    d = df.copy()
    d["shift"] = np.where(d.context == d["query"], "same", "different")
    d["trained"] = np.where(
        d.reader == d.context,
        "context",
        np.where(d.reader.isin(writer_populations.WRITERS), "other", d.reader),
    )
    return d


def report(a):
    records = []
    for a.group in ["develop", "indirect"]:
        expected = setup(a)
        for i in a.indices:
            r = json.loads((a.out / a.group / f"{i}.json").read_text())
            if r["setup"] != expected or any(
                x["index"] != i or x["group"] != a.group for x in r["cases"]
            ):
                raise ValueError("different settings")
            records.extend(r["cases"])
    data = analyze(pd.DataFrame(records))
    a.report.mkdir(parents=True, exist_ok=False)
    data.to_csv(a.report / "cases.csv", index=False)
    for key, groups in [
        ("overall", ["trained", "shift"]),
        ("individual", ["reader", "context", "query"]),
        ("law", ["trained", "shift", "law"]),
        ("cancer", ["trained", "shift", "cancer"]),
    ]:
        summary(data, ["group", "ot", *groups]).to_csv(a.report / (key + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--base", type=Path, default=Path("lab/writers"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--group", choices=["develop", "indirect"], default="develop")
    p.add_argument("--model", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report:
        report(a)
    else:
        a.out = a.out / a.group
        run(a)
