"""Learned chart measurements in nested 4k and 20k synthetic studies.

A shared representation has one common projection across the six cohorts.
Locally fitted vocabularies are deliberately excluded. The earlier pooled
study fixes the factual treatment studies, shuffled table and comparison fits.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS

from . import metrics, pooled_input, pooled_panel, pooled_studies
from .confirm_models import digest
from .extra_panel import checksum, predict, put
from .reader_panel import atomic
from .transport_eval import PROJECTION

OPTIONS = ("shared80", "plus_numbers", "plus_zeroed", "plus_series")
ORIGINAL = ("structured", "shared", "rotated", "notes")


def aligned(ids, parts):
    keys = np.concatenate([k for k, x in parts])
    rows = {int(v): i for i, v in enumerate(keys)}
    if (
        len(keys) != len(rows)
        or len(np.unique(ids)) != len(ids)
        or not set(ids) <= rows.keys()
    ):
        raise ValueError("unexpected patient assignment")
    return np.concatenate([x for _, x in parts], axis=0)[[rows[int(i)] for i in ids]]


def read(home, groups, expected):
    paths = {}
    parts = []
    maps = set()
    for cohort, rows in groups:
        columns = []
        mapping = []
        for source, wanted in (
            ("recorded", ("view_shared", "view_series")),
            ("width15/pfn/values", ("view_pfn",)),
            ("width15/masked/values", ("view_masked",)),
        ):
            f = home / source / "develop" / (cohort + ".npz")
            paths[str(f.relative_to(home))] = digest(f)
            with np.load(f, allow_pickle=False) as data:
                info = json.loads(str(data["identity"]))
                if source != "recorded":
                    mapping.append(info["map"])
                np.testing.assert_array_equal(rows, data["rows"])
                if str(data["group"]) != "develop":
                    raise ValueError("incorrect split")
                columns.extend(data[key] for key in wanted)
        if [x.shape for x in columns] != [
            (len(rows), p) for p in (80, 64, 80, 80)
        ] or len(set(mapping)) != 2:
            raise ValueError("invalid representations")
        maps.add(tuple(mapping))
        parts.append((rows, np.column_stack(columns)))
    if len(maps) != 1:
        raise ValueError("cohort-specific directions")
    z = aligned(expected, parts)
    if not np.isfinite(z).all():
        raise ValueError("invalid features")
    shared, dates, exact, zeroed = np.split(z, [80, 144, 224], axis=1)
    views = {
        "shared80": shared,
        "plus_numbers": np.column_stack([shared, exact]),
        "plus_zeroed": np.column_stack([shared, zeroed]),
        "plus_series": np.column_stack([shared, dates]),
    }
    return views, paths


def prepare(a):
    if digest(a.regression) != PROJECTION:
        raise ValueError("estimator changed")
    groups = pooled_input.split(a.root, "develop")
    order = pooled_input.partition(groups)
    views, source = read(a.features_home, groups, order)
    table, prior = pooled_panel.inputs(a)
    meta = {
        "version": 1,
        "options": list(OPTIONS),
        "endpoints": a.endpoints,
        "initial": pooled_panel.spec(a, "initial"),
        "hybrid": PROJECTION,
        "features": source,
        "table": digest(a.root / "train" / "documented.fp64.npy"),
        "code": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(pooled_input.__file__),
                Path(metrics.__file__),
                Path(pooled_studies.__file__),
                Path(pooled_panel.__file__),
                *sorted(Path(network.__file__).parent.glob("*.py")),
            ]
        },
        "baseline": {
            str(i): digest(a.previous / "initial" / f"{i}.json") for i in range(12)
        },
    }
    return meta, table, views, prior


def index(row):
    return tuple(row[k] for k in ("i", "degree", "obs", "ot", "size", "reader"))


def answers(path, version, i):
    block = json.loads(path.read_text())
    cases = block["cases"]
    if (
        block["version"] != version
        or len(cases) != 240
        or len({index(k) for k in cases}) != 240
        or not all(v["i"] == i for v in cases)
    ):
        raise ValueError("incomplete prior comparison")
    return {index(k): k for k in cases}


def same(ex, ref):
    q = ex.target / ex.unit
    np.testing.assert_allclose(
        [q[:, 0].var(), q[:, 1].var(), np.diff(q, axis=1).var()],
        [ref["cvar"], ref["tvar"], ref["dvar"]],
        atol=1.0e-10,
    )
    if ex.labels["scale"] != ref["scale"]:
        raise ValueError("different effect scale")


def scores(a, i, meta, table, views, prior, model):
    original = answers(a.previous / "initial" / f"{i}.json", meta["initial"], i)
    start = time.monotonic()
    records = []
    count = 0
    # Reproduce stored patient hashes on the original common measurements.
    for study in pooled_studies.cases(
        i,
        table,
        {"structured": prior["structured"]},
        pooled_input.SMALL,
        pooled_input.LARGE,
    ):
        if study.labels["ot"] not in a.endpoints:
            continue
        key = index(study.labels)
        if original[key]["sha"] != metrics.fingerprint(study):
            raise ValueError("original study changed")
    for ex in pooled_studies.cases(
        i, table, views, pooled_input.SMALL, pooled_input.LARGE
    ):
        if ex.labels["ot"] not in a.endpoints:
            continue
        key = index(ex.labels)
        path = a.out / str(i) / ("_".join(str(k) for k in key[1:]) + ".json")
        if not path.exists() and not a.report:
            estimate = predict(ex.study, model)
            row = {
                **ex.labels,
                **metrics.score(estimate, ex),
                "sha": metrics.fingerprint(ex),
                "frozen": a.frozen,
            }
            atomic(path, row)
        row = json.loads(path.read_text())
        if (
            index(row) != key
            or row["frozen"] != a.frozen
            or row["sha"] != metrics.fingerprint(ex)
        ):
            raise ValueError("different predictions")
        same(ex, original[key[:-1] + ("structured",)])
        records.append(row)
        count += 1
        if count % 4 == 0 and not a.report:
            print(
                i,
                count,
                ex.labels["ot"],
                ex.labels["size"],
                round(time.monotonic() - start, 2),
                flush=True,
            )
    if len(records) != 20 * len(views) * len(a.endpoints):
        raise ValueError("incomplete study panel")
    if a.with_original:
        old = answers(
            a.previous / "ensemble" / f"{i}.json", pooled_panel.spec(a, "ensemble"), i
        )
        for key, value in old.items():
            if value["sha"] != original[key]["sha"]:
                raise ValueError("different original study")
            if value["ot"] in a.endpoints:
                records.append(value)
    return records


def report(a, rows):
    import pandas as pd

    x = pd.DataFrame(rows)
    readers = set(OPTIONS + (ORIGINAL if a.with_original else ()))
    keys = ["i", "degree", "obs", "ot", "size"]
    if (
        x.duplicated([*keys, "reader"]).any()
        or set(x.reader) != readers
        or len(x) != len(readers) * len(a.endpoints) * 240
    ):
        raise ValueError("incomplete cases")
    if x.groupby(keys[:4])[["dvar", "cvar", "tvar"]].std().max().max() > 1e-9:
        raise ValueError("different query risks")
    a.report.mkdir(exist_ok=True, parents=True)
    x.to_csv(a.report / "cases.csv", index=False)
    for name, extra in (
        ("overall", []),
        ("by_order", ["degree"]),
        ("signal", ["degree", "scale"]),
        ("allocation", ["degree", "obs"]),
        ("replicates", ["i", "degree"]),
    ):
        metrics.summary(x, ["ot", "size", "reader", *extra]).to_csv(
            a.report / f"{name}.csv", index=False
        )
    groups = [
        metrics.summary(x[x.i != i], ["ot", "size", "reader"]).assign(omitted=i)
        for i in range(12)
    ]
    pd.concat(groups).to_csv(a.report / "omitted.csv", index=False)


def run(a):
    if len(set(a.endpoints)) != len(a.endpoints):
        raise ValueError("duplicate endpoint")
    meta, table, views, prior = prepare(a)
    lock = a.out / "protocol.json"
    if not a.frozen:
        if a.report or a.indices or a.with_original:
            raise ValueError("freeze before scoring")
        a.out.mkdir(parents=True, exist_ok=True)
        put(lock, meta)
        print(checksum(meta), flush=True)
        return
    if a.frozen != checksum(meta) or json.loads(lock.read_text()) != meta:
        raise ValueError("experiment changed")
    if bool(a.indices) == bool(a.report) or (a.with_original and not a.report):
        raise ValueError("fit selected populations or score all")
    model = network.load(a.regression)
    rows = []
    for i in a.indices or range(12):
        rows.extend(scores(a, i, meta, table, views, prior, model))
    if a.report:
        report(a, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--features-home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--previous", type=Path, default=Path("lab/pooled/paired"))
    p.add_argument("--features", type=Path, default=Path("lab/pooled/checked.npz"))
    p.add_argument(
        "--regression", type=Path, default=Path("lab/release/regression.npz")
    )
    p.add_argument("--models", type=Path, default=Path("lab/learners"))
    p.add_argument("--indices", type=int, nargs="+", choices=range(12))
    p.add_argument("--endpoints", nargs="+", choices=ENDPOINTS, default=["binary"])
    p.add_argument("--with-original", action="store_true")
    p.add_argument("--report", type=Path)
    p.add_argument("--frozen")
    p.set_defaults(readers=list(pooled_panel.READERS))
    run(p.parse_args())
