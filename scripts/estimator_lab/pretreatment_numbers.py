"""Use observed pre-index measurements as supervision for numeric note readers.

Task preparation and projection never load a treatment or response panel.
Channel identifiers are used only to group observations from the same
source. A new patient's representation uses the text and its dates only.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import cross_records, patient_axes

from . import patient_axes as measurements
from . import pfn_learn, pfn_read, reader_features
from .confirm_models import digest
from .pfn_numkm import exact_panel
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def selected(folder, groups, stride):
    if stride < 1:
        raise ValueError("positive stride required")
    rows = []
    for key, expected in groups:
        with np.load(folder / "auxiliary" / key / "records.npz") as store:
            ids = store["patients"]
        np.testing.assert_array_equal(np.sort(ids), expected)
        rows.append(ids[(np.arange(len(ids)) // 64) % stride == 0])
    return np.concatenate(rows)


def targets(raw, site, train, calendar):
    """Remove predictable appointment timing from events. Include dates separately."""
    raw = np.asarray(raw, dtype=np.float64)
    n, p = raw.shape
    if (
        len(site) != n
        or not 1 <= calendar < p
        or not np.isfinite(raw).all()
        or not len(train)
        or min(train) < 0
        or max(train) >= n
        or len(np.unique(train)) != len(train)
    ):
        raise ValueError("invalid historical records")
    z = np.empty_like(raw)
    keep = np.zeros(n, bool)
    keep[train] = True
    for cohort in np.unique(site):
        member = site == cohort
        use = keep[member]
        if use.sum() < 3:
            raise ValueError("insufficient history")
        data = raw[member] - raw[member][use].mean(0)
        timing = data[:, -calendar:]
        b = timing / np.maximum(1.0e-5, timing[use].std(0))
        history = data[:, :-calendar]
        g = b[use].T @ b[use] + 0.005 * use.sum() * np.eye(calendar)
        coeff = np.linalg.solve(g, b[use].T @ history[use])
        z[member] = np.column_stack((history - b @ coeff, timing))
    z = z / np.maximum(z[train].std(0), 0.035)
    return z.clip(-5.0, 5.0).astype(np.float32)


def make(a):
    groups = split(a.root, "auxiliary")
    ids, site, ref, tr, va = partitions(groups)
    chosen = selected(a.data, groups, a.stride)
    idx = np.isin(ids, chosen)
    t, v = tr[idx[tr]], va[idx[va]]
    data, stats = measurements.auxiliary(a, groups, ids, t, v)
    if sum(idx) != len(chosen):
        raise ValueError("unmatched people")
    count = data.shape[1] - stats["channels"] * len(cross_records.SUMMARIES)
    y = targets(data, site, t, count)
    # Preserve the row-order contract of the existing trainer. All rows
    # outside the common panel are masked and cannot contribute to fitting.
    y[~idx] = 0.0
    details = {
        "kind": "paired_history",
        "rank": y.shape[1],
        "calendar": count,
        "trials": None,
        "partitions": people(np.r_[tr, va, site]),
        "train_sha": people(ids[tr]),
        "valid_sha": people(ids[va]),
        "ref_sha": people(ids[ref]),
        "selected": people(chosen),
        "stride": a.stride,
        "panel": stats,
        "scripts": {
            p.name + "@" + p.parent.name: digest(p)
            for p in (
                Path(__file__),
                Path(measurements.__file__),
                Path(cross_records.__file__),
            )
        },
    }
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("xb") as file:
        np.savez(file, info=json.dumps(details, sort_keys=True), labels=y, rows=ids)
    print(len(chosen), len(t), len(v), stats["channels"], count, y.shape[1], flush=True)


def supervision(a):
    ids = split(a.root, "auxiliary")
    with np.load(a.labels, allow_pickle=False) as archive:
        spec = json.loads(str(archive["info"]))
        np.testing.assert_array_equal(
            np.concatenate([rows for _, rows in ids]), archive["rows"]
        )
        if (
            spec.get("trials") is not None
            or spec.get("kind") != "paired_history"
            or spec["stride"] != a.stride
            or a.sites != len(ids)
            or spec["selected"] != people(selected(a.raw, ids, a.stride))
            or spec["rank"] != archive["labels"].shape[1]
        ):
            raise ValueError("different people, schedule or targets")
        a.targets = spec["rank"]
    return spec


def orient(a, net, meta, key):
    source = a.out / "projection"
    source.mkdir(exist_ok=True)
    file = source / "measured.npz"
    code = {
        p.name: digest(p)
        for p in [Path(__file__), Path(patient_axes.__file__), Path(pfn_read.__file__)]
    }
    identity = json.dumps(
        {"reader": key, "input": digest(a.labels), "code": code}, sort_keys=True
    )
    if file.exists():
        with np.load(file, allow_pickle=False) as f:
            if str(f["identity"]) != identity:
                raise ValueError("different map")
            model = patient_axes.Map(**{k: f[k] for k in f.files if k != "identity"})
        return model, digest(file)
    info, store, tr, va, site, _, target = pfn_learn.population(a)
    if info != meta or info["trials"] is not None or net.cfg.targets != a.targets:
        raise ValueError("unmatched reader")
    x = pfn_read.extract(net, store, store.rows, a.batch, a.device)
    model = patient_axes.fit(x, target, site, tr, va, width=80)
    print(
        "axes",
        net.cfg.kind,
        len(model.cue),
        np.median(model.score),
        np.linalg.matrix_rank(model.coefficients),
        flush=True,
    )
    features = source / "shared.npz"
    with features.open("wb") as f:
        np.savez(f, identity=identity, features=x, rows=store.rows)
    with file.open("xb") as f:
        np.savez(f, identity=identity, **asdict(model))
    return model, digest(file)


def export(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.30)
    supervision(a)
    file = a.out / "best.pt"
    reader = digest(file)
    net, meta = pfn_read.checkpoint(file, a.device)
    projection, sha = orient(a, net, meta, reader)
    previous = np.concatenate([r for _, r in split(a.root, "auxiliary")])
    expected = next(iter(meta["records"].values()))
    for key, rows in split(a.root, "develop"):
        if np.intersect1d(rows, previous).size:
            raise ValueError("overlap")
        store, source = exact_panel(a, key, rows)
        for tag in ("codec", "encoder", "vocab", "code", "block"):
            if source[tag] != expected[tag]:
                raise ValueError("input embedding changed")
        name = "view_record_" + net.cfg.kind
        x = pfn_read.extract(net, store, rows, a.batch, a.device)
        v = projection.transform(x)
        reader_features.save(
            a.out / "values" / "develop" / (key + ".npz"),
            {"model": reader, "map": sha, "input": source},
            rows,
            "develop",
            {name: v.astype(np.float32)},
        )
        print(key, len(v), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="task", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/auxiliary"))
    p.add_argument("--stride", type=int, default=4)
    for mode in ("train", "export"):
        p = sub.add_parser(mode)
        pfn_learn.arguments(p)
        if mode == "train":
            p.add_argument("kind", choices=("pfn", "masked", "moments"))
            p.set_defaults(seed=913071, lr=0.001, patience=6, epochs=24, bf16=True)
        else:
            p.set_defaults(block=64, group="develop")
    a = parser.parse_args()
    if a.task == "prepare":
        make(a)
    elif a.task == "train":
        supervision(a)
        pfn_learn.fit(a)
    else:
        export(a)
