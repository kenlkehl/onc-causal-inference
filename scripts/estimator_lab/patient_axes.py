"""Orient neural history vectors using pre-index events from separate patients."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.note_learning.directions import Projection
from oci.representation_lab import cross_records, patient_axes
from oci.trajectory_learning.observations import Records
from oci.trajectory_learning.panel import Scale

from . import reader_archive, scramble_axes
from .confirm_models import digest
from .extra_panel import put
from .raw_histories import split
from .reader_features import save
from .sequence_trials import digest as people
from .series_fit import partitions

SOURCES = {"full": "parallel", "unlabeled": "no_trials", "rotated": "parallel"}
VECTORS = {
    "full": "learned_sequence",
    "unlabeled": "view_latent",
    "rotated": "learned_sequence",
}


def auxiliary(a, groups, ids, tr, va):
    series, calendar, versions = [], [], {}
    keep = np.zeros(len(ids), bool)
    keep[tr] = True
    for key, rows in groups:
        path = a.series / (key + ".npz")
        events = Records.load(path, rows)
        series.append(events)
        metadata = a.data / "auxiliary" / key / "records.npz"
        with np.load(metadata) as f:
            order = np.argsort(f["patients"])
            np.testing.assert_array_equal(f["patients"][order], rows)
            if str(f["split"]) != "auxiliary":
                raise ValueError("historical patients required")
            calendar.append(cross_records.cadence(f["notes"], f["days"])[order])
        versions[key] = {"series": digest(path), "dates": digest(metadata)}
    masks = np.split(keep, np.cumsum([s.n for s in series])[:-1])
    scale = Scale.fit(series, masks, min_people=250)
    width = len(scale.keys) * len(cross_records.SUMMARIES) + calendar[0].shape[1]
    y = np.zeros((len(ids), width), dtype=np.float32)
    cursor = 0
    for s, c, m in zip(series, calendar, masks, strict=True):
        z = np.column_stack([cross_records.summarize(s, scale), c])
        available = np.isfinite(z[m])
        mu = np.nansum(z[m], axis=0) / np.maximum(1, available.sum(0))
        # A missing value carries the site's training mean. Frequency
        # columns already record the absence of the measurement.
        y[cursor : cursor + s.n] = np.where(np.isfinite(z), z, mu)
        cursor += s.n
    if cursor != len(ids) or not np.isfinite(y).all():
        raise ValueError("failed to reconstruct auxiliary task matrix")
    metadata = {
        "order": people(ids),
        "training": people(ids[tr]),
        "validation": people(ids[va]),
        "columns": width,
        "channels": len(scale.keys),
        "inputs": versions,
    }
    return y, metadata


def reader(a, key):
    return a.original if SOURCES[key] == "parallel" else a.home / SOURCES[key]


def rotate(a, key, model, x):
    if key != "rotated":
        return x, {}
    p = a.basis / "basis.npz"
    version = json.loads(p.with_suffix(".json").read_text())
    if version["network"] != model or digest(p) != version["matrix"]:
        raise ValueError("changed original projection")
    projection = Projection.load(p, model)
    z = projection.transform(x)
    rotation = scramble_axes.fixed_rotation(80, scramble_axes.SEEDS[0])
    return z @ rotation, {"projection": digest(p), "rotation": scramble_axes.SEEDS[0]}


def signature():
    return {
        f.name + "@" + f.parent.name: digest(f)
        for f in [
            Path(__file__),
            Path(patient_axes.__file__),
            Path(cross_records.__file__),
            Path(scramble_axes.__file__),
        ]
    }


def fit(a):
    start = time.monotonic()
    groups = split(a.root, "auxiliary")
    ids, site, _, tr, va = partitions(groups)
    targets, info = auxiliary(a, groups, ids, tr, va)
    print("panel", targets.shape, round(time.monotonic() - start, 1), flush=True)
    report = {
        "history": info,
        "readers": {},
        "code": signature(),
        "ridge": 0.015,
        "cutoff": 0.015,
    }
    a.out.mkdir(exist_ok=True, parents=True)
    for key, name in SOURCES.items():
        network = reader(a, key) / "best.pt"
        archive = a.archive / (name + ".npz")
        identity = reader_archive.identity(groups, a.data, network)
        hidden = reader_archive.checked(archive, identity, ids)
        if key == "unlabeled":
            base = json.loads(network.with_suffix(".json").read_text())
            if base.get("supplement") or base.get("trials"):
                raise ValueError("historical treatment supervision in control")
        raw, rotation = rotate(a, key, digest(network), hidden)
        model = patient_axes.fit(
            raw,
            targets,
            site,
            tr,
            va,
            width=80,
            ridge=report["ridge"],
            cutoff=report["cutoff"],
        )
        out = a.out / (key + ".npz")
        with out.open("xb") as f:
            np.savez(f, **vars(model))
        details = {
            "reader": digest(network),
            "archive": digest(archive),
            "model": digest(out),
            "intervention": rotation,
            "measured": len(model.cue),
            "median": float(np.median(model.score)) if len(model.score) else None,
            "rank": int(np.linalg.matrix_rank(model.coefficients)),
        }
        report["readers"][key] = details
        if details["rank"] != 80:
            raise ArithmeticError("insufficient output rank")
        print(
            key,
            details["measured"],
            details["median"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    put(a.out / "summary.json", report)


def export(a):
    source = a.out / "summary.json"
    report = json.loads(source.read_text())
    if report["code"] != signature():
        raise ValueError("other measurement protocol")
    train = np.concatenate([v for _, v in split(a.root, "auxiliary")])
    if people(train) != report["history"]["order"]:
        raise ValueError("different historical cohorts")
    for name, rows in split(a.root, "develop"):
        if np.intersect1d(train, rows).size:
            raise ValueError("overlapping historical patients")
        values = {}
        metadata = {"summary": digest(source)}
        for key in SOURCES:
            details = report["readers"][key]
            path = a.out / (key + ".npz")
            if details["model"] != digest(path):
                raise ValueError("changed directions")
            with np.load(path) as f:
                model = patient_axes.Map(**{k: f[k] for k in f.files})
            data = reader(a, key) / "values" / "develop" / (name + ".npz")
            with np.load(data) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                version = (
                    str(f["model"])
                    if key != "unlabeled"
                    else json.loads(str(f["identity"]))["reader"]["net"]
                )
                if str(f["group"]) != "develop" or version != details["reader"]:
                    raise ValueError("unexpected subjects or text model")
                z, rotation = rotate(a, key, version, f[VECTORS[key]])
            if details["intervention"] != rotation:
                raise ValueError("wrong transformation")
            if key == "rotated":
                audit = a.home / "rotation" / "develop" / (name + ".npz")
                with np.load(audit) as f:
                    np.testing.assert_array_equal(f["rows"], rows)
                    np.testing.assert_allclose(
                        f["view_rotate1"], z, rtol=5e-6, atol=5e-6
                    )
            values["view_paired_" + key] = model.transform(z).astype(np.float32)
            metadata[key] = digest(data)
        save(
            a.out / "values" / "develop" / (name + ".npz"),
            metadata,
            rows,
            "develop",
            values,
        )
        print(name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fit", "export"])
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--original", type=Path, default=Path("lab/neural/parallel"))
    p.add_argument("--basis", type=Path, default=Path("lab/neural/dirPaired"))
    p.add_argument("--archive", type=Path, default=Path("lab/reader_work/fixed_text"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/auxiliary"))
    args = p.parse_args()
    if args.action == "fit":
        fit(args)
    else:
        export(args)
