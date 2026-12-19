"""A matched historical text encoder trained exclusively on pretreatment data.

The optional mixed objective also uses common directions estimated from
randomized observed trial responses on the same auxiliary patients.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.note_learning.reader import vocabulary
from oci.note_learning.records import Histories
from oci.representation_lab import cross_records
from oci.trajectory_learning.observations import Records

from . import parallel_fit
from .confirm_models import digest
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def make(a):
    start = time.monotonic()
    groups = split(a.root, "auxiliary")
    ids, site, r, tr, va = partitions(groups)
    records = []
    clocks = []
    sources = {}
    tok = digest(a.data / "tokenizer.json")
    for key, rows in groups:
        path = a.series / (key + ".npz")
        records.append(Records.load(path, rows))
        raw = a.data / "auxiliary" / key
        h, order = Histories.load(raw, tok, "auxiliary")
        ix = order.argsort()
        np.testing.assert_array_equal(order[ix], rows)
        clocks.append(cross_records.cadence(h.patient, h.dates)[ix])
        sources[key] = [
            digest(path),
            digest(raw / "records.npz"),
            digest(raw / "tokens.bin"),
        ]
    target = cross_records.build(
        records,
        clocks,
        tr,
        min_people=a.min_people,
        count=a.count,
        remove_dates=not a.include_dates,
    )
    meta = {
        "inputs": sources,
        "tokenizer": tok,
        "train_sha": people(ids[tr]),
        "valid_sha": people(ids[va]),
        "ref_sha": people(ids[r]),
        "partitions": people(np.r_[tr, va, site]),
        "order": people(ids),
        "min_people": a.min_people,
        "remove_dates": not a.include_dates,
        "tags": target.tasks,
        "variance": target.explained.tolist(),
        "algorithm": digest(Path(cross_records.__file__)),
    }
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("xb") as f:
        np.savez(
            f, labels=target.data, rows=ids, meta=json.dumps(meta, allow_nan=False)
        )
    print("targets", target.data.shape, round(time.monotonic() - start, 1), flush=True)


def observations(a):
    groups = split(a.root, "auxiliary")
    ids, site, r, tr, va = partitions(groups)
    tok = digest(a.data / "tokenizer.json")
    vocab = vocabulary(a.data / "tokenizer.json").get_vocab_size()
    with np.load(a.directions, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        np.testing.assert_array_equal(ids, f["rows"])
        y = f["labels"][:, : a.count].copy()
    if (
        meta["tokenizer"] != tok
        or meta["partitions"] != people(np.r_[tr, va, site])
        or len(y) != len(ids)
        or not y.shape[1]
        or not np.isfinite(y).all()
    ):
        raise ValueError("incompatible learning targets")
    study = {}
    if a.combined:
        with np.load(a.combined, allow_pickle=False) as f:
            t = json.loads(str(f["info"]))
            if any(
                t[k] != meta[k]
                for k in (
                    "tokenizer",
                    "partitions",
                    "train_sha",
                    "ref_sha",
                    "valid_sha",
                )
            ):
                raise ValueError("trials refer to different patients")
            labels = f["labels"][:, :96]
            y = np.column_stack((y * a.scale, labels))
            study = {"panel": digest(a.combined), "trials": t["trials"]}
    if a.initial:
        m = json.loads(a.initial.with_suffix(".json").read_text())
        if not a.combined or any(
            meta[k] != m[k] for k in ("tokenizer", "train_sha", "ref_sha", "valid_sha")
        ):
            raise ValueError(
                "unpaired initialization or prior labels would change supervision"
            )
        study["starting"] = digest(a.initial)
    docs = []
    indices = []
    pos = 0
    for key, rows in groups:
        base = a.data / "auxiliary" / key
        if [digest(base / "records.npz"), digest(base / "tokens.bin")] != meta[
            "inputs"
        ][key][1:]:
            raise ValueError("chart changed")
        h, order = Histories.load(base, tok, "auxiliary")
        ix = order.argsort()
        np.testing.assert_array_equal(order[ix], rows)
        docs.append(h)
        indices.append(ix + pos)
        pos += len(rows)
    idx = np.concatenate(indices)
    dates = np.concatenate([h.dates for h in docs])
    offsets = np.r_[
        0, np.cumsum(np.concatenate([np.diff(h.ptr) for h in docs]), dtype=np.int64)
    ]
    counts = np.r_[
        0, np.cumsum(np.concatenate([np.diff(h.patient) for h in docs]), dtype=np.int64)
    ]
    data = Histories(np.concatenate([h.tokens for h in docs]), offsets, dates, counts)
    data.validate()
    a.count = y.shape[1]
    site = site[np.argsort(idx)]
    y = y[np.argsort(idx)]
    info = {
        "targets": digest(a.directions),
        "tokenizer": tok,
        "vocab": vocab,
        "training": len(tr),
        "valid": len(va),
        "train_sha": people(ids[tr]),
        "valid_sha": people(ids[va]),
        "ref_sha": people(ids[r]),
        "supplement": study,
        "training_code": digest(Path(__file__)),
    }
    return info, data, idx[tr], idx[va], y.astype(np.float32), site


def main(a):
    if a.action == "targets":
        make(a)
    else:
        parallel_fit.run(a, loader=observations)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["targets", "train"])
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/auxiliary"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--min-people", type=int, default=250)
    p.add_argument("--include-dates", action="store_true")
    p.add_argument(
        "--directions", type=Path, default=Path("lab/reader_work/reconstruct.npz")
    )
    p.add_argument("--combined", type=Path)
    p.add_argument("--initial", type=Path)
    p.add_argument("--scale", type=float, default=0.65)
    p.add_argument("--device", default="cuda")
    for key, val in {
        "count": 128,
        "dim": 48,
        "width": 128,
        "seed": 617001,
        "epochs": 14,
        "patience": 4,
        "batch": 32,
        "length": 128,
        "tiles": 6144,
        "log": 500,
    }.items():
        p.add_argument("--" + key, type=int, default=val)
    for key, val in {"lr": 0.0009, "boost": 3.0, "dropout": 0.12}.items():
        p.add_argument("--" + key, type=float, default=val)
    main(p.parse_args())
