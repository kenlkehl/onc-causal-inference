"""Train a convolutional reader on exactly the PFN readers' historical patients."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.records import Histories

from . import parallel_fit
from .confirm_models import digest
from .paired_histories import combine
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def restrict(ids, requested):
    if (
        len(np.unique(ids)) != len(ids)
        or len(np.unique(requested)) != len(requested)
        or ids.ndim != 1
        or requested.ndim != 1
        or not len(requested)
    ):
        raise ValueError("unique patient identifiers required")
    pos = np.argsort(ids)
    loc = np.searchsorted(ids[pos], requested)
    if (loc == len(ids)).any() or not np.array_equal(ids[pos[loc]], requested):
        raise ValueError("different patient identifiers")
    return pos[loc]


def cohort(a):
    frozen = a.compare / "best.pt"
    info = torch.load(frozen, weights_only=True, map_location="cpu")["info"]["spec"]
    groups = split(a.root, "auxiliary")
    ids, site, r, tr, va = partitions(groups)
    with np.load(a.compare / "projection/shared.npz") as f:
        rows = f["rows"]
        loc = restrict(ids, rows)
        if str(f["model"]) != digest(frozen) or info["order"] != people(rows):
            raise ValueError("inconsistent reference reader")
        np.testing.assert_equal(f["site"], site[loc])
        np.testing.assert_equal(f["ref"], np.isin(loc, r))
    train = np.flatnonzero(np.isin(loc, tr))
    valid = np.flatnonzero(np.isin(loc, va))
    if info["train"] != people(rows[train]) or info["valid"] != people(rows[valid]):
        raise ValueError("different people used for training or validation")
    return groups, info, rows, loc, site[loc], np.isin(loc, r), train, valid


def observations(a):
    groups, info, rows, loc, site, reference, train, valid = cohort(a)
    if digest(a.directions) != info["targets"]:
        raise ValueError("wrong historical targets")
    with np.load(a.directions) as f:
        spec = json.loads(str(f["info"]))
        target = f["labels"][loc, : a.count]
        if target.shape != (len(rows), a.count) or spec["trials"] != info["trials"]:
            raise ValueError("different trial panel")
    token = digest(a.data / "tokenizer.json")
    if spec["tokenizer"] != token:
        raise ValueError("different tokenization")
    histories = []
    seen = []
    for j, (name, ids) in enumerate(groups):
        folder = a.data / "auxiliary" / name
        source = info["records"][name]
        if source["notes"] != digest(folder / "records.npz") or source[
            "tokens"
        ] != digest(folder / "tokens.bin"):
            raise ValueError("different input records")
        data, ix = Histories.load(folder, token, "auxiliary")
        np.testing.assert_array_equal(np.sort(ix), ids)
        selected = rows[site == j]
        if len(selected):
            histories.append(data.subset(restrict(ix, selected)))
            seen.append(selected)
    np.testing.assert_array_equal(np.concatenate(seen), rows)
    meta = {
        "controls_source": digest(a.compare / "best.pt"),
        "loader": digest(Path(__file__)),
        "trials": info["trials"],
        "targets": info["targets"],
        "tokenizer": token,
        "vocab": spec["vocab"],
        "training": len(train),
        "valid": len(valid),
        "reference": int(reference.sum()),
        "train_sha": people(rows[train]),
        "valid_sha": people(rows[valid]),
        "ref_sha": people(rows[reference]),
    }
    return meta, combine(histories), train, valid, target, site


def options(p):
    p.add_argument("out", type=Path)
    p.add_argument("--compare", type=Path, default=Path("lab/reader_work/pfn"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--directions", type=Path, default=Path("lab/chart_tasks/canonical.npz")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=913071)
    p.set_defaults(
        count=96,
        dim=48,
        width=128,
        dropout=0.12,
        initial=None,
        lr=0.001,
        boost=2.0,
        tiles=6144,
        batch=48,
        length=128,
        log=100,
        patience=6,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    options(parser)
    parallel_fit.run(parser.parse_args(), loader=observations)
