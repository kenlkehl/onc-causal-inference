"""Cross the teaching signals for the number reader and its final 80 axes.

Replay both diagonal conditions to check row identities and orientation.
Both off-diagonal conditions use only the same historical rows and as
before the two panels of historical treatment responses are disjoint.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.representation_lab import patient_axes

from . import pfn_read, reader_features
from .confirm_models import digest
from .event_train import trials
from .pfn_numkm import exact_panel
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions
from .series_read import axes


def align(groups, rows, meta, labels):
    ids, site, r, tr, va = partitions(groups)
    if (
        rows.ndim != 1
        or np.unique(rows).size != len(rows)
        or not np.isin(rows, ids).all()
    ):
        raise ValueError("unknown or duplicate historical person")
    order = np.argsort(ids)
    idx = order[np.searchsorted(ids[order], rows)]
    np.testing.assert_array_equal(ids[idx], rows)
    train = np.flatnonzero(np.isin(idx, tr))
    valid = np.flatnonzero(np.isin(idx, va))
    ref = np.isin(idx, r)
    for k, a in (("order", rows), ("train", rows[train]), ("valid", rows[valid])):
        if meta[k] != people(a):
            raise ValueError(f"mismatched {k} split")
    if (
        labels["partitions"] != people(np.r_[tr, va, site])
        or labels["trials"] is not None
    ):
        raise ValueError("incorrect measurement panel")
    for k, a in (("train", tr), ("valid", va), ("ref", r)):
        if labels[k + "_sha"] != people(ids[a]):
            raise ValueError("measurement order changed")
    return idx, site[idx], train, valid, ref


def read_matrix(path, rows, model):
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["rows"], rows)
        if (
            str(f["group"]) != "develop"
            or json.loads(str(f["identity"]))["model"] != model
        ):
            raise ValueError("wrong reader or population")
        return f["unprojected"]


def check(x, reference, width=80):
    if x.shape != (len(reference), width) or not np.isfinite(x).all():
        raise ValueError("wrong rank or nonfinite projection")
    np.testing.assert_allclose(x, reference, atol=6e-5, rtol=1e-5)


def cross(a):
    previous = a.home / "pretreatment"
    labels = previous / "measurements.npz"
    old = a.home / "pfn"
    other = previous / "pfn"
    tr_path, me_path = [p / "best.pt" for p in (old, other)]
    tkey, mkey = map(digest, (tr_path, me_path))
    which, tm = pfn_read.checkpoint(tr_path, "cpu")
    net, mm = pfn_read.checkpoint(me_path, a.device)
    if (
        which.cfg.kind != "pfn"
        or net.cfg.kind != "pfn"
        or which.cfg.width != net.cfg.width
    ):
        raise ValueError("require matched readers with explicit numbers")
    if (
        mm["trials"] is not None
        or tm["trials"] in (None, digest(a.other))
        or mm["targets"] != digest(labels)
    ):
        raise ValueError("need independent and correctly matched teaching tasks")
    for k in ("order", "train", "valid", "records", "stride", "sites"):
        if tm[k] != mm[k]:
            raise ValueError(f"training panel mismatch for {k}")
    old_axes = a.home / "width15/pfn/basis.npz"
    old_info = json.loads(old_axes.with_suffix(".json").read_text())
    original = old / "projection/shared.npz"
    if (
        digest(original) != old_info["fit"]["features"]
        or digest(old_axes) != old_info["digest"]
        or digest(a.other) != old_info["fit"]["observations"]
        or tkey != old_info["fit"]["model"]
        or old_info["fit"]["penalty"] != 0.15
    ):
        raise ValueError("trial projection mismatch")
    saved = Projection.load(old_axes, tkey)
    measured = other / "projection/measured.npz"
    measurements = other / "projection/shared.npz"
    with np.load(original, allow_pickle=False) as f:
        if str(f["model"]) != tkey:
            raise ValueError("unmatched trial reader")
        xt, rows, site0, r0 = (f[k] for k in ("features", "rows", "site", "ref"))
    with np.load(measured, allow_pickle=False) as f:
        info = json.loads(str(f["identity"]))
        stored = patient_axes.Map(**{k: f[k] for k in f.files if k != "identity"})
        if info["reader"] != mkey or info["input"] != digest(labels):
            raise ValueError("wrong measured panel")
    with np.load(measurements, allow_pickle=False) as f:
        np.testing.assert_array_equal(rows, f["rows"])
        if json.loads(str(f["identity"])) != info:
            raise ValueError("wrong hidden representation")
        xm = f["features"]
    groups = split(a.root, "auxiliary")
    with np.load(labels, allow_pickle=False) as f:
        idx, site, train, valid, r = align(groups, rows, mm, json.loads(str(f["info"])))
        target = f["labels"][idx]
    np.testing.assert_array_equal(site, site0)
    np.testing.assert_array_equal(r, r0)
    mm_replay = patient_axes.fit(xm, target, site, train, valid, width=80)
    check(mm_replay.transform(xm), stored.transform(xm))
    trial_measurement = patient_axes.fit(xt, target, site, train, valid, width=80)
    ids = np.sort(np.concatenate([p for _, p in groups]))
    treat, y = trials(a.other, ids, rows)
    measurement_trial, meta = axes(xm, treat, y, site, r, count=80, penalty=0.15)
    print(
        "cues, trial and measurement",
        len(trial_measurement.cue),
        len(stored.cue),
        "trial axes",
        meta,
        flush=True,
    )
    if measurement_trial.basis.shape[1] != 80:
        raise ValueError("insufficient trial directions")
    config = {
        "snapshots": [
            digest(p)
            for p in (
                tr_path,
                me_path,
                original,
                measurements,
                old_axes,
                measured,
                a.other,
                labels,
            )
        ],
        "version": [
            digest(Path(p))
            for p in (__file__, patient_axes.__file__, pfn_read.__file__)
        ],
        "trials": meta,
        "cues": list(map(int, trial_measurement.cue)),
    }
    return (
        net,
        ids,
        tkey,
        mkey,
        saved,
        stored,
        trial_measurement,
        measurement_trial,
        config,
    )


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.26)
    net, ids, tkey, mkey, tt, mm, tm, mt, config = cross(a)
    for name, rows in split(a.root, "develop"):
        if np.intersect1d(ids, rows).size:
            raise ValueError("historical patient in development")
        file = name + ".npz"
        xt = read_matrix(a.home / "pfn/values/develop" / file, rows, tkey)
        store, source = exact_panel(a, name, rows)
        xm = pfn_read.extract(net, store, rows, a.batch, a.device)
        with np.load(
            a.home / "width15/pfn/values/develop" / file, allow_pickle=False
        ) as f:
            np.testing.assert_array_equal(rows, f["rows"])
            check(tt.transform(xt), f["view_pfn"])
        with np.load(
            a.home / "pretreatment/pfn/values/develop" / file, allow_pickle=False
        ) as f:
            np.testing.assert_array_equal(rows, f["rows"])
            spec = json.loads(str(f["identity"]))
            if spec["input"] != source or spec["model"] != mkey:
                raise ValueError("input or measured model mismatch")
            check(mm.transform(xm), f["view_record_pfn"])
        out = {
            "view_measurement_trial": mt.transform(xm),
            "view_trial_measurement": tm.transform(xt).astype(np.float32),
        }
        reader_features.save(
            a.out / "values" / "develop" / file,
            {"config": config, "source": source},
            rows,
            "develop",
            out,
        )
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=48)
    p.set_defaults(group="develop", block=64)
    run(p.parse_args())
