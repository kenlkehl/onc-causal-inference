"""Predict pretreatment records using the PFN's text and amount pathways.

These paired historical tasks need neither outcome simulations nor a trial
projection. Only the pre-index text representation travels to a new study.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import cross_records
from oci.representation_lab.readers import PFNReader

from . import cross_fit
from .confirm_models import digest
from .pfn_numkm import exact_panel
from .pfn_read import checkpoint, extract
from .raw_histories import split
from .reader_features import save
from .sequence_trials import digest as people
from .series_fit import partitions

WIDTH = 128


def pre_index(src, groups, token):
    """Require the pure pre-index task inventory and all three partitions."""
    ids, site, ref, train, check = partitions(groups)
    with np.load(src, allow_pickle=False) as f:
        if set(f.files) != {"meta", "labels", "rows"}:
            raise ValueError("incorrect target fields")
        np.testing.assert_array_equal(ids, f["rows"])
        meta = json.loads(str(f["meta"]))
        y = f["labels"]
    if set(meta) != {
        "inputs",
        "tokenizer",
        "train_sha",
        "valid_sha",
        "ref_sha",
        "partitions",
        "order",
        "min_people",
        "remove_dates",
        "tags",
        "variance",
        "algorithm",
    }:
        raise ValueError("different pretreatment target definition")
    if (
        not meta["remove_dates"]
        or meta["tokenizer"] != token
        or meta["partitions"] != people(np.r_[train, check, site])
        or meta["algorithm"] != digest(Path(cross_records.__file__))
        or meta["order"] != people(ids)
        or len(meta["tags"]) != WIDTH
        or set(meta["inputs"]) != {k for k, _ in groups}
        or any(s not in cross_records.SUMMARIES for _, s in meta["tags"])
        or any(
            meta[k + "_sha"] != people(ids[ix])
            for k, ix in [("train", train), ("valid", check), ("ref", ref)]
        )
        or y.shape != (len(ids), WIDTH)
        or not np.isfinite(y).all()
    ):
        raise ValueError("different histories, tasks or supervision")
    return y, meta


def prepare(a):
    """Write the matched loss interface, declaring that no trials were used."""
    groups = split(a.root, "auxiliary")
    y, meta = pre_index(a.pairs, groups, digest(a.raw / "tokenizer.json"))
    for key, _ in groups:
        notes = a.raw / "auxiliary" / key
        sources = [
            a.series / (key + ".npz"),
            notes / "records.npz",
            notes / "tokens.bin",
        ]
        if [digest(p) for p in sources] != meta["inputs"][key]:
            raise ValueError("target inputs differ")
    info = {
        k: meta[k]
        for k in [
            "tokenizer",
            "partitions",
            "train_sha",
            "valid_sha",
            "ref_sha",
            "order",
        ]
    }
    info.update(
        {
            "trials": None,
            "rank": WIDTH,
            "source": digest(a.pairs),
            "features": "pre_index_v1",
            "build": digest(Path(cross_fit.__file__)),
            "integration": digest(Path(__file__)),
        }
    )
    a.out.mkdir(exist_ok=True, parents=True)
    dest = a.out / "targets.npz"
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            if json.loads(str(f["info"])) != info:
                raise ValueError("changed targets")
            np.testing.assert_array_equal(f["labels"], y)
    else:
        with dest.open("xb") as f:
            np.savez(f, labels=y, info=json.dumps(info, sort_keys=True))
    print(y.shape, digest(dest), flush=True)


def head(net, x):
    """All 128 coordinates in fixed task order. No loss-based selection."""
    if (
        net.training
        or not isinstance(net.reader, PFNReader)
        or net.cfg.targets != WIDTH
    ):
        raise ValueError("need the paired reader")
    if x.ndim != 2 or x.shape[1] != net.cfg.width or not np.isfinite(x).all():
        raise ValueError("expected complete hidden states")
    with torch.no_grad():
        h = net.head(
            torch.as_tensor(x, dtype=torch.float32, device=net.head[-1].weight.device)
        )
        return h.cpu().numpy()


def checked(a, path):
    directory = a.out
    targets = directory / "targets.npz"
    net, info = checkpoint(path, a.device)
    with np.load(targets, allow_pickle=False) as f:
        labels = json.loads(str(f["info"]))
    if (
        labels.get("features") != "pre_index_v1"
        or labels["trials"] is not None
        or labels["integration"] != digest(Path(__file__))
        or labels["source"] != digest(a.pairs)
        or info["trials"] is not None
        or info["targets"] != digest(targets)
        or info["stride"] != 1
        or info["sites"] != 21
        or net.cfg.kind != path.parent.name
        or net.cfg.targets != WIDTH
    ):
        raise ValueError(
            "need a matched full-panel model based on paired records alone"
        )
    return net, info


def apply(a):
    started = time.monotonic()
    excluded = np.concatenate([rows for _, rows in split(a.root, "auxiliary")])
    selected = {}
    common = None
    for kind in ("pfn", "masked"):
        path = a.out / kind / "best.pt"
        net, info = checked(a, path)
        if common is not None and common != info:
            raise ValueError("different training data")
        selected[kind] = (net, digest(path))
        common = info
    training = next(iter(common["records"].values()))
    for key, rows in split(a.root, "develop"):
        if np.intersect1d(rows, excluded).size:
            raise ValueError("study was included in representation fitting")
        store, src = exact_panel(a, key, rows)
        if any(
            src[k] != training[k]
            for k in ("code", "codec", "encoder", "vocab", "block")
        ):
            raise ValueError("different input encoding")
        raw = {}
        spec = {"source": src, "code": digest(Path(__file__))}
        for kind, (net, sha) in selected.items():
            states = extract(net, store, rows, 48, a.device)
            raw["view_linked_" + kind + "_hidden"] = states
            raw["view_linked_" + kind] = head(net, states)
            spec[kind] = sha
        dest = a.out / "values" / "develop" / (key + ".npz")
        save(dest, spec, rows, "develop", raw)
        print(key, len(rows), round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=["prepare", "apply"])
    p.add_argument("--cache", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/auxiliary"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    p.set_defaults(group="develop", block=64)
    a = p.parse_args()
    if a.pairs is None:
        a.pairs = a.out / "reconstruct.npz"
    if a.action == "prepare":
        prepare(a)
    else:
        if a.cache is None:
            p.error("need a cache to read the six cohorts")
        torch.set_num_threads(1)
        if torch.device(a.device).type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.16)
        apply(a)
