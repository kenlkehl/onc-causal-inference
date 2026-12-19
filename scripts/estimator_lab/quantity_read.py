"""Read exact quantities from text, supplying the original prose in both arms."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.note_learning.events import EventStore
from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
from oci.note_learning.records import Histories
from oci.representation_lab import quantity

from . import reader_archive
from .confirm_models import digest
from .event_train import groups, trials
from .quantity_fit import options, population, window
from .raw_histories import split
from .reader_features import save
from .reader_holdout import select
from .series_read import axes
from .trial_summary import pool


def check(a):
    checkpoint = a.out / "best.pt"
    selected = torch.load(checkpoint, weights_only=True, map_location="cpu")
    primary = torch.load(a.net, weights_only=True, map_location="cpu")
    meta = selected["meta"]
    if (
        meta["starting"] != digest(a.net)
        or meta["source"] != digest(Path(quantity.__file__))
        or meta["tokenizer"] != digest(a.data / "tokenizer.json")
        or meta["trials"] == digest(a.other)
        or meta["labels"] != digest(a.labels)
        or selected["settings"]["sites"] != a.sites
        or selected["shape"]["radius"] != a.radius
    ):
        raise ValueError("changed patients, model, vocabulary or supervision")
    net = quantity.Quantities(quantity.Shape(**selected["shape"]))
    net.load_state_dict(selected["reader"], strict=True)
    original = FullReader(Architecture(**primary["config"]))
    original.load_state_dict(primary["reader"], strict=True)
    flags = {
        "checkpoint": digest(checkpoint),
        "network": meta["starting"],
        "second": digest(a.other),
        "text_panel": digest(a.text_panel) if a.text_panel else None,
        "code": digest(Path(__file__)),
        "count": a.count,
        "penalty": a.penalty,
    }
    return net.to(a.device).eval(), original.to(a.device).eval(), meta, flags


def historical(a, encoder):
    spec, _, obs, _, ids, _, _, _, _ = groups(a)
    if digest(a.other) == spec["trials"]:
        raise ValueError("projection overlaps training trials")
    if a.text_panel:
        return reader_archive.read(a.text_panel, a.net, a.data, a.root)
    f = pool(
        encoder, EventStore(obs, a.device), mixed=torch.device(a.device).type == "cuda"
    )
    return ids, f


def infer(net, windows, a):
    store = quantity.Store(windows, net.config.vocab, a.device)
    return (
        quantity.predict(net, store, np.arange(len(windows.patient) - 1), a.batch)
        .cpu()
        .numpy()
    )


def learn(a, net, original, meta, flags):
    artifact = a.out / "basis.npz"
    record = artifact.with_suffix(".json")
    if record.exists():
        doc = json.loads(record.read_text())
        if digest(artifact) != doc["digest"] or flags != doc["flags"]:
            raise ValueError("changed coordinate matrix")
        return Projection.load(artifact, flags["checkpoint"])
    info, windows, ids, site, _, _, r, _ = population(a)
    if meta != info:
        raise ValueError("different histories")
    extra = infer(net, windows, a)
    del windows
    people, text = historical(a, original)
    np.testing.assert_array_equal(ids, people[: len(ids)])
    treatment, y = trials(a.other, np.sort(people), ids)
    x = np.column_stack((text[: len(ids)], extra))
    ref = np.zeros(len(ids), dtype=bool)
    ref[r] = True
    proj, stats = axes(x, treatment, y, site, ref, count=a.count, penalty=a.penalty)
    np.savez(
        a.out / "auxiliary.npz", rows=ids, features=extra, reader=flags["checkpoint"]
    )
    if proj.basis.shape[1] != a.count:
        raise ValueError("measurement dimension changed")
    proj.save(artifact, flags["checkpoint"])
    doc = {"flags": flags, "stats": stats, "digest": digest(artifact)}
    record.write_text(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(stats, flush=True)
    return proj


def primary_text(a, model, meta, rows, key):
    if a.group == "extra":
        docs, ids = Histories.load(a.extra / key, meta["tokenizer"], "extra")
        np.testing.assert_array_equal(rows, ids)
        data = SequenceStore(docs, model.config.vocab, device=a.device, cache=False)
        return model.predict(data, patients=32, limit=4096, bf16=False), meta[
            "starting"
        ]
    path = a.encoded / a.group / (key + ".npz")
    with np.load(path) as f:
        if (
            str(f["model"]) != meta["starting"]
            or str(f["group"]) != a.group
            or not bool(f["bf16"])
        ):
            raise ValueError("wrong primary encoder")
        np.testing.assert_array_equal(f["rows"], rows)
        return f["learned_sequence"], digest(path)


def run(a):
    started = time.monotonic()
    net, original, meta, flags = check(a)
    projection = learn(a, net, original, meta, flags)
    kind = "value" if net.config.numeric else "blank"
    data = select(a.root) if a.group == "extra" else split(a.root, a.group)
    for i in a.indices:
        if not 0 <= i < len(data):
            raise ValueError("unknown group")
        key, rows = data[i]
        windows, stamp = window(a, a.group, key, rows, meta)
        values = infer(net, windows, a)
        x, source = primary_text(a, original, meta, rows, key)
        joint = projection.transform(np.column_stack((x, values)))
        if not np.isfinite(joint).all():
            raise ValueError("invalid projection")
        dest = a.out / "values" / a.group / (key + ".npz")
        identity = {"words": stamp, "base": source, "fit": digest(a.out / "basis.json")}
        save(
            dest,
            identity,
            rows,
            a.group,
            {"view_" + kind: joint, "view_" + kind + "_hidden": values},
        )
        print(
            a.group, key, joint.shape, round(time.monotonic() - started, 1), flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    options(parser)
    parser.add_argument("--text-panel", type=Path)
    parser.add_argument("indices", nargs="*", type=int)
    parser.add_argument(
        "--group", choices=["develop", "indirect", "extra"], default="develop"
    )
    parser.add_argument(
        "--outcomes", type=Path, default=Path("lab/chart_tasks/parallel.npz")
    )
    parser.add_argument("--records", type=Path, default=Path("lab/events/parallel"))
    parser.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    parser.add_argument(
        "--encoded", type=Path, default=Path("lab/neural/parallel/values")
    )
    parser.add_argument("--count", type=int, default=80)
    parser.add_argument("--penalty", type=float, default=0.35)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.32)
    run(args)
