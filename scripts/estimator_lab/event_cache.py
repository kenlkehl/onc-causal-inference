"""Cache every frozen, dated note state. No study variables are read here."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.events import Observations, read_notes
from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
from oci.note_learning.records import Histories

from .confirm_models import digest
from .raw_histories import split


def load(folder, group, key, expected, model):
    with np.load(folder / group / (key + ".npz"), allow_pickle=False) as f:
        if str(f["model"]) != model or str(f["group"]) != group:
            raise ValueError("wrong text encoder or condition")
        np.testing.assert_array_equal(f["rows"], expected)
        z = Observations(f["X"], f["days"], f["ptr"])
    z.check()
    if len(z.ptr) != len(expected) + 1:
        raise ValueError("patient count mismatch")
    return z


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18)
    reader = digest(a.net)
    meta = json.loads(a.net.with_suffix(".json").read_text())
    tokenizer = digest(a.data / "tokenizer.json")
    blob = torch.load(a.net, map_location="cpu", weights_only=True)
    if (
        tokenizer != meta["tokenizer"]
        or tokenizer != blob["tokenizer"]
        or blob["epoch"] != meta["epoch"]
    ):
        raise ValueError("mismatched sequence checkpoint")
    net = FullReader(Architecture(**blob["config"]))
    net.load_state_dict(blob["reader"], strict=True)
    net.eval().to(device)
    for group in a.groups:
        (a.out / group).mkdir(exist_ok=True, parents=True)
        items = split(a.root, group)
        indices = a.indices
        if not indices:
            indices = meta["controls"].get("indices") if group == "auxiliary" else None
        for i in indices or range(len(items)):
            name, expected = items[i]
            path = a.out / group / (name + ".npz")
            if path.exists():
                load(a.out, group, name, expected, reader)
                continue
            history, rows = Histories.load(a.data / group / name, tokenizer, group)
            order = np.argsort(rows)
            pos = order[np.searchsorted(rows[order], expected)]
            np.testing.assert_array_equal(rows[pos], expected)
            doc = history.subset(pos)
            source = SequenceStore(
                doc, net.config.vocab, device=device, cache=device.type == "cuda"
            )
            z = read_notes(net, source, bf16=device.type == "cuda", limit=a.limit)
            temp = path.with_suffix(".partial")
            with temp.open("wb") as f:
                np.savez(f, rows=expected, group=group, model=reader, X=z.X, days=z.days, ptr=z.ptr)
            temp.replace(path)
            print(
                group,
                name,
                len(z.days),
                len(doc.tokens),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            del z, doc, source, history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--groups", nargs="+", choices=["auxiliary", "develop", "indirect"], default=["auxiliary"]
    )
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=4096)
    run(p.parse_args())
