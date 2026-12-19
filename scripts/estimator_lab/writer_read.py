"""Freeze the reader and trial orientation for a writer-transfer comparison."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes import task_orientation
from oci.note_learning.directions import Projection
from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
from oci.note_learning.records import Histories

from . import writer_populations as pop
from .confirm_models import digest
from .event_train import trials
from .raw_histories import split
from .sequence_trials import digest as people


@torch.no_grad()
def encode(model, a, group, name, reader, expected, selected):
    docs, idx = Histories.load(a.data / group / name, reader, group)
    order = np.argsort(idx)
    if not np.array_equal(idx[order], np.sort(expected)):
        raise ValueError("inconsistent histories")
    ix = order[np.searchsorted(idx[order], selected)]
    np.testing.assert_array_equal(idx[ix], selected)
    # Forward only selected patients. Storing the token array never updates the reader.
    source = SequenceStore(docs, model.config.vocab, device=a.device, cache=False)
    return model.predict(source, rows=ix, limit=4096, bf16=a.bf16, patients=32)


def projection(a, model, settings, checkpoint):
    out = a.out / "basis.npz"
    meta = out.with_suffix(".json")
    token = settings["tokenizer"]
    if meta.exists():
        info = json.loads(meta.read_text())
        if info["setup"] != settings or digest(out) != info["sha"]:
            raise ValueError("changed mapping")
        return Projection.load(out, settings["model"])
    all_groups, chosen, all_ids, rows, site, r, tr, va = pop.spec(a)
    if (
        checkpoint["supervision"] != a.writer
        or checkpoint["historical"] != people(rows)
        or checkpoint["train_sha"] != people(rows[tr])
        or checkpoint["ref_sha"] != people(rows[r])
        or checkpoint["valid_sha"] != people(rows[va])
        or checkpoint["trials"] == settings["tasks"]
    ):
        raise ValueError("wrong writer, training people or prior trials")
    inputs = []
    for (key, full), (name, part) in zip(all_groups, chosen, strict=True):
        if key != name:
            raise ValueError("mismatched patients")
        z = encode(model, a, "auxiliary", name, token, full, part)
        inputs.append(z)
        print(name, z.shape, flush=True)
    subset = np.r_[r, tr]
    assigned, response = trials(a.tasks, all_ids, rows[subset])
    ref = np.arange(len(subset)) < len(r)
    proj, details = task_orientation.estimate(
        np.concatenate(inputs)[subset],
        assigned,
        response,
        site[subset],
        ref,
        count=64,
        penalty=0.23,
    )
    proj.save(out, settings["model"])
    meta.write_text(
        json.dumps(
            {"setup": settings, "details": details, "sha": digest(out)}, indent=2, sort_keys=True
        )
        + "\n"
    )
    print("directions", details, flush=True)
    return proj


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    folder = a.base / a.writer
    path = folder / "best.pt"
    check = json.loads(path.with_suffix(".json").read_text())
    weights = torch.load(path, weights_only=True, map_location="cpu")
    token = digest(a.data / "tokenizer.json")
    if (
        weights["tokenizer"] != token
        or check["tokenizer"] != token
        or weights["epoch"] != check["epoch"]
    ):
        raise ValueError("reader changed")
    model = FullReader(Architecture(**weights["config"]))
    model.load_state_dict(weights["reader"], strict=True)
    model.eval().to(a.device)
    settings = {
        "writer": a.writer,
        "tasks": digest(a.tasks),
        "tokenizer": token,
        "model": digest(path),
        "training": digest(path.with_suffix(".json")),
        "partition": a.partition,
        "mixed_precision": a.bf16,
        "code": [digest(Path(v)) for v in (__file__, pop.__file__, task_orientation.__file__)],
    }
    a.out = folder / "export"
    a.out.mkdir(exist_ok=True)
    proj = projection(a, model, settings, check)
    version = digest(a.out / "basis.json")
    for tag in ("develop", "indirect"):
        place = a.out / "values" / tag
        place.mkdir(parents=True, exist_ok=True)
        for name, raw in split(a.root, tag):
            file = place / (name + ".npz")
            if file.exists():
                with np.load(file) as f:
                    if str(f["model"]) != version or str(f["group"]) != tag:
                        raise ValueError("reader or condition changed")
                    np.testing.assert_array_equal(f["rows"], raw)
                continue
            z = encode(model, a, tag, name, token, raw, raw)
            x = proj.transform(z)
            tmp = file.with_suffix(".tmp")
            with tmp.open("xb") as stream:
                np.savez(stream, rows=raw, model=version, group=tag, learned_text=x)
            tmp.replace(file)
            print(tag, name, x.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("writer", choices=pop.SOURCES)
    p.add_argument("--base", type=Path, default=Path("lab/writers"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--tasks", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--partition", type=int, default=571903)
    run(p.parse_args())
