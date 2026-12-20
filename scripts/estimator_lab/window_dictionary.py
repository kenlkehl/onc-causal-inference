"""Repeat historical note matching with a fixed list of eligible measurements.

Limit training targets to the vocabulary inferred from the unperturbed historical
patients. The list supplies no examples of correct matches. Each channel's
alignment and accidental match score are calculated separately, so subsetting
them is equivalent to collecting them with the smaller vocabulary from scratch.
This is an explicit sensitivity study to the choice of historical inputs.
"""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from . import extra_panel, window_training
from .confirm_models import digest


def restrict(labels, keys, arrays):
    x, split, exact, hit, back = arrays
    if (
        not keys
        or len(set(keys)) != len(keys)
        or len(set(labels)) != len(labels)
        or not set(keys).issubset(labels)
        or len(x) != len(split)
        or any(v.shape != (len(split), len(labels)) for v in (exact, hit, back))
    ):
        raise ValueError("different vocabulary or sample")
    take = np.array([labels.index(key) for key in keys])
    return x, split, *(v[:, take] for v in (exact, hit, back))


def counts(arrays, name):
    _, code, exact, hit, bg = arrays
    result = []
    for k, part in ((1, "train"), (2, "validation")):
        take = code == k
        h = hit[take].sum(1)
        result.append(
            {
                "vocabulary": name,
                "subset": part,
                "mentions": int(take.sum()),
                "channels": exact.shape[1],
                "exact": int(exact[take].any(1).sum()),
                "near": int((h > 0).sum()),
                "multiple": int((h > 1).sum()),
                "background": float(bg[take].sum(1).mean()),
            }
        )
    return result


def prepare(a):
    if a.base.resolve() == a.out.resolve():
        raise ValueError("separate sensitivity run required")
    original = a.base / "intact" / "exact" / "tagger.pt"
    fit = torch.load(original, map_location="cpu", weights_only=True)
    source = fit["meta"]
    info = json.loads((a.base / "noisy" / "input.json").read_text())
    controls = (
        "train",
        "valid",
        "stride",
        "batch",
        "seed",
        "min_people",
        "epochs",
        "script",
        "tagger",
        "evidence",
        "window",
    )
    if (
        source["method"] != "exact"
        or source["intervention"] is not None
        or any(source[k] != info[k] for k in controls)
        or {k: (v["words"], v["side"]) for k, v in source["sources"].items()}
        != {k: (v["words"], v["side"]) for k, v in info["sources"].items()}
    ):
        raise ValueError("different historical training or validation set")
    opts = SimpleNamespace(
        **vars(a),
        output=a.out / "noisy",
        sites=len(info["sources"]),
        complete=False,
        **{k: info[k] for k in ("epochs", "stride", "batch", "seed", "min_people")},
    )
    full, arrays, reference = window_training.panel(opts)
    if reference != info:
        raise ValueError("different altered records")
    keys = tuple(fit["labels"])
    selected = restrict(full, keys, arrays)
    inventory = counts(arrays, "updated") + counts(selected, "held")
    fixed = {
        **info,
        "fixed": {
            "program": digest(Path(__file__)),
            "parent": digest(original),
            "previous": len(full),
            "present": len(keys),
            "inventory": inventory,
        },
    }
    destination = a.out / "intact" / "exact" / "tagger.pt"
    destination.parent.mkdir(exist_ok=True, parents=True)
    if not destination.exists():
        copyfile(original, destination)
    if digest(destination) != digest(original):
        raise ValueError("unmatched original control")
    description = opts.output / "input.json"
    opts.output.mkdir(exist_ok=True, parents=True)
    if not description.exists():
        extra_panel.put(description, fixed)
    if json.loads(description.read_text()) != fixed:
        raise ValueError("changed historical setup")
    print(inventory, flush=True)
    return opts, keys, selected, fixed


def run(a):
    start = monotonic()
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)
    opts, keys, selected, info = prepare(a)
    tensors = tuple(torch.as_tensor(x, device=a.device) for x in selected)
    del selected
    for method in window_training.evidence.METHODS:
        window_training.fit_one(opts, method, keys, tensors, info, start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/auxiliary"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(p.parse_args())
