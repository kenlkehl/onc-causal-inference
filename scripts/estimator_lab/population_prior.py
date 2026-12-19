"""Compile portable language statistics from aggregate auxiliary measurements.

Within a training cohort, only records from the other training families
supply the background. Held-out cohorts contribute nothing to the reference.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from oci.note_learning.reference import Reference

from .raw_histories import split


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def create(a):
    groups = split(a.root, "auxiliary")
    index = np.load(a.root / "train" / "cohort_index.int32.npy")
    meta = json.loads((a.root / "manifest.json").read_text())["cohorts"]
    if len(set(a.fit)) != len(a.fit) or min(a.fit) < 0 or max(a.fit) >= len(groups):
        raise ValueError("eligible auxiliary cohorts required")
    by_site = {}
    ids = {}
    token = None
    for i in a.fit:
        name, eligible = groups[i]
        family = meta[int(index[eligible[0]])]["cancer"]
        with np.load(a.data / "auxiliary" / (name + ".npz")) as f:
            if token is None:
                token = str(f["sha"])
            rows = f["ids"]
            x = f["values"]
            if (
                token != str(f["sha"])
                or len(x) != len(rows)
                or str(f["group"]) != "auxiliary"
                or int(f["n"]) != len(rows)
                or not np.isin(rows, eligible).all()
            ):
                raise ValueError("misaligned reference corpus")
            by_site[i] = Reference.collect(token, [(f["units"], x)])
            ids[i] = family
            del x
            print(i, name, len(by_site[i].moments), flush=True)
    families = sorted(set(ids.values()))
    if len(families) < 2:
        raise ValueError("a cross-population prior needs at least two families")
    a.out.mkdir(exist_ok=False, parents=True)
    files = {}
    for name in [None] + families:
        group = Reference.combine(v for i, v in by_site.items() if not name or ids[i] != name)
        label = "all" if not name else "other_" + str(families.index(name))
        path = a.out / (label + ".npz")
        group.save(path)
        files[label] = sha(path)
        print(label, group.n, len(group.moments), flush=True)
    usage = {i: "other_" + str(families.index(ids[i])) for i in a.fit}
    info = {"sha256": files, "fit": a.fit, "sources": usage, "tokenizer": token}
    (a.out / "manifest.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


def load(directory, fit, tokenizer, *, index=None):
    info = json.loads((directory / "manifest.json").read_text())
    if tokenizer != info["tokenizer"] or sorted(fit) != sorted(info["fit"]):
        raise ValueError("different background training families or tokenizer")
    name = info["sources"][str(index)] if index in fit else "all"
    if name != "all" and not (name.startswith("other_") and name[len("other_") :].isdigit()):
        raise ValueError("invalid background")
    path = directory / (name + ".npz")
    if sha(path) != info["sha256"][name]:
        raise ValueError("background digest failed")
    return Reference.load(path, tokenizer), info["sha256"]["all"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--fit", nargs="+", type=int, default=list(range(16)))
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    create(p.parse_args())
