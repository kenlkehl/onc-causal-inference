"""Freeze the historical representation once for simultaneous reader comparisons.

Only pre-index text, dates and a reader checkpoint enter the transformation.
These are research caches, not model files for distribution.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import full_text
from oci.note_learning.records import Histories

from .confirm_models import digest
from .raw_histories import split


def identity(groups, data, network):
    version = {
        "checkpoint": digest(network),
        "tokenizer": digest(data / "tokenizer.json"),
        "code": digest(Path(__file__)),
        "encoder": digest(Path(full_text.__file__)),
        "inputs": {},
    }
    for name, _ in groups:
        folder = data / "auxiliary" / name
        version["inputs"][name] = [
            digest(folder / k) for k in ("records.npz", "tokens.bin")
        ]
    return version


def checked(file, spec, expected):
    with np.load(file, allow_pickle=False) as f:
        if json.loads(str(f["version"])) != spec:
            raise ValueError("other reader or historical records")
        if not np.array_equal(f["rows"], expected) or len(np.unique(expected)) != len(
            expected
        ):
            raise ValueError("invalid patient order")
        x = f["features"]
        if x.ndim != 2 or len(x) != len(expected) or not np.isfinite(x).all():
            raise ValueError("invalid observations")
        return x


def read(file, network, data, root):
    groups = split(root, "auxiliary")
    expected = np.concatenate([rows for _, rows in groups])
    return expected, checked(file, identity(groups, data, network), expected)


def make(a):
    started = time.monotonic()
    groups = split(a.root, "auxiliary")
    version = identity(groups, a.data, a.net)
    people = np.concatenate([r for _, r in groups])
    if a.out.exists():
        checked(a.out, version, people)
        return
    state = torch.load(a.net, map_location="cpu", weights_only=True)
    model = full_text.FullReader(full_text.Architecture(**state["config"]))
    model.load_state_dict(state["reader"])
    model = model.to(a.device).eval()
    values = []
    for key, rows in groups:
        folder = a.data / "auxiliary" / key
        docs, ids = Histories.load(folder, version["tokenizer"], "auxiliary")
        order = np.argsort(ids)
        np.testing.assert_array_equal(ids[order], rows)
        store = full_text.SequenceStore(docs, model.config.vocab, device=a.device)
        features = model.predict(store, patients=32, limit=4096, bf16=False)
        values.append(features[order])
        print(key, len(rows), round(time.monotonic() - started, 1), flush=True)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = a.out.with_suffix(".writing")
    with tmp.open("xb") as f:
        np.savez(
            f,
            version=json.dumps(version, sort_keys=True),
            rows=people,
            features=np.vstack(values),
        )
    checked(tmp, version, people)
    tmp.replace(a.out)
    print("archive", digest(a.out), len(people), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.29)
    make(args)
