"""Apply both prespecified portable readers before any outcomes are made."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import inference
from oci.note_learning.records import Histories

from .confirm_models import digest
from .extra_histories import FRESH, N, Q, locate


def encode(reader, context, query):
    study, x = reader.fit_context(context)
    z = study.transform(query)
    if not np.isfinite(x).all() or not np.isfinite(z).all() or study.local is None:
        raise ValueError("unusable representation")
    return np.vstack((x, z))


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    start = time.monotonic()
    readers = {}
    identity = {
        "code": {
            p.name: digest(p)
            for p in [Path(__file__), *sorted(Path(inference.__file__).parent.glob("*.py"))]
        }
    }
    for key in ("primary", "alternative"):
        path = getattr(a, key)
        identity[key] = digest(path / "model.json")
        if identity[key] != getattr(a, key + "_id"):
            raise ValueError("mismatched model")
        model = inference.load(path, device=a.device)
        readers[key] = model.reader
    if identity["primary"] == identity["alternative"]:
        raise ValueError("identical readers")
    token = digest(a.primary / "tokenizer.json")
    if token != digest(a.alternative / "tokenizer.json"):
        raise ValueError("different vocabulary")
    version = json.dumps(identity, sort_keys=True)
    a.out.mkdir(parents=True, exist_ok=True)
    groups = locate(a.root)
    for i in a.indices:
        key, rows = groups[i]
        name = a.out / (key + ".npz")
        if name.exists():
            with np.load(name) as f:
                if str(f["reader"]) != version or int(f["n"]) != N or str(f["tokenizer"]) != token:
                    raise ValueError("different input")
                np.testing.assert_array_equal(rows, f["patients"])
            continue
        docs, ids = Histories.load(a.histories / key, token, "extra")
        np.testing.assert_array_equal(ids, rows)
        context = docs.subset(np.arange(N))
        query = docs.subset(np.arange(N, N + Q))
        data = {}
        for k, model in readers.items():
            data[k] = encode(model, context, query)
            print(key, k, data[k].shape, round(time.monotonic() - start, 1), flush=True)
        shared = len(readers["primary"].basis.singular)
        np.testing.assert_allclose(
            data["primary"][:, :shared], data["alternative"][:, :shared], atol=0.0001
        )
        temp = name.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez(stream, patients=rows, n=N, tokenizer=token, reader=version, **data)
        temp.replace(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("primary", type=Path)
    p.add_argument("alternative", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(len(FRESH)))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--primary-id", default="0e6df58eedc4e9ae72459f8945466d3f94b308990a03326c5d85a49a4eb43fdf"
    )
    p.add_argument(
        "--alternative-id",
        default="a00c833f0f889a6b60922e96475f487398e313bca80a99589562a8bf4b7fc7e8",
    )
    p.add_argument("--histories", type=Path, default=Path("lab/extra"))
    p.add_argument("--out", type=Path, default=Path("lab/extra_views"))
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
