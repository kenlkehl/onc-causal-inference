"""Compare portable reader outputs to the independent development cache."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.inference import load
from oci.note_learning.records import Histories

from .confirm_models import digest
from .raw_histories import split


def run(a):
    torch.set_num_threads(1)
    mixed = torch.device(a.device).type == "cuda"
    if mixed:
        torch.cuda.set_per_process_memory_fraction(0.23)
    reader = load(a.model, device=a.device).reader
    sha = digest(a.model / "tokenizer.json")
    name, rows = split(a.root, a.group)[a.index]
    docs, orig = Histories.load(a.data / a.group / name, sha, a.group)
    ix = np.argsort(orig)
    ids = ix[np.searchsorted(orig[ix], rows)]
    np.testing.assert_array_equal(rows, orig[ids])
    with np.load(a.reference / a.group / (name + ".npz")) as f:
        np.testing.assert_array_equal(rows, f["rows"])
        ref = f["learned_fusion"]
    # The stored clinical panel was computed in BF16. Keep the difference
    # visible and form an independent FP32 reference for the precision test.
    from oci.note_learning.full_text import SequenceStore

    start = time.monotonic()
    batch = SequenceStore(docs, reader.sequence.config.vocab, device=a.device, cache=mixed)
    cut = len(reader.basis.singular)
    direct = reader.sequence.predict(batch, rows=ids, limit=4096, patients=48, bf16=False)
    actual = reader.basis.transform(direct)
    old = ref[:, :cut]
    print(
        "BF16 to FP32",
        np.abs(old - actual).max(),
        np.mean((old - actual) ** 2) ** 0.5,
        np.corrcoef(old.ravel(), actual.ravel())[0, 1],
        flush=True,
    )
    ref[:, :cut] = actual
    del batch
    fitted, z = reader.fit_context(docs.subset(ids[:4096]))
    print("fit", z.shape, fitted.diagnostics(), round(time.monotonic() - start, 1), flush=True)
    q = fitted.transform(docs.subset(ids[4096:]))
    vals = np.vstack([z, q])
    cut = len(reader.basis.singular)
    for key, sel in [("shared", slice(None, cut)), ("local", slice(cut, None))]:
        u = vals[:, sel]
        v = ref[:, sel]
        diff = u - v
        print(
            key,
            "max",
            np.max(np.abs(diff)),
            "rmse",
            np.sqrt(np.mean(diff**2)),
            "correlation",
            np.corrcoef(u.ravel(), v.ravel())[1, 0],
            flush=True,
        )
    order = np.random.default_rng(823).permutation(np.arange(4096, len(ids)))
    q2 = fitted.transform(docs.subset(ids[order]))
    single = np.vstack([fitted.transform(docs.subset(ids[k : k + 1])) for k in order[:20]])
    print(
        "query_batch_delta",
        np.abs(vals[order] - q2).max(),
        np.abs(vals[order[:20]] - single).max(),
        flush=True,
    )
    np.testing.assert_allclose(vals[order], q2, atol=1.0e-4)
    np.testing.assert_allclose(vals[order[:20]], single, atol=1.0e-4)
    if np.sqrt(np.mean((vals - ref) ** 2)) > 0.001:
        raise ValueError("reader differs from research implementation")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--index", type=int, default=0, choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--group", default="develop", choices=["develop", "indirect"])
    run(p.parse_args())
