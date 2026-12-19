"""Read dates and text using a frozen cross-record prediction objective.

The first output orders predicted channels by historical validation utility.
The second keeps the complete hidden state. Neither consumes measurement
records, outcomes or study labels in the new population.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
from oci.note_learning.records import Histories

from .confirm_models import digest
from .pfn_numkm import align
from .raw_histories import split
from .reader_features import save
from .reader_holdout import select


def load(directory, device, size):
    net = directory / "best.pt"
    provenance = net.with_suffix(".json")
    h = directory / "head.npy"
    config = json.loads(provenance.read_text())
    payload = torch.load(net, weights_only=True, map_location="cpu")
    reader = FullReader(Architecture(**payload["config"]))
    reader.load_state_dict(payload["reader"])
    head = np.load(h, allow_pickle=False)
    err = np.asarray(config["validation"])
    if (
        head.shape != (len(err), reader.config.width)
        or not np.isfinite(err).all()
        or not np.isfinite(head).all()
    ):
        raise ValueError("incompatible projection head")
    if not 1 <= size <= len(head):
        raise ValueError("invalid output width")
    positions = np.argsort(err, kind="stable")[:size]
    idx = positions.tolist()
    identity = {
        "net": digest(net),
        "fit": digest(provenance),
        "head": digest(h),
        "channels": idx,
        "tokenizer": config["tokenizer"],
    }
    return reader.eval().to(device), head[positions], identity


def encode(net, head, records, ids, required, device):
    order = align(ids, required)
    store = SequenceStore(records, net.config.vocab, device=device, cache=False)
    hidden = net.predict(store, patients=32, limit=4096, bf16=False)[order]
    if not np.isfinite(hidden).all():
        raise ValueError("incomplete text measurements")
    return hidden, hidden @ head.T


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    start = time.monotonic()
    model, head, meta = load(a.directory, a.device, a.count)
    for group in a.groups:
        populations = select(a.root) if group == "extra" else split(a.root, group)
        for i in a.indices if a.indices else range(len(populations)):
            if not 0 <= i < len(populations):
                raise ValueError("invalid requested index")
            key, rows = populations[i]
            src = (a.extra if group == "extra" else a.data / group) / key
            dest = a.directory / "values" / group / (key + ".npz")
            original, ids = Histories.load(src, meta["tokenizer"], group)
            tag = {
                "reader": meta,
                "tokens": digest(src / "tokens.bin"),
                "notes": digest(src / "records.npz"),
            }
            hidden, result = encode(model, head, original, ids, rows, a.device)
            save(dest, tag, rows, group, {"view_latent": hidden, "view_cross": result})
            print(group, key, len(rows), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("indices", nargs="*", type=int)
    p.add_argument(
        "--groups",
        nargs="+",
        choices=["auxiliary", "develop", "indirect", "extra"],
        default=["develop"],
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--extra", type=Path, default=Path("lab/reader_work/extra"))
    run(p.parse_args())
