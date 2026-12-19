"""Use only treatment-context text and historical background word counts."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.reference import Reference
from oci.representation_lab import local_contrast

from .confirm_models import digest
from .raw_histories import split
from .reader_features import save
from .reader_holdout import CONTEXT


def main(a):
    start = time.monotonic()
    vocab = digest(a.tokenizer)
    reference = Reference.load(a.background, vocab)
    version = {
        "prior": digest(a.background),
        "token": vocab,
        "code": digest(Path(__file__)),
        "model": digest(Path(local_contrast.__file__)),
        "width": a.width,
    }
    studies = split(a.root, a.group)
    for i in a.indices:
        key, rows = studies[i]
        path = a.data / a.group / (key + ".npz")
        with np.load(path, allow_pickle=False) as f:
            if (
                str(f["sha"]) != vocab
                or str(f["group"]) != a.group
                or int(f["n"]) != CONTEXT
            ):
                raise ValueError("unexpected tokenizer or context")
            np.testing.assert_array_equal(f["ids"], rows)
            variance = reference.stats(f["units"])[:, 1]
            raw = f["values"][:, :, 0].astype(np.float32)
        maps = local_contrast.fit(
            raw[:CONTEXT], variance, width=a.width, device=a.device
        )
        data = {"view_unlabeled_" + m: u.apply(raw) for m, u in maps.items()}
        save(
            a.out / a.group / (key + ".npz"),
            {**version, "source": digest(path)},
            rows,
            a.group,
            data,
        )
        print(key, len(raw), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", choices=range(6), type=int)
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument(
        "--tokenizer", type=Path, default=Path("lab/raw_notes/tokenizer.json")
    )
    p.add_argument(
        "--background",
        type=Path,
        default=Path("research_models/learned_history_large/reference.npz"),
    )
    p.add_argument("--group", choices=["develop", "indirect"], default="develop")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    main(args)
