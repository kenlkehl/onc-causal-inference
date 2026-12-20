"""Does count dispersion help recover seldom-repeated phrases?"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import occupancy

from . import context_words
from .confirm_models import digest
from .reader_features import save
from .reader_holdout import CONTEXT


def run(a):
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18)
    start = time.monotonic()
    codes = [Path(x.__file__) for x in (context_words, occupancy)] + [Path(__file__)]
    for i in a.indices:
        key, rows, x, token = context_words.frequencies(i)
        path = a.graph / "develop" / (key + ".npz")
        with np.load(path) as f:
            graph = f["view_graph_grouped"]
            np.testing.assert_array_equal(f["rows"], rows)
        meta = {
            "code": {p.parent.name + "/" + p.name: digest(p) for p in codes},
            "source": token,
            "mask": digest(path),
        }
        raw = torch.as_tensor(x, device=a.device)
        mask = torch.as_tensor(graph[:CONTEXT], device=a.device)
        data = {}
        for name, discount, rank, basis in (
            ("frequent", 2.0, 80, None),
            ("plain", 0.0, 80, None),
            ("uncovered", 2.0, 64, mask),
        ):
            reader = occupancy.fit(
                raw[:CONTEXT], discount=discount, rank=rank, mask=basis
            )
            data["view_" + name] = reader.transform(raw).cpu().numpy()
            meta[name] = reader.active
        save(a.out / "develop" / (key + ".npz"), meta, rows, "develop", data)
        print(
            i,
            key,
            meta["frequent"],
            meta["plain"],
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--graph", type=Path, default=Path("lab/reader_work/language/graph"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(p.parse_args())
