"""Patient representations from covariation of unnamed local phrases."""

import argparse
import time
from pathlib import Path

import torch

from oci.representation_lab import lexical_covariance as lc

from . import context_words
from .confirm_models import digest
from .reader_features import save
from .reader_holdout import CONTEXT


def run(a):
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    start = time.monotonic()
    codes = [Path(u.__file__) for u in (lc, context_words)] + [Path(__file__)]
    for i in a.indices:
        key, rows, x, sha = context_words.frequencies(i, group=a.group)
        meta = {
            "in": sha,
            "group": a.group,
            "code": {str(p.parent.name) + "/" + p.name: digest(p) for p in codes},
        }
        raw = torch.as_tensor(x, device=a.device)
        data = {}
        for condition, bg in [("graph", 6), ("unadjusted", 0)]:
            fit = lc.fit(raw[:CONTEXT], background=bg, rank=80)
            for name, arr in fit.transform(raw).items():
                data["view_" + condition + "_" + name] = arr.cpu().numpy()
        save(a.out / a.group / (key + ".npz"), meta, rows, a.group, data)
        print(i, key, len(fit.terms), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--group", default="develop", choices=("develop", "indirect"))
    run(p.parse_args())
