"""Evaluate cross-view retrieval on other cancer cohorts, separately from causal scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.encoder import NoteEncoder

from .history import DEVELOP, cohorts
from .pretrain import batches, halves, objective, pack, source


@torch.inference_mode()
def retrieve(root, weights, device="cpu"):
    torch.manual_seed(7819)
    torch.set_num_threads(1)
    rng = np.random.default_rng(344)
    encoders = {p.stem: NoteEncoder.load(p, device) for p in weights}
    src = source(root)
    _, labels, _, groups = cohorts(root)
    results = {}
    for key in DEVELOP:
        idx = groups[key]
        scores = {k: [] for k in encoders}
        for ids in batches(labels[idx], 256, rng):
            if len(ids) < 256:
                continue
            x, d, v = [a.to(device) for a in pack(src, idx[ids], 32, rng)]
            a, b = halves(v)
            for name, model in encoders.items():
                _, acc = objective(model(x, d, a), model(x, d, b))
                scores[name].append(float(acc))
        results[key] = {k: float(np.mean(x)) for k, x in scores.items()}
        print(key, results[key], flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    values = retrieve(a.root, a.weights, a.device)
    a.out.write_text(json.dumps(values, indent=2) + "\n")
