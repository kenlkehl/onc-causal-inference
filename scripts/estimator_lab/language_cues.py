"""Encode the generic English examples once, with the same local text model."""

import argparse
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.clauses import encode_units
from oci.estimator_lab.meaning import anchors

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(1)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.15)
    z = encode_units(anchors(expanded=a.expanded), a.model, device=a.device)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    print(z.shape)
    np.save(a.output, z)
