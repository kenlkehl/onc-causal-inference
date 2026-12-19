"""Export the fitted temporal encoder and projection without its training cache."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from oci.note_learning.directions import Projection
from oci.trajectory_learning import encoder, inference

from .confirm_models import digest


def save(net, basis, out):
    _, normalizer, _ = encoder.load(net)
    # Check correspondence before copying, including dimensions.
    projection = Projection.load(basis, digest(net))
    out.mkdir(parents=True, exist_ok=False)
    paths = {}
    for name, source in [("trajectory.pt", net), ("basis.npz", basis)]:
        dest = out / name
        shutil.copyfile(source, dest)
        paths[name] = digest(dest)
    manifest = {
        "format": "learned_series_v1",
        "sha256": paths,
        "channels": normalizer.keys,
        "outputs": len(projection.singular),
    }
    (out / "model.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    inference.load(out)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("basis", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = save(a.net, a.basis, a.out)
    print(a.out, len(result["channels"]), result["outputs"])
