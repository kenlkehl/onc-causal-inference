"""Create and use a patient-level numeric encoder without any historical records."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from oci.note_learning.directions import Projection
from oci.representation_lab import number_inference as numbers

from .confirm_models import digest
from .numeric_driver import infer, options
from .pfn_read import checkpoint


def export(checkpoint_path, projection_path, backbone, out):
    """Retain the pooling and time layers. Omit auxiliary heads and historical features."""
    sha = digest(checkpoint_path)
    net, metadata = checkpoint(checkpoint_path, "cpu")
    basis = Projection.load(projection_path, sha)
    b = {k: digest(backbone / k) for k in numbers.BACKBONE}
    records = list(metadata["records"].values())
    if (
        net.cfg.kind != "pfn"
        or basis.basis.shape != (128, 80)
        or not records
        or any(
            rec["encoder"] != b["model.safetensors"]
            or rec["vocab"] != b["tokenizer.json"]
            or rec["codec"] != records[0]["codec"]
            or rec["group"] != "auxiliary"
            for rec in records
        )
    ):
        raise ValueError(
            "require a matched explicit reader, projection and language model"
        )
    out.mkdir(exist_ok=False, parents=True)
    state = out / "pooling.pt"
    torch.save(net.reader.state_dict(), state)
    basis.save(out / "axes.npz", digest(state))
    info = {
        "format": numbers.VERSION,
        "config": asdict(net.cfg),
        "history_codec": records[0]["codec"],
        "backbone": b,
        "sha256": {name: digest(out / name) for name in numbers.PARAMETERS},
        "source": {"weights": sha, "axes": digest(projection_path)},
    }
    (out / "model.json").write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    pack = sub.add_parser("export")
    pack.add_argument("checkpoint", type=Path)
    pack.add_argument("projection", type=Path)
    pack.add_argument("backbone", type=Path)
    pack.add_argument("out", type=Path)
    solve = sub.add_parser("predict")
    solve.add_argument("history", type=Path)
    solve.add_argument("numbers", type=Path)
    solve.add_argument("backbone", type=Path)
    options(solve)
    solve.add_argument("--series-model", type=Path)
    args = p.parse_args()
    if args.action == "export":
        print(
            json.dumps(
                export(args.checkpoint, args.projection, args.backbone, args.out),
                indent=2,
            )
        )
    else:
        infer(args)
