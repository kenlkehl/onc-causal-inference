"""Create and use a patient-level numeric encoder without any historical records."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from oci.estimator_lab.study import ENDPOINTS
from oci.note_learning import inference as history
from oci.note_learning.directions import Projection
from oci.representation_lab import number_inference as numbers
from oci.trajectory_learning import inference as events

from .confirm_models import digest
from .pfn_read import checkpoint
from .predict import prepare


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


def infer(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    data, ids = prepare(
        a.context,
        a.query,
        a.endpoint,
        horizon=a.horizon,
        embedded=a.embedded,
        order_repeats=getattr(a, "order_repeats", None),
    )
    if "notes" not in data:
        raise ValueError("the numeric reader requires dated text")
    if (a.series_model is not None) != ("series" in data):
        raise ValueError("provide series and their trained timeline model together")
    model = history.load(a.history, device=a.device)
    model = numbers.attach(
        model, a.numbers, a.backbone, patients=a.patients, block=a.block
    )
    if a.series_model is not None:
        model = events.attach(model, a.series_model, device=a.device)
    prediction = model.predict(**data, diagnostics=True)
    out = {
        k: prediction[k]
        for k in (
            "ate",
            "context_by_arm",
            "numeric_context",
            "numeric_query",
            "shared_columns",
            "local_status",
            "local_columns",
            "local_contexts",
            "local_method",
        )
    }
    fields = ("mu0", "mu1", "cate")
    if "order_repeats" in prediction:
        fields += (
            "order_mu0_sd",
            "order_mu1_sd",
            "order_cate_sd",
            "order_cate_min",
            "order_cate_max",
        )
        out["order_sensitivity"] = {
            k: prediction[k]
            for k in (
                "order_repeats",
                "tied_context_columns",
                "order_cate_rms_sd",
                "order_cate_max_sd",
                "order_ate_sd",
            )
        }
    if a.series_model is not None:
        out.update(
            {
                k: prediction[k]
                for k in (
                    "series_context",
                    "series_query",
                    "series_columns",
                    "series_channels",
                )
            }
        )
    out.update(
        endpoint=a.endpoint,
        horizon=a.horizon,
        patients=[
            {
                "id": label,
                **{k: float(prediction[k][i]) for k in fields},
            }
            for i, label in enumerate(ids)
        ],
        model_id=digest(a.numbers / "model.json"),
        history_id=digest(a.history / "model.json"),
        series_id=digest(a.series_model / "model.json")
        if a.series_model is not None
        else None,
    )
    result = json.dumps(
        out, sort_keys=True, indent=2, allow_nan=False, default=lambda x: x.item()
    )
    with a.out.open("x") as fp:
        fp.write(result + "\n")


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
    solve.add_argument("context", type=Path)
    solve.add_argument("query", type=Path)
    solve.add_argument("out", type=Path)
    solve.add_argument("--endpoint", choices=ENDPOINTS, required=True)
    solve.add_argument("--horizon", type=float)
    solve.add_argument("--device", default="cpu")
    solve.add_argument("--series-model", type=Path)
    solve.add_argument("--embedded", type=int, default=0)
    solve.add_argument(
        "--order-repeats",
        type=int,
        help="average over 2 to 128 shuffles of the factual study using stable IDs",
    )
    solve.add_argument("--patients", type=int, default=16)
    solve.add_argument("--block", type=int, default=384)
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
