"""Offline numeric reader prediction for an observed study."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

# The standalone script lives beside the exported prediction package.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from oci.estimator_lab.study import ENDPOINTS
from oci.note_learning import inference as history
from oci.representation_lab import number_inference as numbers
from oci.trajectory_learning import inference as events


def manifest_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def infer(a):
    if __package__:
        from .predict import prepare
    else:
        from predict import prepare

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
    timed = getattr(a, "time_features", None)
    local = getattr(a, "local_fit", None)
    amount = getattr(a, "time_weight", None)
    if amount is not None:
        if not timed:
            raise ValueError("--time-weight requires --time-features")
        from oci.representation_lab import time_blend

        amount = time_blend.weight(amount)
    tagger = getattr(a, "tagger", None)
    if tagger is not None and (not timed or a.series_model is not None):
        raise ValueError("--tagger applies only to time features from text")
    if timed and a.series_model is None:
        tagger = tagger or a.numbers.parent / "learned_mentions"
        if not (tagger / "model.json").is_file():
            raise ValueError("include the measurement model or specify --tagger")
    model = history.load(a.history, device=a.device)
    model = numbers.attach(
        model, a.numbers, a.backbone, patients=a.patients, block=a.block
    )
    host_local = getattr(a, "cpu_local", False)
    if host_local:
        from oci.representation_lab import host_local as local_device

        model = local_device.attach(model, a.history)
    if a.series_model is not None:
        model = events.attach(model, a.series_model, device=a.device)
    if timed:
        from oci.representation_lab import study_time

        model = study_time.attach(model, a.numbers, mode=timed, tagger=tagger)
    if local is not None:
        from oci.representation_lab import local_support

        model = local_support.attach(model, local)
    prediction = (
        model.predict(**data, diagnostics=True)
        if amount is None
        else time_blend.predict(model, **data, time_weight=amount)
    )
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
    if timed:
        out["time_features"] = prediction["time_features"]
    if amount is not None:
        out["time_weight"] = prediction["time_weight"]
    if local is not None:
        out["local_support"] = prediction["local_support"]
    if host_local:
        out["local_device"] = "cpu"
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
        model_id=manifest_hash(a.numbers / "model.json"),
        history_id=manifest_hash(a.history / "model.json"),
        series_id=manifest_hash(a.series_model / "model.json")
        if a.series_model is not None
        else None,
    )
    result = json.dumps(
        out, sort_keys=True, indent=2, allow_nan=False, default=lambda x: x.item()
    )
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fp:
        fp.write(result + "\n")


def options(solve):
    solve.add_argument("context", type=Path)
    solve.add_argument("query", type=Path)
    solve.add_argument("out", type=Path)
    solve.add_argument("--endpoint", choices=ENDPOINTS, required=True)
    solve.add_argument("--horizon", type=float)
    solve.add_argument("--device", default="cpu")
    solve.add_argument(
        "--cpu-local",
        action="store_true",
        help="fit and apply the study-specific language projection on CPU while neural readers use --device",
    )
    solve.add_argument("--embedded", type=int, default=0)
    solve.add_argument(
        "--order-repeats",
        type=int,
        help="average over 2 to 128 shuffles of the factual study using stable IDs",
    )
    solve.add_argument("--patients", type=int, default=16)
    solve.add_argument("--block", type=int, default=384)
    solve.add_argument(
        "--local-fit",
        choices=("original", "guarded", "compact", "shared"),
        help="screen or reduce the language features fitted on the current study",
    )
    solve.add_argument(
        "--time-weight",
        help="with --time-features, mix base and extended arm predictions using 0 to 1 or adaptive",
    )
    solve.add_argument(
        "--time-features",
        choices=("curves", "modes"),
        help="add optional trajectories from supplied series, or infer them from text",
    )
    solve.add_argument(
        "--tagger",
        type=Path,
        help="measurement classifier for text trajectories (defaults to sibling learned_mentions)",
    )


def main(root):
    if not (root / "learned_numbers" / "model.json").is_file():
        raise RuntimeError("run this entry point in the exported archive")
    solve = argparse.ArgumentParser(description=__doc__)
    options(solve)
    solve.add_argument("--series", action="store_true", help="also use named series")
    solve.add_argument("--backbone", type=Path, default=root / "backbone")
    a = solve.parse_args()
    if not a.backbone.is_dir():
        solve.error("provide the matching local model with --backbone")
    a.history = root / "learned_history"
    a.numbers = root / "learned_numbers"
    a.series_model = root / "learned_series" if a.series else None
    infer(a)


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
