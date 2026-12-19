"""Run an experimental two-arm study from JSON Lines, with local weights.

Read only pretreatment measurements for the new patients. Protect both
the inputs and the predictions as sensitive data when using real records.
"""

import argparse
import json
import os
from pathlib import Path

from oci.estimator_lab.api import Estimator


def read(path, *, context, survival):
    seen = set()
    records = []
    allowed = {"id", "x", "notes", "streams", "series"}
    required = {"id"}
    if context:
        required.update({"treatment", "y"})
        if survival:
            required.add("event")
    with path.open() as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or not required <= row.keys() <= required | allowed:
                raise ValueError(f"unexpected or missing fields in row {i}")
            key = row["id"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"need a unique nonempty string ID in row {i}")
            seen.add(key)
            if "x" in row and (not isinstance(row["x"], list) or not row["x"]):
                raise ValueError(f"expected a nonempty list of table entries in row {i}")
            history = row.get("notes")
            if history is not None and (
                not isinstance(history, list)
                or any(
                    not isinstance(n, dict) or set(n) != {"day_from_index", "text"} for n in history
                )
            ):
                raise ValueError(f"expected dated notes in row {i}")
            values = row.get("streams")
            if values is not None and (
                not isinstance(values, dict) or set(values) != {"days", "values"}
            ):
                raise ValueError(f"expected dates and vectors in row {i}")
            records.append(row)
    if not records:
        raise ValueError("empty input")
    return records, seen


def prepare(context, query, endpoint, *, horizon=None, embedded=0, order_repeats=None):
    survival = endpoint == "rmst"
    c, known = read(context, context=True, survival=survival)
    q, new = read(query, context=False, survival=survival)
    if not known.isdisjoint(new):
        raise ValueError("overlapping patient IDs")
    if survival != (horizon is not None):
        raise ValueError("specify a horizon for survival only")
    inputs = {
        "treatment": [v["treatment"] for v in c],
        "y": [v["y"] for v in c],
        "endpoint": endpoint,
        "embedded": embedded,
    }
    if order_repeats is not None:
        inputs.update(context_ids=[v["id"] for v in c], order_repeats=order_repeats)
    if survival:
        inputs.update(event=[v["event"] for v in c], horizon=horizon)
    for key in ("x", "notes", "streams", "series"):
        present = [key in v for v in c + q]
        if any(present) and not all(present):
            raise ValueError(f"supply {key} consistently or omit it from all rows")
        if all(present):
            if key == "x" and len({len(v["x"]) for v in c + q}) > 1:
                raise ValueError("different table widths")
            inputs[key] = [v[key] for v in c]
            inputs["query_" + key] = [v[key] for v in q]
    if not set(inputs).intersection({"x", "notes", "streams", "series"}):
        raise ValueError("no measurements")
    return inputs, [v["id"] for v in q]


def study(a):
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
    spec = json.loads((Path(a.model) / "model.json").read_text())
    learned = spec.get("format") == "learned_history_v1"
    if learned:
        from oci.note_learning.inference import load

        extras = (
            "learn_numbers",
            "local_vocabulary",
            "word_factors",
            "report_context",
            "report_fragments",
            "report_factors",
            "report_encoder",
            "group_phrases",
            "language_model",
        )
        if any(getattr(a, k, None) for k in extras):
            raise ValueError("additional text modes require the hybrid study_effects reader")
        model = load(a.model, device=a.device)
    else:
        model = Estimator.load(a.model, device=a.device, with_text="notes" in data)
    if getattr(a, "learn_numbers", False):
        model = model.with_quantities()
    if getattr(a, "local_vocabulary", False):
        model = model.with_local_vocabulary()
    if getattr(a, "word_factors", False):
        model = model.with_word_factors()
    fragments = getattr(a, "report_fragments", False)
    surrounding = getattr(a, "report_context", False)
    if getattr(a, "report_factors", False):
        model = model.with_report_factors(
            getattr(a, "report_encoder", None),
            device=a.device,
            fragments=fragments,
            document_context=surrounding,
        )
    elif surrounding:
        raise ValueError("--report-context requires --report-factors and --report-encoder")
    elif fragments:
        raise ValueError("--report-fragments requires --report-factors")
    elif getattr(a, "report_encoder", None) is not None:
        raise ValueError("--report-encoder requires --report-factors")
    grouped = getattr(a, "group_phrases", False)
    if grouped and not a.language_model:
        raise ValueError("--group-phrases requires --language-model")
    if a.language_model:
        model = model.with_language_model(a.language_model, device=a.device, grouped=grouped)
    if getattr(a, "embedding_rank", None) is not None:
        data["embedding_rank"] = "auto" if a.embedding_rank == "auto" else int(a.embedding_rank)
    if "streams" in data:
        data["summaries"] = getattr(a, "summaries", ("last",))
    if getattr(a, "series_model", None) is not None:
        from oci.trajectory_learning.inference import attach

        if "series" not in data:
            raise ValueError("--series-model requires a series field in all records")
        model = attach(model, a.series_model, device=a.device)
    prediction = model.predict(**data, diagnostics=True)
    fields = ("mu0", "mu1", "cate")
    if "order_repeats" in prediction:
        fields += (
            "order_mu0_sd",
            "order_mu1_sd",
            "order_cate_sd",
            "order_cate_min",
            "order_cate_max",
        )
    observations = [
        {"id": key, **{k: float(prediction[k][i]) for k in fields}} for i, key in enumerate(ids)
    ]
    summary = {
        "endpoint": a.endpoint,
        "horizon": a.horizon,
        "context_by_arm": prediction["context_by_arm"],
        "ate": prediction["ate"],
        "patients": observations,
    }
    if "order_repeats" in prediction:
        summary["order_sensitivity"] = {
            key: prediction[key]
            for key in (
                "order_repeats",
                "tied_context_columns",
                "order_cate_rms_sd",
                "order_cate_max_sd",
                "order_ate_sd",
            )
        }
    if "embedding" in prediction:
        summary["embedding"] = prediction["embedding"]
    if "notes" in data:
        text_fields = (
            ("reader", "shared_columns", "local_contexts", "local_status", "local_method")
            if learned
            else (
                "neural_columns",
                "timing_columns",
                "semantic_columns",
                "factor_columns",
                "numeric_columns",
            )
        )
        summary["text"] = {
            name: prediction[name]
            for name in (
                *text_fields,
                "local_columns",
                "missing_histories",
                "missing_query_histories",
            )
        }
    if "streams" in data:
        summary["temporal"] = {
            k: prediction[k]
            for k in ("temporal_columns", "missing_streams", "missing_query_streams")
        }
    if "series" in data:
        summary["series"] = {
            key: value for key, value in prediction.items() if key.startswith("series_")
        }
    encoded = json.dumps(summary, allow_nan=False, indent=2) + "\n"
    # Never clobber an existing file or print patient values to stdout.
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(encoded)
    print(f"Saved predictions for {len(ids)} patients.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("context", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--endpoint", required=True, choices=["binary", "continuous", "rmst"])
    p.add_argument("--horizon", type=float)
    p.add_argument("--embedded", type=int, default=0)
    p.add_argument(
        "--embedding-rank", help="optional trailing block rank (auto or a positive integer)"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--series-model", type=Path, help="learned reader for named series in known units"
    )
    p.add_argument(
        "--order-repeats", type=int, help="average over 2 to 128 shuffles using stable context IDs"
    )
    p.add_argument("--summaries", nargs="+", choices=["last", "mean", "change"], default=["last"])
    p.add_argument("--language-model", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--report-factors",
        action="store_true",
        help="learn indirect measurements from patterns of recurring statements",
    )
    p.add_argument(
        "--report-context",
        action="store_true",
        help="use statements in the same document to assess a new wording",
    )
    p.add_argument(
        "--report-fragments",
        action="store_true",
        help="look for recurring phrases inside longer statements",
    )
    p.add_argument(
        "--report-encoder", type=Path, help="optional local sentence model for matching new wording"
    )
    p.add_argument(
        "--learn-numbers",
        action="store_true",
        help="discover repeated numerical measurements and trajectories in dated notes",
    )
    p.add_argument(
        "--local-vocabulary",
        action="store_true",
        help="add unnamed measurements from variation in local vocabulary",
    )
    group.add_argument(
        "--word-factors",
        action="store_true",
        help="also learn groups of noisy word indicators from this study",
    )
    p.add_argument(
        "--group-phrases",
        action="store_true",
        help="use the experimental context phrase groups with a sentence encoder",
    )
    study(p.parse_args())
