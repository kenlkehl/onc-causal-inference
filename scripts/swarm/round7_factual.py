"""One anonymous factual payload and a fresh, offline V3.5 worker per job.

This module has no score or simulator imports. Its file readers also run in the
coordinator. Fit execution requires an isolated interpreter in a stripped copy.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
)

METHODS = ("reference", "candidate")
BASE = {
    "n_folds": 5,
    "n_fold_jobs": 1,
    "neural_device": "cpu",
    "use_neural_text": True,
    "use_neural_numeric": True,
    "use_neural_mil": False,
    "use_centered_tensor": False,
    "use_mkl_signed_interactions": False,
}
OPTIONS = {
    "use_phrase_adjustment": True,
    "use_sparse_effect": False,
    "use_sparse_propensity": True,
    "use_sparse_prior": True,
    "use_phrase_transport": True,
    "use_phrase_balance": False,
    "use_followup_support": True,
    "use_joint_support": True,
    "use_residual_midpoint": False,
}
SETTINGS = {"reference": BASE, "candidate": {**BASE, **OPTIONS}}
SEED = 0
OOF = {"e_oof", "mu0_oof", "mu1_oof", "alpha0_oof", "alpha1_oof"}
FIELDS = {f.name for f in dataclasses.fields(FactualStudy)}
ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "LANG": "C.UTF-8",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "TZ": "UTC",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    require(path.is_file() and not path.is_symlink(), f"Expected regular file {path}")
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, (tuple, list)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        d = {str(k): _jsonable(v) for k, v in obj.items()}
        require(len(d) == len(obj) and "$float" not in d, "Ambiguous diagnostic keys")
        return d
    if isinstance(obj, float) and not math.isfinite(obj):
        return {"$float": str(obj)}
    return obj


def canonical(obj):
    return json.dumps(
        _jsonable(obj), allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def _object(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "Repeated JSON key")
    if "$float" in d:
        require(
            len(d) == 1 and d["$float"] in ("nan", "inf", "-inf"), "Invalid float tag"
        )
        return float(d["$float"])
    return d


def _unpack(path, key):
    require(path.is_file() and not path.is_symlink(), "Invalid payload")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(
            len(names) == len(set(names))
            and all(n.endswith(".npy") and "/" not in n for n in names),
            "Bad NPZ inventory",
        )
    with np.load(path, allow_pickle=False) as z:
        require(key in z.files, "Missing metadata")
        blob = z[key].item()
        d = json.loads(blob, object_pairs_hook=_object)
        require(canonical(d) == blob and isinstance(d, dict), "Noncanonical metadata")
        arrays = {n: z[n] for n in z.files if n != key}
    require(all(a.dtype.kind in "biuf" for a in arrays.values()), "Non-numeric array")
    return d, arrays


def _validate(s):
    s.validate()
    if s.outcome_type == "rmst":
        require(
            # Both established RMST conventions carry only observed data.
            # Require one convention across the entire study. Row-wise
            # choices could encode an extra nonfactual indicator.
            (
                np.array_equal(s.Y_ctx, s.event_time_ctx)
                or np.array_equal(s.Y_ctx, np.minimum(s.event_time_ctx, s.rmst_horizon))
            )
            and np.array_equal(s.event_ctx, s.event_indicator_ctx)
            and s.horizon == s.rmst_horizon
            and np.isfinite(s.horizon),
            "Inconsistent survival aliases",
        )
    else:
        require(
            all(
                getattr(s, k) is None
                for k in (
                    "event_time_ctx",
                    "event_indicator_ctx",
                    "event_ctx",
                    "horizon",
                    "rmst_horizon",
                )
            ),
            "Unexpected survival data",
        )
    if s.X_manual_ctx is not None:
        require(
            all(
                x.dtype.kind in "biuf" and not np.isinf(x).any()
                for x in (s.X_manual_ctx, s.X_manual_q)
            ),
            "Invalid manual values",
        )


def stripped(s):
    _validate(s)
    return dataclasses.replace(
        s,
        study_id="study",
        manual_feature_names=tuple(f"column_{j}" for j in range(s.d_manual)),
    )


def _history(row):
    require(
        set(row) == {"notes", "labs", "vitals", "pros"}, "Unexpected history fields"
    )

    def note(x):
        require(
            set(x) == {"day", "note_type", "text"}
            and isinstance(x["text"], str)
            and isinstance(x["note_type"], str),
            "Unexpected note fields",
        )
        return PatientNote(**x)

    def series(d):
        require(isinstance(d, dict), "Expected numeric series mapping")
        return {
            k: tuple((float(day), float(value)) for day, value in v)
            for k, v in d.items()
        }

    return PatientHistory(
        notes=tuple(note(x) for x in row["notes"]),
        **{k: series(row[k]) for k in ("labs", "vitals", "pros")},
    )


def load_input(path):
    d, arrays = _unpack(path, "description")
    required = {"A_ctx", "Y_ctx"}
    if d.get("outcome_type") == "rmst":
        required |= {"event_time_ctx", "event_indicator_ctx", "event_ctx"}
        require(
            np.array_equal(arrays["event_ctx"], arrays["event_indicator_ctx"])
            and d.get("horizon") == d.get("rmst_horizon"),
            "Conflicting raw survival aliases",
        )
    if "X_manual_ctx" in arrays:
        required |= {"X_manual_ctx", "X_manual_q"}
    require(
        set(arrays) == required
        and not (d.keys() & arrays.keys())
        and d.keys() | arrays.keys() == FIELDS,
        "Wrong factual fields",
    )
    for k in ("histories_ctx", "histories_q"):
        if d[k] is not None:
            d[k] = tuple(_history(x) for x in d[k])
    d["manual_feature_names"] = tuple(d["manual_feature_names"])
    s = FactualStudy(**d, **arrays)
    a = stripped(s)
    require(
        s.study_id == a.study_id and s.manual_feature_names == a.manual_feature_names,
        "Nonanonymous input",
    )
    return s


def export_input(study, path):
    s = stripped(study)
    if study.has_encounter_feed:
        raise ValueError("This legacy wire format cannot represent encounters")
    arrays, meta = {}, {}
    for k, v in dataclasses.asdict(s).items():
        (arrays if isinstance(v, np.ndarray) else meta)[k] = v
    # Retain the original four-stream payload and its public job binding.
    for side in ("histories_ctx", "histories_q"):
        for history in meta[side] or ():
            del history["encounters"]
    with path.open("xb") as f:
        np.savez_compressed(f, description=canonical(meta), **arrays)
    key = s.input_digest()
    require(load_input(path).input_digest() == key, "Changed factual payload")
    return key


def validate_prediction(s, p):
    p.validate(s.n_q, s.outcome_type, horizon=s.rmst_horizon)
    e = p.extra
    for k in ("abstained", "point_estimate_withheld"):
        require(isinstance(e.get(k), (bool, np.bool_)), "Missing release flag")
    for k in (
        "query_positivity_supported",
        "followup_unsupported_query_mask",
        "query_joint_warning",
    ):
        if e.get(k) is None:
            continue
        v = np.asarray(e[k])
        require(v.shape == (s.n_q,) and v.dtype == bool, "Invalid query warning")
    if p.propensity_q is not None:
        require(
            np.all((p.propensity_q >= 0) & (p.propensity_q <= 1)),
            "Invalid propensity range",
        )
    oof = e.get("_oof_audit_arrays", {}) or {}
    if e["point_estimate_withheld"]:
        require(
            e["abstained"] and bool(e.get("abstention_reason")), "Invalid withholding"
        )
        require(len(oof) == 0, "Unexpected withheld OOF")
        return
    require(
        np.allclose(p.mu1 - p.mu0, p.cate, atol=1e-8, rtol=1e-8),
        "Incoherent arm difference",
    )
    require(
        p.ate_ci_low - 1e-10 <= p.ate <= p.ate_ci_high + 1e-10,
        "Interval excludes point",
    )
    require(p.propensity_q is not None and set(oof) == OOF, "Missing fitted quantities")
    for arr in oof.values():
        require(
            np.shape(arr) == (s.n_ctx,) and np.isfinite(arr).all(),
            "Incomplete OOF values",
        )
    ehat = np.asarray(oof["e_oof"])
    require(np.all((ehat > 0) & (ehat < 1)), "Invalid OOF propensity")


def write_prediction(path, s, method, p, seconds):
    validate_prediction(s, p)
    extras = dict(p.extra)
    oof = extras.pop("_oof_audit_arrays", {}) or {}
    meta = {
        "input": s.input_digest(),
        "method": method,
        "settings": SETTINGS[method],
        "seed": SEED,
        "prediction": p.digest(s.study_id, method),
        "seconds": seconds,
        "extra": extras,
    }
    a = {k: np.asarray(v, dtype=float) for k, v in oof.items()}
    if p.propensity_q is not None:
        a["propensity_q"] = p.propensity_q
    with path.open("xb") as fp:
        np.savez_compressed(
            fp,
            meta=canonical(meta),
            mu0=p.mu0,
            mu1=p.mu1,
            cate=p.cate,
            scalars=[p.ate, p.ate_se, p.ate_ci_low, p.ate_ci_high],
            **a,
        )


def read_prediction(path, s, method):
    meta, arrays = _unpack(path, "meta")
    require(
        set(meta)
        == {"input", "method", "settings", "seed", "prediction", "seconds", "extra"}
        and method in METHODS
        and meta["input"] == s.input_digest()
        and meta["method"] == method
        and canonical(meta["settings"]) == canonical(SETTINGS[method])
        and meta["seed"] == SEED
        and np.isfinite(meta["seconds"])
        and meta["seconds"] >= 0,
        "Wrong prediction identity",
    )
    require(
        {"mu0", "mu1", "cate", "scalars"}
        <= arrays.keys()
        <= ({"mu0", "mu1", "cate", "scalars", "propensity_q"} | OOF),
        "Unexpected prediction fields",
    )
    for k, v in arrays.items():
        n = 4 if k == "scalars" else (s.n_ctx if k in OOF else s.n_q)
        require(v.shape == (n,) and v.dtype == np.float64, "Bad prediction array")
    extras = meta["extra"]
    require("_oof_audit_arrays" not in extras, "Duplicate OOF")
    extras["_oof_audit_arrays"] = {k: arrays[k] for k in OOF if k in arrays}
    p = CausalPrediction(
        arrays["mu0"],
        arrays["mu1"],
        arrays["cate"],
        *arrays["scalars"],
        propensity_q=arrays.get("propensity_q"),
        extra=extras,
    )
    validate_prediction(s, p)
    require(p.digest(s.study_id, method) == meta["prediction"], "Changed prediction")
    return p, meta["seconds"]


def check_module_path(name, module, root):
    expected = root / name.replace(".", "/")
    path = getattr(module, "__file__", None)
    if path:
        resolved = Path(path).resolve()
        require(
            resolved in (expected.with_suffix(".py"), expected / "__init__.py")
            and resolved.is_file(),
            f"Foreign import {name}",
        )
    else:
        locations = getattr(module, "__path__", ())
        require(
            bool(locations) and all(Path(q).resolve() == expected for q in locations),
            f"Foreign import {name}",
        )


def _imports():
    local = {}
    for name, module in tuple(sys.modules.items()):
        require(
            name.split(".")[0] != "benchmarks", "Evaluation module in factual worker"
        )
        if name.split(".")[0] == "oci":
            check_module_path(name, module, ROOT)
        source = getattr(module, "__file__", None)
        if not source:
            continue
        path = Path(source).resolve()
        if path.is_relative_to(ROOT):
            label = path.relative_to(ROOT).as_posix()
            require(
                label.startswith("oci/") or label == "scripts/swarm/round7_factual.py",
                "Unexpected worker import",
            )
            local[label] = sha(path)
    require("oci/swarm_pipeline/unified_v3.py" in local, "V3.5 not loaded")
    return local


def activity(p):
    return {
        k: p.extra.get(k)
        for k in (
            "neural_text_active",
            "neural_model_path",
            "neural_weights_sha256",
            "neural_device_used",
            "neural_fallback_reason",
            "neural_encoder_fingerprint",
            "numeric_preparation",
            "neural_numeric_active",
            "neural_numeric_model",
            "neural_numeric_weights_sha256",
            "neural_numeric_device",
            "neural_numeric_fallback_reason",
            "n_folds_using_neural_numeric",
            "neural_mil_active",
            "neural_embedder_class",
            "neural_note_pooling",
            "neural_max_length",
            "neural_max_chunks_per_note",
            "neural_chunk_overlap",
            "fold_activity",
            "phrase_adjustment",
            "neural_chunk_pooling",
            "neural_patient_pooling",
        )
    }


def run(method):
    require(
        sys.flags.isolated
        and sys.dont_write_bytecode
        and all(os.environ.get(k) == v for k, v in ENV.items()),
        "Nonisolated worker",
    )
    require(
        method in METHODS
        and (ROOT / "oci").is_dir()
        and not (ROOT / "benchmarks").exists(),
        "Unexpected worker context",
    )
    source, dest = Path("x.npz"), Path("p.npz")
    require(
        Path.cwd() != ROOT and set(Path.cwd().iterdir()) == {source.resolve()},
        "Unexpected initial worker files",
    )

    forbidden = []

    def audit(event, args):
        if event == "import" and str(args[0]).split(".")[0] == "benchmarks":
            forbidden.append(event)
            raise RuntimeError("Evaluation import")
        if event == "open" and isinstance(args[0], (bytes, str)):
            parts = Path(os.fsdecode(args[0])).parts
            if (
                "swarm_bench_v1" in parts
                or "benchmarks" in parts
                or ("swarm" in parts and "docs" in parts)
            ):
                forbidden.append(event)
                raise RuntimeError("Evaluation file read")

    sys.addaudithook(audit)
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    raw = sha(source)
    s = load_input(source)
    key = s.input_digest()
    estimator = UnifiedCausalPipelineV35(**SETTINGS[method])
    before = time.monotonic()
    p = estimator.fit_predict(s, seed=SEED)
    seconds = time.monotonic() - before
    require(sha(source) == raw and s.input_digest() == key, "Factual input modified")
    write_prediction(dest, s, method, p, seconds)
    p2, dt = read_prediction(dest, s, method)
    require(
        dt == seconds and p.digest(s.study_id, method) == p2.digest(s.study_id, method),
        "Output round trip",
    )
    imports = _imports()
    require(not forbidden, "Forbidden access during estimator execution")
    receipt = {
        "input": key,
        "payload": raw,
        "method": method,
        "settings": SETTINGS[method],
        "seed": SEED,
        "prediction": sha(dest),
        "seconds": seconds,
        "activation": activity(p2),
        "imports": imports,
        "executed": sha(Path(__file__)),
        "forbidden_events": forbidden,
    }
    with Path("receipt.json").open("x") as f:
        f.write(canonical(receipt) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
