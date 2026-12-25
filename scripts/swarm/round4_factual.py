"""One synthetic factual study per fresh process. No generators or scoring imports."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    # The coordinator starts this module with -I, from a stripped source copy.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
)

METHODS = ("baseline", "centered")
CONFIG = {
    "n_folds": 5,
    "n_fold_jobs": 1,
    "neural_device": "cpu",
    "use_neural_text": True,
    "use_neural_numeric": True,
    "use_neural_mil": False,
}
SEED = 0


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(x) for x in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def canonical(obj):
    return json.dumps(
        clean(obj), allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stripped(study):
    return dataclasses.replace(
        study,
        study_id="study",
        manual_feature_names=tuple(f"column_{i}" for i in range(study.d_manual)),
    )


def export_input(study, path):
    """Write only schema fields. Preserve missing numeric cells as IEEE floats."""
    stripped_study = stripped(study)
    stripped_study.validate()
    if study.has_encounter_feed:
        raise ValueError("This legacy wire format cannot represent encounters")
    arrays, description = {}, {}
    for key, value in dataclasses.asdict(stripped_study).items():
        if isinstance(value, np.ndarray):
            arrays[key] = value
        else:
            description[key] = value
    # Retain the original four-stream payload and its public job binding.
    for side in ("histories_ctx", "histories_q"):
        for history in description[side] or ():
            del history["encounters"]
    with path.open("xb") as f:
        np.savez_compressed(f, description=canonical(description), **arrays)
    if load_input(path).input_digest() != stripped_study.input_digest():
        raise ValueError("Factual round-trip mismatch")


def _history(row):
    if set(row) != {"notes", "labs", "vitals", "pros"}:
        raise ValueError("Unexpected history fields")

    def series(values):
        return {k: tuple(tuple(pair) for pair in v) for k, v in values.items()}

    return PatientHistory(
        notes=tuple(PatientNote(**n) for n in row["notes"]),
        **{k: series(row[k]) for k in ("labs", "vitals", "pros")},
    )


def load_input(path):
    with np.load(path, allow_pickle=False) as z:
        raw = json.loads(z["description"].item())
        raw.update({k: z[k] for k in z.files if k != "description"})
    if set(raw) != {f.name for f in dataclasses.fields(FactualStudy)}:
        raise ValueError("Unexpected study fields")
    raw["manual_feature_names"] = tuple(raw["manual_feature_names"])
    for key in ("histories_ctx", "histories_q"):
        if raw[key] is not None:
            raw[key] = tuple(_history(h) for h in raw[key])
    s = FactualStudy(**raw)
    s.validate()
    if s.input_digest() != stripped(s).input_digest():
        raise ValueError("Expected anonymous input")
    return s


def write_prediction(path, study, method, p, runtime):
    # Store OOF arrays separately, without rounding. Hash the complete file too.
    extras = dict(p.extra)
    oof = extras.pop("_oof_audit_arrays", {}) or {}
    arrays = {
        "oof_" + k: np.asarray(v, dtype=float) for k, v in oof.items() if v is not None
    }
    meta = {
        "input": study.input_digest(),
        "method": method,
        "seed": SEED,
        "config": {**CONFIG, "use_centered_tensor": method == "centered"},
        "prediction": p.digest(study.study_id, method),
        "seconds": runtime,
        "extra": extras,
    }
    if p.propensity_q is not None:
        arrays["propensity_q"] = p.propensity_q
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            meta=canonical(meta),
            mu0=p.mu0,
            mu1=p.mu1,
            cate=p.cate,
            scalars=[p.ate, p.ate_se, p.ate_ci_low, p.ate_ci_high],
            **arrays,
        )


def read_prediction(path, study, method):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        if (
            method not in METHODS
            or meta["input"] != study.input_digest()
            or meta["method"] != method
            or meta["seed"] != SEED
            or meta["config"] != {**CONFIG, "use_centered_tensor": method == "centered"}
        ):
            raise ValueError("Prediction bound to a different study or method")
        extras = meta["extra"]
        extras["_oof_audit_arrays"] = {
            k[4:]: z[k] for k in z.files if k.startswith("oof_")
        }
        p = CausalPrediction(
            z["mu0"],
            z["mu1"],
            z["cate"],
            *z["scalars"],
            propensity_q=z.get("propensity_q"),
            extra=extras,
        )
    p.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
    if p.digest(study.study_id, method) != meta["prediction"]:
        raise ValueError("Prediction checksum mismatch")
    return p, meta["seconds"]


def run(method, source, dest):
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    if method not in METHODS:
        raise ValueError(method)
    s = load_input(source)
    start = s.input_digest()
    est = UnifiedCausalPipelineV35(**CONFIG, use_centered_tensor=method == "centered")
    t = time.monotonic()
    p = est.fit_predict(s, seed=SEED)
    dt = time.monotonic() - t
    if s.input_digest() != start or any(
        k.split(".")[0] == "benchmarks" for k in sys.modules
    ):
        raise ValueError("Input mutation or nonfactual module in worker")
    p.validate(s.n_q, s.outcome_type, horizon=s.rmst_horizon)
    write_prediction(dest, s, method, p, dt)
    read_prediction(dest, s, method)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
