"""Round 8 factual wire format, prediction receipts and one offline fit.

No generator, score, law name or original study ID reaches this worker.
The prior round supplies shared numerical/JSON primitives, never its launcher.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)
from scripts.swarm import round7_factual as common

BASE = common.BASE
SEED = common.SEED
OOF = common.OOF
_unpack = common._unpack
canonical = common.canonical
check_module_path = common.check_module_path
fingerprint = common.fingerprint
require = common.require
sha = common.sha
MODES = ("off", "presence", "bag", "sequence")
# Independent optional control analysis. Never combined with an encounter arm.
TEST_WIDE = True
METHODS = (*MODES, "wide") if TEST_WIDE else MODES
SETTINGS = {
    m: {
        **BASE,
        "encounter_mode": "off" if m == "wide" else m,
        "use_wide_screen": m == "wide",
    }
    for m in METHODS
}


def planned_methods(group):
    return METHODS if group == "control" else MODES


ENV = {**common.ENV, "NUMBA_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1"}
FIELDS = {f.name for f in dataclasses.fields(FactualStudy)}
HISTORY = {f.name for f in dataclasses.fields(PatientHistory)}
ENCOUNTER = {f.name for f in dataclasses.fields(PatientEncounter)}
NOTE = {f.name for f in dataclasses.fields(PatientNote)}


def stripped(s):
    require(
        type(s) is FactualStudy and set(vars(s)) == FIELDS, "Unexpected study fields"
    )
    for hs in (s.histories_ctx, s.histories_q):
        if hs is None:
            continue
        require(type(hs) is tuple, "Expected history tuple")
        for h in hs:
            require(
                type(h) is PatientHistory and set(vars(h)) == HISTORY,
                "Unexpected history",
            )
            require(
                all(type(n) is PatientNote and set(vars(n)) == NOTE for n in h.notes)
                and all(
                    type(e) is PatientEncounter and set(vars(e)) == ENCOUNTER
                    for e in h.encounters or ()
                ),
                "Unexpected event fields",
            )
            for group in (h.labs, h.vitals, h.pros):
                require(
                    isinstance(group, dict) and all(type(k) is str for k in group),
                    "Invalid channel name",
                )
    return common.stripped(s)


def _history(row):
    require(isinstance(row, dict) and set(row) == HISTORY, "Unexpected history fields")

    def note(x):
        require(
            isinstance(x, dict)
            and set(x) == NOTE
            and type(x["text"]) is str
            and type(x["note_type"]) is str
            and type(x["day"]) in (int, float),
            "Unexpected note fields",
        )
        return PatientNote(**x)

    def series(d):
        require(isinstance(d, dict), "Expected numeric series mapping")
        for values in d.values():
            require(
                isinstance(values, list)
                and all(
                    isinstance(point, list)
                    and len(point) == 2
                    and all(type(v) in (int, float) for v in point)
                    for point in values
                ),
                "Invalid numeric point",
            )
        return {k: tuple(tuple(point) for point in values) for k, values in d.items()}

    def encounter(e):
        require(
            isinstance(e, dict) and set(e) == ENCOUNTER, "Unexpected encounter fields"
        )
        codes = {}
        for system in ("icd10cm", "cpt"):
            values = e[system]
            require(values is None or type(values) is list, "Invalid encounter codes")
            codes[system] = None if values is None else tuple(values)
        return PatientEncounter(
            e["day"], setting=e["setting"], available_day=e["available_day"], **codes
        )

    visits = row["encounters"]
    require(
        isinstance(row["notes"], list) and (visits is None or isinstance(visits, list)),
        "Expected baseline lists",
    )
    h = PatientHistory(
        notes=tuple(note(x) for x in row["notes"]),
        encounters=None if visits is None else tuple(encounter(e) for e in visits),
        **{k: series(row[k]) for k in ("labs", "vitals", "pros")},
    )
    h.validate()
    return h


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
            require(isinstance(d[k], list), "Unexpected histories")
            d[k] = tuple(_history(x) for x in d[k])
    require(
        type(d["n_q"]) is int and type(d["manual_feature_names"]) is list,
        "Invalid query metadata",
    )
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
    arrays, meta = {}, {}
    for k, v in dataclasses.asdict(s).items():
        (arrays if isinstance(v, np.ndarray) else meta)[k] = v
    with path.open("xb") as f:
        np.savez_compressed(f, description=canonical(meta), **arrays)
    loaded = load_input(path)
    key = s.input_digest()
    require(loaded.input_digest() == key, "Changed factual payload")
    for k in ("histories_ctx", "histories_q"):
        require(getattr(s, k) == getattr(loaded, k), "History changed on wire")
    for k, v in arrays.items():
        b = getattr(loaded, k)
        require(
            b.dtype == v.dtype
            and b.shape == v.shape
            and np.array_equal(b, v, equal_nan=True),
            "Array changed on wire",
        )
    return key


def validate_prediction(s, p):
    common.validate_prediction(s, p)
    if (
        not p.extra["point_estimate_withheld"]
        or p.extra.get("abstention_reason") == "treatment_positivity_violation"
    ):
        require(
            all(
                p.extra.get(k) is not None
                for k in ("query_positivity_supported", "query_empty_pair_warning")
            ),
            "Missing fitted assignment warning",
        )
    if s.outcome_type == "rmst" and p.extra.get("numeric_preparation") is not None:
        require(
            p.extra.get("followup_unsupported_query_mask") is not None,
            "Missing follow-up warning",
        )
    for key in ("query_joint_advisory", "query_empty_pair_warning"):
        v = p.extra.get(key)
        if v is not None:
            a = np.asarray(v)
            require(a.dtype == bool and a.shape == (s.n_q,), "Invalid query flag")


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
        if name.split(".")[0] == "scripts":
            require(path.is_relative_to(ROOT), "Unexpected project script")
        if path.is_relative_to(ROOT):
            label = path.relative_to(ROOT).as_posix()
            require(
                label.startswith("oci/")
                or label
                in {
                    "scripts/swarm/round7_factual.py",
                    "scripts/swarm/round8_factual.py",
                },
                "Unexpected worker import",
            )
            local[label] = sha(path)
    require("oci/swarm_pipeline/unified_v3.py" in local, "V3.5 not loaded")
    return local


def activity(p):
    return {
        **common.activity(p),
        "encounters": p.extra.get("encounters"),
        "wide_screen": p.extra.get("wide_screen"),
    }


def _permitted_path(name, worker, scratch):
    """Check Python-level file access in an isolated trial invocation.

    Allow shared installed packages and the fixed offline encoder. Within
    this run, only the exported worker and one anonymous scratch directory
    are legitimate. This audit is not an operating-system sandbox.
    """
    path = Path(os.fsdecode(name))
    absolute = path.resolve()
    for parts in (path.parts, absolute.parts):
        if (
            "private" in parts
            or "swarm_bench_v1" in parts
            or "benchmarks" in parts
            or ("swarm" in parts and "docs" in parts)
        ):
            return False
    return (
        not absolute.is_relative_to(worker.parent)
        or absolute.is_relative_to(worker)
        or absolute.is_relative_to(scratch)
    )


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

    scratch = Path.cwd().parent
    require(
        scratch.parent == ROOT.parent
        and scratch != ROOT
        and Path(os.environ["HOME"]).resolve() == scratch / "home"
        and Path(os.environ["TMPDIR"]).resolve() == scratch / "tmp",
        "Wrong isolated scratch layout",
    )
    forbidden = []

    def audit(event, args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            forbidden.append(event)
            raise RuntimeError("Network access in offline worker")
        if event == "import" and str(args[0]).split(".")[0] == "benchmarks":
            forbidden.append(event)
            raise RuntimeError("Evaluation import")
        if (
            event in {"open", "os.listdir", "os.scandir", "os.chdir"}
            and args
            and isinstance(args[0], (bytes, str))
            and not _permitted_path(args[0], ROOT, scratch)
        ):
            forbidden.append(event)
            raise RuntimeError("Evaluation or sibling job access")

    sys.addaudithook(audit)
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    raw = sha(source)
    s = load_input(source)
    key = s.input_digest()
    estimator = UnifiedCausalPipelineV35(**SETTINGS[method])
    require(
        all(getattr(estimator, k) == v for k, v in SETTINGS[method].items()),
        "Estimator settings not applied",
    )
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
