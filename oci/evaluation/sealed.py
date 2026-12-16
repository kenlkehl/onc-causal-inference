"""Sealed evaluation of causal foundation models and baselines on heldout_bench arms.

Usage::

    python -m oci.evaluation.sealed predict --tier validation --run-kind dev --methods M.json
    python -m oci.evaluation.sealed seal    --tier validation --run-kind dev --methods M.json
    python -m oci.evaluation.sealed run     --tier test --run-kind sealed_2026-12-09 --methods M.json \\
        --preregistration docs/design_notes/pfn_sealed_preregistration_2026-12-09.md
    python -m oci.evaluation.sealed status
    python -m oci.evaluation.sealed unseal
    python -m oci.evaluation.sealed ceiling --tier validation --methods C.json \\
        --compare artifacts/heldout_eval/validation/RUN/results.json

``predict`` runs every method on every cohort's inputs (resumably) and freezes
each method's predictions with a digest. A method (or its featurizer) with a
``cohort_report`` method, such as the explicit multimodal features of a
retention-checked preset, gets each cohort's report written beside its
predictions (``cohorts/<digest>.features.json``, outside the digest) and their
aggregate in ``feature_report.json`` at freezing, and the console shows the
aggregate's counts (sealed tiers) or counts and lowest retention quantiles
(:func:`write_feature_report`). ``seal`` re-verifies the frozen
predictions, closes the input reader, loads the oracle, and scores. ``run``
does both. ``ceiling`` runs the methods of an oracle-covariate methods file on
each cohort's true patient characteristics instead of its records
(``oci.evaluation.sealed_ceiling``).

Validation and pilot tiers print their results. The test tier is blinded by
procedure:

* the oracle and the scored results live under ``$OCI_HELDOUT_ORACLE_ROOT``
  (outside the repository, marked ``SEALED``);
* results go only to ``$OCI_HELDOUT_ORACLE_ROOT/sealed_results/<run_kind>.json``;
  the console shows counts and hashes through :class:`SealedLog`, which
  refuses any floating-point value; scoring runs with stdout, stderr,
  warnings, and logging silenced;
* before the sealed run scores anything, ``preflight`` refuses it unless the
  pre-registration's machine-readable Part B (:func:`parse_part_b`) is
  complete and matches the files actually used: the scored checkpoints, the
  baseline-settings files (which must be tuned, not interim), the arm
  manifests it lists, and ``heldout_bench/FREEZE.json`` (which every scored
  test arm's manifest must carry); the bootstrap must use the pre-registered
  ``n_boot`` (:data:`DEFAULT_N_BOOT`);
* the sealed run (``sealed_2026-12-09``) appends a float-free entry to
  ``benchmarks/sealed_ledger.jsonl`` recording the checkpoint, manifest,
  registry, pre-registration, Part B, baseline-settings, and evaluation-code
  hashes and ``n_boot`` with the prediction digest and the results-file hash;
* ``sealed_2026-12-09`` is sealed once, and ``unseal`` re-hashes the
  pre-registration and the results file against the ledger, reuses the
  recorded ``n_boot``, and publishes the full report (primary endpoints,
  mechanism-family subgroups, generator slices, secondary cells, and
  SES-barrier equity strata).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
from typing import Any, Protocol
import warnings

import numpy as np

from oci.evaluation.cate_metrics import (
    DEFAULT_N_BOOT,
    NULL_TOL,
    CohortPrediction,
    CohortTruth,
    restrict_rows,
    score_cohorts,
)
from oci.evaluation.heldout_data import (
    TIER_ARMS,
    CohortInputs,
    CohortSpec,
    HeldoutInputReader,
    load_truths,
)
from oci.evaluation.tiers import SEALED_MARKER, TierRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = Path(__file__).resolve().parent
LEDGER_PATH = REPO_ROOT / "benchmarks" / "sealed_ledger.jsonl"
DEFAULT_INPUT_ROOT = REPO_ROOT / "artifacts" / "heldout_2026-12-09"
ORACLE_ENV = "OCI_HELDOUT_ORACLE_ROOT"
ORACLE_DATA_DIR = "heldout_2026-12-09"
METHODS_SCHEMA = "oci_sealed_methods_v1"
RESULTS_SCHEMA = "oci_sealed_results_v1"
RUN_KINDS = ("sealed_2026-12-09",)
SEALED_TIERS = frozenset({"test"})
#: The committed pre-registration of ``sealed_2026-12-09`` (``unseal``'s default).
DEFAULT_PREREGISTRATION = REPO_ROOT / "docs" / "design_notes" / "pfn_sealed_preregistration_2026-12-09.md"
#: Repository-relative path of the heldout_bench freeze record (oci never imports heldout_bench).
FREEZE_FILE = "heldout_bench/FREEZE.json"
#: Schema of the machine-readable JSON block in the pre-registration's Part B.
PART_B_SCHEMA = "oci_preregistration_part_b_v1"
#: Sections of the Part B block; each maps a name to a SHA-256.
PART_B_SECTIONS = ("checkpoint_sha256", "file_sha256", "arm_manifest_sha256")
#: ``status`` a baseline-settings file needs on the test tier (written by
#: ``scripts/tune_cate_baselines.py``); interim settings carry ``interim_untuned``.
TUNED_SETTINGS_STATUS = "validation_tuned"
#: Scoring code whose SHA-256 is recorded in the sealed ledger.
EVAL_CODE_FILES = ("cate_metrics.py", "heldout_data.py", "sealed.py", "sealed_report.py", "tiers.py")
#: Repository files of the methods (recorded in the sealed ledger): every oci
#: module the methods and the scoring code import, at module level or inside a
#: function (``tests/test_sealed_eval.py`` checks both).
METHOD_CODE_FILES = (
    "causal_programs/continuous.py",
    "causal_programs/rmst.py",
    "oci/evaluation/cate_baselines.py",
    "oci/evaluation/continuous.py",
    "oci/evaluation/documentation_shift.py",
    "oci/evaluation/pfn_inference.py",
    "oci/evaluation/reference_features.py",
    "oci/evaluation/rmst.py",
    "oci/evaluation/sealed_ceiling.py",
    "oci/evaluation/sealed_featurizers.py",
    "oci/evaluation/sealed_fm_methods.py",
    "oci/evaluation/sealed_methods.py",
    "oci/inference/stage2_diagnostics.py",
    "oci/inference/stage2_documented_unknown.py",
    "oci/inference/stage2_sensitivity.py",
    "oci/longitudinal/captured_documented.py",
    "oci/longitudinal/events.py",
    "oci/longitudinal/mmai_v23.py",
    "oci/longitudinal/model.py",
    "oci/longitudinal/multimodal_pfn.py",
    "oci/longitudinal/multimodal_pfn_presets.py",
    "oci/longitudinal/multimodal_predict.py",
    "oci/longitudinal/note_chunks.py",
    "oci/longitudinal/note_numbers.py",
    "oci/longitudinal/note_types.py",
    "oci/longitudinal/record_capture.py",
    "oci/longitudinal/rich_cache.py",
    "oci/longitudinal/rich_cache_io.py",
    "oci/longitudinal/rich_cache_vocab.py",
    "oci/longitudinal/training.py",
    "oci/models/causal_forest_head.py",
    "oci/models/elastic_net_nuisance.py",
    "oci/models/htr_number_summary.py",
    "oci/models/lossless_tokenization.py",
    "oci/tabular_pfn/model.py",
    "oci/tabular_pfn/ridge.py",
    "oci/tabular_pfn/distributed.py",
    "oci/tabular_pfn/intervals.py",
    "oci/tabular_pfn/outcomes.py",
    "oci/tabular_pfn/preprocessing.py",
    "oci/tabular_pfn/prior.py",
    "oci/tabular_pfn/program_prior.py",
    "oci/tabular_pfn/training.py",
    "synthetic_data/rich_records/contract.py",
    "synthetic_data/rich_records/documented.py",
    "synthetic_data/rich_records/vocab.py",
)
_FLOAT_TEXT = re.compile(r"\d\.\d|\d[eE][-+]\d|\b(?:nan|inf|infinity)\b", re.IGNORECASE)
_RUN_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class SealedOutputError(RuntimeError):
    """A sealed run tried to print or record something other than counts and hashes."""


class SealedRunError(RuntimeError):
    """A sealed-run precondition failed."""


# ---------------------------------------------------------------------------
# Output discipline


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(json.dumps(value, sort_keys=True, default=str).encode("utf-8"))


def assert_float_free(value: Any, where: str = "value") -> None:
    """Fail if a (nested) value holds a float or float-like text."""

    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (float, np.floating)):
        raise SealedOutputError(f"{where} holds a floating-point value")
    if isinstance(value, (int, np.integer)):
        return
    if isinstance(value, str):
        if _FLOAT_TEXT.search(value):
            raise SealedOutputError(f"{where} holds float-like text")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            assert_float_free(str(key), f"{where} key")
            assert_float_free(item, f"{where}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_float_free(item, f"{where}[{index}]")
        return
    raise SealedOutputError(f"{where} has unsupported type {type(value).__name__}")


class SealedLog:
    """Console output; when sealed, only fixed messages with integer or hash fields."""

    def __init__(self, *, sealed: bool, stream: Any = None) -> None:
        self.sealed = bool(sealed)
        self.stream = stream if stream is not None else sys.stdout

    def emit(self, message: str, **fields: Any) -> None:
        if self.sealed:
            assert_float_free(message, "message")
            assert_float_free(fields, "fields")
        text = message
        if fields:
            text += " " + " ".join(f"{key}={value}" for key, value in fields.items())
        print(text, file=self.stream, flush=True)

    def block(self, text: str) -> None:
        """Print free text (a results table); refused when sealed."""

        if self.sealed:
            raise SealedOutputError("result tables are not printed for sealed tiers")
        print(text, file=self.stream, flush=True)


@contextmanager
def _silenced(active: bool):
    """Swallow stdout, stderr, warnings, and logging while sealed scores are computed."""

    if not active:
        yield
        return
    sink = io.StringIO()
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings(), redirect_stdout(sink), redirect_stderr(sink):
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(previous)


# ---------------------------------------------------------------------------
# Methods


class Method(Protocol):
    """A model or baseline suite scored by the sealed evaluator."""

    name: str

    def identity(self) -> dict[str, Any]:
        """JSON-able identity: checkpoint SHA-256s, configuration, format version."""

    def predict(self, inputs: CohortInputs) -> list[CohortPrediction]:
        """Predictions for the cohort's query rows (one per method label)."""


def load_methods_file(path: str | Path) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    spec = json.loads(raw.decode("utf-8"))
    if spec.get("schema_version") != METHODS_SCHEMA:
        raise SealedRunError(f"{path}: methods schema {spec.get('schema_version')!r}")
    names = [entry["name"] for entry in spec.get("methods", [])]
    if not names or len(set(names)) != len(names):
        raise SealedRunError(f"{path}: method names must be present and unique")
    for name in names:
        if not _RUN_LABEL.match(name):
            raise SealedRunError(f"{path}: unsafe method name {name!r}")
    return spec, _sha256_bytes(raw)


def build_methods(spec: Mapping[str, Any], only: Iterable[str] | None = None) -> list[Method]:
    from oci.evaluation.sealed_methods import build_method

    wanted = None if only is None else set(only)
    entries = [e for e in spec["methods"] if wanted is None or e["name"] in wanted]
    if wanted is not None and len(entries) != len(wanted):
        missing = sorted(wanted - {e["name"] for e in entries})
        raise SealedRunError(f"methods not in the methods file: {missing}")
    return [build_method(entry, repo_root=REPO_ROOT) for entry in entries]


def _referenced_spec_files(spec: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, Path]:
    """Every baseline-settings file the methods file references, by method name."""

    out: dict[str, Path] = {}
    for entry in spec.get("methods", []):
        ref = entry.get("spec")
        if ref:
            out[entry["name"]] = Path(ref) if Path(ref).is_absolute() else Path(root) / ref
    return out


def _referenced_spec_hashes(spec: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, str]:
    """SHA-256 of every baseline-settings file the methods file references."""

    return {name: _sha256_bytes(path.read_bytes()) for name, path in _referenced_spec_files(spec, root).items()}


def code_sha256(files: Sequence[str], directory: Path = EVALUATION_DIR) -> str:
    hasher = hashlib.sha256()
    for name in sorted(files):
        path = directory / name
        hasher.update(name.encode() + b"\x00")
        hasher.update(path.read_bytes() if path.is_file() else b"<missing>")
        hasher.update(b"\x00")
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Prediction storage

_ARRAY_FIELDS = ("cate", "mu0", "mu1", "mu0_sd", "mu1_sd", "prop", "cate_lo", "cate_hi")
_SCALAR_FIELDS = ("ate", "ate_lo", "ate_hi")


def _cohort_file(method_dir: Path, spec: CohortSpec) -> Path:
    digest = hashlib.sha256(spec.cohort_id.encode()).hexdigest()[:24]
    return method_dir / "cohorts" / f"{digest}.npz"


def save_predictions(path: Path, predictions: Sequence[CohortPrediction]) -> None:
    arrays: dict[str, np.ndarray] = {}
    meta = []
    for i, pred in enumerate(predictions):
        fields = {}
        for name in _ARRAY_FIELDS:
            value = getattr(pred, name)
            if value is not None:
                arrays[f"{i}:{name}"] = np.asarray(value, dtype=np.float64)
                fields[name] = True
        meta.append(
            {
                "cohort_id": pred.cohort_id,
                "method": pred.method,
                "corpus_id": pred.corpus_id,
                "dgp_id": pred.dgp_id,
                "arrays": sorted(fields),
                "scalars": {
                    name: (None if getattr(pred, name) is None else float(getattr(pred, name)).hex())
                    for name in _SCALAR_FIELDS
                },
            }
        )
    arrays["meta"] = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp, path)


def load_predictions(path: Path) -> list[CohortPrediction]:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(bytes(data["meta"]).decode("utf-8"))
        out = []
        for i, entry in enumerate(meta):
            kwargs: dict[str, Any] = {name: data[f"{i}:{name}"] for name in entry["arrays"]}
            for name, value in entry["scalars"].items():
                kwargs[name] = None if value is None else float.fromhex(value)
            out.append(
                CohortPrediction(
                    cohort_id=entry["cohort_id"],
                    method=entry["method"],
                    corpus_id=entry["corpus_id"],
                    dgp_id=entry["dgp_id"],
                    **kwargs,
                )
            )
    return out


def _method_digest(lines: Iterable[str]) -> str:
    return _sha256_bytes("\n".join(sorted(lines)).encode("utf-8"))


def _identity_sha(identity: Mapping[str, Any]) -> str:
    return _sha256_json(identity)


def _conform(predictions: Sequence[CohortPrediction], spec: CohortSpec) -> list[CohortPrediction]:
    if not predictions:
        raise SealedRunError(f"a method returned no predictions for {spec.cohort_id}")
    labels = [p.method for p in predictions]
    if len(set(labels)) != len(labels):
        raise SealedRunError(f"duplicate method labels for {spec.cohort_id}: {labels}")
    out = []
    for pred in predictions:
        if pred.cohort_id != spec.cohort_id:
            raise SealedRunError(f"prediction for {pred.cohort_id!r} returned for {spec.cohort_id!r}")
        if pred.cate.shape[0] != len(spec.query_ids):
            raise SealedRunError(f"{pred.method} predicted {pred.cate.shape[0]} rows for {spec.cohort_id}")
        if not np.all(np.isfinite(pred.cate)):
            raise SealedRunError(f"{pred.method} predicted non-finite CATEs for {spec.cohort_id}")
        out.append(replace(pred, corpus_id=spec.cluster_key, dgp_id=spec.dgp_key))
    return out


def freeze_method(method_dir: Path, name: str, identity: Mapping[str, Any], specs: Sequence[CohortSpec]) -> dict[str, Any]:
    files: dict[str, str] = {}
    lines: list[str] = []
    count = 0
    for spec in specs:
        path = _cohort_file(method_dir, spec)
        if not path.is_file():
            raise SealedRunError(f"{name}: no predictions for {spec.cohort_id}")
        files[spec.cohort_id] = _sha256_bytes(path.read_bytes())
        for pred in load_predictions(path):
            lines.append(f"{pred.cohort_id}\t{pred.method}\t{pred.digest()}")
            count += 1
    record = {
        "method": name,
        "identity": dict(identity),
        "identity_sha256": _identity_sha(identity),
        "cohort_files": files,
        "predictions": count,
        "digest": _method_digest(lines),
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp = method_dir / "frozen.json.tmp"
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, method_dir / "frozen.json")
    return record


def _frozen_record(path: Path, name: str, expected_sha: str | None = None) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or record.get("method") != name
        or not isinstance(record.get("identity"), dict)
        or record.get("identity_sha256") != _identity_sha(record["identity"])
        or (expected_sha is not None and record["identity_sha256"] != expected_sha)
    ):
        raise SealedRunError(f"{name}: inconsistent frozen method identity")
    return record


@dataclass(frozen=True)
class FrozenRun:
    """Every method's frozen predictions, re-verified against the files on disk."""

    predictions: list[CohortPrediction]
    method_digests: dict[str, str]
    identities: dict[str, dict[str, Any]]
    digest: str

    @classmethod
    def load(
        cls,
        store: Path,
        method_names: Sequence[str],
        specs: Sequence[CohortSpec],
        *,
        specs_for: Callable[[str], Sequence[CohortSpec]] | None = None,
    ) -> "FrozenRun":
        """Load and re-verify every method's frozen predictions.

        Each method must have frozen exactly ``specs`` (or ``specs_for(name)`` when a
        run kind scores different methods on different cohort sources).
        """

        by_id = {s.cohort_id: s for s in specs}
        predictions: list[CohortPrediction] = []
        digests: dict[str, str] = {}
        identities: dict[str, dict[str, Any]] = {}
        labels_seen: dict[str, str] = {}
        for name in method_names:
            expected = {s.cohort_id for s in (specs if specs_for is None else specs_for(name))}
            method_dir = store / name
            frozen_path = method_dir / "frozen.json"
            if not frozen_path.is_file():
                raise SealedRunError(f"method {name} has not been predicted and frozen")
            record = _frozen_record(frozen_path, name)
            if set(record["cohort_files"]) != expected:
                raise SealedRunError(f"{name}: frozen cohorts differ from the export's cohorts")
            lines = []
            for cohort_id, file_sha in record["cohort_files"].items():
                path = _cohort_file(method_dir, by_id[cohort_id])
                if _sha256_bytes(path.read_bytes()) != file_sha:
                    raise SealedRunError(f"{name}: predictions for {cohort_id} changed after freezing")
                for pred in load_predictions(path):
                    owner = labels_seen.setdefault(pred.method, name)
                    if owner != name:
                        raise SealedRunError(f"method label {pred.method!r} is produced by {owner} and {name}")
                    lines.append(f"{pred.cohort_id}\t{pred.method}\t{pred.digest()}")
                    predictions.append(pred)
            digest = _method_digest(lines)
            if digest != record["digest"]:
                raise SealedRunError(f"{name}: prediction digest does not match its frozen record")
            digests[name] = digest
            identities[name] = record["identity"]
        run_digest = _method_digest(f"{n}\t{d}" for n, d in digests.items())
        return cls(predictions=predictions, method_digests=digests, identities=identities, digest=run_digest)


# ---------------------------------------------------------------------------
# Predict


#: Schema of a method's ``feature_report.json``.
FEATURE_REPORT_SCHEMA = "oci_feature_report_v1"


def _cohort_report_file(method_dir: Path, spec: CohortSpec) -> Path:
    return _cohort_file(method_dir, spec).with_suffix(".features.json")


def _save_cohort_report(method: Any, spec: CohortSpec, method_dir: Path) -> None:
    """Write a cohort's feature report when the method, or else its featurizer, keeps one."""

    for source in (method, getattr(method, "featurizer", None)):
        cohort_report = getattr(source, "cohort_report", None)
        if callable(cohort_report):
            report = cohort_report(spec.cohort_id)
            if report is not None:
                path = _cohort_report_file(method_dir, spec)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report, sort_keys=True, default=_json_default), encoding="utf-8")
            return


def write_feature_report(method_dir: Path, name: str, specs: Sequence[CohortSpec], log: SealedLog
                         ) -> dict[str, Any] | None:
    """Aggregate a method's per-cohort feature reports into ``feature_report.json``.

    For note-unit retention: the cohorts reported, those with a truncated patient, the
    truncated patients summed over cohorts, the lowest, median, and highest cohort ``p10``
    (the retention the fail-closed check compares with ``min_chunk_retention``), the lowest
    patient retention, and the largest 90th percentile of units per patient. The console
    shows the counts, plus the lowest and median ``p10`` when the tier is not sealed.
    Returns the aggregate (``None`` when no cohort has a report).
    """

    reports = {}
    for spec in specs:
        path = _cohort_report_file(method_dir, spec)
        if path.is_file():
            reports[spec.cohort_id] = json.loads(path.read_text(encoding="utf-8"))
    retention = [r["unit_retention"] for r in reports.values() if isinstance(r.get("unit_retention"), Mapping)]
    if not retention:
        return None
    p10 = np.asarray([r["p10"] for r in retention], dtype=np.float64)
    aggregate = {
        "schema_version": FEATURE_REPORT_SCHEMA,
        "method": name,
        "cohorts": len(reports),
        "min_chunk_retention": sorted({float(r["min_chunk_retention"]) for r in reports.values()
                                       if "min_chunk_retention" in r}),
        "max_sentences": sorted({int(r["max_sentences"]) for r in reports.values() if "max_sentences" in r}),
        "unit_retention": {
            "cohorts": len(retention),
            "cohorts_truncated": int(sum(int(r["patients_truncated"]) > 0 for r in retention)),
            "patients_truncated": int(sum(int(r["patients_truncated"]) for r in retention)),
            "p10_min": float(p10.min()),
            "p10_median": float(np.median(p10)),
            "p10_max": float(p10.max()),
            "patient_min": float(min(float(r["min"]) for r in retention)),
            "units_p90_max": float(max(float(r["units_p90"]) for r in retention)),
        },
    }
    tmp = method_dir / "feature_report.json.tmp"
    tmp.write_text(json.dumps(aggregate, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, method_dir / "feature_report.json")
    ur = aggregate["unit_retention"]
    fields: dict[str, Any] = {"method": name, "cohorts": ur["cohorts"], "cohorts_truncated": ur["cohorts_truncated"],
                              "patients_truncated": ur["patients_truncated"]}
    if not log.sealed:
        fields.update(p10_min=f"{ur['p10_min']:.4f}", p10_median=f"{ur['p10_median']:.4f}")
    log.emit("note-unit retention", **fields)
    return aggregate


def _predict_one(method: Method, reader: HeldoutInputReader, spec: CohortSpec, method_dir: Path) -> None:
    predictions = _conform(method.predict(reader.inputs(spec)), spec)
    save_predictions(_cohort_file(method_dir, spec), predictions)
    _save_cohort_report(method, spec, method_dir)


_WORKER: dict[str, Any] = {}


def _limit_worker_threads() -> None:
    # Spawned processes may have loaded BLAS during imports. Limit both
    # loaded libraries and those imported later by the selected method.
    from threadpoolctl import threadpool_limits

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    threadpool_limits(limits=1)


def _worker_init(reader_factory: str, reader_kwargs: Mapping[str, Any], entry: Mapping[str, Any]) -> None:
    import importlib

    _limit_worker_threads()
    from oci.evaluation.sealed_methods import build_method

    module, _, attr = reader_factory.partition(":")
    _WORKER["reader"] = getattr(importlib.import_module(module), attr)(**dict(reader_kwargs))
    _WORKER["method"] = build_method(dict(entry), repo_root=REPO_ROOT)


def _worker_task(spec: CohortSpec, method_dir: str) -> str:
    _predict_one(_WORKER["method"], _WORKER["reader"], spec, Path(method_dir))
    return spec.cohort_id


def _fit_worker_init(baseline_spec: Mapping[str, Any]) -> None:
    _limit_worker_threads()
    from oci.evaluation.cate_baselines import build_baselines

    _WORKER["baselines"] = build_baselines(baseline_spec)


def _fit_worker_task(
    spec: CohortSpec,
    X_ctx,
    X_q,
    t_ctx,
    y_ctx,
    method_dir: str,
    outcome_type: str = "binary",
    event_ctx=None,
) -> str:
    from oci.evaluation.sealed_methods import predict_matrices

    predictions = _conform(
        predict_matrices(
            _WORKER["baselines"],
            X_ctx,
            t_ctx,
            y_ctx,
            X_q,
            spec,
            outcome_type=outcome_type,
            event_ctx=event_ctx,
        ),
        spec,
    )
    save_predictions(_cohort_file(Path(method_dir), spec), predictions)
    return spec.cohort_id


def _predict_baseline_suite(method: Any, reader: HeldoutInputReader, todo: Sequence[CohortSpec],
                            method_dir: Path, jobs: int, log: SealedLog) -> None:
    """Featurize in this process (cohort order) and fit the baselines in ``jobs`` workers."""

    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    ctx = mp.get_context("spawn")
    pending: set = set()
    done = 0
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_fit_worker_init,
                             initargs=(dict(method.spec),)) as pool:

        def drain(limit: int) -> None:
            nonlocal pending, done
            while len(pending) > limit:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
                    done += 1
                    if done % 25 == 0 or done == len(todo):
                        log.emit("progress", method=method.name, done=done, of=len(todo))

        for spec in todo:
            inputs = reader.inputs(spec)
            X_ctx, X_q, _, _ = method.featurizer.featurize(inputs)
            _save_cohort_report(method, spec, method_dir)
            pending.add(
                pool.submit(
                    _fit_worker_task,
                    spec,
                    X_ctx,
                    X_q,
                    np.asarray(inputs.t_ctx),
                    np.asarray(inputs.y_ctx),
                    str(method_dir),
                    inputs.outcome_type,
                    None if inputs.event_ctx is None else np.asarray(inputs.event_ctx),
                )
            )
            drain(2 * jobs)
        drain(0)


def _sealed_retention_message(exc: BaseException, name: str) -> str | None:
    """A note-unit retention failure as counts only (sealed tiers), or ``None`` for other errors.

    ``ChunkRetentionError`` (``oci.longitudinal.note_numbers``) carries the counts; its own text
    gives retention quantiles and is dropped, with the exception chain, on sealed tiers.
    """

    counts = getattr(exc, "counts_message", None)
    if not callable(counts):
        return None
    message = f"{name}: {counts()}"
    return "note-unit retention check failed" if _FLOAT_TEXT.search(message) else message


def _predict_todo(method: Method, reader: HeldoutInputReader, todo: Sequence[CohortSpec], method_dir: Path,
                  entry: Mapping[str, Any] | None, jobs: int, log: SealedLog) -> None:
    if jobs > 1 and len(todo) > 1 and hasattr(method, "featurizer") and hasattr(method, "spec"):
        _predict_baseline_suite(method, reader, todo, method_dir, jobs, log)
    elif jobs > 1 and entry is not None and len(todo) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=jobs,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(*reader.worker_args(), dict(entry)),
        ) as pool:
            for done, _ in enumerate(pool.map(_worker_task, todo, [str(method_dir)] * len(todo)), start=1):
                if done % 25 == 0 or done == len(todo):
                    log.emit("progress", method=method.name, done=done, of=len(todo))
    else:
        for done, spec in enumerate(todo, start=1):
            _predict_one(method, reader, spec, method_dir)
            if done % 25 == 0 or done == len(todo):
                log.emit("progress", method=method.name, done=done, of=len(todo))


def predict_methods(
    reader: HeldoutInputReader,
    methods: Sequence[Method],
    store: Path,
    log: SealedLog,
    *,
    entries: Mapping[str, Mapping[str, Any]] | None = None,
    jobs: int = 1,
) -> dict[str, dict[str, Any]]:
    """Predict every cohort with every method (resuming finished cohorts) and freeze each method."""

    specs = reader.cohorts()
    records: dict[str, dict[str, Any]] = {}
    for m_index, method in enumerate(methods, start=1):
        method_dir = store / method.name
        identity = method.identity()
        identity_sha = _identity_sha(identity)
        frozen_path = method_dir / "frozen.json"
        identity_path = method_dir / "identity.json"
        if identity_path.is_file():
            saved = json.loads(identity_path.read_text(encoding="utf-8"))
            if _identity_sha(saved) != identity_sha:
                raise SealedRunError(
                    f"{method.name}: stored predictions come from a different method identity; "
                    "use a new output directory"
                )
        if frozen_path.is_file():
            records[method.name] = _frozen_record(frozen_path, method.name, identity_sha)
            log.emit("method already frozen", method=method.name)
            continue
        method_dir.mkdir(parents=True, exist_ok=True)
        identity_path.write_text(json.dumps(identity, indent=2, sort_keys=True), encoding="utf-8")
        todo = [s for s in specs if not _cohort_file(method_dir, s).is_file()]
        log.emit("predicting", method=method.name, index=m_index, methods=len(methods),
                 cohorts=len(specs), remaining=len(todo))
        entry = None if entries is None else entries.get(method.name)
        try:
            _predict_todo(method, reader, todo, method_dir, entry, jobs, log)
        except Exception as exc:
            message = _sealed_retention_message(exc, method.name) if log.sealed else None
            if message is None:
                raise
            raise SealedRunError(message) from None
        write_feature_report(method_dir, method.name, specs, log)
        records[method.name] = freeze_method(method_dir, method.name, identity, specs)
        log.emit("frozen", method=method.name, predictions=records[method.name]["predictions"],
                 digest=records[method.name]["digest"])
    return records


# ---------------------------------------------------------------------------
# Score


def score_frozen(
    frozen: FrozenRun,
    specs: Sequence[CohortSpec],
    bundle: Any,
) -> list[dict[str, Any]]:
    """Per-cohort metric records with arm, generator, N_ctx, and DGP labels.

    Estimands: ``true_ite`` on every cohort; ``identified`` (the identified ITE)
    where it differs from the true ITE; on cohorts with query rows outside
    overlap, ``in_overlap`` and ``outside_overlap`` (the true ITE on those rows
    only, without the cohort-level ATE); and the SES-barrier equity strata on
    primary cells. A stratum record's ``null_draw`` says whether the whole
    cohort's true ITE is null; ``false_het_sd`` is kept only there (a
    non-null draw whose effect happens to be constant within the stratum
    reports none).

    Every record's ``corpus_id`` (the bootstrap cluster) is the cohort's
    patient world (``CohortSpec.cluster_key``), so corpora derived from one
    world resample together whatever the frozen predictions recorded.
    """

    by_id = {s.cohort_id: s for s in specs}
    frozen_predictions = [
        replace(p, corpus_id=by_id[p.cohort_id].cluster_key) if p.cohort_id in by_id else p
        for p in frozen.predictions
    ]
    records: list[dict[str, Any]] = []
    scored: list[tuple[str, list[CohortPrediction], dict[str, CohortTruth]]] = []
    for estimand, truths in (("true_ite", bundle.truths), ("identified", bundle.identified)):
        scored.append((estimand, [p for p in frozen_predictions if p.cohort_id in truths], truths))
    masks = getattr(bundle, "overlap", {}) or {}
    for estimand, inside in (("in_overlap", True), ("outside_overlap", False)):
        preds, truths = [], {}
        for prediction in frozen_predictions:
            mask = masks.get(prediction.cohort_id)
            if mask is None or not (mask if inside else ~mask).any():
                continue
            sub_prediction, sub_truth = restrict_rows(
                prediction, bundle.truths[prediction.cohort_id], mask if inside else ~mask
            )
            preds.append(sub_prediction)
            truths[prediction.cohort_id] = sub_truth
        scored.append((estimand, preds, truths))
    equity_strata = getattr(bundle, "equity_strata", {}) or {}
    for stratum_name, stratum_masks in equity_strata.items():
        preds, truths = [], {}
        for prediction in frozen_predictions:
            spec = by_id.get(prediction.cohort_id)
            if spec is None:
                continue
            cell = bundle.metadata.get(spec.dgp_key, {}).get("cell") or "primary"
            if cell != "primary":
                continue
            mask = stratum_masks.get(prediction.cohort_id)
            if mask is None or int(np.sum(mask)) < 2:
                continue
            sub_prediction, sub_truth = restrict_rows(
                prediction, bundle.truths[prediction.cohort_id], mask
            )
            preds.append(sub_prediction)
            truths[prediction.cohort_id] = sub_truth
        scored.append((stratum_name, preds, truths))
    stratum_names = set(equity_strata)
    for estimand, preds, truths in scored:
        if not truths:
            continue
        for record in score_cohorts(preds, truths):
            spec = by_id[record["cohort_id"]]
            record.update(spec.labels())
            record["estimand"] = estimand
            if estimand in stratum_names:
                full_truth = bundle.truths[record["cohort_id"]]
                scale = float(full_truth.outcome_scale) if full_truth.outcome_scale is not None else 1.0
                eff_null_tol = NULL_TOL * scale if full_truth.outcome_type in ("continuous", "rmst") else NULL_TOL
                null_draw = float(np.std(full_truth.true_ite)) <= eff_null_tol
                record["null_draw"] = bool(null_draw)
                if not null_draw:
                    record["false_het_sd"] = None
            for key, value in bundle.metadata.get(spec.dgp_key, {}).items():
                if isinstance(value, (str, int, bool)) or value is None:
                    record[f"dgp_{key}"] = value
            records.append(record)
    return records


@dataclass
class RunPaths:
    tier: str
    run_kind: str
    input_root: Path
    oracle_data: Path
    store: Path
    results: Path
    sealed_root: Path | None
    #: Overrides the tier's blinding (the post-unseal test-tier ceiling is not blinded).
    blinded: bool | None = None

    @property
    def sealed(self) -> bool:
        return self.tier in SEALED_TIERS if self.blinded is None else self.blinded


def resolve_paths(
    tier: str,
    run_kind: str,
    *,
    input_root: str | Path | None = None,
    sealed_root: str | Path | None = None,
    out: str | Path | None = None,
) -> RunPaths:
    if tier not in TIER_ARMS:
        raise SealedRunError(f"unknown tier {tier!r}")
    if not _RUN_LABEL.match(run_kind):
        raise SealedRunError(f"unsafe run kind {run_kind!r}")
    inputs = Path(input_root) if input_root else DEFAULT_INPUT_ROOT
    if tier in SEALED_TIERS:
        if run_kind not in RUN_KINDS:
            raise SealedRunError(f"test-tier run kinds are {RUN_KINDS}")
        if out is not None:
            raise SealedRunError("test-tier predictions and results are stored under the sealed root")
        raw = sealed_root or os.environ.get(ORACLE_ENV)
        if not raw:
            raise SealedRunError(f"set {ORACLE_ENV} (or --sealed-root) for the test tier")
        root = Path(raw).resolve()
        if root == REPO_ROOT or REPO_ROOT in root.parents:
            raise SealedRunError("the sealed root must be outside the repository")
        if not (root / SEALED_MARKER).is_file():
            raise SealedRunError(f"{root} has no {SEALED_MARKER} marker")
        return RunPaths(
            tier=tier,
            run_kind=run_kind,
            input_root=inputs,
            oracle_data=root / ORACLE_DATA_DIR,
            store=root / "sealed_runs" / run_kind / "predictions",
            results=root / "sealed_results" / f"{run_kind}.json",
            sealed_root=root,
        )
    store_root = Path(out) if out else REPO_ROOT / "artifacts" / "heldout_eval" / tier / run_kind
    return RunPaths(
        tier=tier,
        run_kind=run_kind,
        input_root=inputs,
        oracle_data=inputs,
        store=store_root / "predictions",
        results=store_root / "results.json",
        sealed_root=None,
    )


# ---------------------------------------------------------------------------
# Ledger and git


def read_ledger(path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_ledger(path: Path, entry: Mapping[str, Any]) -> None:
    assert_float_free(entry, "ledger entry")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(entry), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def git_state(root: Path = REPO_ROOT, *, ignore: Sequence[Path] = (LEDGER_PATH,)) -> dict[str, Any]:
    """HEAD commit and whether any tracked or untracked file differs (ignoring the ledger)."""

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                    text=True, check=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout

    commit = (git("rev-parse", "HEAD") or "unknown").strip()
    status = git("status", "--porcelain", "--untracked-files=normal")
    skip = {str(Path(p).resolve().relative_to(root)) for p in ignore if root in Path(p).resolve().parents}
    changed = None
    if status is not None:
        changed = [line[3:] for line in status.splitlines() if line.strip() and line[3:] not in skip]
    return {"commit": commit, "dirty": None if changed is None else bool(changed),
            "changed": [] if changed is None else changed[:20]}


def _tracked(path: Path, root: Path = REPO_ROOT) -> bool:
    try:
        subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", str(path)],
                       capture_output=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


@dataclass
class SealContext:
    """Provenance inputs for a seal; ``git``, ``tracked``, ``repo_root``, and
    ``required_n_boot`` are injectable for tests."""

    methods_spec: Mapping[str, Any]
    methods_sha256: str
    registry: TierRegistry
    preregistration: Path | None = None
    ledger: Path = LEDGER_PATH
    git: Callable[[], dict[str, Any]] = git_state
    tracked: Callable[[Path], bool] = _tracked
    #: Root that Part B's ``file_sha256`` paths and ``FREEZE_FILE`` are relative to.
    repo_root: Path = REPO_ROOT
    #: Bootstrap replicates the test tier must use (pre-registration A5).
    required_n_boot: int | None = DEFAULT_N_BOOT


# ---------------------------------------------------------------------------
# Pre-registration Part B

_PART_B_HEADING = re.compile(r"^## Part B\b.*$", re.MULTILINE)
_NEXT_HEADING = re.compile(r"^## ", re.MULTILINE)
_JSON_FENCE = re.compile(r"^```json[^\n]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


def parse_part_b(
    text: str,
    *,
    schema: str = PART_B_SCHEMA,
    sections: Sequence[str] = PART_B_SECTIONS,
) -> dict[str, Any]:
    """The machine-readable block of the pre-registration's Part B.

    Part B (the section headed ``## Part B``) holds exactly one fenced
    ``json`` block with ``"schema_version": "oci_preregistration_part_b_v1"``
    and three maps from a name to a SHA-256 (or ``"pending"``):
    ``checkpoint_sha256`` (methods-file method name -> checkpoint),
    ``file_sha256`` (repository-relative path -> file), and
    ``arm_manifest_sha256`` (export arm -> ``manifest.json``). Other
    pre-registrations (the prior rounds) pass their own ``schema`` and the
    ``sections`` that must be non-empty name-to-hash maps.
    """

    heading = _PART_B_HEADING.search(text)
    if heading is None:
        raise SealedRunError("the pre-registration has no '## Part B' section")
    rest = text[heading.end():]
    following = _NEXT_HEADING.search(rest)
    section = rest[: following.start()] if following else rest
    blocks = []
    for body in _JSON_FENCE.findall(section):
        try:
            value = json.loads(body)
        except json.JSONDecodeError as exc:
            raise SealedRunError(f"a Part B JSON block does not parse: {exc}") from None
        if isinstance(value, dict) and value.get("schema_version") == schema:
            blocks.append(value)
    if len(blocks) != 1:
        raise SealedRunError(f"Part B must hold exactly one {schema} JSON block; found {len(blocks)}")
    block = blocks[0]
    for key in sections:
        section_map = block.get(key)
        if not isinstance(section_map, dict) or not section_map:
            raise SealedRunError(f"Part B has no {key} entries")
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in section_map.items()):
            raise SealedRunError(f"Part B {key} must map names to SHA-256 strings")
    return block


def _repo_relative(path: Path, root: Path) -> str | None:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None


def verify_part_b(
    block: Mapping[str, Any],
    *,
    identities: Mapping[str, Mapping[str, Any]],
    methods_spec: Mapping[str, Any],
    input_root: Path,
    arm_manifests: Mapping[str, Mapping[str, Any]],
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Refuse unless Part B is complete and matches the files the sealed run uses.

    Checks every recorded SHA-256 (none may be pending); the scored methods'
    checkpoint SHA-256s against ``checkpoint_sha256`` (the same set of
    methods); every referenced baseline-settings file, and ``FREEZE_FILE``,
    against ``file_sha256`` (with every other listed file); each listed arm's
    ``manifest.json`` under ``input_root``; that every baseline-settings file
    is tuned (``status`` ``validation_tuned``); and that every scored arm's
    manifest carries the freeze record. Returns the verified hashes.
    """

    root = Path(repo_root)
    pending = sorted(
        f"{key}:{name}" for key in PART_B_SECTIONS for name, value in block[key].items()
        if not _SHA256.match(value)
    )
    if pending:
        raise SealedRunError(f"Part B of the pre-registration is incomplete (pending: {pending})")

    scored = {name: str(identity["checkpoint_sha256"]) for name, identity in identities.items()
              if identity.get("checkpoint_sha256")}
    recorded = dict(block["checkpoint_sha256"])
    if set(scored) != set(recorded):
        raise SealedRunError(
            f"Part B records checkpoints for {sorted(recorded)} but the run scores checkpoints of {sorted(scored)}"
        )
    wrong = sorted(name for name, sha in scored.items() if recorded[name] != sha)
    if wrong:
        raise SealedRunError(f"checkpoint SHA-256 differs from Part B for {wrong}")

    files = dict(block["file_sha256"])
    required: dict[str, str] = {}
    for name, path in _referenced_spec_files(methods_spec, root).items():
        rel = _repo_relative(path, root)
        if rel is None:
            raise SealedRunError(f"{name}: baseline settings {path} are outside the repository")
        required[rel] = f"baseline settings of {name}"
    required[FREEZE_FILE] = "the heldout_bench freeze record"
    missing = sorted(rel for rel in required if rel not in files)
    if missing:
        raise SealedRunError(f"Part B does not record {missing}")
    for rel, sha in sorted(files.items()):
        path = root / rel
        if not path.is_file():
            raise SealedRunError(f"Part B records {rel}, which does not exist")
        if _sha256_bytes(path.read_bytes()) != sha:
            raise SealedRunError(f"{rel} differs from its Part B SHA-256")
    for name, path in _referenced_spec_files(methods_spec, root).items():
        status = json.loads(path.read_text(encoding="utf-8")).get("status")
        if status != TUNED_SETTINGS_STATUS:
            raise SealedRunError(
                f"{name}: baseline settings {path.name} have status {status!r}, not {TUNED_SETTINGS_STATUS!r}"
            )

    manifests = dict(block["arm_manifest_sha256"])
    for arm, sha in sorted(manifests.items()):
        path = Path(input_root) / arm / "manifest.json"
        if not path.is_file():
            raise SealedRunError(f"Part B records the {arm} manifest, which is not under {input_root}")
        if _sha256_bytes(path.read_bytes()) != sha:
            raise SealedRunError(f"the {arm} manifest differs from its Part B SHA-256")

    freeze = json.loads((root / FREEZE_FILE).read_text(encoding="utf-8"))
    unfrozen = sorted(arm for arm, manifest in arm_manifests.items() if manifest.get("freeze") != freeze)
    if unfrozen:
        raise SealedRunError(f"arms {unfrozen} were not generated under {FREEZE_FILE}")
    return {"part_b_sha256": _sha256_json(dict(block)), "freeze_sha256": files[FREEZE_FILE]}


# ---------------------------------------------------------------------------
# Run kinds


class RunKind:
    """How one kind of sealed run reads, guards, scores, stores, and reports.

    The base class is the single-run evaluation of the heldout_bench arms
    (``sealed_2026-12-09``): it reads the arms of a tier with
    :class:`~oci.evaluation.heldout_data.HeldoutInputReader` (designed draws only),
    loads truth with :func:`~oci.evaluation.heldout_data.load_truths`, verifies the
    pre-registration's Part B with :func:`verify_part_b`, and reports with
    :mod:`oci.evaluation.sealed_report`. Other kinds (the prior rounds of
    ``oci.rounds``) subclass it and are added with :func:`register_run_kind`; the
    test-tier guards, freezing, the ledger entry, and the bootstrap are shared.
    """

    #: Ledger event of a sealed run of this kind (one per kind and tier).
    seal_event = "sealed_run"
    #: Ledger event and tier of its unseal.
    unseal_event = "unseal"
    unseal_tier = "test"
    #: Tiers whose runs are blinded (results only under the sealed root, hashes on the console).
    sealed_tiers: frozenset[str] = SEALED_TIERS
    #: Scoring code (relative to ``eval_code_dir``) and method code (relative to the
    #: repository root) whose SHA-256s enter the ledger entry.
    eval_code_files: tuple[str, ...] = EVAL_CODE_FILES
    eval_code_dir: Path = EVALUATION_DIR
    method_code_files: tuple[str, ...] = METHOD_CODE_FILES
    #: Pre-registration ``unseal`` verifies when the ledger entry records no path.
    default_preregistration: Path = DEFAULT_PREREGISTRATION

    def __init__(self, name: str) -> None:
        if not _RUN_LABEL.match(name):
            raise SealedRunError(f"unsafe run kind {name!r}")
        self.name = name

    # -- where things live

    def oracle_data(self, sealed_root: Path) -> Path:
        return Path(sealed_root) / ORACLE_DATA_DIR

    def store_dir(self, sealed_root: Path) -> Path:
        return Path(sealed_root) / "sealed_runs" / self.name / "predictions"

    def results_path(self, sealed_root: Path) -> Path:
        return Path(sealed_root) / "sealed_results" / f"{self.name}.json"

    def unsealed_dir(self, sealed_root: Path) -> Path:
        return Path(sealed_root) / "unsealed"

    # -- inputs and truth

    def reader(self, paths: "RunPaths") -> Any:
        """The input reader of a run (designed draws of the tier's arms)."""

        return HeldoutInputReader(paths.input_root, TIER_ARMS[paths.tier], allow_sealed=paths.sealed)

    def method_specs(self, name: str, specs: Sequence[Any], methods_spec: Mapping[str, Any]) -> Sequence[Any]:
        """The cohorts a method predicts (every cohort)."""

        return specs

    def load_truths(self, paths: "RunPaths", specs: Sequence[Any], *, frozen_digest: str,
                    verified_digest: str, reader: Any) -> Any:
        return load_truths(paths.oracle_data, specs, frozen_digest=frozen_digest,
                           verified_digest=verified_digest, reader=reader,
                           allow_sealed=paths.tier in SEALED_TIERS)

    # -- protocol

    def verify_protocol(self, paths: "RunPaths", ctx: "SealContext", identities: Mapping[str, Mapping[str, Any]],
                        *, n_boot: int, arm_manifests: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        """Check the committed pre-registration against the run; returns the verified hashes."""

        block = parse_part_b(Path(ctx.preregistration).read_text(encoding="utf-8"))
        return verify_part_b(block, identities=identities, methods_spec=ctx.methods_spec,
                             input_root=paths.input_root, arm_manifests=arm_manifests,
                             repo_root=ctx.repo_root)

    def ledger_fields(self, verified: Mapping[str, Any]) -> dict[str, Any]:
        """Protocol fields of the ledger entry (float-free)."""

        return {"part_b_sha256": verified["part_b_sha256"], "freeze_sha256": verified["freeze_sha256"]}

    # -- reports

    def summarize(self, records: Sequence[Mapping[str, Any]], methods_spec: Mapping[str, Any], *,
                  n_boot: int) -> dict[str, Any]:
        from oci.evaluation import sealed_report

        return sealed_report.summarize_run(records, methods_spec, n_boot=n_boot)

    def markdown(self, summary: Mapping[str, Any], *, title: str) -> str:
        from oci.evaluation import sealed_report

        return sealed_report.markdown_run(summary, title=title)

    def unsealed_report(self, payload: Mapping[str, Any], *, n_boot: int) -> tuple[str, dict[str, Any]]:
        from oci.evaluation import sealed_report

        return sealed_report.unsealed_report(payload, n_boot=n_boot)


#: The single-run kind; also the behaviour of unregistered validation and pilot labels.
DEFAULT_RUN_KIND = RunKind(RUN_KINDS[0])
RUN_KIND_REGISTRY: dict[str, RunKind] = {DEFAULT_RUN_KIND.name: DEFAULT_RUN_KIND}


def register_run_kind(kind: RunKind, *, replace_existing: bool = False) -> RunKind:
    """Add a run kind (``oci.rounds`` registers its round and reserve kinds)."""

    current = RUN_KIND_REGISTRY.get(kind.name)
    if current is not None and current is not kind and not replace_existing:
        if type(current) is type(kind) and vars(current) == vars(kind):
            return current
        raise SealedRunError(f"run kind {kind.name!r} is already registered")
    RUN_KIND_REGISTRY[kind.name] = kind
    return kind


def run_kind(name: str) -> RunKind:
    """The registered kind of a run label (unregistered labels behave like the single run)."""

    return RUN_KIND_REGISTRY.get(name, DEFAULT_RUN_KIND)


def preflight(
    paths: RunPaths,
    ctx: SealContext,
    identities: Mapping[str, Mapping[str, Any]],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    arm_manifests: Mapping[str, Mapping[str, Any]] | None = None,
    kind: RunKind | None = None,
) -> dict[str, Any]:
    """Refuse a test-tier seal that would break the protocol; return the git state
    (with ``part_b`` holding the verified protocol hashes on the test tier)."""

    kind = kind or run_kind(paths.run_kind)
    state = ctx.git()
    if not paths.sealed:
        return state
    if state.get("dirty") is not False:
        raise SealedRunError("the working tree is not clean; commit before a sealed run")
    if ctx.preregistration is None or not Path(ctx.preregistration).is_file():
        raise SealedRunError("a sealed run needs --preregistration")
    if not ctx.tracked(Path(ctx.preregistration)):
        raise SealedRunError("the pre-registration must be committed")
    entries = [e for e in read_ledger(ctx.ledger) if e.get("event") == kind.seal_event and e.get("tier") == paths.tier]
    if any(e.get("run_kind") == paths.run_kind for e in entries):
        raise SealedRunError(f"{paths.run_kind} is already sealed for the {paths.tier} tier")
    if paths.results.exists():
        raise SealedRunError(f"{paths.results} already exists")
    if ctx.required_n_boot is not None and int(n_boot) != int(ctx.required_n_boot):
        raise SealedRunError(f"the sealed run uses the pre-registered n_boot={ctx.required_n_boot}; got {n_boot}")
    verified = kind.verify_protocol(paths, ctx, identities, n_boot=int(n_boot), arm_manifests=arm_manifests or {})
    return {**state, "part_b": verified}


def seal(
    paths: RunPaths,
    reader: HeldoutInputReader,
    method_names: Sequence[str],
    ctx: SealContext,
    log: SealedLog,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    extra_payload: Mapping[str, Any] | None = None,
    kind: RunKind | None = None,
) -> dict[str, Any]:
    """Verify frozen predictions, load the oracle, score, and store (and for the test tier, log).

    ``kind`` defaults to the registered kind of ``paths.run_kind``; it supplies the
    cohorts each method predicted, the truth loader, the protocol check, the ledger
    fields, and the summary.
    """

    kind = kind or run_kind(paths.run_kind)
    specs = reader.cohorts()

    def specs_for(name: str) -> Sequence[Any]:
        return kind.method_specs(name, specs, ctx.methods_spec)

    frozen = FrozenRun.load(paths.store, method_names, specs, specs_for=specs_for)
    state = preflight(paths, ctx, frozen.identities, n_boot=n_boot,
                      arm_manifests={arm: reader.manifest(arm) for arm in reader.arms}, kind=kind)
    manifest_sha = reader.manifest_sha256()
    input_hashes = reader.freeze()
    verified = FrozenRun.load(paths.store, method_names, specs, specs_for=specs_for).digest
    log.emit("predictions verified", methods=len(method_names), cohorts=len(specs),
             predictions=len(frozen.predictions), digest=frozen.digest)

    error_path = paths.results.with_suffix(".error.txt")
    try:
        with _silenced(paths.sealed):
            bundle = kind.load_truths(
                paths,
                specs,
                frozen_digest=frozen.digest,
                verified_digest=verified,
                reader=reader,
            )
            records = score_frozen(frozen, specs, bundle)
            summary = kind.summarize(records, ctx.methods_spec, n_boot=n_boot)
    except Exception:
        if not paths.sealed:
            raise
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise SealedRunError(
            f"sealed scoring failed; the traceback is in {error_path.name} beside the sealed results"
        ) from None

    payload = {
        "schema_version": RESULTS_SCHEMA,
        "tier": paths.tier,
        "run_kind": paths.run_kind,
        "arms": list(reader.arms),
        "methods_spec": ctx.methods_spec,
        "methods_sha256": ctx.methods_sha256,
        "prediction_digest": frozen.digest,
        "method_digests": frozen.method_digests,
        "manifest_sha256": manifest_sha,
        "oracle_hashes": bundle.hashes,
        "n_boot": int(n_boot),
        "records": records,
        "summary": summary,
        **dict(extra_payload or {}),
    }
    data = json.dumps(payload, indent=1, sort_keys=True, default=_json_default).encode("utf-8")
    paths.results.parent.mkdir(parents=True, exist_ok=True)
    if paths.sealed and paths.results.exists():
        raise SealedRunError(f"{paths.results} already exists")
    paths.results.write_bytes(data)
    results_sha = _sha256_bytes(data)
    if paths.sealed:
        prereg_path = Path(ctx.preregistration)
        prereg_sha = _sha256_bytes(prereg_path.read_bytes())
        entry = {
            "event": kind.seal_event,
            "tier": paths.tier,
            "run_kind": paths.run_kind,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": {"commit": state.get("commit"), "dirty": state.get("dirty")},
            "arms": list(reader.arms),
            "manifest_sha256": manifest_sha,
            "tier_registry_sha256": ctx.registry.sha256,
            "preregistration_sha256": prereg_sha,
            "preregistration_path": _repo_relative(prereg_path, REPO_ROOT) or str(prereg_path.resolve()),
            **kind.ledger_fields(state["part_b"]),
            "n_boot": int(n_boot),
            "methods_sha256": ctx.methods_sha256,
            "baseline_spec_sha256": _sha256_json(_referenced_spec_hashes(ctx.methods_spec, ctx.repo_root)),
            "eval_code_sha256": code_sha256(kind.eval_code_files, kind.eval_code_dir),
            "method_code_sha256": code_sha256(kind.method_code_files, REPO_ROOT),
            "method_identity_sha256": {n: _identity_sha(i) for n, i in frozen.identities.items()},
            "checkpoint_sha256": {
                n: i.get("checkpoint_sha256") for n, i in frozen.identities.items()
                if i.get("checkpoint_sha256") is not None
            },
            "method_digests": frozen.method_digests,
            "prediction_digest": frozen.digest,
            "input_hashes_sha256": _sha256_json(input_hashes),
            "oracle_hashes_sha256": _sha256_json(bundle.hashes),
            "cohorts": len(specs),
            "predictions": len(frozen.predictions),
            "sealed_results_sha256": results_sha,
        }
        append_ledger(ctx.ledger, entry)
        log.emit("sealed", tier=paths.tier, run_kind=paths.run_kind, results_sha256=results_sha)
    else:
        report = kind.markdown(summary, title=f"{paths.tier} / {paths.run_kind}")
        (paths.results.parent / "report.md").write_text(report + "\n", encoding="utf-8")
        log.block(report)
    return {"results_sha256": results_sha, "prediction_digest": frozen.digest}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


# ---------------------------------------------------------------------------
# Status and unseal


def status(ledger: Path, log: SealedLog) -> None:
    entries = read_ledger(ledger)
    if not entries:
        log.emit("no sealed runs")
        return
    for entry in entries:
        log.emit(
            str(entry.get("event")),
            tier=str(entry.get("tier")),
            run_kind=str(entry.get("run_kind")),
            timestamp=str(entry.get("timestamp")),
            commit=str(entry.get("git", {}).get("commit", ""))[:12],
            predictions=int(entry.get("predictions", 0)),
            prediction_digest=str(entry.get("prediction_digest", ""))[:16],
            results_sha256=str(entry.get("sealed_results_sha256", ""))[:16],
        )


def verify_sealed_results(
    sealed_root: str | Path,
    ledger: Path,
    *,
    kind: RunKind | None = None,
    n_boot: int | None = None,
    preregistration: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """``(ledger entry, results payload, n_boot)`` of a kind's one sealed run, verified.

    The pre-registration (``preregistration``, else the path the ledger entry
    records, else the kind's default) must still hash to the entry's
    ``preregistration_sha256``, the results file to its ``sealed_results_sha256``,
    and ``n_boot`` (when given) must equal the recorded value.
    """

    kind = kind or DEFAULT_RUN_KIND
    root = Path(sealed_root)
    entries = [
        e for e in read_ledger(ledger)
        if e.get("event") == kind.seal_event and e.get("tier") == kind.unseal_tier and e.get("run_kind") == kind.name
    ]
    if len(entries) != 1:
        raise SealedRunError(f"unseal needs exactly one sealed {kind.name}; the ledger has {len(entries)}")
    entry = entries[0]
    if preregistration is not None:
        prereg_path = Path(preregistration)
    elif entry.get("preregistration_path"):
        recorded_path = Path(entry["preregistration_path"])
        prereg_path = recorded_path if recorded_path.is_absolute() else REPO_ROOT / recorded_path
    else:
        prereg_path = kind.default_preregistration
    if not prereg_path.is_file():
        raise SealedRunError(f"the pre-registration {prereg_path} is missing; refusing to unseal")
    if _sha256_bytes(prereg_path.read_bytes()) != entry.get("preregistration_sha256"):
        raise SealedRunError(
            "the pre-registration differs from the one sealed (preregistration_sha256); refusing to unseal"
        )
    recorded_n_boot = entry.get("n_boot")
    if not isinstance(recorded_n_boot, int) or isinstance(recorded_n_boot, bool):
        raise SealedRunError("the sealed run did not record n_boot; refusing to unseal")
    if n_boot is not None and int(n_boot) != recorded_n_boot:
        raise SealedRunError(f"the sealed run used n_boot={recorded_n_boot}; refusing n_boot={n_boot}")
    path = kind.results_path(root)
    data = path.read_bytes()
    if _sha256_bytes(data) != entry["sealed_results_sha256"]:
        raise SealedRunError(f"{path.name} does not match its ledger hash")
    payload = json.loads(data.decode("utf-8"))
    if payload.get("n_boot") != recorded_n_boot:
        raise SealedRunError("the sealed results and the ledger disagree on n_boot")
    return entry, payload, recorded_n_boot


def unseal(
    sealed_root: str | Path,
    ledger: Path,
    log: SealedLog,
    *,
    n_boot: int | None = None,
    preregistration: str | Path | None = None,
    kind: RunKind | None = None,
) -> Path:
    """Verify the sealed test run against the ledger and publish the unsealed report.

    The pre-registration (``preregistration``, else the path the ledger entry
    records) must still hash to the entry's ``preregistration_sha256``, the
    results file to its ``sealed_results_sha256``, and the report uses the
    recorded ``n_boot`` (a different ``n_boot`` is refused). ``kind`` defaults
    to ``sealed_2026-12-09``.
    """

    kind = kind or DEFAULT_RUN_KIND
    root = Path(sealed_root)
    entry, payload, recorded_n_boot = verify_sealed_results(
        root, ledger, kind=kind, n_boot=n_boot, preregistration=preregistration
    )
    report_md, report = kind.unsealed_report(payload, n_boot=recorded_n_boot)
    out_dir = kind.unsealed_dir(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(report_md + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=1, sort_keys=True, default=_json_default), encoding="utf-8"
    )
    append_ledger(
        ledger,
        {
            "event": kind.unseal_event,
            "tier": kind.unseal_tier,
            "run_kind": kind.name,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sealed_results_sha256": entry["sealed_results_sha256"],
            "preregistration_sha256": entry["preregistration_sha256"],
            "n_boot": recorded_n_boot,
            "report_sha256": _sha256_bytes((out_dir / "report.md").read_bytes()),
        },
    )
    print(report_md, flush=True)
    return out_dir / "report.md"


# ---------------------------------------------------------------------------
# Oracle-covariate ceiling


def ceiling_paths(
    tier: str,
    *,
    input_root: str | Path | None = None,
    sealed_root: str | Path | None = None,
    out: str | Path | None = None,
    ledger: Path = LEDGER_PATH,
    covariates: str = "engineered",
) -> RunPaths:
    """Where a ceiling reads and writes; on the test tier only after ``unseal``, never blinded."""

    from oci.evaluation.sealed_ceiling import ceiling_run_kind

    run_kind = ceiling_run_kind(covariates)
    if tier not in SEALED_TIERS:
        default = REPO_ROOT / "artifacts" / "heldout_eval" / tier / run_kind
        return resolve_paths(tier, run_kind, input_root=input_root, out=out or default)
    if not any(e.get("event") == "unseal" and e.get("tier") == tier for e in read_ledger(ledger)):
        raise SealedRunError("the test-tier ceiling runs only after unseal")
    if out is not None:
        raise SealedRunError("the test-tier ceiling is stored under the sealed root")
    base = resolve_paths(tier, RUN_KINDS[0], input_root=input_root, sealed_root=sealed_root)
    root = base.sealed_root / "unsealed" / run_kind
    return RunPaths(tier=tier, run_kind=run_kind, input_root=base.input_root,
                    oracle_data=base.oracle_data, store=root / "predictions",
                    results=root / "results.json", sealed_root=base.sealed_root, blinded=False)


def run_ceiling(args: argparse.Namespace) -> int:
    """Predict (resumably) with the oracle-covariate methods, score, and compare."""

    from oci.evaluation import sealed_ceiling

    spec, methods_sha = load_methods_file(args.methods)
    paths = ceiling_paths(args.tier, input_root=args.input_root, sealed_root=args.sealed_root,
                          out=args.out, ledger=Path(args.ledger),
                          covariates=sealed_ceiling.methods_covariates(spec))
    log = SealedLog(sealed=False)
    reader = sealed_ceiling.OracleCovariateReader(
        paths.input_root, TIER_ARMS[args.tier], oracle_root=paths.oracle_data,
        allow_sealed=args.tier in SEALED_TIERS,
    )
    names = [entry["name"] for entry in spec["methods"]]
    log.emit("ceiling export", tier=args.tier, arms=",".join(reader.arms), cohorts=len(reader.cohorts()),
             methods_sha256=methods_sha)
    only = None if not args.only else [n.strip() for n in args.only.split(",") if n.strip()]
    entries = {entry["name"]: entry for entry in spec["methods"]}
    predict_methods(reader, build_methods(spec, only), paths.store, log, entries=entries, jobs=args.jobs)
    if only is not None:
        log.emit("predicted the selected methods; rerun without --only to score")
        return 0
    covariate_hashes = reader.hash_all_covariates()
    ctx = SealContext(methods_spec=spec, methods_sha256=methods_sha, registry=TierRegistry.load())
    seal(paths, reader, names, ctx, log, n_boot=args.n_boot,
         extra_payload={"covariate_hashes": covariate_hashes})
    ceiling = json.loads(paths.results.read_text(encoding="utf-8"))
    for compare in args.compare or []:
        notes = json.loads(Path(compare).read_text(encoding="utf-8"))
        report_md, report = sealed_ceiling.compare_runs(ceiling, notes, n_boot=args.n_boot)
        stem = f"comparison_{notes.get('run_kind', 'run')}"
        (paths.results.parent / f"{stem}.md").write_text(report_md + "\n", encoding="utf-8")
        (paths.results.parent / f"{stem}.json").write_text(
            json.dumps(report, indent=1, sort_keys=True, default=_json_default), encoding="utf-8"
        )
        log.emit("comparison written", path=str(paths.results.parent / f"{stem}.md"))
    return 0


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m oci.evaluation.sealed", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("predict", "seal", "run"):
        p = sub.add_parser(name)
        p.add_argument("--tier", required=True, choices=sorted(TIER_ARMS))
        p.add_argument("--run-kind", required=True, help="sealed_2026-12-09 for the test tier; a label otherwise")
        p.add_argument("--methods", required=True, help="methods file (schema oci_sealed_methods_v1)")
        p.add_argument("--input-root", default=None, help=f"export root (default {DEFAULT_INPUT_ROOT})")
        p.add_argument("--sealed-root", default=None, help=f"test tier: defaults to ${ORACLE_ENV}")
        p.add_argument("--out", default=None, help="validation/pilot output directory")
        if name in ("predict", "run"):
            p.add_argument("--only", default=None, help="comma-separated method names to predict")
            p.add_argument("--jobs", type=int, default=1, help="worker processes per method")
        if name in ("seal", "run"):
            p.add_argument("--preregistration", default=None, help="committed pre-registration (test tier)")
            p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p = sub.add_parser("status")
    p.add_argument("--ledger", default=str(LEDGER_PATH))
    p = sub.add_parser("unseal")
    p.add_argument("--ledger", default=str(LEDGER_PATH))
    p.add_argument("--sealed-root", default=None)
    p.add_argument("--preregistration", default=None,
                   help="pre-registration to verify (default: the path the ledger entry records)")
    p.add_argument("--n-boot", type=int, default=None,
                   help="must equal the sealed run's recorded n_boot (default: the recorded value)")
    p = sub.add_parser("ceiling", help="the methods of an oracle-covariate methods file on true covariates")
    p.add_argument("--tier", required=True, choices=sorted(TIER_ARMS))
    p.add_argument("--methods", required=True, help="oracle-covariate methods file (oci_sealed_methods_v1)")
    p.add_argument("--input-root", default=None, help=f"export root (default {DEFAULT_INPUT_ROOT})")
    p.add_argument("--sealed-root", default=None, help=f"test tier: defaults to ${ORACLE_ENV}")
    p.add_argument("--out", default=None, help="pilot/validation output directory")
    p.add_argument("--only", default=None, help="comma-separated method names to predict (no scoring)")
    p.add_argument("--jobs", type=int, default=1, help="worker processes per method")
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--ledger", default=str(LEDGER_PATH))
    p.add_argument("--compare", action="append", default=None,
                   help="results.json of an ordinary run on the same tier (repeatable)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "status":
        status(Path(args.ledger), SealedLog(sealed=True))
        return 0
    if args.command == "ceiling":
        return run_ceiling(args)
    if args.command == "unseal":
        root = args.sealed_root or os.environ.get(ORACLE_ENV)
        if not root:
            raise SealedRunError(f"set {ORACLE_ENV} (or --sealed-root)")
        unseal(root, Path(args.ledger), SealedLog(sealed=False), n_boot=args.n_boot,
               preregistration=args.preregistration)
        return 0
    paths = resolve_paths(args.tier, args.run_kind, input_root=args.input_root,
                          sealed_root=args.sealed_root, out=args.out)
    log = SealedLog(sealed=paths.sealed)
    spec, methods_sha = load_methods_file(args.methods)
    reader = run_kind(args.run_kind).reader(paths)
    names = [entry["name"] for entry in spec["methods"]]
    log.emit("export", tier=args.tier, arms=",".join(reader.arms), cohorts=len(reader.cohorts()),
             methods_sha256=methods_sha)
    if args.command in ("predict", "run"):
        only = None if not args.only else [n.strip() for n in args.only.split(",") if n.strip()]
        methods = build_methods(spec, only)
        entries = {entry["name"]: entry for entry in spec["methods"]}
        predict_methods(reader, methods, paths.store, log, entries=entries, jobs=args.jobs)
        if args.command == "predict":
            return 0
    ctx = SealContext(
        methods_spec=spec,
        methods_sha256=methods_sha,
        registry=TierRegistry.load(),
        preregistration=None if args.preregistration is None else Path(args.preregistration),
    )
    seal(paths, reader, names, ctx, log, n_boot=args.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
