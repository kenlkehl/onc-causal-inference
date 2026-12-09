"""Sealed evaluation of causal foundation models and baselines on heldout_bench arms.

Usage::

    python -m oci.evaluation.sealed predict --tier validation --run-kind dev --methods M.json
    python -m oci.evaluation.sealed seal    --tier validation --run-kind dev --methods M.json
    python -m oci.evaluation.sealed run     --tier test --run-kind run1 --methods M.json \\
        --preregistration docs/design_notes/pfn_sealed_preregistration.md
    python -m oci.evaluation.sealed status
    python -m oci.evaluation.sealed unseal
    python -m oci.evaluation.sealed ceiling --tier validation --methods C.json \
        --compare artifacts/heldout_eval/validation/RUN/results.json

``predict`` runs every method on every cohort's inputs (resumably) and freezes
each method's predictions with a digest. ``seal`` re-verifies the frozen
predictions, closes the input reader, loads the oracle, and scores. ``run``
does both. ``ceiling`` runs the methods of an oracle-covariate methods file on
each cohort's true patient characteristics instead of its records
(``oci.evaluation.sealed_ceiling``): the documented covariates or the
engineered ones, as the file's ``covariates`` says, each ceiling under its own
run kind. It scores them the same way, and with ``--compare`` reports the
paired differences from an ordinary run's results; on the test tier it runs
only after ``unseal``.

Validation and pilot tiers print their results. The test tier is blinded by
procedure:

* the oracle and the scored results live under ``$OCI_HELDOUT_ORACLE_ROOT``
  (outside the repository, marked ``SEALED``);
* results go only to ``$OCI_HELDOUT_ORACLE_ROOT/sealed_results/<run_kind>.json``;
  the console shows counts and hashes through :class:`SealedLog`, which
  refuses any floating-point value; scoring runs with stdout, stderr,
  warnings, and logging silenced;
* each sealed run appends a float-free entry to ``benchmarks/sealed_ledger.jsonl``
  recording the checkpoint, manifest, registry, pre-registration,
  baseline-settings, and evaluation-code hashes with the prediction digest and
  the results-file hash;
* each run kind (``run1``, ``run2``) is sealed once, ``run2`` only after
  ``run1``, and ``unseal`` reports both only when the ledger holds both with
  matching pre-registration, manifest, registry, baseline-settings, and
  evaluation-code hashes.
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
DEFAULT_INPUT_ROOT = REPO_ROOT / "artifacts" / "heldout_v1"
ORACLE_ENV = "OCI_HELDOUT_ORACLE_ROOT"
ORACLE_DATA_DIR = "heldout_v1"
METHODS_SCHEMA = "oci_sealed_methods_v1"
RESULTS_SCHEMA = "oci_sealed_results_v1"
RUN_KINDS = ("run1", "run2")
SEALED_TIERS = frozenset({"test"})
#: Scoring code; its hash must match between run 1 and run 2.
EVAL_CODE_FILES = ("cate_metrics.py", "heldout_data.py", "sealed.py", "sealed_report.py", "tiers.py")
#: Prediction adapters; recorded, but allowed to differ between runs.
#: Repository files of the methods (recorded, not matched: run 2 changes model code
#: behind configuration fields): adapters, featurizers, baselines, and the model
#: modules they load.
METHOD_CODE_FILES = (
    "oci/evaluation/cate_baselines.py",
    "oci/evaluation/pfn_inference.py",
    "oci/evaluation/sealed_ceiling.py",
    "oci/evaluation/sealed_featurizers.py",
    "oci/evaluation/sealed_fm_methods.py",
    "oci/evaluation/sealed_methods.py",
    "oci/longitudinal/events.py",
    "oci/longitudinal/model.py",
    "oci/longitudinal/note_numbers.py",
    "oci/longitudinal/option_b.py",
    "oci/longitudinal/training.py",
    "oci/models/causal_forest_head.py",
    "oci/models/elastic_net_nuisance.py",
    "oci/models/htr_number_summary.py",
    "oci/models/lossless_tokenization.py",
    "oci/tabular_pfn/model.py",
    "oci/tabular_pfn/preprocessing.py",
    "oci/tabular_pfn/prior.py",
    "oci/tabular_pfn/training.py",
)
#: Ledger fields that must agree between run 1 and run 2 before unsealing.
UNSEAL_MATCH_FIELDS = (
    "preregistration_sha256",
    "manifest_sha256",
    "tier_registry_sha256",
    "baseline_spec_sha256",
    "eval_code_sha256",
)
_FLOAT_TEXT = re.compile(r"\d\.\d|\d[eE][-+]\d|\b(?:nan|inf|infinity)\b", re.IGNORECASE)
_RUN_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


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


def _referenced_spec_hashes(spec: Mapping[str, Any]) -> dict[str, str]:
    """SHA-256 of every baseline-settings file the methods file references."""

    out: dict[str, str] = {}
    for entry in spec.get("methods", []):
        ref = entry.get("spec")
        if ref:
            path = Path(ref) if Path(ref).is_absolute() else REPO_ROOT / ref
            out[entry["name"]] = _sha256_bytes(path.read_bytes())
    return out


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
        out.append(replace(pred, corpus_id=spec.corpus_key, dgp_id=spec.dgp_key))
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


@dataclass(frozen=True)
class FrozenRun:
    """Every method's frozen predictions, re-verified against the files on disk."""

    predictions: list[CohortPrediction]
    method_digests: dict[str, str]
    identities: dict[str, dict[str, Any]]
    digest: str

    @classmethod
    def load(cls, store: Path, method_names: Sequence[str], specs: Sequence[CohortSpec]) -> "FrozenRun":
        expected = {s.cohort_id for s in specs}
        by_id = {s.cohort_id: s for s in specs}
        predictions: list[CohortPrediction] = []
        digests: dict[str, str] = {}
        identities: dict[str, dict[str, Any]] = {}
        labels_seen: dict[str, str] = {}
        for name in method_names:
            method_dir = store / name
            frozen_path = method_dir / "frozen.json"
            if not frozen_path.is_file():
                raise SealedRunError(f"method {name} has not been predicted and frozen")
            record = json.loads(frozen_path.read_text(encoding="utf-8"))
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


def _predict_one(method: Method, reader: HeldoutInputReader, spec: CohortSpec, method_dir: Path) -> None:
    predictions = _conform(method.predict(reader.inputs(spec)), spec)
    save_predictions(_cohort_file(method_dir, spec), predictions)


_WORKER: dict[str, Any] = {}


def _worker_init(reader_factory: str, reader_kwargs: Mapping[str, Any], entry: Mapping[str, Any]) -> None:
    import importlib

    from oci.evaluation.sealed_methods import build_method

    module, _, attr = reader_factory.partition(":")
    _WORKER["reader"] = getattr(importlib.import_module(module), attr)(**dict(reader_kwargs))
    _WORKER["method"] = build_method(dict(entry), repo_root=REPO_ROOT)


def _worker_task(spec: CohortSpec, method_dir: str) -> str:
    _predict_one(_WORKER["method"], _WORKER["reader"], spec, Path(method_dir))
    return spec.cohort_id


def _fit_worker_init(baseline_spec: Mapping[str, Any]) -> None:
    from oci.evaluation.cate_baselines import build_baselines

    _WORKER["baselines"] = build_baselines(baseline_spec)


def _fit_worker_task(spec: CohortSpec, X_ctx, X_q, t_ctx, y_ctx, method_dir: str) -> str:
    from oci.evaluation.sealed_methods import predict_matrices

    predictions = _conform(predict_matrices(_WORKER["baselines"], X_ctx, t_ctx, y_ctx, X_q, spec), spec)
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
            pending.add(pool.submit(_fit_worker_task, spec, X_ctx, X_q, np.asarray(inputs.t_ctx),
                                    np.asarray(inputs.y_ctx), str(method_dir)))
            drain(2 * jobs)
        drain(0)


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
            log.emit("method already frozen", method=method.name)
            records[method.name] = json.loads(frozen_path.read_text(encoding="utf-8"))
            continue
        method_dir.mkdir(parents=True, exist_ok=True)
        identity_path.write_text(json.dumps(identity, indent=2, sort_keys=True), encoding="utf-8")
        todo = [s for s in specs if not _cohort_file(method_dir, s).is_file()]
        log.emit("predicting", method=method.name, index=m_index, methods=len(methods),
                 cohorts=len(specs), remaining=len(todo))
        entry = None if entries is None else entries.get(method.name)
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
    where it differs from the true ITE; and, on cohorts with query rows outside
    overlap, ``in_overlap`` and ``outside_overlap`` (the true ITE on those rows
    only, without the cohort-level ATE).
    """

    by_id = {s.cohort_id: s for s in specs}
    records: list[dict[str, Any]] = []
    scored: list[tuple[str, list[CohortPrediction], dict[str, CohortTruth]]] = []
    for estimand, truths in (("true_ite", bundle.truths), ("identified", bundle.identified)):
        scored.append((estimand, [p for p in frozen.predictions if p.cohort_id in truths], truths))
    masks = getattr(bundle, "overlap", {}) or {}
    for estimand, inside in (("in_overlap", True), ("outside_overlap", False)):
        preds, truths = [], {}
        for prediction in frozen.predictions:
            mask = masks.get(prediction.cohort_id)
            if mask is None or not (mask if inside else ~mask).any():
                continue
            sub_prediction, sub_truth = restrict_rows(
                prediction, bundle.truths[prediction.cohort_id], mask if inside else ~mask
            )
            preds.append(sub_prediction)
            truths[prediction.cohort_id] = sub_truth
        scored.append((estimand, preds, truths))
    for estimand, preds, truths in scored:
        if not truths:
            continue
        for record in score_cohorts(preds, truths):
            spec = by_id[record["cohort_id"]]
            record.update(spec.labels())
            record["estimand"] = estimand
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
    """Provenance inputs for a seal; ``git`` and ``tracked`` are injectable for tests."""

    methods_spec: Mapping[str, Any]
    methods_sha256: str
    registry: TierRegistry
    preregistration: Path | None = None
    ledger: Path = LEDGER_PATH
    git: Callable[[], dict[str, Any]] = git_state
    tracked: Callable[[Path], bool] = _tracked


def preflight(paths: RunPaths, ctx: SealContext, identities: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Refuse a test-tier seal that would break the protocol; return the git state."""

    state = ctx.git()
    if not paths.sealed:
        return state
    if state.get("dirty") is not False:
        raise SealedRunError("the working tree is not clean; commit before a sealed run")
    if ctx.preregistration is None or not Path(ctx.preregistration).is_file():
        raise SealedRunError("a sealed run needs --preregistration")
    if not ctx.tracked(Path(ctx.preregistration)):
        raise SealedRunError("the pre-registration must be committed")
    entries = [e for e in read_ledger(ctx.ledger) if e.get("event") == "sealed_run" and e.get("tier") == paths.tier]
    if any(e.get("run_kind") == paths.run_kind for e in entries):
        raise SealedRunError(f"{paths.run_kind} is already sealed for the {paths.tier} tier")
    if paths.run_kind == "run2" and not any(e.get("run_kind") == "run1" for e in entries):
        raise SealedRunError("run1 must be sealed before run2")
    if paths.results.exists():
        raise SealedRunError(f"{paths.results} already exists")
    if paths.run_kind == "run1":
        newer = [n for n, i in identities.items() if int(i.get("format_version", 1)) > 1]
        if newer:
            raise SealedRunError(f"run1 uses legacy (format 1) models only; got {newer}")
    return state


def seal(
    paths: RunPaths,
    reader: HeldoutInputReader,
    method_names: Sequence[str],
    ctx: SealContext,
    log: SealedLog,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    extra_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify frozen predictions, load the oracle, score, and store (and for the test tier, log)."""

    specs = reader.cohorts()
    frozen = FrozenRun.load(paths.store, method_names, specs)
    state = preflight(paths, ctx, frozen.identities)
    manifest_sha = reader.manifest_sha256()
    input_hashes = reader.freeze()
    verified = FrozenRun.load(paths.store, method_names, specs).digest
    log.emit("predictions verified", methods=len(method_names), cohorts=len(specs),
             predictions=len(frozen.predictions), digest=frozen.digest)

    from oci.evaluation import sealed_report

    error_path = paths.results.with_suffix(".error.txt")
    try:
        with _silenced(paths.sealed):
            bundle = load_truths(
                paths.oracle_data,
                specs,
                frozen_digest=frozen.digest,
                verified_digest=verified,
                reader=reader,
                allow_sealed=paths.tier in SEALED_TIERS,
            )
            records = score_frozen(frozen, specs, bundle)
            summary = sealed_report.summarize_run(records, ctx.methods_spec, n_boot=n_boot)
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
        prereg_sha = _sha256_bytes(Path(ctx.preregistration).read_bytes())
        entry = {
            "event": "sealed_run",
            "tier": paths.tier,
            "run_kind": paths.run_kind,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": {"commit": state.get("commit"), "dirty": state.get("dirty")},
            "arms": list(reader.arms),
            "manifest_sha256": manifest_sha,
            "tier_registry_sha256": ctx.registry.sha256,
            "preregistration_sha256": prereg_sha,
            "methods_sha256": ctx.methods_sha256,
            "baseline_spec_sha256": _sha256_json(_referenced_spec_hashes(ctx.methods_spec)),
            "eval_code_sha256": code_sha256(EVAL_CODE_FILES),
            "method_code_sha256": code_sha256(METHOD_CODE_FILES, REPO_ROOT),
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
        report = sealed_report.markdown_run(summary, title=f"{paths.tier} / {paths.run_kind}")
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


def unseal(
    sealed_root: str | Path, ledger: Path, log: SealedLog, *, n_boot: int = DEFAULT_N_BOOT
) -> Path:
    """Report run 1 and run 2 together once both are sealed against the same protocol."""

    root = Path(sealed_root)
    entries = [e for e in read_ledger(ledger) if e.get("event") == "sealed_run" and e.get("tier") == "test"]
    chosen: dict[str, dict[str, Any]] = {}
    for kind in RUN_KINDS:
        matches = [e for e in entries if e.get("run_kind") == kind]
        if len(matches) != 1:
            raise SealedRunError(f"unseal needs exactly one sealed {kind}; the ledger has {len(matches)}")
        chosen[kind] = matches[0]
    mismatched = [f for f in UNSEAL_MATCH_FIELDS if chosen["run1"].get(f) != chosen["run2"].get(f)]
    if mismatched:
        raise SealedRunError(f"run1 and run2 differ in {mismatched}; refusing to unseal")
    payloads = {}
    for kind, entry in chosen.items():
        path = root / "sealed_results" / f"{kind}.json"
        data = path.read_bytes()
        if _sha256_bytes(data) != entry["sealed_results_sha256"]:
            raise SealedRunError(f"{path.name} does not match its ledger hash")
        payloads[kind] = json.loads(data.decode("utf-8"))
    from oci.evaluation import sealed_report

    same_identity = sorted(
        set(chosen["run1"]["method_identity_sha256"].items())
        & set(chosen["run2"]["method_identity_sha256"].items())
    )
    determinism = {
        name: chosen["run1"]["method_digests"].get(name) == chosen["run2"]["method_digests"].get(name)
        for name, _ in same_identity
    }
    report_md, report = sealed_report.unsealed_report(payloads, determinism=determinism, n_boot=n_boot)
    out_dir = root / "unsealed"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(report_md + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=1, sort_keys=True, default=_json_default), encoding="utf-8"
    )
    append_ledger(
        ledger,
        {
            "event": "unseal",
            "tier": "test",
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run1_results_sha256": chosen["run1"]["sealed_results_sha256"],
            "run2_results_sha256": chosen["run2"]["sealed_results_sha256"],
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
        p.add_argument("--run-kind", required=True, help="run1/run2 for the test tier; a label otherwise")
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
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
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
        unseal(root, Path(args.ledger), SealedLog(sealed=False), n_boot=args.n_boot)
        return 0
    paths = resolve_paths(args.tier, args.run_kind, input_root=args.input_root,
                          sealed_root=args.sealed_root, out=args.out)
    log = SealedLog(sealed=paths.sealed)
    spec, methods_sha = load_methods_file(args.methods)
    reader = HeldoutInputReader(paths.input_root, TIER_ARMS[args.tier], allow_sealed=paths.sealed)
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
