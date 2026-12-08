"""Oracle-covariate ceiling for the sealed evaluator.

The ceiling runs the same methods on each cohort's true patient
characteristics, the ``oracle/world.parquet`` table that ``heldout_bench``
writes beside each corpus's oracle, instead of the notes and streams. Comparing
it with the ordinary run of the same methods shows how much accuracy is lost
between the records and the features (text representation and extraction),
and how much remains with perfect features (the estimator itself).

Reading true covariates before predicting breaks the input/oracle separation on
purpose, so the ceiling has its own command (``python -m oci.evaluation.sealed
ceiling``), reader (:class:`OracleCovariateReader`), and output directory. The
featurizer and method factories here refuse ordinary cohort inputs, so they
cannot run inside ``predict`` or ``run``. On the test tier the command runs only
after ``unseal``.

Covariates are every column of the world table except identifiers
(``patient_id``, ``patient_index``, ``is_query``), documentation flags
(``doc_*``), and latent variables (``latent_*``, which no record states). That
leaves demographics, labs, comorbidities, frailty deficits, the context's
disease features, derived indices (creatinine clearance, frailty index, bands),
and for longitudinal corpora the stream summaries the mechanisms use. In the
secondary latent-frailty cells the ceiling therefore targets the identified
effect. Categorical columns are one-hot encoded over the levels seen in the
context rows; a column missing for any row gets a missingness indicator and
the context median; columns constant over the context rows are dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oci.evaluation.cate_metrics import CohortPrediction, paired_difference
from oci.evaluation.heldout_data import CohortInputs, CohortSpec, HeldoutDataError, HeldoutInputReader
from oci.evaluation.tiers import assert_not_test_tier

WORLD_FILE = "world.parquet"
CEILING_RUN_KIND = "oracle_covariate_ceiling"
ID_COLUMNS = ("patient_id", "patient_index", "is_query")
EXCLUDED_PREFIXES = ("doc_", "latent_", "true_", "oracle_", "ground_truth")
#: Metrics compared for each arm overall; subgroups compare the first two.
COMPARISON_METRICS = ("cate_rmse", "het_skill", "ate_abs", "centered_rmse", "spearman")
PRIMARY_ESTIMAND = "true_ite"


@dataclass(frozen=True)
class CeilingInputs(CohortInputs):
    """Cohort inputs plus the true covariates of its context and query rows (same order)."""

    covariates: pd.DataFrame | None = None


class OracleCovariateReader(HeldoutInputReader):
    """The input reader of the ceiling command: inputs plus each corpus's true covariates."""

    def __init__(self, root: str | Path, arms: Sequence[str], *, oracle_root: str | Path,
                 allow_sealed: bool = False) -> None:
        super().__init__(root, arms, allow_sealed=allow_sealed)
        self.oracle_root = Path(oracle_root)
        self.covariate_hashes: dict[str, str] = {}
        self._covariates: dict[str, pd.DataFrame] = {}

    def worker_args(self) -> tuple[str, dict[str, Any]]:
        return (
            "oci.evaluation.sealed_ceiling:OracleCovariateReader",
            {"root": str(self.root), "arms": list(self.arms), "oracle_root": str(self.oracle_root),
             "allow_sealed": self.allow_sealed},
        )

    def covariates(self, arm: str, generator: str, corpus: str) -> pd.DataFrame:
        key = f"{arm}/{generator}/{corpus}"
        if key not in self._covariates:
            if self.frozen:
                raise RuntimeError("input reads are closed: oracle data may already be loaded")
            path = self.oracle_root / arm / generator / corpus / "oracle" / WORLD_FILE
            assert_not_test_tier(path, allow_sealed=self.allow_sealed)
            if not path.is_file():
                raise HeldoutDataError(f"missing true-covariate table {path}")
            data = path.read_bytes()
            self.covariate_hashes[f"{key}/oracle/{WORLD_FILE}"] = hashlib.sha256(data).hexdigest()
            frame = pd.read_parquet(io.BytesIO(data))
            if "patient_id" not in frame.columns:
                raise HeldoutDataError(f"{path} has no patient_id column")
            frame = frame.assign(patient_id=frame["patient_id"].astype(str))
            if frame["patient_id"].duplicated().any():
                raise HeldoutDataError(f"{path} repeats patient IDs")
            self._covariates[key] = frame.set_index("patient_id", drop=False)
        return self._covariates[key]

    def hash_all_covariates(self) -> dict[str, str]:
        """Read (and hash) every corpus's true-covariate table; returns the hashes."""

        for arm, generator, corpus in self.corpora():
            self.covariates(arm, generator, corpus)
        return dict(self.covariate_hashes)

    def inputs(self, spec: CohortSpec) -> CeilingInputs:
        base = super().inputs(spec)
        world = self.covariates(spec.arm, spec.generator, spec.corpus)
        rows = list(spec.context_ids) + list(spec.query_ids)
        absent = [p for p in rows if p not in world.index]
        if absent:
            raise HeldoutDataError(f"{spec.cohort_id}: {len(absent)} rows have no true covariates")
        return CeilingInputs(spec=base.spec, patients=base.patients, t_ctx=base.t_ctx, y_ctx=base.y_ctx,
                             question=base.question, covariates=world.loc[rows].reset_index(drop=True))


# ---------------------------------------------------------------------------
# Features


def covariate_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns
            if c not in ID_COLUMNS and not str(c).lower().startswith(EXCLUDED_PREFIXES)]


def covariate_matrix(frame: pd.DataFrame, n_ctx: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(X_ctx, X_q, names)`` from a world table whose first ``n_ctx`` rows are the context."""

    blocks: list[np.ndarray] = []
    names: list[str] = []
    for name in covariate_columns(frame):
        column = frame[name]
        if pd.api.types.is_bool_dtype(column) or pd.api.types.is_numeric_dtype(column):
            values = column.to_numpy(dtype=np.float64, na_value=np.nan)
            missing = ~np.isfinite(values)
            if missing.any():
                seen = values[:n_ctx][~missing[:n_ctx]]
                fill = float(np.median(seen)) if seen.size else 0.0
                blocks += [np.where(missing, fill, values), missing.astype(np.float64)]
                names += [name, f"{name}:missing"]
            else:
                blocks.append(values)
                names.append(name)
        else:
            text = column.astype("string")
            for level in sorted(set(text.iloc[:n_ctx].dropna())):
                blocks.append((text == level).fillna(False).to_numpy(dtype=np.float64))
                names.append(f"{name}={level}")
    if not blocks:
        raise HeldoutDataError("the true-covariate table has no usable columns")
    X = np.column_stack(blocks)
    ctx = X[:n_ctx]
    keep = ctx.max(axis=0) > ctx.min(axis=0)
    if not keep.any():
        raise HeldoutDataError("every true covariate is constant over the context rows")
    X = X[:, keep]
    return X[:n_ctx], X[n_ctx:], [n for n, k in zip(names, keep) if k]


def _covariates_of(inputs: CohortInputs) -> pd.DataFrame:
    frame = getattr(inputs, "covariates", None)
    if frame is None:
        raise HeldoutDataError(
            "oracle-covariate methods need the ceiling command's inputs "
            "(python -m oci.evaluation.sealed ceiling)"
        )
    return frame


class OracleCovariateFeaturizer:
    """True covariates as the context and query matrices (ceiling command only)."""

    def identity(self) -> dict[str, Any]:
        return {"kind": "oracle_covariates_v1", "excluded_columns": list(ID_COLUMNS),
                "excluded_prefixes": list(EXCLUDED_PREFIXES)}

    def featurize(self, inputs: CohortInputs):
        X_ctx, X_q, _ = covariate_matrix(_covariates_of(inputs), inputs.n_ctx)
        return X_ctx, X_q, None, None


def oracle_covariates() -> OracleCovariateFeaturizer:
    return OracleCovariateFeaturizer()


# ---------------------------------------------------------------------------
# Methods


class OracleTabularPFNMethod:
    """``SparseTabularCausalPFN`` zero-shot on the true covariates."""

    def __init__(self, name: str, run_dir: str, *, checkpoint: str = "final", crossfit_folds: int = 5,
                 device: str | None = None, deterministic: bool = True):
        from oci.evaluation.pfn_inference import tabular_pfn_predictor
        from oci.evaluation.sealed_fm_methods import (
            _device,
            enable_determinism,
            load_tabular_pfn,
            repo_relative,
            sha256_file,
        )
        from oci.tabular_pfn.model import checkpoint_format_version

        self.name = name
        self.featurizer = OracleCovariateFeaturizer()
        determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.crossfit_folds = int(crossfit_folds)
        self.model, saved, path = load_tabular_pfn(run_dir, checkpoint, self.device)
        self._identity = {
            "kind": "tabular_pfn",
            "inputs": "oracle_covariates",
            "featurizer": self.featurizer.identity(),
            "format_version": checkpoint_format_version(self.model.cfg),
            "checkpoint": repo_relative(path),
            "checkpoint_sha256": sha256_file(path),
            "checkpoint_step": int(saved["step"]),
            "model_config": saved["model"],
            "crossfit_folds": self.crossfit_folds,
            "device_type": "cuda" if str(self.device).startswith("cuda") else "cpu",
            **determinism,
        }
        self.predictor = tabular_pfn_predictor(self.model, self.device)

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    def predict(self, inputs: CohortInputs) -> list[CohortPrediction]:
        from oci.evaluation.sealed_fm_methods import _prediction

        X_ctx, X_q, _, _ = self.featurizer.featurize(inputs)
        return [_prediction(self.predictor, X_ctx.astype(np.float32), X_q.astype(np.float32),
                            inputs, self.name, self.crossfit_folds)]


class OracleOptionBHeadMethod:
    """A Stage-3 model's tabular head (no text, no learned columns) on the true covariates."""

    def __init__(self, name: str, run_dir: str, *, checkpoint: str = "best", crossfit_folds: int = 5,
                 device: str | None = None, deterministic: bool = True):
        from oci.evaluation.sealed_fm_methods import (
            _device,
            _resolve,
            enable_determinism,
            option_b_predictor,
            repo_relative,
            sha256_file,
        )
        from oci.longitudinal.option_b import load_option_b_run
        from oci.tabular_pfn.model import checkpoint_format_version

        if checkpoint not in ("final", "best"):
            raise ValueError("checkpoint must be 'final' (checkpoint.pt) or 'best' (best_checkpoint.pt)")
        self.name = name
        self.featurizer = OracleCovariateFeaturizer()
        determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.crossfit_folds = int(crossfit_folds)
        run = _resolve(run_dir)
        path = run / ("best_checkpoint.pt" if checkpoint == "best" else "checkpoint.pt")
        if not path.is_file():
            raise FileNotFoundError(path)
        self.model, saved = load_option_b_run(run, self.device, prefer_best=checkpoint == "best")
        self._identity = {
            "kind": "option_b_tabular_head",
            "inputs": "oracle_covariates",
            "featurizer": self.featurizer.identity(),
            "format_version": checkpoint_format_version(self.model.tabular_head.cfg),
            "checkpoint": repo_relative(path),
            "checkpoint_sha256": sha256_file(path),
            "checkpoint_step": int(saved.get("step", -1)),
            "checkpoint_format_version": saved.get("format_version"),
            "crossfit_folds": self.crossfit_folds,
            "device_type": "cuda" if str(self.device).startswith("cuda") else "cpu",
            **determinism,
        }
        self.predictor = option_b_predictor(self.model, None)

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    def predict(self, inputs: CohortInputs) -> list[CohortPrediction]:
        from oci.evaluation.sealed_fm_methods import _prediction

        X_ctx, X_q, _, _ = self.featurizer.featurize(inputs)
        return [_prediction(self.predictor, X_ctx.astype(np.float32), X_q.astype(np.float32),
                            inputs, self.name, self.crossfit_folds)]


def tabular_pfn(*, name: str, **kwargs) -> OracleTabularPFNMethod:
    return OracleTabularPFNMethod(name, **kwargs)


def option_b_head(*, name: str, **kwargs) -> OracleOptionBHeadMethod:
    return OracleOptionBHeadMethod(name, **kwargs)


# ---------------------------------------------------------------------------
# Comparison with the ordinary (notes and streams) run


def method_pairs(ceiling: Mapping[str, Any], notes: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(ceiling label, notes label)`` for every method scored in both runs.

    A ceiling entry's ``compare_to`` names its counterpart in the ordinary run
    (default: the same name); baseline suites pair by baseline name.
    """

    mapping = {str(e["name"]): str(e.get("compare_to", e["name"]))
               for e in ceiling.get("methods_spec", {}).get("methods", []) if e.get("kind") != "baselines"}
    in_notes = {r["method"] for r in notes["records"]}
    labels = sorted({r["method"] for r in ceiling["records"]})
    return [(label, mapping.get(label, label)) for label in labels
            if not label.startswith("reference:") and mapping.get(label, label) in in_notes]


def _groups(records: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        arm, gen, n = record.get("arm"), record.get("generator"), record.get("n_ctx")
        for key in (f"{arm}", f"{arm}/n{n}", f"{arm}/{gen}", f"{arm}/{gen}/n{n}"):
            out.setdefault(key, []).append(record)
    return out


def _group_order(key: str) -> tuple[Any, ...]:
    """Arm overall, then by context size, then by generator, then generator by size."""

    parts = key.split("/")

    def size(part: str) -> int | None:
        return int(part[1:]) if part.startswith("n") and part[1:].isdigit() else None

    if len(parts) == 1:
        return (parts[0], 0, "", -1)
    if len(parts) == 2:
        n = size(parts[1])
        return (parts[0], 1, "", n) if n is not None else (parts[0], 2, parts[1], -1)
    return (parts[0], 2, parts[1], size(parts[2]) or 0)


def compare_runs(ceiling: Mapping[str, Any], notes: Mapping[str, Any], *,
                 n_boot: int = 2000) -> tuple[str, dict[str, Any]]:
    """Per-cohort paired differences, true covariates minus notes, for every shared method.

    Only the primary estimand (``true_ite``) is compared. Returns the markdown
    report and its JSON form.
    """

    pairs = method_pairs(ceiling, notes)
    rows: list[dict[str, Any]] = []
    for prefix, payload in (("covariates", ceiling), ("notes", notes)):
        for record in payload["records"]:
            if record.get("estimand", PRIMARY_ESTIMAND) == PRIMARY_ESTIMAND:
                rows.append({**record, "method": f"{prefix}:{record['method']}"})
    groups = _groups(rows)
    result: dict[str, Any] = {"pairs": [list(p) for p in pairs], "groups": {}}
    lines = ["# Oracle-covariate ceiling versus notes and streams", "",
             f"Ceiling run: `{ceiling.get('run_kind')}` ({ceiling.get('tier')}); notes run: "
             f"`{notes.get('run_kind')}` ({notes.get('tier')}). Differences are per cohort, "
             "true covariates minus notes, with two-stage cluster-bootstrap 95% intervals. "
             "Lower CATE RMSE, ATE error, and centered RMSE are better; higher heterogeneity "
             "skill and Spearman are better.", ""]
    for key in sorted(groups, key=_group_order):
        records = groups[key]
        table: dict[str, Any] = {}
        lines += [f"## {key}", "",
                  "| Method (ceiling / notes) | Metric | Cohorts | Notes | Covariates | Difference [95% CI] |",
                  "|---|---|---:|---:|---:|---|"]
        metrics = COMPARISON_METRICS if "/" not in key else COMPARISON_METRICS[:2]
        for c_label, n_label in pairs:
            for metric in metrics:
                diff = paired_difference(records, f"covariates:{c_label}", f"notes:{n_label}", metric,
                                         n_boot=n_boot)
                if not diff.get("cohorts"):
                    continue
                shared = {r["cohort_id"] for r in records if r["method"] == f"covariates:{c_label}"
                          and r.get(metric) is not None} & \
                         {r["cohort_id"] for r in records if r["method"] == f"notes:{n_label}"
                          and r.get(metric) is not None}

                def mean_of(label: str) -> float:
                    vals = [float(r[metric]) for r in records if r["method"] == label and r["cohort_id"] in shared]
                    return float(np.mean(vals))

                entry = {**diff, "notes_mean": mean_of(f"notes:{n_label}"),
                         "covariates_mean": mean_of(f"covariates:{c_label}")}
                table[f"{c_label}|{n_label}|{metric}"] = entry
                name = c_label if c_label == n_label else f"{c_label} / {n_label}"
                ci = (f"{entry['mean']:+.4f} [{entry['ci_low']:+.4f}, {entry['ci_high']:+.4f}]"
                      if entry.get("ci_low") is not None else f"{entry['mean']:+.4f}")
                lines.append(f"| {name} | {metric} | {entry['cohorts']} | {entry['notes_mean']:.4f} | "
                             f"{entry['covariates_mean']:.4f} | {ci} |")
        lines.append("")
        result["groups"][key] = table
    return "\n".join(lines).rstrip(), result
