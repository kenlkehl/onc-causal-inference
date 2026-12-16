"""Oracle-covariate ceilings for the sealed evaluator.

A ceiling runs the same methods on each cohort's true patient characteristics,
the ``oracle/world.parquet`` table that ``heldout_bench`` writes beside each
corpus's oracle, instead of the notes and structured modalities. Comparing it with the
ordinary run of the same methods shows how much accuracy is lost between the
records and the features (text representation and extraction), and how much
remains with perfect features (the estimator itself).

Two ceilings, each with its own methods file (``covariates`` at the top level)
and run kind:

``documented`` (``documented_covariate_ceiling``)
    What a perfect reader of the record would extract: the raw values the
    notes state (demographics, labs, ECOG, comorbidities, frailty deficits,
    SES/access barriers, medication count, neuropathy grade, and disease
    features), with undocumented MNAR values set missing, and the six note-contact
    counts (``NOTE_CONTACT_COLUMNS``: telephone, triage, portal, nursing, and
    social-work notes, which the note types and headers state and the generic
    note cadence does not separate). Derived indices and mechanism-specific
    modality summaries are dropped; cohorts with notes add the 26-d note timeline
    and cadence, and cohorts with structured modalities the generic
    ``patient_summary_vector`` + ``patient_presence_vector`` computed directly from
    the cohort's observed modalities (so ``pros_only`` sees strictly the PRO
    modality and ``longitudinal_no_pros`` sees no PROs).

``engineered`` (``engineered_covariate_ceiling``)
    Every column of the world table except identifiers, documentation flags,
    and latent variables (restricted to PRO-only columns on ``pros_only`` and
    excluding PRO columns on ``longitudinal_no_pros``): the estimator's ceiling
    with the mechanism's own features.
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

from oci.evaluation.cate_metrics import DEFAULT_N_BOOT, CohortPrediction, paired_difference
from oci.evaluation.heldout_data import CohortInputs, CohortSpec, HeldoutDataError, HeldoutInputReader
from oci.evaluation.sealed_report import PRIMARY_CELL, _label_order, context_size_label
from oci.evaluation.tiers import assert_not_test_tier

WORLD_FILE = "world.parquet"
#: Run kind (and output directory name) of each ceiling.
CEILING_RUN_KINDS = {"engineered": "engineered_covariate_ceiling",
                     "documented": "documented_covariate_ceiling"}
DEFAULT_COVARIATES = "engineered"
ID_COLUMNS = ("patient_id", "patient_index", "is_query")
EXCLUDED_PREFIXES = ("doc_", "latent_", "true_", "oracle_", "ground_truth")
#: World columns that the mechanisms derive from documented values and no note
#: states: ``heldout_bench.world.add_derived``'s columns and ``polypharmacy``.
DERIVED_COLUMNS = (
    "crcl",
    "frailty_count",
    "frailty_index",
    "ses_barrier_score",
    "calvert_term",
    "bilirubin_band",
    "platelet_band",
    "ecog_band",
    "log_ldh_ratio",
    "polypharmacy",
)
#: Note-contact counts every record with notes documents (``heldout_bench.modalities.CONTACT_FEATURES``):
#: the note types and headers state them, and the generic note cadence counts all notes together, so the
#: documented ceiling keeps them.
NOTE_CONTACT_COLUMNS = (
    "phone_contact_count_180",
    "triage_call_count_90",
    "portal_message_count_180",
    "nursing_contact_count_180",
    "social_work_note_count_180",
    "days_since_triage_call",
)
#: Mechanism-specific modality and presence summaries dropped from the documented ceiling (the generic
#: note-cadence and modality summaries replace them).
MECHANISM_MODALITY_SUMMARIES = (
    "crcl_slope_180",
    "ed_visits_90",
    "pro_fatigue",
    "weight_change_180",
    "ldh_jump_60",
    "platelet_nadir_180",
    "anc_cv_180",
    "days_since_discharge",
    "lab_burst_14d",
    "lab_cadence_ratio",
    "pro_dropoff_60d",
    "pro_completion_rate",
    "has_pro_modality",
    "cross_modal_burst_7d",
    "note_burst_14d",
    "note_count_180",
    "pro_pain_mean",
    "pro_dyspnea_mean",
    "pro_appetite_mean",
    "pro_fatigue_slope",
    "pro_burst_14d",
    "pro_count_180",
    "pro_recency_days",
)
#: World columns observable strictly from the PRO modality (used by ``pros_only`` engineered ceiling).
PRO_ONLY_WORLD_COLUMNS = (
    "pro_fatigue",
    "pro_pain_mean",
    "pro_dyspnea_mean",
    "pro_appetite_mean",
    "pro_fatigue_slope",
    "pro_dropoff_60d",
    "pro_burst_14d",
    "has_pro_modality",
    "pro_count_180",
    "pro_recency_days",
)
#: PRO-dependent world columns excluded on ``longitudinal_no_pros`` engineered ceiling.
PRO_DEPENDENT_COLUMNS = frozenset((*PRO_ONLY_WORLD_COLUMNS, "pro_completion_rate"))


def ceiling_run_kind(covariates: str) -> str:
    if covariates not in CEILING_RUN_KINDS:
        raise ValueError(f"covariates must be one of {sorted(CEILING_RUN_KINDS)}, got {covariates!r}")
    return CEILING_RUN_KINDS[covariates]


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
        return CeilingInputs(
            spec=base.spec,
            patients=base.patients,
            t_ctx=base.t_ctx,
            y_ctx=base.y_ctx,
            question=base.question,
            outcome_type=base.outcome_type,
            event_ctx=base.event_ctx,
            tabular_cols=base.tabular_cols,
            role_hint_spec=base.role_hint_spec,
            covariates=world.loc[rows].reset_index(drop=True),
        )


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


def documented_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The raw documented covariates of a world table (undocumented values missing)."""

    dropped = set(DERIVED_COLUMNS) | set(MECHANISM_MODALITY_SUMMARIES)
    columns = [c for c in covariate_columns(frame) if c not in dropped]
    out = frame[columns].copy()
    for name in columns:
        flag = f"doc_{name}"
        if flag in frame.columns:
            out[name] = out[name].astype("float64").where(frame[flag].astype(bool).to_numpy(), np.nan)
    return out.reset_index(drop=True)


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

    def __init__(self, covariates: str = DEFAULT_COVARIATES) -> None:
        ceiling_run_kind(covariates)
        self.covariates = covariates

    def identity(self) -> dict[str, Any]:
        if self.covariates == "engineered":
            return {"kind": "oracle_covariates_v2", "excluded_columns": list(ID_COLUMNS),
                    "excluded_prefixes": list(EXCLUDED_PREFIXES)}
        return {"kind": "documented_covariates_v3", "excluded_columns": list(ID_COLUMNS),
                "excluded_prefixes": list(EXCLUDED_PREFIXES), "derived_columns": list(DERIVED_COLUMNS),
                "mechanism_modality_summaries": list(MECHANISM_MODALITY_SUMMARIES),
                "note_contact_columns": list(NOTE_CONTACT_COLUMNS),
                "undocumented": "missing",
                "modality_summary": "patient_summary_vector+patient_presence_vector+note_cadence"}

    def frame(self, inputs: CohortInputs) -> pd.DataFrame:
        world = _covariates_of(inputs)
        gen = inputs.spec.generator
        if self.covariates == "engineered":
            if gen == "pros_only":
                cols = [c for c in PRO_ONLY_WORLD_COLUMNS if c in world.columns]
                return world[cols].reset_index(drop=True)
            if gen == "longitudinal_no_pros":
                cols = [c for c in world.columns if c not in PRO_DEPENDENT_COLUMNS]
                return world[cols].reset_index(drop=True)
            return world

        from oci.evaluation.sealed_featurizers import (
            modality_presence_matrix,
            modality_summary_matrix,
            patient_notes,
        )
        from oci.longitudinal.mmai_v23 import extract_note_timeline_and_cadence_features

        notes = patient_notes(inputs.patients)
        parts: list[pd.DataFrame] = []
        if gen != "pros_only":
            parts.append(documented_frame(world))
            note_meta = np.asarray(
                [extract_note_timeline_and_cadence_features(n) for n in notes], dtype=np.float64
            )
            parts.append(pd.DataFrame(note_meta, columns=[f"note_meta_{i}" for i in range(note_meta.shape[1])]))
        summary = modality_summary_matrix(inputs.patients, notes, n_ctx=inputs.n_ctx)
        if summary is not None:
            parts.append(pd.DataFrame(summary, columns=[f"modality_summary_{i}" for i in range(summary.shape[1])]))
        presence = modality_presence_matrix(inputs.patients, notes, n_ctx=inputs.n_ctx)
        if presence is not None:
            parts.append(pd.DataFrame(presence, columns=[f"modality_presence_{i}" for i in range(presence.shape[1])]))
        if not parts:
            return documented_frame(world)
        return pd.concat(parts, axis=1)

    def featurize(self, inputs: CohortInputs):
        X_ctx, X_q, _ = covariate_matrix(self.frame(inputs), inputs.n_ctx)
        return X_ctx, X_q, None, None


def oracle_covariates(covariates: str = DEFAULT_COVARIATES) -> OracleCovariateFeaturizer:
    return OracleCovariateFeaturizer(covariates)


# ---------------------------------------------------------------------------
# Methods


class OracleTabularPFNMethod:
    """``SparseTabularCausalPFN`` zero-shot on the true covariates."""

    def __init__(self, name: str, run_dir: str, *, checkpoint: str = "final", crossfit_folds: int = 5,
                 device: str | None = None, deterministic: bool = True, covariates: str = DEFAULT_COVARIATES):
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
        self.featurizer = OracleCovariateFeaturizer(covariates)
        determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.crossfit_folds = int(crossfit_folds)
        self.model, saved, path = load_tabular_pfn(run_dir, checkpoint, self.device)
        self._identity = {
            "kind": "sparse_tabular_causal_pfn",
            "inputs": "oracle_covariates" if covariates == "engineered" else "documented_covariates",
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
        from oci.evaluation.pfn_inference import tabular_pfn_predictor
        from oci.evaluation.sealed_fm_methods import _prediction, _resolve_inputs_role_hints

        X_ctx, X_q, names = covariate_matrix(self.featurizer.frame(inputs), inputs.n_ctx)
        sources = [n.split("=", 1)[0].removesuffix(":missing") for n in names]
        hints = _resolve_inputs_role_hints(inputs, names, sources)
        predictor = (
            tabular_pfn_predictor(
                self.model, self.device, outcome_type=inputs.outcome_type, role_hints=hints
            )
            if (inputs.outcome_type != "binary" or hints is not None)
            else self.predictor
        )
        return [_prediction(predictor, X_ctx.astype(np.float32), X_q.astype(np.float32),
                            inputs, self.name, self.crossfit_folds)]


class OracleMultimodalPFNHeadMethod:
    """``MultimodalTabularPFN``'s tabular head (no text, no learned columns) on the true covariates."""

    def __init__(self, name: str, run_dir: str, *, checkpoint: str = "final", crossfit_folds: int = 5,
                 device: str | None = None, deterministic: bool = True, covariates: str = DEFAULT_COVARIATES):
        from oci.evaluation.sealed_fm_methods import (
            _device,
            _resolve,
            enable_determinism,
            multimodal_pfn_predictor,
            repo_relative,
            sha256_file,
        )
        from oci.longitudinal.multimodal_pfn import load_multimodal_pfn_run
        from oci.tabular_pfn.model import checkpoint_format_version

        if checkpoint not in ("final", "best"):
            raise ValueError("checkpoint must be 'final' (checkpoint.pt) or 'best' (best_checkpoint.pt)")
        self.name = name
        self.featurizer = OracleCovariateFeaturizer(covariates)
        determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.crossfit_folds = int(crossfit_folds)
        run = _resolve(run_dir)
        path = run / ("best_checkpoint.pt" if checkpoint == "best" else "checkpoint.pt")
        if not path.is_file():
            raise FileNotFoundError(path)
        self.model, saved = load_multimodal_pfn_run(run, self.device, prefer_best=checkpoint == "best")
        self._identity = {
            "kind": "multimodal_pfn_tabular_head",
            "inputs": "oracle_covariates" if covariates == "engineered" else "documented_covariates",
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
        self.predictor = multimodal_pfn_predictor(self.model, None)

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    def predict(self, inputs: CohortInputs) -> list[CohortPrediction]:
        from oci.evaluation.sealed_fm_methods import (
            _prediction,
            _resolve_inputs_role_hints,
            multimodal_pfn_predictor,
        )

        X_ctx, X_q, names = covariate_matrix(self.featurizer.frame(inputs), inputs.n_ctx)
        sources = [n.split("=", 1)[0].removesuffix(":missing") for n in names]
        hints = _resolve_inputs_role_hints(inputs, names, sources)
        predictor = (
            multimodal_pfn_predictor(
                self.model, None, outcome_type=inputs.outcome_type, role_hints=hints
            )
            if (inputs.outcome_type != "binary" or hints is not None)
            else self.predictor
        )
        return [_prediction(predictor, X_ctx.astype(np.float32), X_q.astype(np.float32),
                            inputs, self.name, self.crossfit_folds)]


def methods_covariates(spec: Mapping[str, Any]) -> str:
    """A ceiling methods file's ``covariates``; every entry must use the same ones."""

    covariates = str(spec.get("covariates", DEFAULT_COVARIATES))
    ceiling_run_kind(covariates)
    for entry in spec.get("methods", []):
        kwargs = entry.get("featurizer", {}).get("kwargs", {}) if entry.get("kind") == "baselines" \
            else entry.get("kwargs", {})
        if str(kwargs.get("covariates", DEFAULT_COVARIATES)) != covariates:
            raise ValueError(f"method {entry.get('name')!r} does not use the file's {covariates} covariates")
    return covariates


def sparse_tabular_causal_pfn(*, name: str, **kwargs) -> OracleTabularPFNMethod:
    return OracleTabularPFNMethod(name, **kwargs)


def multimodal_pfn_head(*, name: str, **kwargs) -> OracleMultimodalPFNHeadMethod:
    return OracleMultimodalPFNHeadMethod(name, **kwargs)


# ---------------------------------------------------------------------------
# Comparison with the ordinary (notes and structured modalities) run


def method_pairs(ceiling: Mapping[str, Any], notes: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(ceiling label, notes label)`` for every method scored in both runs."""

    mapping = {str(e["name"]): str(e.get("compare_to", e["name"]))
               for e in ceiling.get("methods_spec", {}).get("methods", []) if e.get("kind") != "baselines"}
    in_notes = {r["method"] for r in notes["records"]}
    labels = sorted({r["method"] for r in ceiling["records"]})
    return [(label, mapping.get(label, label)) for label in labels
            if not label.startswith("reference:") and mapping.get(label, label) in in_notes]


def _groups(records: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    """Primary cells per arm, context-size bucket (``sealed_report.context_size_label``), generator,
    and generator by bucket; each secondary cell per arm."""

    out: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        arm, gen, n = record.get("arm"), record.get("generator"), context_size_label(record.get("n_ctx"))
        cell = record.get("dgp_cell") or PRIMARY_CELL
        keys = ((f"{arm}", f"{arm}/{n}", f"{arm}/{gen}", f"{arm}/{gen}/{n}")
                if cell == PRIMARY_CELL else (f"{arm}:{cell}",))
        for key in keys:
            out.setdefault(key, []).append(record)
    return out


def _group_order(key: str) -> tuple[Any, ...]:
    """Arm overall, then by context size, then by generator, then generator by size; secondary cells last."""

    if ":" in key:
        arm, cell = key.split(":", 1)
        return (arm, 3, cell, -1)
    parts = key.split("/")

    def size(part: str) -> float | None:
        order = _label_order(part) if part.startswith("n") else -1.0
        return order if order >= 0 else None

    if len(parts) == 1:
        return (parts[0], 0, "", -1)
    if len(parts) == 2:
        n = size(parts[1])
        return (parts[0], 1, "", n) if n is not None else (parts[0], 2, parts[1], -1)
    return (parts[0], 2, parts[1], size(parts[2]) or 0)


def compare_runs(ceiling: Mapping[str, Any], notes: Mapping[str, Any], *,
                 n_boot: int = DEFAULT_N_BOOT) -> tuple[str, dict[str, Any]]:
    """Per-cohort paired differences, true covariates minus notes, for every shared method."""

    pairs = method_pairs(ceiling, notes)
    rows: list[dict[str, Any]] = []
    for prefix, payload in (("covariates", ceiling), ("notes", notes)):
        for record in payload["records"]:
            if record.get("estimand", PRIMARY_ESTIMAND) == PRIMARY_ESTIMAND:
                rows.append({**record, "method": f"{prefix}:{record['method']}"})
    groups = _groups(rows)
    result: dict[str, Any] = {"pairs": [list(p) for p in pairs], "groups": {}}
    title = {"engineered_covariate_ceiling": "Engineered-covariate ceiling",
             "documented_covariate_ceiling": "Documented-covariate ceiling"}.get(
        str(ceiling.get("run_kind")), "Oracle-covariate ceiling")
    lines = [f"# {title} versus notes and structured modalities", "",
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
        metrics = COMPARISON_METRICS if "/" not in key and ":" not in key else COMPARISON_METRICS[:2]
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
