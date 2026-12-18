"""Run a trained multimodal PFN on labeled context and unlabeled query Parquet files."""

from __future__ import annotations

import os
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from oci.evaluation.heldout_data import CohortInputs, CohortSpec
from oci.evaluation.sealed_fm_methods import MODALITIES, MultimodalTabularPFNMethod
from oci.tabular_pfn.intervals import BootstrapCI, append_intervals, arm_support, paired_intervals, patient_id_key
from oci.tabular_pfn.outcomes import (
    ORACLE_COLUMN_PREFIXES,
    format_prediction_columns,
    merge_role_hint_specs,
    normalize_outcome_type,
    reserved_feature_columns,
    validate_context_outcome,
)


def _normalize_col_list(cols: Sequence[str] | None) -> list[str]:
    if not cols:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in (cols,) if isinstance(cols, str) else cols:
        for part in str(raw).split(","):
            name = part.strip()
            if not name or name in seen:
                continue
            if name.lower().startswith(ORACLE_COLUMN_PREFIXES):
                raise ValueError(f"Oracle-prefixed column {name!r} cannot be used as a feature")
            seen.add(name)
            out.append(name)
    return out


def _read_inputs(
    context,
    queries,
    notes_only,
    *,
    outcome_type: str = "binary",
    treatment_col: str = "treatment_indicator",
    outcome_col: str = "outcome_indicator",
    time_col: str | None = None,
    horizon_days: float | None = None,
    event_col: str | None = None,
    tabular_cols: Sequence[str] | None = None,
    confounder_cols: Sequence[str] | None = None,
    modifier_cols: Sequence[str] | None = None,
    features_json: str | Path | None = None,
):
    """Project pretreatment modalities plus optional pre-structured tabular columns.

    Labels (treatment, outcome, and survival event indicator) are read only from context.
    """
    otype = normalize_outcome_type(outcome_type)
    if otype not in ("survival", "rmst") and (time_col is not None or event_col is not None):
        raise ValueError("--time-col and --event-col require a survival or RMST outcome")
    if otype in ("survival", "rmst"):
        y_col = time_col or (outcome_col if outcome_col != "outcome_indicator" else "event_time")
        ev_col: str | None = event_col or "event_indicator"
        if len({treatment_col, y_col, ev_col}) != 3:
            raise ValueError("Treatment, follow-up time and event columns must be distinct")
        ctx_labels = (treatment_col, y_col, ev_col)
    else:
        y_col = outcome_col
        ev_col = None
        ctx_labels = (treatment_col, y_col)

    hint_spec = merge_role_hint_specs(
        confounder_cols=confounder_cols,
        modifier_cols=modifier_cols,
        features_json=features_json,
    )
    requested_tab = _normalize_col_list(tabular_cols)
    reserved = reserved_feature_columns("patient_id", treatment_col, outcome_col, time_col, event_col)
    bad_reserved = [c for c in (*requested_tab, *hint_spec.all_cols) if c in reserved]
    if bad_reserved:
        raise ValueError(f"Tabular feature columns cannot include ID/label columns: {', '.join(bad_reserved)}")
    # Modality list columns are already handled through the multimodal pipeline.
    requested_tab = [c for c in requested_tab if c not in MODALITIES]

    ctx_ds = ds.dataset(context, format="parquet")
    q_ds = ds.dataset(queries, format="parquet")
    ctx_names = set(ctx_ds.schema.names)
    q_names = set(q_ds.schema.names)

    # Auto-include any hinted Parquet column that is not a modality/ID/label column.
    tab_cols = list(requested_tab)
    if not hint_spec.is_empty:
        for c in hint_spec.all_cols:
            if c in MODALITIES:
                raise ValueError(f"Role hints require a scalar baseline column, got modality {c!r}")
            if c in tab_cols:
                continue
            tab_cols.append(c)

    if tab_cols:
        missing_ctx = [c for c in tab_cols if c not in ctx_names]
        missing_q = [c for c in tab_cols if c not in q_names]
        if missing_ctx:
            raise ValueError(f"Context Parquet missing tabular column(s): {', '.join(missing_ctx)}")
        if missing_q:
            raise ValueError(f"Query Parquet missing tabular column(s): {', '.join(missing_q)}")

    tables, ids, frames, comparison_ids = [], [], [], []
    context_fields = None
    for path, dataset, labels in ((context, ctx_ds, ctx_labels), (queries, q_ds, ())):
        fields = ("notes",) if notes_only else MODALITIES
        available = [name for name in fields if name in dataset.schema.names]
        if context_fields is not None and available != context_fields:
            mismatch = sorted(set(context_fields) ^ set(available))
            raise ValueError(f"Context and query modality columns differ: {', '.join(mismatch)}")
        context_fields = available
        if not available:
            raise ValueError(f"{path} needs at least one of {fields}")
        missing_labels = [c for c in labels if c not in dataset.schema.names]
        if missing_labels:
            raise ValueError(f"{path} missing required label column(s): {', '.join(missing_labels)}")
        if "patient_id" not in dataset.schema.names:
            raise ValueError("Patient IDs must be present in both tables")
        read_cols = ["patient_id", *available, *tab_cols, *labels]
        table = dataset.to_table(columns=read_cols)
        if not len(table):
            raise ValueError("Expected nonempty context and query cohorts")
        patient_ids = table["patient_id"].to_pylist()
        if any(pd.isna(pid) or not str(pid).strip() for pid in patient_ids):
            raise ValueError("Patient IDs must be present")
        keys = tuple(str(pid).strip() for pid in patient_ids)
        comparison_ids.append(set(map(patient_id_key, patient_ids)))
        if len(comparison_ids[-1]) != len(keys):
            raise ValueError("Patient IDs must be unique within each cohort")
        ids.append(keys)
        tables.append(table)
        frame = table.select([*available, *tab_cols]).to_pandas()
        frame["patient_id"] = keys
        for name in MODALITIES:
            if name not in frame:
                frame[name] = None
        frames.append(frame)
    if comparison_ids[0].intersection(comparison_ids[1]):
        raise ValueError("Context and query patient IDs must be disjoint")

    t = np.asarray(tables[0][treatment_col].to_numpy(zero_copy_only=False))
    y = np.asarray(tables[0][y_col].to_numpy(zero_copy_only=False))
    ev = (
        np.asarray(tables[0][ev_col].to_numpy(zero_copy_only=False))
        if ev_col is not None
        else None
    )
    if otype == "binary":
        if not all(np.isin(v, [0, 1]).all() for v in (t, y)):
            raise ValueError("Context treatment_indicator and outcome_indicator must be binary")
    else:
        if not np.isin(t, [0, 1]).all():
            raise ValueError(f"Context {treatment_col} must be binary")
        if otype == "rmst":
            from oci.tabular_pfn.outcomes import normalize_rmst_followup

            u, d = normalize_rmst_followup(y, ev, horizon_days)
            validate_context_outcome(t, u, outcome_type=otype, event=d)
        else:
            validate_context_outcome(t, y, outcome_type=otype, event=ev)
    if len(np.unique(t)) != 2:
        raise ValueError("The context must include both treatment groups")
    spec = CohortSpec(
        arm="predict",
        generator="notes_only" if notes_only else "longitudinal",
        corpus="input",
        dgp="observed",
        n_ctx=len(t),
        context_ids=ids[0],
        query_ids=ids[1],
        outcome_type=otype, horizon_days=horizon_days,
    )
    inputs = CohortInputs(
        spec,
        pd.concat(frames, ignore_index=True),
        t.astype(np.int64, copy=False),
        y.astype(np.float64 if otype != "binary" else np.int64, copy=False),
        outcome_type=otype,
        event_ctx=None if ev is None else ev.astype(np.float64, copy=False),
        tabular_cols=tuple(tab_cols),
        role_hint_spec=None if hint_spec.is_empty else hint_spec,
    )
    return inputs, tables[1]["patient_id"]


def _resampled_inputs(inputs: CohortInputs, index: np.ndarray) -> CohortInputs:
    """Keep whole charts, tabular rows and labels aligned, including duplicates."""
    rows = np.concatenate((index, np.arange(inputs.n_ctx, len(inputs.patients))))
    ids = tuple(inputs.spec.context_ids[i] for i in index)
    return replace(
        inputs,
        spec=replace(inputs.spec, context_ids=ids),
        patients=inputs.patients.iloc[rows].reset_index(drop=True),
        t_ctx=inputs.t_ctx[index],
        y_ctx=inputs.y_ctx[index],
        event_ctx=None if inputs.event_ctx is None else inputs.event_ctx[index],
    )


def _multimodal_intervals(method, inputs, pred, ci):
    # Reuse frozen patient encodings. Refit cohort-level transformations and
    # recompute structured hints and both arm predictions on every replicate.
    def means(p):
        return np.column_stack((p.mu0, p.mu1))

    def predict(rows):
        resampled, = method.predict_resample(_resampled_inputs(inputs, rows), rows)
        return means(resampled)

    opts = {}
    if inputs.outcome_type == "rmst":
        horizon = inputs.spec.horizon_days
        opts = dict(days=[horizon], followup=inputs.y_ctx, at_risk=arm_support(inputs.t_ctx, inputs.y_ctx, horizon))
    return paired_intervals(
        inputs.t_ctx, means(pred), predict, ci, outcome=inputs.outcome_type, **opts
    )


def predict_multimodal(
    run_dir,
    context,
    queries,
    output,
    *,
    device=None,
    backbone_path=None,
    use_best=False,
    notes_only=False,
    inference_batch_size=None,
    temporal_batch_size=None,
    ridge_precision: str | None = None,
    attention_precision: str | None = None,
    outcome_type: str = "binary",
    treatment_col: str = "treatment_indicator",
    outcome_col: str = "outcome_indicator",
    time_col: str | None = None,
    horizon_days: float | None = None,
    event_col: str | None = None,
    tabular_cols: Sequence[str] | None = None,
    confounder_cols: Sequence[str] | None = None,
    modifier_cols: Sequence[str] | None = None,
    features_json: str | Path | None = None,
    ci: BootstrapCI | None = None,
):
    """Score one cohort with the checkpoint's own feature settings, preserving query order.

    Supports ``binary``, ``continuous``, single-absorbing-event ``survival`` (conditional log HR),
    and ``rmst`` (restricted mean survival time in days at ``horizon_days``) outcomes,
    optional pre-structured patient-level ``tabular_cols`` fused alongside multimodal streams,
    and user-designated ``confounder_cols`` / ``modifier_cols`` / ``features_json`` hints.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    otype = normalize_outcome_type(outcome_type)
    if otype != "rmst" and horizon_days is not None:
        raise ValueError("--horizon-days requires --outcome-type rmst")
    if ci is not None and otype == "survival":
        raise ValueError("Use an RMST checkpoint for multimodal survival intervals")
    # Reject incompatible endpoints before reading either cohort.
    method = MultimodalTabularPFNMethod(
        requested_outcome=otype,
        name="multimodal",
        run_dir=str(Path(run_dir).resolve()),
        checkpoint="best" if use_best else "final",
        crossfit_folds=0,
        device=device,
        backbone=str(Path(backbone_path).resolve()) if backbone_path else None,
        inference_batch_size=inference_batch_size,
        temporal_batch_size=temporal_batch_size,
    )
    has_extra_opts = (
        otype != "binary"
        or treatment_col != "treatment_indicator"
        or outcome_col != "outcome_indicator"
        or time_col is not None
        or event_col is not None
        or tabular_cols is not None
        or confounder_cols is not None
        or modifier_cols is not None
        or features_json is not None
    )
    if has_extra_opts:
        inputs, query_ids = _read_inputs(
            context,
            queries,
            notes_only,
            outcome_type=otype,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            time_col=time_col,
            horizon_days=horizon_days,
            event_col=event_col,
            tabular_cols=tabular_cols,
            confounder_cols=confounder_cols,
            modifier_cols=modifier_cols,
            features_json=features_json,
        )
    else:
        inputs, query_ids = _read_inputs(context, queries, notes_only)
    if ci is not None:
        ci.validate(inputs.t_ctx)
    if ridge_precision is not None or attention_precision is not None:
        method.model.tabular_head.set_inference_precision(
            ridge_precision=ridge_precision, attention_precision=attention_precision,
        )
    method.encodings.retain_patients = ci is not None
    if (
        temporal_batch_size
        and str(method.device).startswith("cuda")
        and method.temporal_precision in ("auto", "bf16")
        and method.model.temporal_encoder is not None
        and (not notes_only or method.uses_note_stream)
        and temporal_batch_size < method.model.model_cfg.temporal_chunk_size
    ):
        warnings.warn(
            "Smaller temporal batches can change learned features and predictions in mixed precision.",
            stacklevel=2,
        )
    if ci is None:
        pred, = method.predict(inputs)
    else:
        with method.bootstrap_context(inputs):
            pred, = method.predict(inputs)
            intervals = _multimodal_intervals(method, inputs, pred, ci)
    prop = np.asarray(pred.prop, dtype=np.float32)
    if otype == "binary":
        columns = {
            "risk_control": np.asarray(pred.mu0, dtype=np.float32),
            "risk_treated": np.asarray(pred.mu1, dtype=np.float32),
            "risk_difference": np.asarray(pred.cate, dtype=np.float32),
            "risk_control_sd": np.asarray(pred.mu0_sd, dtype=np.float32),
            "risk_treated_sd": np.asarray(pred.mu1_sd, dtype=np.float32),
            "propensity_score": prop,
        }
    else:
        columns = format_prediction_columns(
            otype,
            np.asarray(pred.mu0, dtype=np.float32),
            np.asarray(pred.mu1, dtype=np.float32),
            np.asarray(pred.mu0_sd, dtype=np.float32),
            np.asarray(pred.mu1_sd, dtype=np.float32),
            prop,
        )
    if otype == "rmst":
        columns["horizon_days"] = np.full_like(prop, horizon_days)
    if not all(np.isfinite(x).all() for x in columns.values()):
        raise ValueError("Model returned nonfinite predictions")
    table = pa.table({
        "patient_id": query_ids,
        **{name: pa.array(values, type=pa.float32()) for name, values in columns.items()},
        "outside_overlap": (prop < np.float32(0.05)) | (prop > np.float32(0.95)),
    })
    if ci is not None:
        table = append_intervals(table, ci, intervals)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory) / "predictions.parquet"
        pq.write_table(table, tmp)
        # Claim the destination exclusively, as in oci.longitudinal.cli.predict.
        with output.open("xb"):
            pass
        try:
            os.replace(tmp, output)
        except Exception:
            output.unlink(missing_ok=True)
            raise
    return len(table)
