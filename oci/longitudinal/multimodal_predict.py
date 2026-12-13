"""Run a trained multimodal PFN on labeled context and unlabeled query Parquet files."""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from oci.evaluation.heldout_data import CohortInputs, CohortSpec
from oci.evaluation.sealed_fm_methods import MODALITIES, MultimodalTabularPFNMethod

from .training import OBSERVED


def _read_inputs(context, queries, notes_only):
    """Project only pretreatment modalities. Labels are read only from context."""
    tables, ids, frames = [], [], []
    context_fields = None
    for path, labels in ((context, OBSERVED), (queries, [])):
        dataset = ds.dataset(path, format="parquet")
        fields = ("notes",) if notes_only else MODALITIES
        available = [name for name in fields if name in dataset.schema.names]
        if context_fields is not None and available != context_fields:
            mismatch = sorted(set(context_fields) ^ set(available))
            raise ValueError(f"Context and query modality columns differ: {', '.join(mismatch)}")
        context_fields = available
        if not available:
            raise ValueError(f"{path} needs at least one of {fields}")
        table = dataset.to_table(columns=["patient_id", *available, *labels])
        if not len(table):
            raise ValueError("Expected nonempty context and query cohorts")
        patient_ids = table["patient_id"].to_pylist()
        if any(pd.isna(pid) or not str(pid).strip() for pid in patient_ids):
            raise ValueError("Patient IDs must be present")
        keys = tuple(map(str, patient_ids))
        if len(set(keys)) != len(keys):
            raise ValueError("Patient IDs must be unique within each cohort")
        ids.append(keys)
        tables.append(table)
        frame = table.select(available).to_pandas()
        frame["patient_id"] = keys
        for name in MODALITIES:
            if name not in frame:
                frame[name] = None
        frames.append(frame)
    if set(ids[0]).intersection(ids[1]):
        raise ValueError("Context and query patient IDs must be disjoint")
    t, y = (tables[0][key].to_numpy() for key in OBSERVED)
    if not all(np.isin(v, [0, 1]).all() for v in (t, y)):
        raise ValueError("Context treatment_indicator and outcome_indicator must be binary")
    if len(np.unique(t)) != 2:
        raise ValueError("The context must include both treatment groups")
    spec = CohortSpec(arm="predict", generator="notes_only" if notes_only else "longitudinal",
                      corpus="input", dgp="observed", n_ctx=len(t), context_ids=ids[0], query_ids=ids[1])
    return CohortInputs(spec, pd.concat(frames, ignore_index=True), t, y), tables[1]["patient_id"]


def predict_multimodal(run_dir, context, queries, output, *, device=None, backbone_path=None,
                       use_best=False, notes_only=False, inference_batch_size=None, temporal_batch_size=None):
    """Score one cohort with the checkpoint's own feature settings, preserving query order."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    inputs, query_ids = _read_inputs(context, queries, notes_only)
    method = MultimodalTabularPFNMethod(
        name="multimodal", run_dir=str(Path(run_dir).resolve()),
        checkpoint="best" if use_best else "final", crossfit_folds=0, device=device,
        backbone=str(Path(backbone_path).resolve()) if backbone_path else None,
        inference_batch_size=inference_batch_size, temporal_batch_size=temporal_batch_size,
    )
    method.encodings.retain_patients = False
    if (temporal_batch_size and method.model.temporal_encoder is not None
            and (not notes_only or method.uses_note_stream)
            and temporal_batch_size < method.model.model_cfg.temporal_chunk_size):
        warnings.warn("Smaller temporal batches can change learned features and predictions in mixed precision.",
                      stacklevel=2)
    pred, = method.predict(inputs)
    prop = np.asarray(pred.prop, dtype=np.float32)
    columns = {
        "risk_control": pred.mu0, "risk_treated": pred.mu1, "risk_difference": pred.cate,
        "risk_control_sd": pred.mu0_sd, "risk_treated_sd": pred.mu1_sd, "propensity_score": prop,
    }
    if not all(np.isfinite(x).all() for x in columns.values()):
        raise ValueError("Model returned nonfinite predictions")
    table = pa.table({
        "patient_id": query_ids,
        **{name: pa.array(values, type=pa.float32()) for name, values in columns.items()},
        "outside_overlap": (prop < np.float32(0.05)) | (prop > np.float32(0.95)),
    })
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
