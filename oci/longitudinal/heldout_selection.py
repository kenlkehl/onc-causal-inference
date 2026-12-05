"""Checkpoint-selection cohorts from the ``heldout_bench`` validation arm.

Part A4 of ``docs/design_notes/pfn_sealed_preregistration.md`` adds a
validation subset to the Stage-3 checkpoint-selection score: for each
generator, ``cohorts_per_generator`` cohorts spread evenly over the context
sizes up to ``MAX_SELECTION_N_CTX`` (100, 200, 400, and 800), chosen within each
(generator, size) cell by the SHA-256 of ``SELECTION_SALT`` and the cohort ID. Only the ``validation`` arm is read; a
path under a ``SEALED`` marker is refused.

TinyOncBERT is frozen during Stage-3 training, so each cohort's explicit
features and note-stream embeddings are computed once, when the set is built,
through the sealed evaluator's per-patient encoding cache. Each evaluation
recomputes only the learned temporal columns and the hybrid head's predictions,
without cross-fitting, and scores the query rows' CATEs with
``oci.evaluation.cate_metrics`` (cohorts weighted equally).
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SELECTION_SALT = "oci_stage3_checkpoint_selection_v1"
ARM = "validation"
# Part A4 fixes the subset at four sizes; the 2,000- and 5,000-patient cohorts stay out of it.
MAX_SELECTION_N_CTX = 800


def _rank(cohort_id: str) -> str:
    return hashlib.sha256(f"{SELECTION_SALT}:{cohort_id}".encode()).hexdigest()


def selection_specs(specs, cohorts_per_generator: int) -> list:
    """The selection subset of validation-arm cohort specs (generator order, then size, then rank)."""

    if cohorts_per_generator < 1:
        raise ValueError("cohorts_per_generator must be positive")
    chosen = []
    generators = sorted({s.generator for s in specs if s.arm == ARM})
    if not generators:
        raise ValueError(f"no {ARM}-arm cohorts")
    for generator in generators:
        pool = [s for s in specs if s.arm == ARM and s.generator == generator
                and s.n_ctx <= MAX_SELECTION_N_CTX]
        sizes = sorted({s.n_ctx for s in pool})
        base, extra = divmod(cohorts_per_generator, len(sizes))
        for i, size in enumerate(sizes):
            cell = sorted((s for s in pool if s.n_ctx == size), key=lambda s: _rank(s.cohort_id))
            want = base + (1 if i < extra else 0)
            if len(cell) < want:
                raise ValueError(f"{generator} n_ctx={size}: {len(cell)} cohorts, {want} needed")
            chosen.extend(cell[:want])
    return chosen


def load_validation_truths(root: str | Path, specs) -> tuple[dict[str, Any], dict[str, str]]:
    """Oracle truths of validation-arm cohorts (refuses any other arm or a sealed path)."""

    from oci.evaluation.cate_metrics import CohortTruth
    from oci.evaluation.tiers import assert_not_test_tier

    root = Path(root)
    truths: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    frames: dict[str, pd.DataFrame] = {}
    for spec in specs:
        if spec.arm != ARM:
            raise ValueError(f"checkpoint selection reads only the {ARM} arm, not {spec.arm!r}")
        if spec.dgp_key not in frames:
            path = root / spec.arm / spec.generator / spec.corpus / "oracle" / f"{spec.dgp}.parquet"
            assert_not_test_tier(path)
            data = path.read_bytes()
            hashes[str(path.relative_to(root))] = hashlib.sha256(data).hexdigest()
            frame = pd.read_parquet(io.BytesIO(data))
            frames[spec.dgp_key] = frame.assign(patient_id=frame["patient_id"].astype(str)).set_index("patient_id")
        frame = frames[spec.dgp_key]
        query = frame.loc[list(spec.query_ids)]

        def column(name: str, rows: pd.DataFrame = query) -> np.ndarray | None:
            return rows[name].to_numpy(dtype=np.float64) if name in rows.columns else None

        truths[spec.cohort_id] = CohortTruth(
            cohort_id=spec.cohort_id,
            true_ite=query["true_ite"].to_numpy(dtype=np.float64),
            true_y0=column("true_y0"),
            true_y1=column("true_y1"),
            true_prop=column("true_prop"),
        )
    return truths, hashes


@dataclass
class _Cohort:
    spec: Any
    notes_only: bool
    X_ctx: np.ndarray
    X_q: np.ndarray
    t_ctx: np.ndarray
    y_ctx: np.ndarray
    rows: list[dict] | None
    note_stream: Any


class HeldoutSelectionSet:
    """The validation subset, with its label-free features computed once."""

    def __init__(self, root: str | Path, model, *, cohorts_per_generator: int = 16) -> None:
        import torch

        from oci.evaluation import sealed_fm_methods as fm
        from oci.evaluation.heldout_data import HeldoutInputReader
        from oci.longitudinal.option_b import (
            assemble_option_a_features_from_precomputed,
        )

        self.root = Path(root)
        reader = HeldoutInputReader(self.root, [ARM])
        self.specs = selection_specs(reader.cohorts(), cohorts_per_generator)
        device = model.centers.device
        uses_note_stream = fm.option_b_uses_note_stream(model)
        cache = fm.PatientEncodingCache(
            model.backbone, model.tokenizer, device, model.feature_cfg, need_note_stream=uses_note_stream
        )
        self.cohorts: list[_Cohort] = []
        with torch.inference_mode():
            for spec in sorted(self.specs, key=lambda s: (s.corpus_key, s.cohort_id)):
                inputs = reader.inputs(spec)
                notes_only = fm.is_notes_only(inputs)
                rows = fm.cohort_rows(inputs)
                pre = cache.cohort(inputs, rows)
                n = inputs.n_ctx
                X_ctx, X_q, _ = assemble_option_a_features_from_precomputed(
                    pre, 0, n, n, len(rows), model.feature_cfg, include_struct=not notes_only
                )
                stream = pre.note_stream.to("cpu") if pre.note_stream is not None else None
                self.cohorts.append(_Cohort(
                    spec=spec, notes_only=notes_only,
                    X_ctx=X_ctx.float().cpu().numpy(), X_q=X_q.float().cpu().numpy(),
                    t_ctx=np.asarray(inputs.t_ctx, dtype=np.float32),
                    y_ctx=np.asarray(inputs.y_ctx, dtype=np.float32),
                    rows=None if notes_only else rows, note_stream=stream,
                ))
        input_hashes = reader.freeze()
        self.truths, oracle_hashes = load_validation_truths(self.root, self.specs)
        self.uses_note_stream = uses_note_stream
        self.identity = {
            "arm": ARM,
            "salt": SELECTION_SALT,
            "cohorts_per_generator": int(cohorts_per_generator),
            "cohort_ids": [s.cohort_id for s in self.specs],
            "manifest_sha256": reader.manifest_sha256(),
            "inputs_sha256": hashlib.sha256(json.dumps(input_hashes, sort_keys=True).encode()).hexdigest(),
            "oracle_sha256": hashlib.sha256(json.dumps(oracle_hashes, sort_keys=True).encode()).hexdigest(),
        }

    def evaluate(self, model) -> dict[str, Any]:
        """Equal-weight CATE metrics of ``model`` on the subset (module modes restored afterwards)."""

        import torch

        from oci.evaluation import sealed_fm_methods as fm
        from oci.evaluation.cate_metrics import CohortPrediction, score_cohorts

        modes = [(m, m.training) for m in model.modules()]
        model.eval()
        device = model.centers.device
        predictions = []
        try:
            for c in self.cohorts:
                stream = c.note_stream.to(device) if c.note_stream is not None else None
                Z_ctx, Z_q = fm.option_b_learned_columns(
                    model, c.rows, stream, len(c.X_ctx), len(c.X_q), notes_only=c.notes_only,
                    uses_note_stream=self.uses_note_stream,
                )
                if Z_ctx is None:
                    predictor, Xc, Xq = fm.option_b_predictor(model, None), c.X_ctx, c.X_q
                else:
                    predictor = fm.option_b_predictor(model, c.X_ctx.shape[1])
                    Xc = np.hstack([c.X_ctx, Z_ctx.float().cpu().numpy()])
                    Xq = np.hstack([c.X_q, Z_q.float().cpu().numpy()])
                out = predictor(Xc, c.t_ctx, c.y_ctx, Xq)
                predictions.append(CohortPrediction(
                    cohort_id=c.spec.cohort_id, method="selection", cate=out["mu1"] - out["mu0"],
                    corpus_id=c.spec.corpus_key, dgp_id=c.spec.dgp_key,
                    mu0=out["mu0"], mu1=out["mu1"], prop=out["prop"],
                ))
                del stream
        finally:
            for module, mode in modes:
                module.training = mode
            if device.type == "cuda":
                torch.cuda.empty_cache()
        records = score_cohorts(predictions, self.truths, include_references=False)
        return summarize_selection(records, {c.spec.cohort_id: c.spec.generator for c in self.cohorts})


def summarize_selection(records, generators: dict[str, str]) -> dict[str, Any]:
    """Equal-weight means over cohorts, overall and per generator."""

    def mean(values) -> float | None:
        vals = [float(v) for v in values if v is not None]
        return float(np.mean(vals)) if vals else None

    out: dict[str, Any] = {
        "cohorts": len(records),
        "cate_rmse": mean(r["cate_rmse"] for r in records),
        "het_skill": mean(r["het_skill"] for r in records),
        "ate_abs": mean(r["ate_abs"] for r in records),
    }
    for generator in sorted(set(generators.values())):
        sub = [r for r in records if generators[r["cohort_id"]] == generator]
        out[f"{generator}_cate_rmse"] = mean(r["cate_rmse"] for r in sub)
    return out
