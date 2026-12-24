"""Auditable Multimodal, External OCI & Round 1 Dev Sharp MIL Evaluator.

Addresses every evaluation integrity requirement:
  - Strict two-stage separation (Stage 1 factual freeze -> Stage 2 oracle scoring).
  - Exact verified key extraction from ``score_prediction`` (fails loudly on missing
    applicable keys; distinguishes undefined constant-vector correlations ``None`` from
    ``0.0`` and abstentions).
  - Accurate ``has_notes`` check (scans actual pre-index note presence, never assumes
    ``histories_ctx is not None`` implies notes).
  - Matched ``mil_inner_folds`` (default ``3``, identical to V3.5's native inner partition)
    and matched frozen Tier 2 control (``mil_mode='tier2_unfrozen', mil_unfreeze_layers=0``)
    alongside base V3.5, Tier 1 Frozen MIL, and Tier 2 Unfrozen (6 layers) MIL.
  - Live provenance capture (real git HEAD, dirty diff SHA-256, solver seed, estimator
    config, model/tokenizer SHA-256, effective MIL mode/layers/folds/splits).
  - Strict ``--merge`` validation rejecting duplicate keys, mismatched input digests,
    or mixed code revisions, and emitting strict RFC-8259 JSON (``allow_nan=False``).
  - Strict stratification separating ``identifiable`` laws from ``partial_id_stress``
    (e.g., ``adv06`` scored on abstention + Manski bound coverage/width, never mixed into
    point-PEHE leaderboards).
  - NEVER touches ``sealed_eval`` or ``fm_heldout``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np

from benchmarks.swarm_bench_v1.metrics import score_prediction
from benchmarks.swarm_bench_v1.numeric_notes_transfer_eval import get_numeric_transfer_laws
from benchmarks.swarm_bench_v1.repeated_draw_eval import get_repeated_draw_laws
from benchmarks.swarm_bench_v1.schema import CausalPrediction, FactualStudy, OracleTruth
from benchmarks.swarm_bench_v1.tier1_dev import build_tier1_study, get_tier1_specs
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
from scripts.swarm.eval_external_oci_cohorts import (
    get_external_cohort_specs,
    load_factual_study,
    load_oracle_truth,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars to strict RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def capture_code_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Capture live Git HEAD, tracked diff SHA-256, untracked source SHA-256, encoder & manifest digests."""
    def _git(*args: str) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout

    head = _git("rev-parse", "HEAD").strip() or "unknown"
    status_lines = [
        ln for ln in _git("status", "--porcelain", "--", "oci", "scripts", "benchmarks", "tests").splitlines()
        if ln.strip()
    ]
    diff_text = _git("diff", "HEAD", "--", "oci", "scripts", "benchmarks", "tests")
    diff_sha = hashlib.sha256(diff_text.encode("utf-8")).hexdigest() if diff_text else "clean"

    # Hash ALL untracked files under oci/scripts/benchmarks/tests so untracked generators are fingerprinted!
    untracked_rel = sorted(
        ln.strip()
        for ln in _git("ls-files", "--others", "--exclude-standard", "--", "oci", "scripts", "benchmarks", "tests").splitlines()
        if ln.strip()
    )
    if untracked_rel:
        uh = hashlib.sha256()
        for rel in untracked_rel:
            fp = repo_root / rel
            if fp.is_file():
                uh.update(rel.encode("utf-8"))
                uh.update(b"\x00")
                uh.update(fp.read_bytes())
                uh.update(b"\x00")
        untracked_sha = uh.hexdigest()
    else:
        untracked_sha = "none"

    worktree_sha = hashlib.sha256(f"{head}|{diff_sha}|{untracked_sha}".encode("utf-8")).hexdigest()

    # Bind locked benchmark generator & scorer manifests (integrity SHA-256s only; zero sealed sampling)
    manifests: dict[str, Any] = {}
    try:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import compute_sealed_eval_manifest

        m1 = compute_sealed_eval_manifest()
        manifests["r1_manifest_sha256"] = m1.get("manifest_sha256")
        manifests["r1_generator_sha256"] = m1.get("generator_source_sha256")
    except Exception:
        manifests["r1_manifest_sha256"] = None
    try:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import compute_r2_sealed_eval_manifest

        m2 = compute_r2_sealed_eval_manifest()
        manifests["r2_manifest_sha256"] = m2.get("manifest_sha256")
        manifests["r2_generator_sha256"] = m2.get("generator_source_sha256")
        manifests["r2_scorer_sha256"] = m2.get("scorer_source_sha256")
    except Exception:
        manifests["r2_manifest_sha256"] = None
    try:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_power_dgps import compute_power_sealed_eval_manifest

        mp = compute_power_sealed_eval_manifest()
        manifests["power_manifest_sha256"] = mp.get("manifest_sha256")
        manifests["power_generator_sha256"] = mp.get("generator_source_sha256")
    except Exception:
        manifests["power_manifest_sha256"] = None
    try:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import compute_r3_sealed_eval_manifest

        m3 = compute_r3_sealed_eval_manifest()
        manifests["r3_manifest_sha256"] = m3.get("manifest_sha256")
        manifests["r3_generator_sha256"] = m3.get("generator_source_sha256")
        manifests["r3_scorer_sha256"] = m3.get("scorer_source_sha256")
    except Exception:
        manifests["r3_manifest_sha256"] = None
    try:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import compute_r4_sealed_eval_manifest

        m4 = compute_r4_sealed_eval_manifest()
        manifests["r4_manifest_sha256"] = m4.get("manifest_sha256")
        manifests["r4_generator_sha256"] = m4.get("generator_source_sha256")
        manifests["r4_scorer_sha256"] = m4.get("scorer_source_sha256")
    except Exception:
        manifests["r4_manifest_sha256"] = None
    try:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import compute_r5_sealed_eval_manifest

        m5 = compute_r5_sealed_eval_manifest()
        manifests["r5_manifest_sha256"] = m5.get("manifest_sha256")
        manifests["r5_generator_sha256"] = m5.get("generator_source_sha256")
        manifests["r5_scorer_sha256"] = m5.get("scorer_source_sha256")
        manifests["r5_tokenizer_surface_controls_sha256"] = m5.get("tokenizer_surface_controls_sha256")
    except Exception:
        manifests["r5_manifest_sha256"] = None

    # Bind local clinical encoder weights & tokenizer digests
    encoder_prov: dict[str, Any] = {}
    try:
        from oci.swarm_pipeline.neural_mil import (
            DEFAULT_CLINICAL_ENCODER_PATH,
            compute_encoder_weights_sha256,
            compute_tokenizer_sha256,
        )

        encoder_prov["model_path"] = str(DEFAULT_CLINICAL_ENCODER_PATH)
        encoder_prov["weights_sha256"] = compute_encoder_weights_sha256(DEFAULT_CLINICAL_ENCODER_PATH)
        encoder_prov["tokenizer_sha256"] = compute_tokenizer_sha256(DEFAULT_CLINICAL_ENCODER_PATH)
    except Exception:
        encoder_prov["weights_sha256"] = None
        encoder_prov["tokenizer_sha256"] = None

    return {
        "git_head": head,
        "git_dirty": bool(status_lines),
        "git_diff_sha256": diff_sha,
        "git_modified_count": len(status_lines),
        "untracked_files_count": len(untracked_rel),
        "untracked_files": untracked_rel,
        "untracked_files_sha256": untracked_sha,
        "worktree_content_sha256": worktree_sha,
        "benchmark_manifests": manifests,
        "clinical_encoder_provenance": encoder_prov,
    }


def _study_has_ctx_notes(study: FactualStudy) -> bool:
    if study.histories_ctx is None:
        return False
    return any(
        any(math.isfinite(float(nt.day)) and float(nt.day) <= 0.0 and str(nt.text or "").strip() for nt in h.notes)
        for h in study.histories_ctx
    )


def _safe_pearson(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """Return Pearson r, or None when undefined (constant vector / non-finite / <2 rows)."""
    if a is None or b is None:
        return None
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.shape != y.shape or x.size < 2:
        return None
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-12 or sy < 1e-12:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    return r if math.isfinite(r) else None


def _safe_r2(pred: np.ndarray | None, truth: np.ndarray | None) -> float | None:
    if pred is None or truth is None:
        return None
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    t = np.asarray(truth, dtype=np.float64).reshape(-1)
    if p.shape != t.shape or p.size < 2:
        return None
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(t))):
        return None
    vt = float(np.var(t))
    if vt < 1e-12:
        return None
    val = float(1.0 - float(np.mean((p - t) ** 2)) / vt)
    return val if math.isfinite(val) else None


def _peak_vram_gib() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3), 3)
    except Exception:
        pass
    return None


def _reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _build_estimator(
    variant: str,
    *,
    mil_inner_folds: int = 3,
    n_fold_jobs: int = 5,
) -> tuple[UnifiedCausalPipelineV35, dict[str, Any]]:
    """Construct matched estimator variant + explicit configuration provenance dictionary."""
    if variant == "v35_default":
        cfg = {
            "variant": variant,
            "n_folds": 5,
            "use_neural_text": True,
            "use_neural_text_requested": True,
            "use_neural_text_effective": True,
            "mil_replace_note_embedder": False,
            "use_neural_numeric": True,
            "use_neural_mil": False,
            "mil_mode": None,
            "mil_inner_folds": None,
            "mil_unfreeze_layers": None,
        }
        est = UnifiedCausalPipelineV35(
            n_folds=5,
            n_fold_jobs=n_fold_jobs,
            use_neural_text=True,
            use_neural_numeric=True,
            use_neural_mil=False,
            neural_device="auto",
        )
        est.name = "v35_default"
        return est, cfg
    if variant == "v35_mil_t1_sl":
        cfg = {
            "variant": variant,
            "n_folds": 5,
            "use_neural_text": True,
            "use_neural_text_requested": True,
            "use_neural_text_effective": True,
            "mil_integration_mode": "superlearner",
            "mil_replace_note_embedder": False,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier1_frozen",
            "mil_inner_folds": int(mil_inner_folds),
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 0,
        }
        est = UnifiedCausalPipelineV35(
            n_folds=5,
            n_fold_jobs=n_fold_jobs,
            use_neural_text=True,
            use_neural_numeric=True,
            use_neural_mil=True,
            mil_mode="tier1_frozen",
            mil_integration_mode="superlearner",
            mil_replace_note_embedder=False,
            mil_inner_folds=int(mil_inner_folds),
            mil_top_k_chunks=32,
            mil_unfreeze_layers=0,
            neural_device="auto",
        )
        est.name = f"v35_mil_t1_sl_m{int(mil_inner_folds)}"
        return est, cfg
    if variant == "v35_mil_t1_sl_repr":
        cfg = {
            "variant": variant,
            "n_folds": 5,
            "use_neural_text": True,
            "use_neural_text_requested": True,
            "use_neural_text_effective": True,
            "mil_integration_mode": "superlearner_repr",
            "mil_repr_dim": 6,
            "mil_replace_note_embedder": False,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier1_frozen",
            "mil_inner_folds": int(mil_inner_folds),
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 0,
        }
        est = UnifiedCausalPipelineV35(
            n_folds=5,
            n_fold_jobs=n_fold_jobs,
            use_neural_text=True,
            use_neural_numeric=True,
            use_neural_mil=True,
            mil_mode="tier1_frozen",
            mil_integration_mode="superlearner_repr",
            mil_repr_dim=6,
            mil_replace_note_embedder=False,
            mil_inner_folds=int(mil_inner_folds),
            mil_top_k_chunks=32,
            mil_unfreeze_layers=0,
            neural_device="auto",
        )
        est.name = f"v35_mil_t1_sl_repr_m{int(mil_inner_folds)}"
        return est, cfg
    if variant == "v35_mil_t1_numkm":
        cfg = {
            "variant": variant,
            "n_folds": 5,
            "use_neural_text": False,
            "use_neural_text_requested": True,
            "use_neural_text_effective": False,
            "mil_integration_mode": "concat_legacy",
            "mil_replace_note_embedder": True,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier1_frozen",
            "mil_inner_folds": int(mil_inner_folds),
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 0,
        }
        est = UnifiedCausalPipelineV35(
            n_folds=5,
            n_fold_jobs=n_fold_jobs,
            use_neural_text=True,
            use_neural_numeric=True,
            use_neural_mil=True,
            mil_mode="tier1_frozen",
            mil_integration_mode="concat_legacy",
            mil_replace_note_embedder=True,
            mil_inner_folds=int(mil_inner_folds),
            mil_top_k_chunks=32,
            mil_unfreeze_layers=0,
            neural_device="auto",
        )
        est.name = f"v35_mil_t1_numkm_m{int(mil_inner_folds)}"
        return est, cfg
    if variant == "v35_mil_t2_frozen0_numkm":
        cfg = {
            "variant": variant,
            "n_folds": 5,
            "use_neural_text": False,
            "use_neural_text_requested": True,
            "use_neural_text_effective": False,
            "mil_integration_mode": "concat_legacy",
            "mil_replace_note_embedder": True,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier2_unfrozen",
            "mil_inner_folds": int(mil_inner_folds),
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 0,
        }
        est = UnifiedCausalPipelineV35(
            n_folds=5,
            n_fold_jobs=n_fold_jobs,
            use_neural_text=True,
            use_neural_numeric=True,
            use_neural_mil=True,
            mil_mode="tier2_unfrozen",
            mil_integration_mode="concat_legacy",
            mil_replace_note_embedder=True,
            mil_inner_folds=int(mil_inner_folds),
            mil_top_k_chunks=32,
            mil_unfreeze_layers=0,
            neural_device="auto",
        )
        est.name = f"v35_mil_t2_frozen0_numkm_m{int(mil_inner_folds)}"
        return est, cfg
    if variant == "v35_mil_t2_numkm":
        cfg = {
            "variant": variant,
            "n_folds": 5,
            "use_neural_text": False,
            "use_neural_text_requested": True,
            "use_neural_text_effective": False,
            "mil_integration_mode": "concat_legacy",
            "mil_replace_note_embedder": True,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier2_unfrozen",
            "mil_inner_folds": int(mil_inner_folds),
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 6,
        }
        est = UnifiedCausalPipelineV35(
            n_folds=5,
            n_fold_jobs=n_fold_jobs,
            use_neural_text=True,
            use_neural_numeric=True,
            use_neural_mil=True,
            mil_mode="tier2_unfrozen",
            mil_integration_mode="concat_legacy",
            mil_replace_note_embedder=True,
            mil_inner_folds=int(mil_inner_folds),
            mil_top_k_chunks=32,
            mil_unfreeze_layers=6,
            neural_device="auto",
        )
        est.name = f"v35_mil_t2_numkm_m{int(mil_inner_folds)}"
        return est, cfg
    raise ValueError(f"Unknown variant: {variant!r}")


def _require_score_key(scored: Mapping[str, Any], key: str, *, context: str) -> Any:
    if key not in scored:
        raise KeyError(f"Expected scorer key {key!r} missing in {context}; available={sorted(scored.keys())}")
    return scored[key]


def _extract_record(
    study: FactualStudy,
    pred: CausalPrediction,
    truth: OracleTruth,
    *,
    method_name: str,
    runtime_sec: float,
    peak_vram_gib: float | None,
    seed: int = 0,
    estimator_config: Mapping[str, Any] | None = None,
    code_provenance: Mapping[str, Any] | None = None,
    identification_stratum: str = "identifiable",
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract verified metrics from ``score_prediction`` + ``CausalPrediction`` with strict key checks."""
    digest = pred.digest(study.study_id, method_name)
    scored = score_prediction(pred, truth, method_name=method_name, prediction_digest=digest)
    ex = pred.extra if isinstance(pred.extra, Mapping) else {}

    abstained = bool(ex.get("abstained", False))
    prop_r = _safe_pearson(pred.propensity_q, truth.prop_q) if not abstained else None
    prop_r2 = _safe_r2(pred.propensity_q, truth.prop_q) if not abstained else None
    mu0_r = _safe_pearson(pred.mu0, truth.mu0_q) if not abstained else None
    mu1_r = _safe_pearson(pred.mu1, truth.mu1_q) if not abstained else None
    ite_r = _safe_pearson(pred.cate, truth.cate_q) if not abstained else None

    ctx_lbl = f"{study.study_id}:{method_name}"
    if not abstained:
        ite_spearman = _require_score_key(scored, "spearman", context=ctx_lbl)
        flat_pehe = _require_score_key(scored, "flat_est_ate_pehe", context=ctx_lbl)
        pehe = _require_score_key(scored, "pehe", context=ctx_lbl)
        centered_pehe = _require_score_key(scored, "centered_pehe", context=ctx_lbl)
        het_skill = _require_score_key(scored, "het_skill", context=ctx_lbl)
        cate_r2 = _require_score_key(scored, "cate_r2", context=ctx_lbl)
        qini_ratio = _require_score_key(scored, "qini_ratio", context=ctx_lbl)
        autoc_ratio = _require_score_key(scored, "autoc_ratio", context=ctx_lbl)
        pred_cate_sd = _require_score_key(scored, "pred_cate_sd", context=ctx_lbl)
        true_cate_sd = _require_score_key(scored, "true_cate_sd", context=ctx_lbl)
        arm_ece_mean_norm = _require_score_key(scored, "arm_ece_mean_norm", context=ctx_lbl)
        if study.outcome_type == "binary":
            arm_auroc_ratio = _require_score_key(scored, "arm_auroc_ratio_mean", context=ctx_lbl)
            arm_excess_brier = _require_score_key(scored, "arm_excess_brier_mean", context=ctx_lbl)
            arm_r2_ratio = None
            cont_r2_ratio = None
            rmst_r2_ratio = None
        else:
            arm_auroc_ratio = None
            arm_excess_brier = None
            arm_r2_ratio = _require_score_key(scored, "arm_r2_ratio_mean", context=ctx_lbl)
            cont_r2_ratio = arm_r2_ratio if study.outcome_type == "continuous" else None
            rmst_r2_ratio = arm_r2_ratio if study.outcome_type == "rmst" else None
    else:
        ite_spearman = None
        flat_pehe = None
        pehe = None
        centered_pehe = None
        het_skill = None
        cate_r2 = None
        qini_ratio = None
        autoc_ratio = None
        pred_cate_sd = None
        true_cate_sd = float(np.std(truth.cate_q))
        arm_ece_mean_norm = None
        arm_auroc_ratio = None
        arm_excess_brier = None
        arm_r2_ratio = None
        cont_r2_ratio = None
        rmst_r2_ratio = None

    manski_b = ex.get("manski_ate_bound")
    if manski_b is None and isinstance(ex.get("identification_bounds"), Mapping):
        manski_b = ex["identification_bounds"].get("manski_ate_bound")
    manski_covers_pop: bool | None = None
    manski_width: float | None = None
    if isinstance(manski_b, (list, tuple)) and len(manski_b) == 2:
        lo_b, hi_b = float(manski_b[0]), float(manski_b[1])
        if math.isfinite(lo_b) and math.isfinite(hi_b):
            manski_covers_pop = bool(lo_b - 1e-12 <= float(truth.ate_pop) <= hi_b + 1e-12)
            manski_width = float(hi_b - lo_b)

    t_meta = truth.metadata if isinstance(truth.metadata, Mapping) else {}
    hte_power_regime = t_meta.get("hte_power_regime")
    if hte_power_regime is None:
        if str(identification_stratum) == "partial_id_stress":
            hte_power_regime = "partial_id_stress"
        elif bool(truth.is_null_cate):
            hte_power_regime = "null"
        else:
            # Predeclared Round 1 / Round 2 / Power reporting standard (honesty_guard_log Entry 11)
            _predeclared_prefixes = {
                "adv01": "adequately_powered_hte",
                "adv02": "adequately_powered_hte",
                "adv03": "underpowered_hte",
                "adv04": "underpowered_hte",
                "adv05": "underpowered_hte",
                "adv06": "partial_id_stress",
                "adv07": "adequately_powered_hte",
                "adv08": "null",
                "r2_01": "adequately_powered_hte",
                "r2_02": "adequately_powered_hte",
                "r2_03": "adequately_powered_hte",
                "r2_04": "null",
                "r2_05": "adequately_powered_hte",
                "r2_06": "partial_id_stress",
                "pwr01a": "underpowered_hte",
                "pwr01b": "adequately_powered_hte",
                "pwr02a": "underpowered_hte",
                "pwr02b": "adequately_powered_hte",
                "pwr03a": "underpowered_hte",
                "pwr03b": "adequately_powered_hte",
                "r3_01": "adequately_powered_hte",
                "r3_02": "null",
                "r3_03": "adequately_powered_hte",
                "r3_04": "adequately_powered_hte",
                "r4_01": "null",
                "r4_02": "partial_id_stress",
                "r4_03": "adequately_powered_hte",
                "r4_04": "partial_id_stress",
                "r4_05": "adequately_powered_hte",
                "r5_01": "null",
                "r5_02": "null",
                "r5_03": "partial_id_stress",
                "r5_04": "adequately_powered_hte",
                "r5_05": "partial_id_stress",
                "r5_06": "adequately_powered_hte",
                "r5_07": "underpowered_hte",
                "r5_08": "adequately_powered_hte",
            }
            lid_probe = str((extra_meta or {}).get("law_id") or study.study_id).lower()
            for pfx, reg_lbl in _predeclared_prefixes.items():
                if lid_probe.startswith(pfx):
                    hte_power_regime = reg_lbl
                    break
            if hte_power_regime is None:
                hte_power_regime = "unclassified"

    query_cate_mean_pred: float | None = None
    query_cate_mean_true: float | None = None
    query_cate_mean_bias: float | None = None
    if not abstained:
        cp_arr = np.asarray(pred.cate, dtype=np.float64)
        ct_arr = np.asarray(truth.cate_q, dtype=np.float64)
        if cp_arr.size > 0 and ct_arr.size == cp_arr.size and np.all(np.isfinite(cp_arr)) and np.all(np.isfinite(ct_arr)):
            query_cate_mean_pred = float(np.mean(cp_arr))
            query_cate_mean_true = float(np.mean(ct_arr))
            query_cate_mean_bias = float(query_cate_mean_pred - query_cate_mean_true)

    rec: dict[str, Any] = {
        "study_id": study.study_id,
        "method": method_name,
        "seed": int(seed),
        "identification_stratum": str(identification_stratum),
        "hte_power_regime": hte_power_regime,
        "outcome_type": study.outcome_type,
        "modality": study.modality,
        "n_ctx": int(study.n_ctx),
        "n_q": int(study.n_q),
        "d_manual": int(study.d_manual),
        "has_notes": _study_has_ctx_notes(study),
        "is_null_cate": bool(truth.is_null_cate),
        "outcome_scale": float(truth.outcome_scale),
        "input_digest": study.input_digest(),
        "prediction_sha256": digest,
        "runtime_sec": round(float(runtime_sec), 2),
        "peak_vram_gib": peak_vram_gib,
        "abstained": abstained,
        "abstention_reason": ex.get("abstention_reason"),
        "manski_ate_bound": list(manski_b) if isinstance(manski_b, (list, tuple)) else None,
        "manski_covers_ate_pop": manski_covers_pop,
        "manski_bound_width": manski_width,
        "ate_true_pop": float(truth.ate_pop),
        "ate_true_query": float(truth.ate_query),
        "ate_pred": None if abstained else float(pred.ate),
        "ate_bias_pop": None if abstained else float(pred.ate - truth.ate_pop),
        "ate_abs_err_pop": None if abstained else float(abs(pred.ate - truth.ate_pop)),
        "ate_se": None if abstained else float(pred.ate_se),
        "ate_ci_low": None if abstained else float(pred.ate_ci_low),
        "ate_ci_high": None if abstained else float(pred.ate_ci_high),
        "ate_cov_pop": None if abstained else scored.get("ate_ci_covered_pop"),
        "ate_cov_query": None if abstained else scored.get("ate_ci_covered_query"),
        "ate_eif_se_n": float(truth.eif_se_n),
        "prop_r": prop_r,
        "prop_r2": prop_r2,
        "mu0_r": mu0_r,
        "mu1_r": mu1_r,
        "ite_r": ite_r,
        "ite_spearman": ite_spearman,
        "pehe": pehe,
        "flat_pehe": flat_pehe,
        "centered_pehe": centered_pehe,
        "query_cate_mean_pred": query_cate_mean_pred,
        "query_cate_mean_true": query_cate_mean_true,
        "query_cate_mean_bias": query_cate_mean_bias,
        "het_skill": het_skill,
        "cate_r2": cate_r2,
        "cate_cal_slope": None if abstained else scored.get("cate_cal_slope"),
        "qini_ratio": qini_ratio,
        "autoc_ratio": autoc_ratio,
        "pred_cate_sd": pred_cate_sd,
        "true_cate_sd": true_cate_sd,
        "selected_alpha": ex.get("selected_alpha"),
        "arm_auroc_ratio": arm_auroc_ratio,
        "arm_excess_brier": arm_excess_brier,
        "arm_ece_mean_norm": arm_ece_mean_norm,
        "arm_r2_ratio": arm_r2_ratio,
        "cont_r2_ratio": cont_r2_ratio,
        "rmst_r2_ratio": rmst_r2_ratio,
        "neural_text_active": ex.get("neural_text_active"),
        "neural_mil_active": ex.get("neural_mil_active"),
        "neural_mil_requested_mode": ex.get("neural_mil_requested_mode"),
        "neural_mil_mode": ex.get("neural_mil_mode"),
        "neural_mil_integration_mode": ex.get("neural_mil_integration_mode"),
        "neural_mil_sl_active_folds": ex.get("neural_mil_sl_active_folds"),
        "neural_mil_effective_unfreeze_layers": ex.get("neural_mil_effective_unfreeze_layers"),
        "neural_mil_weights_sha256": ex.get("neural_mil_weights_sha256"),
        "neural_mil_tokenizer_sha256": ex.get("neural_mil_tokenizer_sha256"),
        "neural_mil_device_used": ex.get("neural_mil_device_used"),
        "neural_mil_inner_folds": ex.get("neural_mil_inner_folds"),
        "neural_mil_n_features": ex.get("neural_mil_n_features"),
        "neural_mil_dina_accepted_folds": ex.get("neural_mil_dina_accepted_folds"),
        "neural_mil_dina_accepted_fits": ex.get("neural_mil_dina_accepted_fits"),
        "neural_mil_dina_total_fits": ex.get("neural_mil_dina_total_fits"),
        "neural_mil_encode_time_s": ex.get("neural_mil_encode_time_s"),
        "neural_mil_fit_time_s": ex.get("neural_mil_fit_time_s"),
        "prop_weights": ex.get("prop_weights"),
        "outcome_arm0_weights": ex.get("outcome_arm0_weights"),
        "outcome_arm1_weights": ex.get("outcome_arm1_weights"),
        "cate_weights": ex.get("cate_weights"),
        "neural_numeric_active": ex.get("neural_numeric_active"),
        "n_num_km_clusters_mean": ex.get("n_num_km_clusters_mean"),
        "num_km_anisotropy_centering_applied": ex.get("num_km_anisotropy_centering_applied"),
        "num_km_eff_sim_threshold": ex.get("num_km_eff_sim_threshold"),
        "num_km_eff_seed_stop_sim": ex.get("num_km_eff_seed_stop_sim"),
        "num_km_eff_merge_sim": ex.get("num_km_eff_merge_sim"),
        "use_neural_text_effective": bool(ex.get("neural_text_active", False)),
        "balance_max_smd": ex.get("balance_max_smd_all"),
        "estimator_config": dict(estimator_config) if estimator_config is not None else None,
        "code_provenance": dict(code_provenance) if code_provenance is not None else None,
    }
    if extra_meta:
        rec.update(extra_meta)
    return _sanitize_json(rec)


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "n/a"
    return format(val, fmt)


def _log_row(rec: Mapping[str, Any]) -> None:
    if rec.get("abstained"):
        print(
            f"  [{rec['study_id']}] {rec['method']:28s} | ABSTAINED ({rec['abstention_reason']}) | "
            f"manski={rec['manski_ate_bound']} covers={rec['manski_covers_ate_pop']} "
            f"t={rec['runtime_sec']}s",
            flush=True,
        )
        return
    print(
        f"  [{rec['study_id']}] {rec['method']:28s} | "
        f"ATE={_fmt_num(rec['ate_pred'])} (true={_fmt_num(rec['ate_true_pop'])}, "
        f"bias={_fmt_num(rec['ate_bias_pop'], '+.4f')}, cov={rec['ate_cov_pop']}) | "
        f"propR2={_fmt_num(rec['prop_r2'], '.3f')} mu0r={_fmt_num(rec['mu0_r'], '.3f')} "
        f"mu1r={_fmt_num(rec['mu1_r'], '.3f')} ITEr={_fmt_num(rec['ite_r'], '.3f')} "
        f"Sp={_fmt_num(rec['ite_spearman'], '.3f')} | "
        f"PEHE={_fmt_num(rec['pehe'])} (flat={_fmt_num(rec['flat_pehe'])}) "
        f"alpha={rec['selected_alpha']} dina={rec['neural_mil_dina_accepted_fits']}/{rec['neural_mil_dina_total_fits']} "
        f"t={rec['runtime_sec']}s vram={rec['peak_vram_gib']}G",
        flush=True,
    )


_STANDARD_PLAN_VERSION = "phase4_sl_v1"
_STANDARD_NOTE_VARIANTS = ("v35_default", "v35_mil_t1_sl", "v35_mil_t1_sl_repr")
_STANDARD_NONOTE_VARIANTS = ("v35_default",)
_KNOWN_STANDARD_SUITES = (
    "hnscc01_t2_numkm",
    "oci_other4",
    "bench_multimodal",
    "adv_r1_dev",
    "adv_r2_dev",
    "adv_power_dev",
    "adv_r3_dev",
    "adv_r4_dev",
    "adv_r5_dev",
)


def _method_name_for_variant(variant: str, *, mil_inner_folds: int = 3) -> str:
    if variant == "v35_default":
        return "v35_default"
    return f"{variant}_m{int(mil_inner_folds)}"


def _planned_variants_for_study(has_notes: bool, *, include_legacy_control: bool = False) -> tuple[str, ...]:
    if not has_notes:
        return _STANDARD_NONOTE_VARIANTS
    if include_legacy_control:
        return _STANDARD_NOTE_VARIANTS + ("v35_mil_t1_numkm",)
    return _STANDARD_NOTE_VARIANTS


def run_hnscc01_t2_numkm(seed: int = 0, mil_inner_folds: int = 3) -> dict[str, Any]:
    """Run matched V3.5 default vs MIL SL (c) vs MIL SL+repr (c+) on hnscc_01 (dev/exploratory)."""
    prov = capture_code_provenance()
    specs = [
        s for s in get_external_cohort_specs("standard", n_ctx_val=2000)
        if s.study_id == "oci_val_notes_hnscc01_neg"
    ]
    assert len(specs) == 1
    spec = specs[0]
    print(
        f"=== Running hnscc01_t2_numkm (dev/exploratory, plan={_STANDARD_PLAN_VERSION}, n_ctx={spec.n_ctx}, M_in={mil_inner_folds}, "
        f"GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}) ===",
        flush=True,
    )

    study = load_factual_study(spec)
    variants = _planned_variants_for_study(True)
    frozen: list[tuple[str, dict[str, Any], CausalPrediction, str, float, float | None]] = []
    for var in variants:
        est, cfg = _build_estimator(var, mil_inner_folds=mil_inner_folds, n_fold_jobs=5)
        _reset_peak_vram()
        t0 = time.perf_counter()
        pred = est.fit_predict(study, seed=seed)
        dt = time.perf_counter() - t0
        vram = _peak_vram_gib()
        pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
        dig = pred.digest(study.study_id, est.name)
        frozen.append((est.name, cfg, pred, dig, dt, vram))
        print(f"    froze {est.name:28s} in {dt:.1f}s (vram={vram}G)", flush=True)

    truth = load_oracle_truth(spec)
    records: list[dict[str, Any]] = []
    for mname, cfg, pred, dig, dt, vram in frozen:
        assert pred.digest(study.study_id, mname) == dig
        rec = _extract_record(
            study,
            pred,
            truth,
            method_name=mname,
            runtime_sec=dt,
            peak_vram_gib=vram,
            seed=seed,
            estimator_config=cfg,
            code_provenance=prov,
            extra_meta={
                "suite": "hnscc01_t2_numkm",
                "split_note": "dev_exploratory_only",
                "source": spec.source,
                "regime": spec.regime,
            },
        )
        records.append(rec)
        _log_row(rec)
    return {
        "suite": "hnscc01_t2_numkm",
        "plan_version": _STANDARD_PLAN_VERSION,
        "code_provenance": prov,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "mil_inner_folds": int(mil_inner_folds),
        "records": records,
    }


def run_oci_other4(seed: int = 0, n_ctx_val: int = 800, mil_inner_folds: int = 3) -> dict[str, Any]:
    """Run matched V3.5 default vs Tier 1 vs Frozen Tier 2 (0L) vs Unfrozen Tier 2 (6L) on other OCI cohorts."""
    prov = capture_code_provenance()
    target_ids = (
        "oci_val_long_dlbcl01_pos",
        "oci_val_long_aml02_null",
        "oci_llm_cervix_q04_v029",
        "oci_llm_myeloma_q03_v049",
        "oci_mm_nsclc_5c5m",
    )
    spec_map = {s.study_id: s for s in get_external_cohort_specs("standard", n_ctx_val=n_ctx_val)}
    specs = [spec_map[sid] for sid in target_ids]

    print(
        f"=== Running oci_other4 (+ nsclc_5c5m), n_ctx_val={n_ctx_val}, M_in={mil_inner_folds}, "
        f"GPU={os.environ.get('CUDA_VISIBLE_DEVICES')} ===",
        flush=True,
    )

    factual_studies = [(s, load_factual_study(s)) for s in specs]
    est_by_var = {
        v: _build_estimator(v, mil_inner_folds=mil_inner_folds, n_fold_jobs=5)
        for v in _STANDARD_NOTE_VARIANTS
    }

    frozen: list[tuple[Any, FactualStudy, str, dict[str, Any], CausalPrediction, str, float, float | None]] = []
    for spec, study in factual_studies:
        print(f"\n--- Cohort: {spec.study_id} ({spec.modality}, n_ctx={study.n_ctx}, n_q={study.n_q}) ---", flush=True)
        for var in _planned_variants_for_study(_study_has_ctx_notes(study)):
            est, cfg = est_by_var[var]
            _reset_peak_vram()
            t0 = time.perf_counter()
            pred = est.fit_predict(study, seed=seed)
            dt = time.perf_counter() - t0
            vram = _peak_vram_gib()
            pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
            dig = pred.digest(study.study_id, est.name)
            frozen.append((spec, study, est.name, cfg, pred, dig, dt, vram))
            print(f"    froze {est.name:28s} in {dt:.1f}s (vram={vram}G)", flush=True)

    truth_map = {s.study_id: load_oracle_truth(s) for s in specs}
    records: list[dict[str, Any]] = []
    for spec, study, mname, cfg, pred, dig, dt, vram in frozen:
        assert pred.digest(study.study_id, mname) == dig
        rec = _extract_record(
            study,
            pred,
            truth_map[spec.study_id],
            method_name=mname,
            runtime_sec=dt,
            peak_vram_gib=vram,
            seed=seed,
            estimator_config=cfg,
            code_provenance=prov,
            extra_meta={"suite": "oci_other4", "source": spec.source, "regime": spec.regime},
        )
        records.append(rec)
        _log_row(rec)

    return {
        "suite": "oci_other4",
        "plan_version": _STANDARD_PLAN_VERSION,
        "code_provenance": prov,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "n_ctx_val": int(n_ctx_val),
        "mil_inner_folds": int(mil_inner_folds),
        "records": records,
    }


def run_bench_multimodal(seed: int = 0, mil_inner_folds: int = 3) -> dict[str, Any]:
    """Evaluate existing benchmarks/swarm_bench_v1 multimodal, structured, MAR, RMST, and Lexicon F transfer suites."""
    prov = capture_code_provenance()
    print(
        f"=== Running bench_multimodal (M_in={mil_inner_folds}, GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}) ===",
        flush=True,
    )

    items: list[tuple[str, str, FactualStudy, OracleTruth, bool, str]] = []
    t1_fast = {s.study_id: s for s in get_tier1_specs("fast_dev")}
    t1_rmst = {s.study_id: s for s in get_tier1_specs("rmst_dev")}
    t1_picks = [
        ("tier1_long_stream", t1_fast["t1_long_traj_bin"], True),
        ("tier1_text_neg", t1_fast["t1_text_neg_bin"], True),
        ("tier1_multimodal", t1_fast["t1_mm_z_plus_h"], True),
        ("tier1_mar", t1_fast["t1_partial_mar"], False),
        ("tier1_rmst_inf_cens", t1_rmst["t1_rmst_inf_cens"], False),
        ("tier1_rmst_long", t1_rmst["t1_rmst_long"], True),
        ("tier1_rmst_null", t1_rmst["t1_rmst_null"], False),
    ]
    for grp, sp, run_t2 in t1_picks:
        st, tr = build_tier1_study(sp)
        items.append((grp, sp.study_id, st, tr, run_t2, "identifiable"))

    rd_map = {l.law_id: l for l in get_repeated_draw_laws()}
    rd_picks = [
        ("rd_rmst_diff_cens", "law06_nonph_diff_censor_rmst", 2, False),
        ("rd_notes_het", "law07a_notes_only_het", 2, True),
        ("rd_notes_null", "law07b_notes_only_null", 2, True),
        ("rd_mar_bin", "law08_bin_vis_mar_het", 2, False),
    ]
    for grp, lid, n_draws, run_t2 in rd_picks:
        law = rd_map[lid]
        for d in range(n_draws):
            st, tr = law.sample_draw(d)
            items.append((grp, f"{lid}_d{d}", st, tr, run_t2, law.identification_stratum))

    tr_map = {l.law_id: l for l in get_numeric_transfer_laws()}
    for lid in (
        "lawT1_transfer_overlap_bin_het",
        "lawT2_transfer_overlap_bin_null",
        "lawT3_transfer_overlap_cont_het",
    ):
        law = tr_map[lid]
        for d in range(2):
            st, tr = law.sample_draw(d)
            items.append(("lexicon_f_transfer", f"{lid}_d{d}", st, tr, True, law.identification_stratum))

    est_by_var = {
        v: _build_estimator(v, mil_inner_folds=mil_inner_folds, n_fold_jobs=5)
        for v in _STANDARD_NOTE_VARIANTS
    }

    records: list[dict[str, Any]] = []
    for grp, tag, study, truth, _run_t2, stratum in items:
        has_notes = _study_has_ctx_notes(study)
        est_list = [est_by_var[v] for v in _planned_variants_for_study(has_notes)]
        print(f"\n--- [{grp}] {tag} ({study.outcome_type}, {study.modality}, n={study.n_ctx}/{study.n_q}) ---", flush=True)
        for est, cfg in est_list:
            _reset_peak_vram()
            t0 = time.perf_counter()
            pred = est.fit_predict(study, seed=seed)
            dt = time.perf_counter() - t0
            vram = _peak_vram_gib()
            pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
            rec = _extract_record(
                study,
                pred,
                truth,
                method_name=est.name,
                runtime_sec=dt,
                peak_vram_gib=vram,
                seed=seed,
                estimator_config=cfg,
                code_provenance=prov,
                identification_stratum=stratum,
                extra_meta={"suite": "bench_multimodal", "group": grp, "tag": tag},
            )
            records.append(rec)
            _log_row(rec)

    return {
        "suite": "bench_multimodal",
        "plan_version": _STANDARD_PLAN_VERSION,
        "code_provenance": prov,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "mil_inner_folds": int(mil_inner_folds),
        "records": records,
    }


def _run_adv_dev_laws(
    suite_name: str,
    dev_laws: Sequence[Any],
    *,
    seed: int = 0,
    mil_inner_folds: int = 3,
    n_draws: int = 2,
) -> dict[str, Any]:
    """Evaluate strictly DEV split of an adversarial healthcare suite under the shared versioned plan."""
    if int(n_draws) <= 0:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}")
    prov = capture_code_provenance()
    print(
        f"=== Running {suite_name} (DEV ONLY, plan={_STANDARD_PLAN_VERSION}, {len(dev_laws)} laws x {n_draws} draws, "
        f"M_in={mil_inner_folds}, GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}) ===",
        flush=True,
    )
    est_by_var = {
        v: _build_estimator(v, mil_inner_folds=mil_inner_folds, n_fold_jobs=5)
        for v in _STANDARD_NOTE_VARIANTS
    }
    records: list[dict[str, Any]] = []
    for law in dev_laws:
        for d in range(int(n_draws)):
            study, truth = law.sample_draw(d)
            has_notes = _study_has_ctx_notes(study)
            est_list = [est_by_var[v] for v in _planned_variants_for_study(has_notes)]
            tag = f"{law.law_id}_d{d}"
            print(
                f"\n--- [{law.identification_stratum}] {tag} ({study.outcome_type}, {study.modality}, "
                f"has_notes={has_notes}, n={study.n_ctx}/{study.n_q}) ---",
                flush=True,
            )
            for est, cfg in est_list:
                _reset_peak_vram()
                t0 = time.perf_counter()
                pred = est.fit_predict(study, seed=seed)
                dt = time.perf_counter() - t0
                vram = _peak_vram_gib()
                pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
                rec = _extract_record(
                    study,
                    pred,
                    truth,
                    method_name=est.name,
                    runtime_sec=dt,
                    peak_vram_gib=vram,
                    seed=seed,
                    estimator_config=cfg,
                    code_provenance=prov,
                    identification_stratum=law.identification_stratum,
                    extra_meta={
                        "suite": suite_name,
                        "law_id": law.law_id,
                        "draw_idx": int(d),
                        "tag": tag,
                    },
                )
                records.append(rec)
                _log_row(rec)

    return {
        "suite": suite_name,
        "plan_version": _STANDARD_PLAN_VERSION,
        "split": "dev",
        "code_provenance": prov,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "mil_inner_folds": int(mil_inner_folds),
        "n_draws": int(n_draws),
        "records": records,
    }


def run_adv_r1_dev(seed: int = 0, mil_inner_folds: int = 3, n_draws: int = 2) -> dict[str, Any]:
    """Evaluate strictly DEV split of Round 1 Adversarial Messy-Healthcare DGPs (NEVER sealed_eval!)."""
    from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import get_adversarial_healthcare_dev_laws

    return _run_adv_dev_laws(
        "adv_r1_dev",
        get_adversarial_healthcare_dev_laws(),
        seed=seed,
        mil_inner_folds=mil_inner_folds,
        n_draws=n_draws,
    )


def run_adv_r2_dev(seed: int = 0, mil_inner_folds: int = 3, n_draws: int = 2) -> dict[str, Any]:
    """Evaluate strictly DEV split of Round 2 Adversarial Messy-Healthcare DGPs (NEVER sealed_eval!)."""
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import get_adversarial_healthcare_r2_dev_laws

    return _run_adv_dev_laws(
        "adv_r2_dev",
        get_adversarial_healthcare_r2_dev_laws(),
        seed=seed,
        mil_inner_folds=mil_inner_folds,
        n_draws=n_draws,
    )


def run_adv_power_dev(seed: int = 0, mil_inner_folds: int = 3, n_draws: int = 2) -> dict[str, Any]:
    """Evaluate strictly DEV split of Power-Calibrated Healthcare DGPs (NEVER sealed_eval!)."""
    from benchmarks.swarm_bench_v1.adversarial_healthcare_power_dgps import get_adversarial_healthcare_power_dev_laws

    return _run_adv_dev_laws(
        "adv_power_dev",
        get_adversarial_healthcare_power_dev_laws(),
        seed=seed,
        mil_inner_folds=mil_inner_folds,
        n_draws=n_draws,
    )


def run_adv_r3_dev(seed: int = 0, mil_inner_folds: int = 3, n_draws: int = 2) -> dict[str, Any]:
    """Evaluate strictly DEV split of Round 3 Unseen-Phrasing Companion DGPs (NEVER sealed_eval!)."""
    from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import (
        get_adversarial_healthcare_r3_dev_laws,
    )

    return _run_adv_dev_laws(
        "adv_r3_dev",
        get_adversarial_healthcare_r3_dev_laws(),
        seed=seed,
        mil_inner_folds=mil_inner_folds,
        n_draws=n_draws,
    )


def run_adv_r4_dev(seed: int = 0, mil_inner_folds: int = 3, n_draws: int = 2) -> dict[str, Any]:
    """Evaluate strictly DEV split of Round 4 Generalization & Support-Stress Companion (NEVER sealed_eval!)."""
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import (
        get_adversarial_healthcare_r4_dev_laws,
    )

    return _run_adv_dev_laws(
        "adv_r4_dev",
        get_adversarial_healthcare_r4_dev_laws(),
        seed=seed,
        mil_inner_folds=mil_inner_folds,
        n_draws=n_draws,
    )


def run_adv_r5_dev(seed: int = 0, mil_inner_folds: int = 3, n_draws: int = 2) -> dict[str, Any]:
    """Evaluate strictly DEV split of Round 5 Fresh Locked Suite (NEVER sealed_eval!)."""
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import (
        get_adversarial_healthcare_r5_dev_laws,
    )

    return _run_adv_dev_laws(
        "adv_r5_dev",
        get_adversarial_healthcare_r5_dev_laws(),
        seed=seed,
        mil_inner_folds=mil_inner_folds,
        n_draws=n_draws,
    )


_CANONICAL_DIGEST_CACHE: dict[tuple[str, int, int, int, int], dict[tuple[str, int, str], str]] = {}
_CANONICAL_TRUTH_CACHE: dict[tuple[str, int, int, int, int], dict[tuple[str, int, str], dict[str, Any]]] = {}


def _truth_check_entry(study: FactualStudy, truth: Any | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "outcome_type": str(study.outcome_type),
        "n_ctx": int(study.n_ctx),
        "n_q": int(study.n_q),
        "has_notes": bool(_study_has_ctx_notes(study)),
    }
    if truth is not None:
        out["ate_true_pop"] = float(truth.ate_pop)
        out["ate_true_query"] = float(truth.ate_query)
        out["outcome_scale"] = float(truth.outcome_scale)
        out["true_cate_sd"] = float(np.std(truth.cate_q))
        out["is_null_cate"] = bool(truth.is_null_cate)
    return out


def build_expected_roster_and_digests_for_suite(
    suite: str,
    *,
    seed: int = 0,
    n_ctx_val: int = 800,
    mil_inner_folds: int = 3,
    n_draws: int = 2,
    include_digests: bool = True,
) -> tuple[list[tuple[str, str, int, str]], dict[tuple[str, int, str], str]]:
    """Build deterministic expected (study_id, method, seed, suite) keys and canonical input_digests."""
    if suite not in _KNOWN_STANDARD_SUITES:
        raise ValueError(f"Unknown standard suite {suite!r}; expected one of {_KNOWN_STANDARD_SUITES}")
    if int(n_draws) <= 0:
        raise ValueError(f"n_draws must be >= 1 for suite {suite!r}, got {n_draws}")
    if int(n_ctx_val) <= 0:
        raise ValueError(f"n_ctx_val must be >= 1 for suite {suite!r}, got {n_ctx_val}")
    if int(mil_inner_folds) < 2:
        raise ValueError(f"mil_inner_folds must be >= 2 for suite {suite!r}, got {mil_inner_folds}")

    note_methods = tuple(_method_name_for_variant(v, mil_inner_folds=mil_inner_folds) for v in _STANDARD_NOTE_VARIANTS)
    nonote_methods = tuple(_method_name_for_variant(v, mil_inner_folds=mil_inner_folds) for v in _STANDARD_NONOTE_VARIANTS)
    keys: list[tuple[str, str, int, str]] = []
    cache_k = (str(suite), int(seed), int(n_ctx_val), int(mil_inner_folds), int(n_draws))
    digests: dict[tuple[str, int, str], str] = {}
    truth_map: dict[tuple[str, int, str], dict[str, Any]] = {}
    if include_digests and cache_k in _CANONICAL_DIGEST_CACHE and cache_k in _CANONICAL_TRUTH_CACHE:
        digests = dict(_CANONICAL_DIGEST_CACHE[cache_k])
        truth_map = dict(_CANONICAL_TRUTH_CACHE[cache_k])
        include_digests_compute = False
    else:
        include_digests_compute = bool(include_digests)

    if suite == "hnscc01_t2_numkm":
        for m in note_methods:
            keys.append(("oci_val_notes_hnscc01_neg", m, int(seed), suite))
        if include_digests_compute:
            specs = [
                s for s in get_external_cohort_specs("standard", n_ctx_val=2000)
                if s.study_id == "oci_val_notes_hnscc01_neg"
            ]
            if specs:
                st = load_factual_study(specs[0])
                digests[(st.study_id, int(seed), suite)] = st.input_digest()
                truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, None)
    elif suite == "oci_other4":
        target_ids = (
            "oci_val_long_dlbcl01_pos",
            "oci_val_long_aml02_null",
            "oci_llm_cervix_q04_v029",
            "oci_llm_myeloma_q03_v049",
            "oci_mm_nsclc_5c5m",
        )
        spec_map = {s.study_id: s for s in get_external_cohort_specs("standard", n_ctx_val=n_ctx_val)}
        for sid in target_ids:
            st = load_factual_study(spec_map[sid])
            if include_digests_compute:
                digests[(st.study_id, int(seed), suite)] = st.input_digest()
                truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, None)
            ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
            for m in ms:
                keys.append((sid, m, int(seed), suite))
    elif suite == "bench_multimodal":
        t1_fast = {s.study_id: s for s in get_tier1_specs("fast_dev")}
        t1_rmst = {s.study_id: s for s in get_tier1_specs("rmst_dev")}
        t1_picks = [
            t1_fast["t1_long_traj_bin"],
            t1_fast["t1_text_neg_bin"],
            t1_fast["t1_mm_z_plus_h"],
            t1_fast["t1_partial_mar"],
            t1_rmst["t1_rmst_inf_cens"],
            t1_rmst["t1_rmst_long"],
            t1_rmst["t1_rmst_null"],
        ]
        for sp in t1_picks:
            st, tr = build_tier1_study(sp)
            if include_digests_compute:
                digests[(st.study_id, int(seed), suite)] = st.input_digest()
                truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
            ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
            for m in ms:
                keys.append((st.study_id, m, int(seed), suite))
        rd_map = {l.law_id: l for l in get_repeated_draw_laws()}
        for lid, nd in [
            ("law06_nonph_diff_censor_rmst", 2),
            ("law07a_notes_only_het", 2),
            ("law07b_notes_only_null", 2),
            ("law08_bin_vis_mar_het", 2),
        ]:
            law = rd_map[lid]
            for d in range(nd):
                st, tr = law.sample_draw(d)
                if include_digests_compute:
                    digests[(st.study_id, int(seed), suite)] = st.input_digest()
                    truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
                ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
                for m in ms:
                    keys.append((st.study_id, m, int(seed), suite))
        tr_map = {l.law_id: l for l in get_numeric_transfer_laws()}
        for lid in (
            "lawT1_transfer_overlap_bin_het",
            "lawT2_transfer_overlap_bin_null",
            "lawT3_transfer_overlap_cont_het",
        ):
            law = tr_map[lid]
            for d in range(2):
                st, tr = law.sample_draw(d)
                if include_digests_compute:
                    digests[(st.study_id, int(seed), suite)] = st.input_digest()
                    truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
                ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
                for m in ms:
                    keys.append((st.study_id, m, int(seed), suite))
    elif suite == "adv_r1_dev":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import get_adversarial_healthcare_dev_laws

        for law in get_adversarial_healthcare_dev_laws():
            for d in range(int(n_draws)):
                st, tr = law.sample_draw(d)
                if include_digests_compute:
                    digests[(st.study_id, int(seed), suite)] = st.input_digest()
                    truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
                ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
                for m in ms:
                    keys.append((st.study_id, m, int(seed), suite))
    elif suite == "adv_r2_dev":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import get_adversarial_healthcare_r2_dev_laws

        for law in get_adversarial_healthcare_r2_dev_laws():
            for d in range(int(n_draws)):
                st, tr = law.sample_draw(d)
                if include_digests_compute:
                    digests[(st.study_id, int(seed), suite)] = st.input_digest()
                    truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
                ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
                for m in ms:
                    keys.append((st.study_id, m, int(seed), suite))
    elif suite == "adv_power_dev":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_power_dgps import (
            get_adversarial_healthcare_power_dev_laws,
        )

        for law in get_adversarial_healthcare_power_dev_laws():
            for d in range(int(n_draws)):
                st, tr = law.sample_draw(d)
                if include_digests_compute:
                    digests[(st.study_id, int(seed), suite)] = st.input_digest()
                    truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
                ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
                for m in ms:
                    keys.append((st.study_id, m, int(seed), suite))
    elif suite == "adv_r3_dev":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import (
            get_adversarial_healthcare_r3_dev_laws,
        )

        for law in get_adversarial_healthcare_r3_dev_laws():
            for d in range(int(n_draws)):
                st, tr = law.sample_draw(d)
                if include_digests_compute:
                    digests[(st.study_id, int(seed), suite)] = st.input_digest()
                    truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
                ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
                for m in ms:
                    keys.append((st.study_id, m, int(seed), suite))
    elif suite == "adv_r4_dev":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import (
            get_adversarial_healthcare_r4_dev_laws,
        )

        for law in get_adversarial_healthcare_r4_dev_laws():
            for d in range(int(n_draws)):
                st, tr = law.sample_draw(d)
                if include_digests_compute:
                    digests[(st.study_id, int(seed), suite)] = st.input_digest()
                    truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
                ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
                for m in ms:
                    keys.append((st.study_id, m, int(seed), suite))
    elif suite == "adv_r5_dev":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import (
            get_adversarial_healthcare_r5_dev_laws,
        )

        for law in get_adversarial_healthcare_r5_dev_laws():
            for d in range(int(n_draws)):
                st, tr = law.sample_draw(d)
                if include_digests_compute:
                    digests[(st.study_id, int(seed), suite)] = st.input_digest()
                    truth_map[(st.study_id, int(seed), suite)] = _truth_check_entry(st, tr)
                ms = note_methods if _study_has_ctx_notes(st) else nonote_methods
                for m in ms:
                    keys.append((st.study_id, m, int(seed), suite))
    if include_digests and digests:
        _CANONICAL_DIGEST_CACHE[cache_k] = dict(digests)
        _CANONICAL_TRUTH_CACHE[cache_k] = dict(truth_map)
    return keys, digests


def build_expected_roster_for_suite(
    suite: str,
    *,
    seed: int = 0,
    n_ctx_val: int = 800,
    mil_inner_folds: int = 3,
    n_draws: int = 2,
) -> list[tuple[str, str, int, str]]:
    """Build deterministic expected (study_id, method, seed, suite) keys for a standard suite."""
    keys, _ = build_expected_roster_and_digests_for_suite(
        suite,
        seed=seed,
        n_ctx_val=n_ctx_val,
        mil_inner_folds=mil_inner_folds,
        n_draws=n_draws,
        include_digests=False,
    )
    return keys


def _validate_and_sig_provenance(prov: Mapping[str, Any] | None, *, context: str) -> tuple[str, ...]:
    """Validate that a code_provenance mapping is complete and build a canonical consistency signature."""
    if not isinstance(prov, Mapping) or not prov:
        raise ValueError(f"Missing required code_provenance stamp in {context}")
    git_head = str(prov.get("git_head") or "").strip()
    git_diff = str(prov.get("git_diff_sha256") or "").strip()
    untracked = str(prov.get("untracked_files_sha256") or "").strip()
    worktree = str(prov.get("worktree_content_sha256") or "").strip()
    if not git_head or not git_diff or not worktree:
        raise ValueError(f"Incomplete git/worktree fields in code_provenance ({context})")
    bm = prov.get("benchmark_manifests")
    if not isinstance(bm, Mapping) or not bm:
        raise ValueError(f"Missing required benchmark_manifests in code_provenance ({context})")
    enc = prov.get("clinical_encoder_provenance")
    if not isinstance(enc, Mapping) or not enc.get("weights_sha256") or not enc.get("tokenizer_sha256"):
        raise ValueError(f"Missing required clinical_encoder_provenance digests in {context}")
    return (
        git_head,
        git_diff,
        untracked,
        worktree,
        json.dumps(dict(bm), sort_keys=True),
        json.dumps(dict(enc), sort_keys=True),
    )


_HEX64_RE = __import__("re").compile(r"^[0-9a-f]{64}$")


def _expected_config_fields_for_method(method: str) -> dict[str, Any] | None:
    """Return full canonical estimator_config expectations bound to a standard method (F49-5 + A0B-4)."""
    m = str(method or "").strip()
    if m == "v35_default":
        return {
            "variant": "v35_default",
            "n_folds": 5,
            "use_neural_text": True,
            "use_neural_text_requested": True,
            "use_neural_text_effective": True,
            "use_neural_numeric": True,
            "use_neural_mil": False,
            "mil_mode": None,
            "mil_inner_folds": None,
            "mil_unfreeze_layers": None,
            "mil_replace_note_embedder": False,
        }
    if m.startswith("v35_mil_t1_sl_repr_m"):
        try:
            mf = int(m.rsplit("_m", 1)[1])
        except ValueError:
            return None
        return {
            "variant": "v35_mil_t1_sl_repr",
            "n_folds": 5,
            "use_neural_text": True,
            "use_neural_text_requested": True,
            "use_neural_text_effective": True,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier1_frozen",
            "mil_integration_mode": "superlearner_repr",
            "mil_repr_dim": 6,
            "mil_inner_folds": mf,
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 0,
            "mil_replace_note_embedder": False,
        }
    if m.startswith("v35_mil_t1_sl_m"):
        try:
            mf = int(m.rsplit("_m", 1)[1])
        except ValueError:
            return None
        return {
            "variant": "v35_mil_t1_sl",
            "n_folds": 5,
            "use_neural_text": True,
            "use_neural_text_requested": True,
            "use_neural_text_effective": True,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier1_frozen",
            "mil_integration_mode": "superlearner",
            "mil_inner_folds": mf,
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 0,
            "mil_replace_note_embedder": False,
        }
    if m.startswith("v35_mil_t1_numkm_m"):
        try:
            mf = int(m.rsplit("_m", 1)[1])
        except ValueError:
            return None
        return {
            "variant": "v35_mil_t1_numkm",
            "n_folds": 5,
            "use_neural_text": False,
            "use_neural_text_requested": True,
            "use_neural_text_effective": False,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier1_frozen",
            "mil_integration_mode": "concat_legacy",
            "mil_inner_folds": mf,
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 0,
            "mil_replace_note_embedder": True,
        }
    if m.startswith("v35_mil_t2_frozen0_numkm_m"):
        try:
            mf = int(m.rsplit("_m", 1)[1])
        except ValueError:
            return None
        return {
            "variant": "v35_mil_t2_frozen0_numkm",
            "n_folds": 5,
            "use_neural_text": False,
            "use_neural_text_requested": True,
            "use_neural_text_effective": False,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier2_unfrozen",
            "mil_integration_mode": "concat_legacy",
            "mil_inner_folds": mf,
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 0,
            "mil_replace_note_embedder": True,
        }
    if m.startswith("v35_mil_t2_numkm_m"):
        try:
            mf = int(m.rsplit("_m", 1)[1])
        except ValueError:
            return None
        return {
            "variant": "v35_mil_t2_numkm",
            "n_folds": 5,
            "use_neural_text": False,
            "use_neural_text_requested": True,
            "use_neural_text_effective": False,
            "use_neural_numeric": True,
            "use_neural_mil": True,
            "mil_mode": "tier2_unfrozen",
            "mil_integration_mode": "concat_legacy",
            "mil_inner_folds": mf,
            "mil_top_k_chunks": 32,
            "mil_unfreeze_layers": 6,
            "mil_replace_note_embedder": True,
        }
    return None


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _validate_record_payload(
    rec: Mapping[str, Any],
    *,
    context: str,
    canonical_truth: Mapping[str, Any] | None = None,
) -> list[str]:
    """Validate record completeness, method config binding, bounds, and score identities (F49-5 + A0B-4)."""
    errs: list[str] = []
    if not isinstance(rec.get("abstained"), bool):
        errs.append(f"missing_bool_abstained:{context}")
        return errs
    pred_sha = rec.get("prediction_sha256")
    if not isinstance(pred_sha, str) or not _HEX64_RE.match(pred_sha.strip().lower()):
        errs.append(f"invalid_prediction_sha256:{context}")
    cfg = rec.get("estimator_config")
    if not isinstance(cfg, Mapping) or not cfg:
        errs.append(f"missing_estimator_config:{context}")
    else:
        exp_cfg = _expected_config_fields_for_method(str(rec.get("method", "")))
        if exp_cfg is not None:
            for ck, cv in exp_cfg.items():
                if ck not in cfg:
                    errs.append(f"missing_method_config_key_{ck}:{context}")
                elif cfg.get(ck) != cv:
                    errs.append(f"method_config_mismatch_{ck}={cfg.get(ck)!r}_expected_{cv!r}:{context}")

    otype = str(rec.get("outcome_type", "")).strip().lower()
    if otype and otype not in ("binary", "continuous", "rmst"):
        errs.append(f"invalid_outcome_type={otype!r}:{context}")

    oscale = rec.get("outcome_scale")
    if oscale is not None:
        if not _is_finite_num(oscale) or float(oscale) <= 0.0:
            errs.append(f"invalid_outcome_scale={oscale!r}:{context}")
            oscale = None
        else:
            oscale = float(oscale)

    sel_alpha = rec.get("selected_alpha")
    if sel_alpha is not None:
        if not _is_finite_num(sel_alpha) or not (0.0 - 1e-9 <= float(sel_alpha) <= 1.0 + 1e-9):
            errs.append(f"invalid_selected_alpha={sel_alpha!r}:{context}")

    for tk in ("ate_true_pop", "ate_true_query"):
        tv = rec.get(tk)
        if tv is not None:
            if not _is_finite_num(tv):
                errs.append(f"non_finite_{tk}:{context}")
            elif otype == "binary" and abs(float(tv)) > 1.0 + 1e-9:
                errs.append(f"binary_{tk}_out_of_range={tv!r}:{context}")
            elif otype == "rmst" and oscale is not None and abs(float(tv)) > oscale + 1e-9:
                errs.append(f"rmst_{tk}_out_of_range={tv!r}:{context}")

    # Cross-check against reconstructed canonical simulator truth when available (Astra 0b017be1 Check 11)
    if canonical_truth is not None:
        if otype and canonical_truth.get("outcome_type") and otype != canonical_truth["outcome_type"]:
            errs.append(f"canonical_outcome_type_mismatch:{context}")
        for ck in ("ate_true_pop", "ate_true_query", "outcome_scale", "true_cate_sd"):
            if ck in canonical_truth:
                rv = rec.get(ck)
                if not _is_finite_num(rv):
                    errs.append(f"missing_or_non_finite_canonical_{ck}:{context}")
                else:
                    tol = 1e-6 * max(1.0, abs(float(canonical_truth[ck])))
                    if abs(float(rv) - float(canonical_truth[ck])) > tol:
                        errs.append(
                            f"canonical_{ck}_mismatch={rv!r}_expected_{canonical_truth[ck]!r}:{context}"
                        )
        # For non-abstained synthetic records with known canonical truth, forbid null-deletion of key scores (#581)
        if "ate_true_pop" in canonical_truth and not rec["abstained"]:
            for req_syn_num in ("pehe", "flat_pehe", "centered_pehe", "selected_alpha", "ate_bias_pop", "ate_abs_err_pop"):
                if not _is_finite_num(rec.get(req_syn_num)):
                    errs.append(f"missing_or_non_finite_synthetic_{req_syn_num}:{context}")
            for req_syn_cov in ("ate_cov_pop", "ate_cov_query"):
                if rec.get(req_syn_cov) is None or not isinstance(rec.get(req_syn_cov), (bool, int, float)):
                    errs.append(f"missing_or_invalid_synthetic_{req_syn_cov}:{context}")

    if rec["abstained"]:
        reason = rec.get("abstention_reason")
        if not isinstance(reason, str) or not reason.strip():
            errs.append(f"missing_abstention_reason:{context}")
        mb = rec.get("manski_ate_bound")
        is_cont_no_domain = otype == "continuous"
        if mb is None and is_cont_no_domain:
            # Continuous outcomes without estimator-supplied domain bounds have no assumption-free Manski bound
            # (distinct from claiming the simulator DGP itself is unbounded).
            pass
        elif not (
            isinstance(mb, (list, tuple))
            and len(mb) == 2
            and all(_is_finite_num(v) for v in mb)
            and float(mb[0]) <= float(mb[1]) + 1e-9
        ):
            errs.append(f"missing_valid_manski_ate_bound:{context}")
        elif rec.get("manski_covers_ate_pop") is not None and _is_finite_num(rec.get("ate_true_pop")):
            exp_mcov = bool(float(mb[0]) - 1e-9 <= float(rec["ate_true_pop"]) <= float(mb[1]) + 1e-9)
            if bool(rec["manski_covers_ate_pop"]) != exp_mcov:
                errs.append(f"manski_covers_ate_pop_mismatch:{context}")
    else:
        nums: dict[str, float] = {}
        for req_num in ("ate_pred", "ate_se", "ate_ci_low", "ate_ci_high"):
            val = rec.get(req_num)
            if not _is_finite_num(val):
                errs.append(f"missing_finite_{req_num}:{context}")
            else:
                nums[req_num] = float(val)
        if len(nums) == 4:
            if nums["ate_se"] < 0.0:
                errs.append(f"negative_ate_se:{context}")
            if nums["ate_ci_low"] > nums["ate_ci_high"] + 1e-9:
                errs.append(f"inverted_ate_ci:{context}")
            if not (nums["ate_ci_low"] - 1e-9 <= nums["ate_pred"] <= nums["ate_ci_high"] + 1e-9):
                errs.append(f"ate_pred_outside_ci:{context}")
            # Verify coverage & bias arithmetic whenever target truths are present
            if _is_finite_num(rec.get("ate_true_pop")):
                tp = float(rec["ate_true_pop"])
                exp_bias = nums["ate_pred"] - tp
                if rec.get("ate_bias_pop") is not None:
                    if not _is_finite_num(rec["ate_bias_pop"]) or abs(float(rec["ate_bias_pop"]) - exp_bias) > 1e-5 * max(1.0, abs(exp_bias)):
                        errs.append(f"ate_bias_pop_mismatch:{context}")
                if rec.get("ate_abs_err_pop") is not None:
                    if not _is_finite_num(rec["ate_abs_err_pop"]) or abs(float(rec["ate_abs_err_pop"]) - abs(exp_bias)) > 1e-5 * max(1.0, abs(exp_bias)):
                        errs.append(f"ate_abs_err_pop_mismatch:{context}")
                if rec.get("ate_cov_pop") is not None:
                    cov_lo = nums["ate_ci_low"] - 1e-9 <= tp <= nums["ate_ci_high"] + 1e-9
                    cov_strict = nums["ate_ci_low"] <= tp <= nums["ate_ci_high"]
                    if not isinstance(rec["ate_cov_pop"], (bool, int, float)):
                        errs.append(f"invalid_ate_cov_pop_type:{context}")
                    elif bool(rec["ate_cov_pop"]) not in (cov_lo, cov_strict):
                        errs.append(f"ate_cov_pop_inconsistent:{context}")
            if _is_finite_num(rec.get("ate_true_query")) and rec.get("ate_cov_query") is not None:
                tq = float(rec["ate_true_query"])
                cov_q_lo = nums["ate_ci_low"] - 1e-9 <= tq <= nums["ate_ci_high"] + 1e-9
                cov_q_strict = nums["ate_ci_low"] <= tq <= nums["ate_ci_high"]
                if not isinstance(rec["ate_cov_query"], (bool, int, float)):
                    errs.append(f"invalid_ate_cov_query_type:{context}")
                elif bool(rec["ate_cov_query"]) not in (cov_q_lo, cov_q_strict):
                    errs.append(f"ate_cov_query_inconsistent:{context}")

        # Non-negativity of error / SD quantities & correlation bounds
        for nn_k in ("pehe", "flat_pehe", "centered_pehe", "pred_cate_sd", "true_cate_sd"):
            nv = rec.get(nn_k)
            if nv is not None and (not _is_finite_num(nv) or float(nv) < -1e-12):
                errs.append(f"negative_or_invalid_{nn_k}={nv!r}:{context}")
        for corr_k in ("ite_r", "ite_spearman", "prop_r", "mu0_r", "mu1_r"):
            cv = rec.get(corr_k)
            if cv is not None and (not _is_finite_num(cv) or abs(float(cv)) > 1.0 + 1e-9):
                errs.append(f"out_of_range_{corr_k}={cv!r}:{context}")

        # Algebraic PEHE & query-mean decompositions
        if all(_is_finite_num(rec.get(k)) for k in ("query_cate_mean_pred", "query_cate_mean_true", "query_cate_mean_bias")):
            q_diff = float(rec["query_cate_mean_pred"]) - float(rec["query_cate_mean_true"])
            if abs(float(rec["query_cate_mean_bias"]) - q_diff) > 1e-5 * max(1.0, abs(q_diff), abs(float(rec["query_cate_mean_true"]))):
                errs.append(f"query_cate_mean_bias_mismatch:{context}")
        if all(_is_finite_num(rec.get(k)) for k in ("pehe", "centered_pehe", "query_cate_mean_bias")):
            lhs = float(rec["pehe"]) ** 2
            rhs = float(rec["centered_pehe"]) ** 2 + float(rec["query_cate_mean_bias"]) ** 2
            if abs(lhs - rhs) > 1e-4 * max(1.0, lhs, rhs):
                errs.append(f"pehe_pythagorean_identity_mismatch:{context}")
        if (
            "ate_pred" in nums
            and all(_is_finite_num(rec.get(k)) for k in ("flat_pehe", "true_cate_sd", "ate_true_query"))
        ):
            lhs_f = float(rec["flat_pehe"]) ** 2
            rhs_f = float(rec["true_cate_sd"]) ** 2 + (nums["ate_pred"] - float(rec["ate_true_query"])) ** 2
            if abs(lhs_f - rhs_f) > 1e-4 * max(1.0, lhs_f, rhs_f):
                errs.append(f"flat_pehe_identity_mismatch:{context}")
        if all(_is_finite_num(rec.get(k)) for k in ("centered_pehe", "pred_cate_sd", "true_cate_sd", "ite_r")):
            sd_p, sd_t, rr = float(rec["pred_cate_sd"]), float(rec["true_cate_sd"]), float(rec["ite_r"])
            lhs_c = float(rec["centered_pehe"]) ** 2
            rhs_c = sd_p * sd_p + sd_t * sd_t - 2.0 * rr * sd_p * sd_t
            if abs(lhs_c - rhs_c) > 1e-3 * max(1.0, lhs_c, abs(rhs_c)):
                errs.append(f"centered_pehe_corr_identity_mismatch:{context}")
    return errs


def merge_parts(
    part_paths: Sequence[Path],
    out_path: Path,
    *,
    allow_mixed_revisions: bool = False,
    expected_keys: Sequence[tuple[str, str, int, str]] | None = None,
    expected_digests_override: Mapping[tuple[str, int, str], str] | None = None,
    allow_incomplete: bool = False,
    verify_canonical_digests: bool = True,
) -> None:
    """Strictly validate roster, provenance, canonical digests, and payloads before emitting RFC-8259 JSON."""
    merged_records: list[dict[str, Any]] = []
    suites_meta: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int, str]] = set()
    study_digests: dict[tuple[str, int], str] = {}
    revisions: set[tuple[str, ...]] = set()
    run_provs: list[dict[str, Any]] = []
    seen_prov_sigs: set[tuple[str, ...]] = set()
    suite_params: dict[str, dict[str, int]] = {}
    part_suites_declared: set[str] = set()
    payload_errors: list[str] = []
    plan_errors: list[str] = []

    for p in part_paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        recs = data.get("records", [])
        part_prov = data.get("code_provenance") or None
        if part_prov is not None:
            sig = _validate_and_sig_provenance(part_prov, context=f"part:{p.name}")
            revisions.add(sig)
            if sig not in seen_prov_sigs:
                seen_prov_sigs.add(sig)
                run_provs.append(part_prov)
        st_name = str(data.get("suite") or "")
        part_plan = data.get("plan_version")
        if st_name in _KNOWN_STANDARD_SUITES:
            if part_plan != _STANDARD_PLAN_VERSION:
                plan_errors.append(
                    f"plan_version_mismatch:{p.name}:got={part_plan!r},expected={_STANDARD_PLAN_VERSION!r}"
                )
        elif part_plan is not None and part_plan != _STANDARD_PLAN_VERSION:
            plan_errors.append(
                f"plan_version_mismatch:{p.name}:got={part_plan!r},expected={_STANDARD_PLAN_VERSION!r}"
            )
        if st_name:
            part_suites_declared.add(st_name)
            sp_cur = suite_params.setdefault(st_name, {})
            if "mil_inner_folds" in data:
                sp_cur["mil_inner_folds"] = int(data["mil_inner_folds"])
            if "n_draws" in data:
                sp_cur["n_draws"] = int(data["n_draws"])
            if "n_ctx_val" in data:
                sp_cur["n_ctx_val"] = int(data["n_ctx_val"])
        for r in recs:
            r_prov = r.get("code_provenance") or part_prov
            rsig = _validate_and_sig_provenance(
                r_prov, context=f"record:{r.get('study_id')}:{r.get('method')} in {p.name}"
            )
            revisions.add(rsig)
            if rsig not in seen_prov_sigs:
                seen_prov_sigs.add(rsig)
                run_provs.append(r_prov)
            enc_prov = r_prov.get("clinical_encoder_provenance", {})
            rec_mil_w = r.get("neural_mil_weights_sha256")
            if rec_mil_w is not None and str(rec_mil_w) != str(enc_prov.get("weights_sha256")):
                raise ValueError(
                    f"Record neural_mil_weights_sha256 ({rec_mil_w}) disagrees with "
                    f"code_provenance.clinical_encoder_provenance.weights_sha256 ({enc_prov.get('weights_sha256')}) in {p.name}"
                )
            r_suite = str(r.get("suite", st_name))
            k = (str(r["study_id"]), str(r["method"]), int(r.get("seed", 0)), r_suite)
            if k in seen_keys:
                raise ValueError(f"Duplicate merged record key {k} in {p}")
            seen_keys.add(k)
            sk = (str(r["study_id"]), int(r.get("seed", 0)))
            dig = str(r.get("input_digest") or "")
            if not dig:
                raise ValueError(f"Missing input_digest for {k} in {p}")
            if sk in study_digests and study_digests[sk] != dig:
                raise ValueError(
                    f"Input digest mismatch for {sk}: {study_digests[sk]} vs {dig} in {p}"
                )
            study_digests[sk] = dig
            payload_errors.extend(_validate_record_payload(r, context=f"{k} in {p.name}"))
            merged_records.append(r)
        suites_meta.append(
            {
                "part_file": p.name,
                "suite": data.get("suite"),
                "n_records": len(recs),
                "cuda_visible_devices": data.get("cuda_visible_devices"),
                "code_provenance": part_prov,
            }
        )

    if len(merged_records) == 0 and not allow_incomplete:
        raise ValueError("Refusing to certify empty merge with 0 records. Pass allow_incomplete=True for recovery output.")

    if len(revisions) == 0:
        raise ValueError("Refusing to certify merge with no validated code_provenance stamps.")

    if len(revisions) > 1 and not allow_mixed_revisions:
        raise ValueError(f"Refusing to merge mixed code/encoder/manifest provenance ({len(revisions)} distinct signatures)")

    if plan_errors and not allow_incomplete:
        raise ValueError(
            f"Refusing to certify merge with {len(plan_errors)} plan_version mismatch(es), "
            f"e.g. {plan_errors[:4]}"
        )

    if payload_errors and not allow_incomplete:
        raise ValueError(
            f"Refusing to certify merge with {len(payload_errors)} invalid/empty record payload(s), "
            f"e.g. {payload_errors[:4]}"
        )

    # Strict suite validation: reject unknown/misspelled suite names unless explicit custom keys+digests supplied
    known_std = set(_KNOWN_STANDARD_SUITES)
    all_suites_seen = {s for s in (part_suites_declared | {str(r.get("suite", "")) for r in merged_records}) if s}
    if expected_keys is not None:
        all_suites_seen |= {str(x[3]) for x in expected_keys if len(x) >= 4 and str(x[3])}
    unknown_suites = sorted(all_suites_seen - known_std)
    if unknown_suites and not (expected_keys is not None and expected_digests_override is not None):
        raise ValueError(
            f"Refusing to certify merge with unknown/misspelled suite(s) {unknown_suites}; "
            f"expected one of {sorted(known_std)}"
        )

    suites_present = sorted(all_suites_seen & known_std)
    seeds_seen = sorted(
        {int(r.get("seed", 0)) for r in merged_records}
        | ({int(x[2]) for x in expected_keys} if expected_keys is not None else set())
    ) or [0]

    # Always reconstruct expected rosters, canonical digests, and canonical truth targets for every standard suite!
    reconstructed_digests: dict[tuple[str, int, str], str] = {}
    reconstructed_truth: dict[tuple[str, int, str], dict[str, Any]] = {}
    canonical_exp_set: set[tuple[str, str, int, str]] = set()
    for s_nm in suites_present:
        sp = suite_params.get(s_nm, {})
        for sd_v in seeds_seen:
            sk_list, sd_map = build_expected_roster_and_digests_for_suite(
                s_nm,
                seed=sd_v,
                n_ctx_val=sp.get("n_ctx_val", 800),
                mil_inner_folds=sp.get("mil_inner_folds", 3),
                n_draws=sp.get("n_draws", 2),
                include_digests=bool(verify_canonical_digests),
            )
            canonical_exp_set.update(sk_list)
            if verify_canonical_digests:
                reconstructed_digests.update(sd_map)
                ck_t = (str(s_nm), int(sd_v), int(sp.get("n_ctx_val", 800)), int(sp.get("mil_inner_folds", 3)), int(sp.get("n_draws", 2)))
                if ck_t in _CANONICAL_TRUTH_CACHE:
                    reconstructed_truth.update(_CANONICAL_TRUTH_CACHE[ck_t])

    # Cross-verify record target truths against reconstructed canonical suite targets (Check 11)
    if verify_canonical_digests and reconstructed_truth:
        for r in merged_records:
            dk = (str(r["study_id"]), int(r.get("seed", 0)), str(r.get("suite", "")))
            ct = reconstructed_truth.get(dk)
            if ct is not None:
                payload_errors.extend(
                    _validate_record_payload(r, context=f"canonical_truth:{dk}", canonical_truth=ct)
                )
        if payload_errors and not allow_incomplete:
            raise ValueError(
                f"Refusing to certify merge with {len(payload_errors)} invalid/inconsistent record payload(s), "
                f"e.g. {payload_errors[:4]}"
            )

    custom_expected_keys_subset = False
    if expected_keys is not None:
        exp_set = {tuple(x) for x in expected_keys}  # type: ignore[misc]
        if canonical_exp_set and exp_set != canonical_exp_set:
            custom_expected_keys_subset = True
    else:
        exp_set = set(canonical_exp_set)
    if len(exp_set) == 0:
        raise ValueError("Refusing to certify merge with empty expected roster (no valid suite or expected_keys).")

    missing_keys = sorted(exp_set - seen_keys)
    unexpected_keys = sorted(seen_keys - exp_set)
    canonical_missing_keys = sorted(canonical_exp_set - seen_keys) if canonical_exp_set else []
    if missing_keys and not allow_incomplete:
        raise ValueError(
            f"Refusing to certify incomplete merge ({len(seen_keys)}/{len(exp_set)} expected records; "
            f"missing {len(missing_keys)}, e.g. {missing_keys[:5]}). Pass allow_incomplete=True for recovery output."
        )
    if unexpected_keys and not allow_incomplete:
        raise ValueError(
            f"Refusing to certify merge with {len(unexpected_keys)} unexpected record key(s), "
            f"e.g. {unexpected_keys[:5]}. Pass allow_incomplete=True for recovery output."
        )

    expected_digests: dict[tuple[str, int, str], str] = dict(reconstructed_digests)
    custom_override_used = False
    if expected_digests_override is not None:
        for ok_k, ok_v in expected_digests_override.items():
            tk = tuple(ok_k)
            sv = str(ok_v)
            if tk in reconstructed_digests and reconstructed_digests[tk] != sv:
                raise ValueError(
                    f"Conflicting expected_digests_override for canonical key {tk}: "
                    f"override={sv}, canonical={reconstructed_digests[tk]}"
                )
            if tk not in reconstructed_digests:
                custom_override_used = True
            expected_digests[tk] = sv  # type: ignore[index]

    canonical_digest_mismatches: list[list[Any]] = []
    unverified_digest_keys: list[list[Any]] = []
    if verify_canonical_digests:
        for r in merged_records:
            dk = (str(r["study_id"]), int(r.get("seed", 0)), str(r.get("suite", "")))
            if dk not in expected_digests:
                unverified_digest_keys.append([dk[0], dk[1], dk[2]])
            elif str(r["input_digest"]) != expected_digests[dk]:
                canonical_digest_mismatches.append([dk[0], dk[1], dk[2], str(r["input_digest"]), expected_digests[dk]])
        if unverified_digest_keys and not allow_incomplete:
            raise ValueError(
                f"Cannot verify canonical input_digest for {len(unverified_digest_keys)} record(s), "
                f"e.g. {unverified_digest_keys[:4]}"
            )
        if canonical_digest_mismatches and not allow_incomplete:
            bad0 = canonical_digest_mismatches[0]
            raise ValueError(
                f"Canonical input_digest mismatch for {(bad0[0], bad0[1], bad0[2])}: "
                f"got {bad0[3]}, expected {bad0[4]}"
            )

    provenance_verified = bool(len(revisions) == 1)
    plan_verified = bool(len(plan_errors) == 0)
    digests_verified = bool(
        verify_canonical_digests
        and len(merged_records) > 0
        and len(canonical_digest_mismatches) == 0
        and len(unverified_digest_keys) == 0
    )
    payloads_verified = bool(len(merged_records) > 0 and len(payload_errors) == 0)
    custom_subset_verified = bool(len(exp_set) > 0 and len(missing_keys) == 0 and len(unexpected_keys) == 0)
    full_suite_roster_verified = bool(
        custom_subset_verified
        and (not custom_expected_keys_subset)
        and (len(canonical_missing_keys) == 0)
    )
    roster_verified = bool(full_suite_roster_verified)
    roster_complete = bool(
        full_suite_roster_verified
        and provenance_verified
        and plan_verified
        and digests_verified
        and payloads_verified
        and (not custom_override_used)
    )

    if roster_complete:
        status_str = "complete"
    elif custom_expected_keys_subset and custom_subset_verified and provenance_verified and plan_verified and digests_verified and payloads_verified:
        status_str = "custom_subset"
    elif custom_override_used and custom_subset_verified and provenance_verified and plan_verified and digests_verified and payloads_verified:
        status_str = "custom_override"
    elif allow_incomplete:
        status_str = "incomplete_recovery"
    else:
        status_str = "incomplete"

    merge_prov = capture_code_provenance()
    ident_recs = [r for r in merged_records if r.get("identification_stratum", "identifiable") == "identifiable"]
    partial_recs = [r for r in merged_records if r.get("identification_stratum") == "partial_id_stress"]

    payload = _sanitize_json(
        {
            "schema_version": "multimodal_mil_baseline_v4",
            "plan_version": _STANDARD_PLAN_VERSION,
            "status": status_str,
            "roster_complete": bool(roster_complete),
            "roster_verified": bool(roster_verified),
            "full_suite_roster_verified": bool(full_suite_roster_verified),
            "custom_subset_verified": bool(custom_subset_verified),
            "custom_expected_keys_subset": bool(custom_expected_keys_subset),
            "provenance_verified": bool(provenance_verified),
            "plan_verified": bool(plan_verified),
            "digests_verified": bool(digests_verified),
            "payloads_verified": bool(payloads_verified),
            "custom_override_used": bool(custom_override_used),
            "checks_run": [
                "provenance_consistency",
                "plan_version_verification",
                "record_payload_and_method_binding_validity",
                "canonical_truth_and_score_identity_verification",
                "suite_and_roster_completeness",
                "canonical_input_digest_verification" if verify_canonical_digests else "canonical_input_digest_skipped",
            ],
            "n_expected": int(len(exp_set)),
            "n_canonical_suite_expected": int(len(canonical_exp_set)),
            "missing_expected_keys": [list(x) for x in missing_keys],
            "canonical_missing_keys_count": int(len(canonical_missing_keys)),
            "unexpected_keys": [list(x) for x in unexpected_keys],
            "canonical_digest_mismatches": canonical_digest_mismatches,
            "unverified_digest_keys": unverified_digest_keys,
            "plan_errors": plan_errors,
            "payload_errors": payload_errors,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_provenance": run_provs[0] if len(run_provs) == 1 else run_provs,
            "merge_provenance": merge_prov,
            "code_provenance": merge_prov,
            "suites": suites_meta,
            "n_records": len(merged_records),
            "n_identifiable_records": len(ident_recs),
            "n_partial_id_stress_records": len(partial_recs),
            "records": merged_records,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(
        f"Wrote strict RFC-8259 JSON ({len(merged_records)} records, status={payload['status']}) -> {out_path}",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auditable Multimodal, OCI & Adversarial Dev MIL Evaluator.")
    parser.add_argument(
        "--suite",
        choices=_KNOWN_STANDARD_SUITES,
        default=None,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-ctx-val", type=int, default=800)
    parser.add_argument("--mil-inner-folds", type=int, default=3)
    parser.add_argument("--n-draws", type=int, default=2)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--merge", nargs="+", type=Path, default=None)
    parser.add_argument("--allow-mixed-revisions", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)

    if args.merge:
        merge_parts(
            args.merge,
            args.json_out,
            allow_mixed_revisions=args.allow_mixed_revisions,
            allow_incomplete=args.allow_incomplete,
        )
        return 0

    if args.suite == "hnscc01_t2_numkm":
        res = run_hnscc01_t2_numkm(seed=args.seed, mil_inner_folds=args.mil_inner_folds)
    elif args.suite == "oci_other4":
        res = run_oci_other4(seed=args.seed, n_ctx_val=args.n_ctx_val, mil_inner_folds=args.mil_inner_folds)
    elif args.suite == "bench_multimodal":
        res = run_bench_multimodal(seed=args.seed, mil_inner_folds=args.mil_inner_folds)
    elif args.suite == "adv_r1_dev":
        res = run_adv_r1_dev(seed=args.seed, mil_inner_folds=args.mil_inner_folds, n_draws=args.n_draws)
    elif args.suite == "adv_r2_dev":
        res = run_adv_r2_dev(seed=args.seed, mil_inner_folds=args.mil_inner_folds, n_draws=args.n_draws)
    elif args.suite == "adv_power_dev":
        res = run_adv_power_dev(seed=args.seed, mil_inner_folds=args.mil_inner_folds, n_draws=args.n_draws)
    elif args.suite == "adv_r3_dev":
        res = run_adv_r3_dev(seed=args.seed, mil_inner_folds=args.mil_inner_folds, n_draws=args.n_draws)
    elif args.suite == "adv_r4_dev":
        res = run_adv_r4_dev(seed=args.seed, mil_inner_folds=args.mil_inner_folds, n_draws=args.n_draws)
    elif args.suite == "adv_r5_dev":
        res = run_adv_r5_dev(seed=args.seed, mil_inner_folds=args.mil_inner_folds, n_draws=args.n_draws)
    else:
        raise SystemExit("Must pass either --suite or --merge")

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(res), indent=2, allow_nan=False) + "\n"
    args.json_out.write_text(text, encoding="utf-8")
    print(f"Saved strict JSON -> {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
