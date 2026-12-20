"""Phase B Paired GPU-1 1-Factor Attribution Evaluation for UnifiedCausalPipelineV32.

Compares four cleanly separated configurations on IDENTICAL draws:
  1. ``v3_1_lex_cpu``       : UnifiedCausalPipelineV31(use_neural_text=False)
  2. ``v3_1_gpu_meanpool``  : UnifiedCausalPipelineV31(use_neural_text=True, neural_device="cuda")
  3. ``v3_2_gpu_nonumkm``   : UnifiedCausalPipelineV32(use_neural_text=True, use_neural_numeric=False, neural_device="cuda")
  4. ``v3_2_gpu_numkm``     : UnifiedCausalPipelineV32(use_neural_text=True, use_neural_numeric=True, neural_device="cuda")

Suites:
  - ``--mode numeric_notes``: All 3 new paraphrased numeric-note laws (lawN1, lawN2, lawN3,
    R=10 draws each, draw_offset=0) + existing non-numeric law07a/law07b (R=10 draws each,
    draw_offset=10000) -> ``docs/swarm/results_v32_numeric_notes.json``.
  - ``--mode external_oci``: 9 visible numeric-rich external OCI cohorts (``heldout_val``:
    aml02_null, dlbcl01, hnscc01; ``llm_eval``: 4 cohorts; ``example_multimodal``: 2 cohorts)
    using strict 2-stage blinded loading (ZERO touch of ``fm_heldout/``) ->
    ``docs/swarm/results_v32_external_oci.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np

from benchmarks.swarm_bench_v1.metrics import aggregate_results, score_prediction
from benchmarks.swarm_bench_v1.numeric_notes_eval import get_numeric_note_laws
from benchmarks.swarm_bench_v1.repeated_draw_eval import (
    RepeatedDrawLaw,
    get_repeated_draw_laws,
    paired_method_comparison,
    summarize_repeated_law,
)
from oci.swarm_pipeline.schema import CausalEstimator, CausalPrediction

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NUMERIC_OUT = REPO_ROOT / "docs" / "swarm" / "results_v32_numeric_notes.json"
DEFAULT_EXTERNAL_OUT = REPO_ROOT / "docs" / "swarm" / "results_v32_external_oci.json"

EXTERNAL_SOURCES_TARGET: tuple[str, ...] = (
    "heldout_val",
    "llm_eval",
    "example_multimodal",
)


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _make_v32_ablation_estimators(*, neural_device: str = "cuda") -> list[CausalEstimator]:
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV31, UnifiedCausalPipelineV32

    e1 = UnifiedCausalPipelineV31(use_neural_text=False)
    e1.name = "v3_1_lex_cpu"

    e2 = UnifiedCausalPipelineV31(use_neural_text=True, neural_device=neural_device)
    e2.name = "v3_1_gpu_meanpool"

    e3 = UnifiedCausalPipelineV32(
        use_neural_text=True,
        use_neural_numeric=False,
        neural_device=neural_device,
    )
    e3.name = "v3_2_gpu_nonumkm"

    e4 = UnifiedCausalPipelineV32(
        use_neural_text=True,
        use_neural_numeric=True,
        neural_device=neural_device,
    )
    e4.name = "v3_2_gpu_numkm"

    return [e1, e2, e3, e4]


def _extract_v32_extra(pred: CausalPrediction) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(pred.extra, Mapping):
        return out
    for k in (
        "tmle_boundary_hit",
        "tmle_score_residual",
        "neural_text_active",
        "neural_model_path",
        "neural_weights_sha256",
        "neural_device_used",
        "neural_fallback_reason",
        "neural_numeric_active",
        "neural_numeric_model",
        "neural_numeric_weights_sha256",
        "neural_numeric_device",
        "neural_numeric_fallback_reason",
        "n_num_km_clusters_mean",
        "n_unique_masked_templates",
        "num_km_mean_coverage",
        "n_text_num_neural_cols_mean",
        "cate_gate_bonferroni",
        "cate_gate_z_eff",
        "ess_ate",
        "selected_alpha",
        "oof_gate_margin",
    ):
        if k in pred.extra:
            val = pred.extra[k]
            if isinstance(val, (bool, int, float, str)) or val is None:
                out[k] = val
    return out


def _prewarm_whole_note_cache(estimators: Sequence[CausalEstimator], studies: Sequence[Any]) -> dict[str, Any]:
    """Pre-encode unique whole notes ONCE into FrozenClinicalNoteEmbedder's pure content-hash cache."""
    import torch

    gpu_est = next((e for e in estimators if getattr(e, "use_neural_text", False)), None)
    if gpu_est is None or not studies or not torch.cuda.is_available():
        return {}
    unique_texts: list[str] = []
    seen: set[str] = set()
    first_with_notes = None
    for st in studies:
        hs = tuple(st.histories_ctx or ()) + tuple(st.histories_q or ())
        if hs and first_with_notes is None:
            first_with_notes = st
        for h in hs:
            for nt in h.notes:
                if nt.text not in seen:
                    seen.add(nt.text)
                    unique_texts.append(nt.text)
    if first_with_notes is None or not unique_texts:
        return {}
    torch.cuda.reset_peak_memory_stats()
    res_prov = gpu_est._resolve_note_embedder_with_provenance(first_with_notes)
    if not res_prov.active or res_prov.embedder is None:
        return {"whole_note_prewarm_active": False, "fallback_reason": res_prov.fallback_reason}
    t0 = time.perf_counter()
    print(f"[v32_eval] Pre-encoding {len(unique_texts)} unique whole notes on GPU-1...", flush=True)
    res_prov.embedder.encode_texts(unique_texts)
    peak_alloc = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    peak_resv = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
    dt = time.perf_counter() - t0
    print(
        f"[v32_eval] Whole-note GPU-1 encode done in {dt:.1f}s | peak_alloc={peak_alloc:.1f} MiB, peak_resv={peak_resv:.1f} MiB",
        flush=True,
    )
    return {
        "whole_note_prewarm_active": True,
        "n_unique_whole_notes": len(unique_texts),
        "encode_sec": round(dt, 2),
        "peak_vram_allocated_mib": round(peak_alloc, 2),
        "peak_vram_reserved_mib": round(peak_resv, 2),
        "weights_sha256": res_prov.weights_sha256,
    }


def _augment_summary(base: dict[str, Any], rows: Sequence[Mapping[str, Any]], law: RepeatedDrawLaw) -> dict[str, Any]:
    out = dict(base)
    if not rows:
        return out
    out["runtime_sec_mean"] = float(np.mean([r["runtime_sec"] for r in rows]))
    out["arm_rmse_mean"] = float(np.mean([r["arm_rmse"] for r in rows]))
    if not law.is_null_cate:
        sse = float(sum(r["het_sse_norm"] for r in rows if np.isfinite(r["het_sse_norm"])))
        sst = float(sum(r["het_sst_norm"] for r in rows if np.isfinite(r["het_sst_norm"])))
        out["pooled_het_skill"] = float(1.0 - sse / sst) if sst > 1e-12 else float("nan")
        out["macro_het_skill"] = out.get("het_skill_mean", float("nan"))
    for ek, ok in (
        ("n_num_km_clusters_mean", "n_num_km_clusters_mean"),
        ("num_km_mean_coverage", "num_km_mean_coverage_mean"),
        ("n_text_num_neural_cols_mean", "n_text_num_neural_cols_mean"),
        ("n_unique_masked_templates", "n_unique_masked_templates_mean"),
        ("cate_gate_z_eff", "cate_gate_z_eff_mean"),
    ):
        vals = [float(r[ek]) for r in rows if ek in r and r[ek] is not None and np.isfinite(r[ek])]
        if vals:
            out[ok] = float(np.mean(vals))
    for fk, ok in (("neural_text_active", "neural_text_active_rate"), ("neural_numeric_active", "neural_numeric_active_rate")):
        if any(fk in r for r in rows):
            out[ok] = float(np.mean([bool(r.get(fk, False)) for r in rows]))
    return out


def run_numeric_notes_suite(*, out_path: Path, reps: int = 10, seed: int = 0) -> dict[str, Any]:
    """Run paired 4-method GPU-1 ablation across lawN1/N2/N3 (offset 0) + law07a/07b (offset +10000)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available — pin CUDA_VISIBLE_DEVICES=1 for V3.2 GPU-1 ablation")

    t_all = time.perf_counter()
    dev_name = torch.cuda.get_device_name(0)
    estimators = _make_v32_ablation_estimators(neural_device="cuda")

    rd_map = {lw.law_id: lw for lw in get_repeated_draw_laws()}
    law_plan: list[tuple[RepeatedDrawLaw, int, int]] = [
        (lw, 0, reps) for lw in get_numeric_note_laws()
    ] + [
        (rd_map["law07a_notes_only_het"], 10000, reps),
        (rd_map["law07b_notes_only_null"], 10000, reps),
    ]

    # Pre-draw identical studies across all laws & pre-warm whole-note cache once
    all_draws: dict[str, list[tuple[Any, Any]]] = {}
    all_studies: list[Any] = []
    laws_meta: dict[str, dict[str, Any]] = {}
    for law, offset, R in law_plan:
        draws = [law.sample_draw(offset + d) for d in range(R)]
        all_draws[law.law_id] = draws
        all_studies.extend(st for st, _ in draws)
        laws_meta[law.law_id] = {
            "concealed_prefix": law.concealed_prefix,
            "description": law.description,
            "identification_stratum": law.identification_stratum,
            "outcome_type": law.outcome_type,
            "modality": law.modality,
            "n_ctx": law.n_ctx,
            "n_q": law.n_q,
            "reps": R,
            "draw_offset": offset,
            "is_null_cate": law.is_null_cate,
        }

    prewarm_info = _prewarm_whole_note_cache(estimators, all_studies)
    torch.cuda.reset_peak_memory_stats()

    summary_by_law: dict[str, dict[str, dict[str, Any]]] = {}
    per_draw_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    peak_alloc_mib = float(prewarm_info.get("peak_vram_allocated_mib", 0.0))
    peak_resv_mib = float(prewarm_info.get("peak_vram_reserved_mib", 0.0))

    for law, offset, R in law_plan:
        draws = all_draws[law.law_id]
        summary_by_law[law.law_id] = {}
        per_draw_rows[law.law_id] = {}
        print(f"[v32_eval] Running {law.law_id} (R={R}, offset={offset})...", flush=True)
        for est in estimators:
            rows: list[dict[str, Any]] = []
            t_m = time.perf_counter()
            for d_idx, (study, truth) in enumerate(draws):
                study.validate()
                ts = time.perf_counter()
                pred = est.fit_predict(study, seed=seed)
                dt = time.perf_counter() - ts
                row = score_prediction(pred, truth, method_name=est.name)
                row["draw_idx"] = offset + d_idx
                row["input_digest"] = study.input_digest()
                row["runtime_sec"] = float(dt)
                row.update(_extract_v32_extra(pred))
                rows.append(row)
                peak_alloc_mib = max(peak_alloc_mib, float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)))
                peak_resv_mib = max(peak_resv_mib, float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)))
            dt_m = time.perf_counter() - t_m
            sm = _augment_summary(summarize_repeated_law(rows, law), rows, law)
            summary_by_law[law.law_id][est.name] = sm
            per_draw_rows[law.law_id][est.name] = rows
            print(
                f"  -> {law.law_id:30s} | {est.name:18s} | bias={sm['ate_bias_mean']:+.4f} "
                f"| cov={sm['ate_cov95_pop']:.3f} | pehe={sm['pehe_mean']:.4f} "
                f"| gate={sm['gate_open_rate']:.2f} | {dt_m:.1f}s",
                flush=True,
            )

    paired = {
        "v3_2_numkm_vs_v3_2_nonumkm": paired_method_comparison({"per_draw_rows": per_draw_rows}, "v3_2_gpu_numkm", "v3_2_gpu_nonumkm"),
        "v3_2_numkm_vs_v3_1_gpu": paired_method_comparison({"per_draw_rows": per_draw_rows}, "v3_2_gpu_numkm", "v3_1_gpu_meanpool"),
        "v3_2_numkm_vs_v3_1_lex": paired_method_comparison({"per_draw_rows": per_draw_rows}, "v3_2_gpu_numkm", "v3_1_lex_cpu"),
        "v3_2_nonumkm_vs_v3_1_gpu": paired_method_comparison({"per_draw_rows": per_draw_rows}, "v3_2_gpu_nonumkm", "v3_1_gpu_meanpool"),
    }

    # Capture provenance snapshot from lawN1 draw 0 of v3_2_gpu_numkm
    v32_r0 = per_draw_rows["lawN1_paraphrased_num_het"]["v3_2_gpu_numkm"][0]
    provenance = {
        "cuda_device_name": dev_name,
        "peak_vram_allocated_mib": round(peak_alloc_mib, 2),
        "peak_vram_reserved_mib": round(peak_resv_mib, 2),
        "whole_note_prewarm": prewarm_info,
        "v3_2_sample_extra": {
            k: v32_r0.get(k)
            for k in (
                "neural_text_active",
                "neural_model_path",
                "neural_weights_sha256",
                "neural_device_used",
                "neural_numeric_active",
                "neural_numeric_model",
                "neural_numeric_weights_sha256",
                "neural_numeric_device",
                "neural_numeric_fallback_reason",
                "n_num_km_clusters_mean",
                "n_unique_masked_templates",
                "num_km_mean_coverage",
                "n_text_num_neural_cols_mean",
                "cate_gate_bonferroni",
                "cate_gate_z_eff",
            )
        },
    }

    final = {
        "schema_version": "v32_numeric_notes_eval_v1",
        "git_head": _git_head(),
        "seed": seed,
        "runtime_sec": round(time.perf_counter() - t_all, 2),
        "methods": [e.name for e in estimators],
        "gpu_provenance": provenance,
        "laws_meta": laws_meta,
        "summary_by_law": summary_by_law,
        "paired_comparisons": paired,
        "per_draw_rows": per_draw_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[v32_eval] Wrote {out_path} (peak_vram_alloc={peak_alloc_mib:.1f} MiB, resv={peak_resv_mib:.1f} MiB)", flush=True)
    return final


def run_external_oci_suite(*, out_path: Path, seed: int = 0) -> dict[str, Any]:
    """Run strict 2-stage blinded 4-method GPU-1 ablation on 9 visible numeric-rich OCI cohorts."""
    import torch
    from scripts.swarm.eval_external_oci_cohorts import (
        get_external_cohort_specs,
        load_external_factual_study,
        load_external_oracle_truth,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available — pin CUDA_VISIBLE_DEVICES=1 for V3.2 GPU-1 external eval")

    t_all = time.perf_counter()
    dev_name = torch.cuda.get_device_name(0)
    estimators = _make_v32_ablation_estimators(neural_device="cuda")
    specs = [
        sp for sp in get_external_cohort_specs("standard")
        if sp.source in EXTERNAL_SOURCES_TARGET
    ]
    print(f"[v32_ext] Loaded {len(specs)} visible external cohorts (ZERO fm_heldout access):", [s.study_id for s in specs], flush=True)

    # Stage 1: Load ONLY factual studies and freeze all predictions BEFORE loading any oracle!
    factual_studies = {sp.study_id: load_external_factual_study(sp) for sp in specs}
    prewarm_info = _prewarm_whole_note_cache(estimators, list(factual_studies.values()))
    torch.cuda.reset_peak_memory_stats()

    frozen_preds: dict[str, dict[str, tuple[CausalPrediction, float]]] = {}
    peak_alloc_mib = float(prewarm_info.get("peak_vram_allocated_mib", 0.0))
    peak_resv_mib = float(prewarm_info.get("peak_vram_reserved_mib", 0.0))

    for sp in specs:
        st = factual_studies[sp.study_id]
        st.validate()
        frozen_preds[sp.study_id] = {}
        print(f"[v32_ext] Stage 1 predicting {sp.study_id} ({sp.source}, n_ctx={st.n_ctx}, n_q={st.n_q})...", flush=True)
        for est in estimators:
            ts = time.perf_counter()
            pred = est.fit_predict(st, seed=seed)
            dt = time.perf_counter() - ts
            pred.validate(st.n_q, st.outcome_type, horizon=st.rmst_horizon)
            frozen_preds[sp.study_id][est.name] = (pred, float(dt))
            peak_alloc_mib = max(peak_alloc_mib, float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)))
            peak_resv_mib = max(peak_resv_mib, float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)))
            print(f"  -> {sp.study_id:30s} | {est.name:18s} | ate={pred.ate:+.4f}±{pred.ate_se:.4f} | {dt:.1f}s", flush=True)

    # Stage 2: Load oracles ONLY AFTER all predictions are frozen!
    all_rows: list[dict[str, Any]] = []
    by_study: dict[str, dict[str, dict[str, Any]]] = {}
    for sp in specs:
        truth = load_external_oracle_truth(sp)
        by_study[sp.study_id] = {}
        for est in estimators:
            pred, dt = frozen_preds[sp.study_id][est.name]
            row = score_prediction(pred, truth, method_name=est.name)
            row["source"] = sp.source
            row["runtime_sec"] = dt
            row.update(_extract_v32_extra(pred))
            all_rows.append(row)
            by_study[sp.study_id][est.name] = row

    agg = aggregate_results(all_rows)
    final = {
        "schema_version": "v32_external_oci_eval_v1",
        "git_head": _git_head(),
        "seed": seed,
        "runtime_sec": round(time.perf_counter() - t_all, 2),
        "methods": [e.name for e in estimators],
        "cohorts": [
            {"study_id": sp.study_id, "source": sp.source, "regime": sp.regime, "modality": sp.modality, "description": sp.description}
            for sp in specs
        ],
        "gpu_provenance": {
            "cuda_device_name": dev_name,
            "peak_vram_allocated_mib": round(peak_alloc_mib, 2),
            "peak_vram_reserved_mib": round(peak_resv_mib, 2),
            "whole_note_prewarm": prewarm_info,
        },
        "aggregate": agg,
        "by_study": by_study,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[v32_ext] Wrote {out_path} ({len(specs)} cohorts, peak_vram_alloc={peak_alloc_mib:.1f} MiB)", flush=True)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V3.2 paired GPU-1 1-factor attribution evaluations")
    parser.add_argument("--mode", choices=("numeric_notes", "external_oci", "both"), default="both")
    parser.add_argument("--numeric-out", type=Path, default=DEFAULT_NUMERIC_OUT)
    parser.add_argument("--external-out", type=Path, default=DEFAULT_EXTERNAL_OUT)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.mode in ("numeric_notes", "both"):
        run_numeric_notes_suite(out_path=args.numeric_out, reps=args.reps, seed=args.seed)
    if args.mode in ("external_oci", "both"):
        run_external_oci_suite(out_path=args.external_out, seed=args.seed)


if __name__ == "__main__":
    main()
