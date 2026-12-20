"""Phase B Paired GPU-1 2x2 Factorial Attribution Evaluation for UnifiedCausalPipelineV32.

Supports clean single-threaded sharding (`--laws`, `--cohorts`), incremental
per-(law, method) / per-(cohort, method) JSON checkpointing, strict
(law_id, draw_idx, input_digest) keyed pairing, and clean merge verification.

Full 2x2 factorial over {NumKM off/on} x {gate 4x / 1-ray} + CPU lexical baseline:
  1. ``v3_1_lex_cpu``       : UnifiedCausalPipelineV31(use_neural_text=False)
  2. ``v3_1_gpu_meanpool``  : UnifiedCausalPipelineV31(use_neural_text=True, neural_device="cuda")          [NumKM=off, gate=4x]
  3. ``v3_2_gpu_nonumkm``   : UnifiedCausalPipelineV32(use_neural_text=True, use_neural_numeric=False, cate_gate_bonferroni=1) [NumKM=off, gate=1-ray]
  4. ``v3_2_gpu_numkm_4x``  : UnifiedCausalPipelineV32(use_neural_text=True, use_neural_numeric=True,  cate_gate_bonferroni=4) [NumKM=on,  gate=4x]
  5. ``v3_2_gpu_numkm``     : UnifiedCausalPipelineV32(use_neural_text=True, use_neural_numeric=True,  cate_gate_bonferroni=1) [NumKM=on,  gate=1-ray]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np

from benchmarks.swarm_bench_v1.metrics import aggregate_results, score_prediction
from benchmarks.swarm_bench_v1.numeric_notes_eval import get_numeric_note_laws
from benchmarks.swarm_bench_v1.repeated_draw_eval import (
    RepeatedDrawLaw,
    get_repeated_draw_laws,
    summarize_repeated_law,
)
from oci.swarm_pipeline.schema import (
    CausalEstimator,
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NUMERIC_OUT = REPO_ROOT / "docs" / "swarm" / "results_v32_numeric_notes.json"
DEFAULT_EXTERNAL_OUT = REPO_ROOT / "docs" / "swarm" / "results_v32_external_oci.json"

EXTERNAL_SOURCES_TARGET: tuple[str, ...] = (
    "heldout_val",
    "llm_eval",
    "example_multimodal",
)

ALL_NUMERIC_LAW_ORDER: tuple[str, ...] = (
    "lawN1_paraphrased_num_het",
    "lawN2_paraphrased_num_null",
    "lawN3_paraphrased_num_cont_het",
    "law07a_notes_only_het",
    "law07b_notes_only_null",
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
        cate_gate_bonferroni=1,
        neural_device=neural_device,
    )
    e3.name = "v3_2_gpu_nonumkm"

    e4 = UnifiedCausalPipelineV32(
        use_neural_text=True,
        use_neural_numeric=True,
        cate_gate_bonferroni=4,
        neural_device=neural_device,
    )
    e4.name = "v3_2_gpu_numkm_4x"

    e5 = UnifiedCausalPipelineV32(
        use_neural_text=True,
        use_neural_numeric=True,
        cate_gate_bonferroni=1,
        neural_device=neural_device,
    )
    e5.name = "v3_2_gpu_numkm"

    return [e1, e2, e3, e4, e5]


def _extract_v32_extra(pred: CausalPrediction) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(pred.extra, Mapping):
        return out
    for k in (
        "tmle_boundary_hit",
        "tmle_boundary_infeasible",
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
        "n_folds_using_neural_numeric",
        "cate_gate_bonferroni",
        "cate_gate_z_eff",
        "ess_ate",
        "selected_alpha",
        "alpha_open",
        "cate_nonflat_after_proj",
        "oof_gate_margin",
        "abstained",
        "abstention_reason",
    ):
        if k in pred.extra:
            val = pred.extra[k]
            if isinstance(val, (bool, int, float, str)) or val is None:
                out[k] = val
    return out


def _paired_by_key(
    per_draw_rows: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    method_a: str,
    method_b: str,
) -> dict[str, dict[str, Any]]:
    """Pair same-draw metrics STRICTLY by (law_id, draw_idx, input_digest) — never positional zip."""
    out: dict[str, dict[str, Any]] = {}
    for law_id, mmap in per_draw_rows.items():
        if method_a not in mmap or method_b not in mmap:
            continue
        idx_a = {(int(r["draw_idx"]), str(r["input_digest"])): r for r in mmap[method_a]}
        idx_b = {(int(r["draw_idx"]), str(r["input_digest"])): r for r in mmap[method_b]}
        if len(idx_a) != len(mmap[method_a]) or len(idx_b) != len(mmap[method_b]):
            raise RuntimeError(f"Duplicate (draw_idx, input_digest) keys on {law_id}")
        common = sorted(set(idx_a) & set(idx_b))
        if not common:
            raise RuntimeError(f"Zero matching (draw_idx, input_digest) pairs for {method_a} vs {method_b} on {law_id}")
        R = len(common)
        scale = float(idx_a[common[0]]["outcome_scale"])
        pehe_diff = np.array([idx_a[k]["pehe"] - idx_b[k]["pehe"] for k in common], dtype=np.float64)
        abs_ate_diff = np.array(
            [abs(idx_a[k]["ate_bias_pop"]) - abs(idx_b[k]["ate_bias_pop"]) for k in common],
            dtype=np.float64,
        )
        cov_diff = np.array(
            [float(idx_a[k]["ate_ci_covered_pop"]) - float(idx_b[k]["ate_ci_covered_pop"]) for k in common],
            dtype=np.float64,
        )
        tol = 1e-10 * scale
        out[law_id] = {
            "n_draws": R,
            "pehe_diff_mean": float(np.mean(pehe_diff)),
            "pehe_diff_mc_se": float(np.std(pehe_diff, ddof=1) / math.sqrt(R)) if R >= 2 else float("nan"),
            "pehe_a_wins": int(np.sum(pehe_diff < -tol)),
            "pehe_ties": int(np.sum(np.abs(pehe_diff) <= tol)),
            "pehe_b_wins": int(np.sum(pehe_diff > tol)),
            "abs_ate_err_diff_mean": float(np.mean(abs_ate_diff)),
            "abs_ate_err_diff_mc_se": float(np.std(abs_ate_diff, ddof=1) / math.sqrt(R)) if R >= 2 else float("nan"),
            "cov95_diff_mean": float(np.mean(cov_diff)),
            "cov95_diff_mc_se": float(np.std(cov_diff, ddof=1) / math.sqrt(R)) if R >= 2 else float("nan"),
        }
    return out


def _convert_law_n1_query_units(text: str) -> str:
    """Convert Lexicon E query note units (cells/uL or /uL -> K/uL, cm -> mm) preserving clinical meaning."""
    def _plt_sub(m: re.Match[str]) -> str:
        val = float(m.group(1).replace(",", ""))
        return f"{val / 1000.0:.1f} K/uL"

    out = re.sub(
        r"(?<!-)\b([1-9][0-9]{1,2},[0-9]{3})\s*(?:cells/uL|/uL|per microliter|per uL)(?!-)",
        _plt_sub,
        text,
    )

    def _cm_sub(m: re.Match[str]) -> str:
        val = float(m.group(1))
        return f"{val * 10.0:.0f} mm"

    out = re.sub(r"\b([0-9]+(?:\.[0-9]+)?)\s*cm\b", _cm_sub, out)
    return out


def _make_unit_converted_query_study(study: FactualStudy) -> FactualStudy:
    """Return a copy of FactualStudy with ONLY query note units converted (context untouched)."""
    assert study.histories_q is not None
    conv_q = tuple(
        PatientHistory(
            notes=tuple(
                PatientNote(day=nt.day, note_type=nt.note_type, text=_convert_law_n1_query_units(nt.text))
                for nt in h.notes
            ),
            labs=h.labs,
            vitals=h.vitals,
            pros=h.pros,
        )
        for h in study.histories_q
    )
    return FactualStudy(
        study_id=study.study_id + "_uconv",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=study.X_manual_q,
        manual_feature_names=study.manual_feature_names,
        histories_ctx=study.histories_ctx,
        histories_q=conv_q,
    )


def _prewarm_whole_note_cache(estimators: Sequence[CausalEstimator], studies: Sequence[Any]) -> dict[str, Any]:
    """Pre-encode unique whole notes (raw + unit-canonicalized) ONCE into pure content-hash cache."""
    import torch
    from oci.swarm_pipeline.neural_numeric import canonicalize_study_notes_units

    torch.set_num_threads(1)
    gpu_est = next((e for e in estimators if getattr(e, "use_neural_text", False)), None)
    if gpu_est is None or not studies or not torch.cuda.is_available():
        return {}
    unique_texts: list[str] = []
    seen: set[str] = set()
    first_with_notes = None
    for st in studies:
        for st_var in (st, canonicalize_study_notes_units(st)):
            hs = tuple(st_var.histories_ctx or ()) + tuple(st_var.histories_q or ())
            if hs and first_with_notes is None:
                first_with_notes = st_var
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
    torch.cuda.empty_cache()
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
    out["nonflat_cate_rate"] = float(out.get("gate_open_rate", float("nan")))
    if any("selected_alpha" in r for r in rows):
        out["alpha_open_rate"] = float(np.mean([float(r.get("selected_alpha", 0.0)) > 0.0 for r in rows]))
    elif any("alpha_open" in r for r in rows):
        out["alpha_open_rate"] = float(np.mean([bool(r.get("alpha_open", False)) for r in rows]))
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
        ("n_folds_using_neural_numeric", "n_folds_using_neural_numeric_mean"),
        ("cate_gate_z_eff", "cate_gate_z_eff_mean"),
    ):
        vals = [float(r[ek]) for r in rows if ek in r and r[ek] is not None and np.isfinite(r[ek])]
        if vals:
            out[ok] = float(np.mean(vals))
    for fk, ok in (("neural_text_active", "neural_text_active_rate"), ("neural_numeric_active", "neural_numeric_active_rate")):
        if any(fk in r for r in rows):
            out[ok] = float(np.mean([bool(r.get(fk, False)) for r in rows]))
    return out


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_numeric_notes_suite(
    *,
    out_path: Path,
    law_filter: Sequence[str] | None = None,
    reps: int = 10,
    uconv_reps: int = 5,
    seed: int = 0,
    stagger_sec: float = 0.0,
) -> dict[str, Any]:
    """Run paired 5-method 2x2 GPU-1 ablation across selected numeric/notes laws with incremental checkpoints."""
    import torch

    if stagger_sec > 0.0:
        time.sleep(float(stagger_sec))
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available — pin CUDA_VISIBLE_DEVICES=1 for V3.2 GPU-1 ablation")

    t_all = time.perf_counter()
    dev_name = torch.cuda.get_device_name(0)
    estimators = _make_v32_ablation_estimators(neural_device="cuda")

    rd_map = {lw.law_id: lw for lw in get_repeated_draw_laws()}
    full_plan: list[tuple[RepeatedDrawLaw, int, int]] = [
        (lw, 0, reps) for lw in get_numeric_note_laws()
    ] + [
        (rd_map["law07a_notes_only_het"], 10000, reps),
        (rd_map["law07b_notes_only_null"], 10000, reps),
    ]
    if law_filter:
        want = set(law_filter)
        law_plan = [item for item in full_plan if item[0].law_id in want]
        if not law_plan:
            raise ValueError(f"No matching laws for filter={law_filter!r}")
    else:
        law_plan = full_plan

    all_draws: dict[str, list[tuple[FactualStudy, Any]]] = {}
    all_studies: list[FactualStudy] = []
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

    run_uconv = "lawN1_paraphrased_num_het" in all_draws and uconv_reps > 0
    n_uconv = min(int(uconv_reps), len(all_draws["lawN1_paraphrased_num_het"])) if run_uconv else 0
    uconv_pairs = [
        (_make_unit_converted_query_study(all_draws["lawN1_paraphrased_num_het"][d][0]), all_draws["lawN1_paraphrased_num_het"][d][1])
        for d in range(n_uconv)
    ]
    all_studies.extend(st for st, _ in uconv_pairs)

    prewarm_info = _prewarm_whole_note_cache(estimators, all_studies)
    torch.cuda.reset_peak_memory_stats()

    summary_by_law: dict[str, dict[str, dict[str, Any]]] = {}
    per_draw_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    orig_n1_preds: dict[str, list[CausalPrediction]] = {e.name: [] for e in estimators}
    peak_alloc_mib = float(prewarm_info.get("peak_vram_allocated_mib", 0.0))
    peak_resv_mib = float(prewarm_info.get("peak_vram_reserved_mib", 0.0))
    git_head = _git_head()

    def _build_payload(uconv_res: Mapping[str, Any] | None = None) -> dict[str, Any]:
        paired = {
            "numkm_effect_1ray (v3_2_numkm vs v3_2_nonumkm)": _paired_by_key(per_draw_rows, "v3_2_gpu_numkm", "v3_2_gpu_nonumkm"),
            "numkm_effect_4x (v3_2_numkm_4x vs v3_1_gpu)": _paired_by_key(per_draw_rows, "v3_2_gpu_numkm_4x", "v3_1_gpu_meanpool"),
            "gate_effect_numkm (v3_2_numkm vs v3_2_numkm_4x)": _paired_by_key(per_draw_rows, "v3_2_gpu_numkm", "v3_2_gpu_numkm_4x"),
            "gate_effect_nonumkm (v3_2_nonumkm vs v3_1_gpu)": _paired_by_key(per_draw_rows, "v3_2_gpu_nonumkm", "v3_1_gpu_meanpool"),
            "total_v3_2_vs_v3_1_gpu": _paired_by_key(per_draw_rows, "v3_2_gpu_numkm", "v3_1_gpu_meanpool"),
            "total_v3_2_vs_v3_1_lex": _paired_by_key(per_draw_rows, "v3_2_gpu_numkm", "v3_1_lex_cpu"),
        }
        v32_sample = {}
        for lid in per_draw_rows:
            if "v3_2_gpu_numkm" in per_draw_rows[lid] and per_draw_rows[lid]["v3_2_gpu_numkm"]:
                r0 = per_draw_rows[lid]["v3_2_gpu_numkm"][0]
                v32_sample = {
                    k: r0.get(k)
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
                        "n_folds_using_neural_numeric",
                        "cate_gate_bonferroni",
                        "cate_gate_z_eff",
                    )
                }
                break
        return {
            "schema_version": "v32_numeric_notes_eval_v2",
            "git_head": git_head,
            "seed": seed,
            "runtime_sec": round(time.perf_counter() - t_all, 2),
            "methods": [e.name for e in estimators],
            "gpu_provenance": {
                "cuda_device_name": dev_name,
                "peak_vram_allocated_mib": round(peak_alloc_mib, 2),
                "peak_vram_reserved_mib": round(peak_resv_mib, 2),
                "whole_note_prewarm": prewarm_info,
                "v3_2_sample_extra": v32_sample,
            },
            "laws_meta": laws_meta,
            "summary_by_law": summary_by_law,
            "paired_comparisons": paired,
            "unit_conversion_robustness_lawN1": dict(uconv_res) if uconv_res is not None else {},
            "per_draw_rows": per_draw_rows,
        }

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
                if law.law_id == "lawN1_paraphrased_num_het" and d_idx < n_uconv:
                    orig_n1_preds[est.name].append(pred)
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
                f"| alphaOpen={sm.get('alpha_open_rate', float('nan')):.2f} "
                f"| nonflat={sm['nonflat_cate_rate']:.2f} | {dt_m:.1f}s",
                flush=True,
            )
            # Incremental checkpoint after every (law, method) block
            _write_json_atomic(out_path, _build_payload())

    unit_conv_summary: dict[str, dict[str, Any]] = {}
    if run_uconv and n_uconv > 0:
        print(f"[v32_eval] Running lawN1 query unit-conversion robustness check (R={n_uconv})...", flush=True)
        for est in estimators:
            max_diffs, mean_diffs, sign_agrees, pehe_origs, pehe_convs = [], [], [], [], []
            for d_idx, (st_conv, tr) in enumerate(uconv_pairs):
                st_conv.validate()
                pred_conv = est.fit_predict(st_conv, seed=seed)
                pred_orig = orig_n1_preds[est.name][d_idx]
                diff = np.abs(pred_conv.cate - pred_orig.cate)
                max_diffs.append(float(np.max(diff)))
                mean_diffs.append(float(np.mean(diff)))
                sign_agrees.append(float(np.mean(np.sign(pred_conv.cate) == np.sign(pred_orig.cate))))
                pehe_origs.append(float(np.sqrt(np.mean((pred_orig.cate - tr.cate_q) ** 2))))
                pehe_convs.append(float(np.sqrt(np.mean((pred_conv.cate - tr.cate_q) ** 2))))
            unit_conv_summary[est.name] = {
                "n_draws": n_uconv,
                "pehe_orig_mean": float(np.mean(pehe_origs)),
                "pehe_converted_mean": float(np.mean(pehe_convs)),
                "pehe_delta_conv_minus_orig": float(np.mean(pehe_convs) - np.mean(pehe_origs)),
                "mean_abs_cate_diff": float(np.mean(mean_diffs)),
                "max_abs_cate_diff": float(np.max(max_diffs)),
                "sign_agreement_mean": float(np.mean(sign_agrees)),
            }
            u = unit_conv_summary[est.name]
            print(
                f"  -> unit_conv lawN1 | {est.name:18s} | pehe {u['pehe_orig_mean']:.4f}->{u['pehe_converted_mean']:.4f} "
                f"| mean|dCATE|={u['mean_abs_cate_diff']:.4f} | max|dCATE|={u['max_abs_cate_diff']:.4f} | sign={u['sign_agreement_mean']:.3f}",
                flush=True,
            )

    final = _build_payload(unit_conv_summary)
    _write_json_atomic(out_path, final)
    print(f"[v32_eval] Wrote {out_path} (peak_vram_alloc={peak_alloc_mib:.1f} MiB, resv={peak_resv_mib:.1f} MiB)", flush=True)
    return final


def run_external_oci_suite(
    *,
    out_path: Path,
    cohort_filter: Sequence[str] | None = None,
    seed: int = 0,
    stagger_sec: float = 0.0,
) -> dict[str, Any]:
    """Run strict 2-stage blinded 5-method GPU-1 ablation on selected visible OCI cohorts with checkpoints."""
    import torch
    from scripts.swarm.eval_external_oci_cohorts import (
        get_external_cohort_specs,
        load_factual_study,
        load_oracle_truth,
    )

    if stagger_sec > 0.0:
        time.sleep(float(stagger_sec))
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available — pin CUDA_VISIBLE_DEVICES=1 for V3.2 GPU-1 external eval")

    t_all = time.perf_counter()
    dev_name = torch.cuda.get_device_name(0)
    estimators = _make_v32_ablation_estimators(neural_device="cuda")
    specs = [
        sp for sp in get_external_cohort_specs("standard")
        if sp.source in EXTERNAL_SOURCES_TARGET
    ]
    if cohort_filter:
        want = set(cohort_filter)
        specs = [sp for sp in specs if sp.study_id in want]
        if not specs:
            raise ValueError(f"No matching external cohorts for filter={cohort_filter!r}")
    print(f"[v32_ext] Loaded {len(specs)} visible external cohorts (ZERO fm_heldout access):", [s.study_id for s in specs], flush=True)

    # Stage 1: Load ONLY factual studies and freeze all predictions BEFORE loading any oracle!
    factual_studies = {sp.study_id: load_factual_study(sp) for sp in specs}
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

    # Stage 2: Load oracles ONLY AFTER all predictions in this shard are frozen!
    all_rows: list[dict[str, Any]] = []
    by_study: dict[str, dict[str, dict[str, Any]]] = {}
    for sp in specs:
        truth = load_oracle_truth(sp)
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
        "schema_version": "v32_external_oci_eval_v2",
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
    _write_json_atomic(out_path, final)
    print(f"[v32_ext] Wrote {out_path} ({len(specs)} cohorts, peak_vram_alloc={peak_alloc_mib:.1f} MiB)", flush=True)
    return final


def merge_numeric_shards(shard_paths: Sequence[Path], out_path: Path) -> dict[str, Any]:
    """Merge sharded numeric-notes JSON files, verifying identical git_head & exact keyed pairing."""
    git_heads: set[str] = set()
    methods: list[str] = []
    laws_meta: dict[str, Any] = {}
    summary_by_law: dict[str, Any] = {}
    per_draw_rows: dict[str, Any] = {}
    unit_conv: dict[str, Any] = {}
    peak_alloc = 0.0
    peak_resv = 0.0
    tot_rt = 0.0
    v32_sample: dict[str, Any] = {}
    dev_name = "unknown"

    for sp in shard_paths:
        data = json.loads(sp.read_text(encoding="utf-8"))
        git_heads.add(str(data.get("git_head", "unknown")))
        tot_rt += float(data.get("runtime_sec", 0.0))
        if not methods:
            methods = list(data["methods"])
        elif list(data["methods"]) != methods:
            raise RuntimeError(f"Method mismatch across shards: {data['methods']} vs {methods}")
        gp = data.get("gpu_provenance", {})
        dev_name = gp.get("cuda_device_name", dev_name)
        peak_alloc = max(peak_alloc, float(gp.get("peak_vram_allocated_mib", 0.0)))
        peak_resv = max(peak_resv, float(gp.get("peak_vram_reserved_mib", 0.0)))
        if gp.get("v3_2_sample_extra") and not v32_sample:
            v32_sample = gp["v3_2_sample_extra"]
        laws_meta.update(data["laws_meta"])
        summary_by_law.update(data["summary_by_law"])
        per_draw_rows.update(data["per_draw_rows"])
        if data.get("unit_conversion_robustness_lawN1"):
            unit_conv = data["unit_conversion_robustness_lawN1"]

    if len(git_heads) != 1:
        raise RuntimeError(f"Mismatched git_head across numeric shards: {git_heads}")

    ord_meta = {k: laws_meta[k] for k in ALL_NUMERIC_LAW_ORDER if k in laws_meta}
    ord_summary = {k: summary_by_law[k] for k in ALL_NUMERIC_LAW_ORDER if k in summary_by_law}
    ord_rows = {k: per_draw_rows[k] for k in ALL_NUMERIC_LAW_ORDER if k in per_draw_rows}

    paired = {
        "numkm_effect_1ray (v3_2_numkm vs v3_2_nonumkm)": _paired_by_key(ord_rows, "v3_2_gpu_numkm", "v3_2_gpu_nonumkm"),
        "numkm_effect_4x (v3_2_numkm_4x vs v3_1_gpu)": _paired_by_key(ord_rows, "v3_2_gpu_numkm_4x", "v3_1_gpu_meanpool"),
        "gate_effect_numkm (v3_2_numkm vs v3_2_numkm_4x)": _paired_by_key(ord_rows, "v3_2_gpu_numkm", "v3_2_gpu_numkm_4x"),
        "gate_effect_nonumkm (v3_2_nonumkm vs v3_1_gpu)": _paired_by_key(ord_rows, "v3_2_gpu_nonumkm", "v3_1_gpu_meanpool"),
        "total_v3_2_vs_v3_1_gpu": _paired_by_key(ord_rows, "v3_2_gpu_numkm", "v3_1_gpu_meanpool"),
        "total_v3_2_vs_v3_1_lex": _paired_by_key(ord_rows, "v3_2_gpu_numkm", "v3_1_lex_cpu"),
    }

    # Cross-check law07a/law07b v3_1_lex_cpu digests & PEHE against frozen 6e82220 results
    v31_ref_path = REPO_ROOT / "docs" / "swarm" / "results_repeated_draw_v31_fresh_seeds.json"
    cross_check: dict[str, Any] = {}
    if v31_ref_path.exists():
        ref = json.loads(v31_ref_path.read_text(encoding="utf-8"))
        for lid in ("law07a_notes_only_het", "law07b_notes_only_null"):
            if lid in ord_rows and lid in ref.get("per_draw_rows", {}):
                cur_r = ord_rows[lid]["v3_1_lex_cpu"]
                ref_r = ref["per_draw_rows"][lid]["unified_causal_pipeline_v3_1"]
                dig_ok = [r["input_digest"] for r in cur_r] == [r["input_digest"] for r in ref_r]
                max_pehe_diff = max(abs(a["pehe"] - b["pehe"]) for a, b in zip(cur_r, ref_r))
                cross_check[lid] = {"digests_match_6e82220": dig_ok, "max_pehe_diff_vs_6e82220": float(max_pehe_diff)}

    final = {
        "schema_version": "v32_numeric_notes_eval_v2",
        "git_head": next(iter(git_heads)),
        "seed": 0,
        "sum_shard_runtime_sec": round(tot_rt, 2),
        "methods": methods,
        "gpu_provenance": {
            "cuda_device_name": dev_name,
            "peak_vram_allocated_mib": round(peak_alloc, 2),
            "peak_vram_reserved_mib": round(peak_resv, 2),
            "v3_2_sample_extra": v32_sample,
        },
        "v31_fresh_seed_cross_check": cross_check,
        "laws_meta": ord_meta,
        "summary_by_law": ord_summary,
        "paired_comparisons": paired,
        "unit_conversion_robustness_lawN1": unit_conv,
        "per_draw_rows": ord_rows,
    }
    _write_json_atomic(out_path, final)
    print(f"[merge_numeric] Wrote {out_path} ({len(ord_summary)} laws, cross_check={cross_check})", flush=True)
    return final


def merge_external_shards(shard_paths: Sequence[Path], out_path: Path) -> dict[str, Any]:
    """Merge sharded external OCI JSON files and recompute exact aggregate metrics."""
    git_heads: set[str] = set()
    methods: list[str] = []
    cohorts: list[dict[str, Any]] = []
    by_study: dict[str, dict[str, dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    peak_alloc = 0.0
    peak_resv = 0.0
    tot_rt = 0.0
    dev_name = "unknown"

    for sp in shard_paths:
        data = json.loads(sp.read_text(encoding="utf-8"))
        git_heads.add(str(data.get("git_head", "unknown")))
        tot_rt += float(data.get("runtime_sec", 0.0))
        if not methods:
            methods = list(data["methods"])
        elif list(data["methods"]) != methods:
            raise RuntimeError(f"Method mismatch across external shards: {data['methods']} vs {methods}")
        gp = data.get("gpu_provenance", {})
        dev_name = gp.get("cuda_device_name", dev_name)
        peak_alloc = max(peak_alloc, float(gp.get("peak_vram_allocated_mib", 0.0)))
        peak_resv = max(peak_resv, float(gp.get("peak_vram_reserved_mib", 0.0)))
        cohorts.extend(data["cohorts"])
        for sid, mmap in data["by_study"].items():
            by_study[sid] = mmap
            for m in methods:
                all_rows.append(mmap[m])

    if len(git_heads) != 1:
        raise RuntimeError(f"Mismatched git_head across external shards: {git_heads}")

    final = {
        "schema_version": "v32_external_oci_eval_v2",
        "git_head": next(iter(git_heads)),
        "seed": 0,
        "sum_shard_runtime_sec": round(tot_rt, 2),
        "methods": methods,
        "cohorts": cohorts,
        "gpu_provenance": {
            "cuda_device_name": dev_name,
            "peak_vram_allocated_mib": round(peak_alloc, 2),
            "peak_vram_reserved_mib": round(peak_resv, 2),
        },
        "aggregate": aggregate_results(all_rows),
        "by_study": by_study,
    }
    _write_json_atomic(out_path, final)
    print(f"[merge_external] Wrote {out_path} ({len(by_study)} cohorts)", flush=True)
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V3.2 paired GPU-1 2x2 factorial attribution evaluations")
    parser.add_argument(
        "--mode",
        choices=("numeric_notes", "external_oci", "both", "merge_numeric", "merge_external"),
        default="both",
    )
    parser.add_argument("--laws", type=str, default="", help="Comma-separated law IDs for sharded numeric_notes")
    parser.add_argument("--cohorts", type=str, default="", help="Comma-separated cohort study_ids for sharded external_oci")
    parser.add_argument("--inputs", type=str, default="", help="Comma-separated shard JSON paths for merge_* modes")
    parser.add_argument("--numeric-out", type=Path, default=DEFAULT_NUMERIC_OUT)
    parser.add_argument("--external-out", type=Path, default=DEFAULT_EXTERNAL_OUT)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--uconv-reps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stagger-sec", type=float, default=0.0)
    args = parser.parse_args()

    law_list = [s.strip() for s in args.laws.split(",") if s.strip()] or None
    cohort_list = [s.strip() for s in args.cohorts.split(",") if s.strip()] or None
    input_paths = [Path(s.strip()) for s in args.inputs.split(",") if s.strip()]

    if args.mode in ("numeric_notes", "both"):
        run_numeric_notes_suite(
            out_path=args.numeric_out,
            law_filter=law_list,
            reps=args.reps,
            uconv_reps=args.uconv_reps,
            seed=args.seed,
            stagger_sec=args.stagger_sec,
        )
    if args.mode in ("external_oci", "both"):
        run_external_oci_suite(
            out_path=args.external_out,
            cohort_filter=cohort_list,
            seed=args.seed,
            stagger_sec=args.stagger_sec,
        )
    if args.mode == "merge_numeric":
        merge_numeric_shards(input_paths, args.numeric_out)
    if args.mode == "merge_external":
        merge_external_shards(input_paths, args.external_out)


if __name__ == "__main__":
    main()
