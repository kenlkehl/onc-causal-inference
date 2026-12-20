"""Astra §6 Head-to-Head Repeated-Draw Independent Validation Runner.

Evaluates four estimators on IDENTICAL draws across all 11 fixed laws
(10 strictly identifiable + 1 quarantined partial-ID collider stress stratum):
  1. ``crossfit_dr_ridge`` (simple linear cross-fit DR ridge baseline)
  2. ``unified_causal_pipeline_v2_2`` (frozen historical V2.2, use_neural_text=False)
  3. ``nested_small_baseline`` (lean outside-in 3-family control, use_neural_text=False)
  4. ``unified_causal_pipeline_v3`` (full outside-in V3, use_neural_text=False)

Plus paired GPU-1 ``TinyOncBERT`` ablation (``V3_gpu`` vs ``V3_lex``) on identical
draws of the pure Lexicon D paraphrased notes-only laws (``law07a_notes_only_het``
and ``law07b_notes_only_null``), recording exact neural provenance & peak VRAM.

Designed for single-threaded CPU workers (``OPENBLAS/OMP/MKL_NUM_THREADS=1``,
``n_jobs=1``) with optional 2-shard execution and clean merge to
``docs/swarm/results_repeated_draw_v3_vs_v22.json``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from benchmarks.swarm_bench_v1.baselines import CrossFitDRRidgeBaseline
from benchmarks.swarm_bench_v1.metrics import score_prediction
from benchmarks.swarm_bench_v1.repeated_draw_eval import (
    RepeatedDrawLaw,
    get_repeated_draw_laws,
    paired_method_comparison,
    summarize_repeated_law,
)
from oci.swarm_pipeline.schema import CausalEstimator, CausalPrediction
from oci.swarm_pipeline.unified_v2 import UnifiedCausalPipelineV22
from oci.swarm_pipeline.unified_v3 import (
    NestedSmallBaseline,
    UnifiedCausalPipelineV3,
    UnifiedCausalPipelineV31,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "docs" / "swarm" / "results_repeated_draw_v3_vs_v22.json"

DEFAULT_REPS: dict[str, int] = {
    "law01_randomized_null": 15,
    "law02_linear_conf_null": 15,
    "law03_threeway_sign_null": 10,
    "law04_rare_event_binary": 30,
    "law05_asym_skew_cont_null": 15,
    "law06_nonph_diff_censor_rmst": 15,
    "law07a_notes_only_het": 10,
    "law07b_notes_only_null": 10,
    "law08_bin_vis_mar_het": 15,
    "law08_cont_vis_mar_het": 15,
    "law09_partial_id_collider": 10,
}

SHARD_A_LAWS: tuple[str, ...] = (
    "law01_randomized_null",
    "law02_linear_conf_null",
    "law04_rare_event_binary",
    "law05_asym_skew_cont_null",
    "law08_bin_vis_mar_het",
    "law09_partial_id_collider",
)

SHARD_B_LAWS: tuple[str, ...] = (
    "law03_threeway_sign_null",
    "law06_nonph_diff_censor_rmst",
    "law07a_notes_only_het",
    "law07b_notes_only_null",
    "law08_cont_vis_mar_het",
)

GPU_ABLATION_LAWS: tuple[str, ...] = (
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


def _make_cpu_estimators(profile: str = "v3_vs_v22") -> list[CausalEstimator]:
    if profile == "v31_fresh":
        return [
            UnifiedCausalPipelineV22(use_neural_text=False),
            NestedSmallBaseline(use_neural_text=False),
            UnifiedCausalPipelineV3(use_neural_text=False),
            UnifiedCausalPipelineV31(use_neural_text=False),
        ]
    return [
        CrossFitDRRidgeBaseline(),
        UnifiedCausalPipelineV22(use_neural_text=False),
        NestedSmallBaseline(use_neural_text=False),
        UnifiedCausalPipelineV3(use_neural_text=False),
    ]


def _augment_law_summary(
    base_summary: dict[str, Any],
    rows: Sequence[Mapping[str, Any]],
    crashes: Sequence[Mapping[str, Any]],
    law: RepeatedDrawLaw,
) -> dict[str, Any]:
    """Add pooled CATE skill, ESS, balance SMDs, runtime, and crash diagnostics."""
    out = dict(base_summary)
    out["n_crashes"] = len(crashes)
    if crashes:
        out["crash_examples"] = list(crashes[:3])
    if not rows:
        return out
    out["runtime_sec_mean"] = float(np.mean([r["runtime_sec"] for r in rows]))
    out["ess_true_n"] = float(rows[0]["ess_n"])
    # Pooled het skill across all draws in the law (for non-null laws)
    if not law.is_null_cate:
        sse_sum = float(sum(r["het_sse_norm"] for r in rows if np.isfinite(r["het_sse_norm"])))
        sst_sum = float(sum(r["het_sst_norm"] for r in rows if np.isfinite(r["het_sst_norm"])))
        out["pooled_het_skill"] = float(1.0 - sse_sum / sst_sum) if sst_sum > 1e-12 else float("nan")
        out["macro_het_skill"] = out.get("het_skill_mean", float("nan"))
    for extra_key, out_key in (
        ("ess_ate", "ess_ate_est_mean"),
        ("max_std_mean_diff_linear", "max_smd_linear_mean"),
        ("max_std_mean_diff_nonlinear", "max_smd_nonlinear_mean"),
        ("tmle_score_residual", "tmle_score_residual_max"),
        ("selected_alpha", "selected_alpha_mean"),
        ("propensity_clip_rate", "propensity_clip_rate_mean"),
        ("oof_gate_margin", "oof_gate_margin_mean"),
    ):
        vals = [float(r[extra_key]) for r in rows if extra_key in r and np.isfinite(r[extra_key])]
        if vals:
            out[out_key] = float(np.max(vals)) if out_key.endswith("_max") else float(np.mean(vals))
    if any("recal_chosen_counts" in r for r in rows):
        tot_counts: dict[str, int] = {}
        for r in rows:
            for k_rc, v_rc in (r.get("recal_chosen_counts") or {}).items():
                tot_counts[k_rc] = tot_counts.get(k_rc, 0) + int(v_rc)
        out["midpoint_recal_chosen_counts"] = tot_counts
    for flag_key, out_key in (
        ("sparse_outcome_warning", "sparse_outcome_warning_rate"),
        ("abstained", "abstention_rate"),
    ):
        if any(flag_key in r for r in rows):
            out[out_key] = float(np.mean([bool(r.get(flag_key, False)) for r in rows]))
    return out


def _extract_extra_fields(pred: CausalPrediction) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(pred.extra, Mapping):
        return out
    for k in (
        "tmle_boundary_hit",
        "tmle_score_residual",
        "rmst_g_floor_rate",
        "neural_text_active",
        "neural_model_path",
        "neural_weights_sha256",
        "neural_device_used",
        "neural_fallback_reason",
        "neural_encoder_fingerprint",
        "ess_ate",
        "max_std_mean_diff_linear",
        "max_std_mean_diff_nonlinear",
        "sparse_outcome_warning",
        "abstained",
        "selected_alpha",
        "propensity_clip_rate",
        "oof_gate_margin",
    ):
        if k in pred.extra:
            val = pred.extra[k]
            if isinstance(val, (bool, int, float, str)) or val is None:
                out[k] = val
    if "midpoint_recalibration" in pred.extra and isinstance(pred.extra["midpoint_recalibration"], list):
        counts: dict[str, int] = {}
        for f_rec in pred.extra["midpoint_recalibration"]:
            if isinstance(f_rec, Mapping):
                ch = (f_rec.get("const_path") or {}).get("chosen")
                if ch is not None:
                    counts[str(ch)] = counts.get(str(ch), 0) + 1
        if counts:
            out["recal_chosen_counts"] = counts
    return out


def run_laws_subset(
    law_ids: Sequence[str],
    estimators: Sequence[CausalEstimator],
    *,
    reps_map: Mapping[str, int],
    seed: int = 0,
    draw_offset: int = 0,
) -> dict[str, Any]:
    """Run estimators on identical draws for the requested subset of laws."""
    t_all = time.perf_counter()
    all_laws = {lw.law_id: lw for lw in get_repeated_draw_laws()}
    selected = [all_laws[lid] for lid in law_ids]

    summary_by_law: dict[str, dict[str, dict[str, Any]]] = {}
    per_draw_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    draw_digests: dict[str, list[str]] = {}
    laws_meta: dict[str, dict[str, Any]] = {}

    for law in selected:
        R = int(reps_map.get(law.law_id, law.default_reps))
        print(
            f"[repeated_draw] Sampling {law.law_id} (R={R}, draw_offset={draw_offset}, "
            f"n_ctx={law.n_ctx}, n_q={law.n_q})...",
            flush=True,
        )
        draws = [law.sample_draw(draw_offset + d_idx) for d_idx in range(R)]
        draw_digests[law.law_id] = [st.input_digest() for st, _ in draws]
        summary_by_law[law.law_id] = {}
        per_draw_rows[law.law_id] = {}
        laws_meta[law.law_id] = {
            "concealed_prefix": law.concealed_prefix,
            "description": law.description,
            "identification_stratum": law.identification_stratum,
            "outcome_type": law.outcome_type,
            "modality": law.modality,
            "n_ctx": law.n_ctx,
            "n_q": law.n_q,
            "reps": R,
            "draw_offset": draw_offset,
            "is_null_cate": law.is_null_cate,
            "target_population": law.target_population,
            "adjustment_assumption": law.adjustment_assumption,
            "censoring_assumption": law.censoring_assumption,
        }

        for est in estimators:
            rows: list[dict[str, Any]] = []
            crashes: list[dict[str, Any]] = []
            t_m = time.perf_counter()
            for d_idx, (study, truth) in enumerate(draws):
                study.validate()
                ts = time.perf_counter()
                try:
                    pred = est.fit_predict(study, seed=seed)
                    dt = time.perf_counter() - ts
                    row = score_prediction(pred, truth, method_name=est.name)
                    row["draw_idx"] = draw_offset + d_idx
                    row["input_digest"] = draw_digests[law.law_id][d_idx]
                    row["runtime_sec"] = float(dt)
                    row.update(_extract_extra_fields(pred))
                    rows.append(row)
                except Exception as exc:
                    dt = time.perf_counter() - ts
                    crashes.append(
                        {
                            "draw_idx": d_idx,
                            "study_id": study.study_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:240],
                            "runtime_sec": float(dt),
                        }
                    )
            dt_m = time.perf_counter() - t_m
            base_sm = summarize_repeated_law(rows, law) if rows else {"law_id": law.law_id, "n_draws": 0}
            sm = _augment_law_summary(base_sm, rows, crashes, law)
            summary_by_law[law.law_id][est.name] = sm
            per_draw_rows[law.law_id][est.name] = rows
            cov_s = f"{sm['ate_cov95_pop']:.3f}" if "ate_cov95_pop" in sm else "nan"
            pehe_s = f"{sm['pehe_mean']:.4f}" if "pehe_mean" in sm else "nan"
            bias_s = f"{sm['ate_bias_mean']:+.4f}" if "ate_bias_mean" in sm else "nan"
            print(
                f"  -> {law.law_id:28s} | {est.name:28s} | ok={len(rows):2d}/{R:2d} "
                f"| bias={bias_s} | cov95={cov_s} | pehe={pehe_s} | {dt_m:.1f}s",
                flush=True,
            )

    return {
        "schema_version": "repeated_draw_eval_v1",
        "git_head": _git_head(),
        "seed": seed,
        "draw_offset": draw_offset,
        "runtime_sec": round(time.perf_counter() - t_all, 2),
        "methods": [e.name for e in estimators],
        "laws_meta": laws_meta,
        "draw_digests": draw_digests,
        "summary_by_law": summary_by_law,
        "per_draw_rows": per_draw_rows,
    }


def run_gpu_ablation(
    *,
    reps_map: Mapping[str, int],
    seed: int = 0,
) -> dict[str, Any]:
    """Run paired GPU-1 TinyOncBERT ablation (V3_gpu) on exact same law07a/law07b draws."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available for GPU-1 TinyOncBERT ablation (set CUDA_VISIBLE_DEVICES=1)")
    torch.cuda.reset_peak_memory_stats()
    dev_name = torch.cuda.get_device_name(0)
    est_gpu = UnifiedCausalPipelineV3(use_neural_text=True, neural_device="cuda")
    est_gpu.name = "unified_causal_pipeline_v3_gpu_tinyoncbert"

    # Pre-encode all unique note texts in ONE GPU-1 pass into the pure content-hash
    # cache (zero cross-row statistics; avoids reloading TinyOncBERT weights 40x from disk).
    all_laws = {lw.law_id: lw for lw in get_repeated_draw_laws()}
    unique_texts: list[str] = []
    seen_texts: set[str] = set()
    sample_study = None
    for lid in GPU_ABLATION_LAWS:
        lw = all_laws[lid]
        R = int(reps_map.get(lid, lw.default_reps))
        for d_idx in range(R):
            st, _ = lw.sample_draw(d_idx)
            if sample_study is None:
                sample_study = st
            for hs in tuple(st.histories_ctx or ()) + tuple(st.histories_q or ()):
                for nt in hs.notes:
                    if nt.text not in seen_texts:
                        seen_texts.add(nt.text)
                        unique_texts.append(nt.text)
    assert sample_study is not None
    res_prov = est_gpu._resolve_note_embedder_with_provenance(sample_study)
    assert res_prov.active and res_prov.embedder is not None, f"TinyOncBERT failed to activate: {res_prov}"
    t_enc = time.perf_counter()
    print(f"[gpu_ablation] Pre-encoding {len(unique_texts)} unique notes on {dev_name} (single GPU-1 pass)...", flush=True)
    res_prov.embedder.encode_texts(unique_texts)
    enc_stats = dict(getattr(res_prov.embedder, "_last_encode_stats", {}))
    peak_alloc_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    peak_resv_mib = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
    print(
        f"[gpu_ablation] Encoded {len(unique_texts)} unique notes in {time.perf_counter() - t_enc:.1f}s "
        f"| peak_alloc={peak_alloc_mib:.1f} MiB, peak_resv={peak_resv_mib:.1f} MiB",
        flush=True,
    )

    res = run_laws_subset(GPU_ABLATION_LAWS, [est_gpu], reps_map=reps_map, seed=seed)
    peak_alloc_mib = max(peak_alloc_mib, float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)))
    peak_resv_mib = max(peak_resv_mib, float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)))
    # Summarize exact provenance from draw 0
    first_rows = res["per_draw_rows"][GPU_ABLATION_LAWS[0]][est_gpu.name]
    prov = {}
    if first_rows:
        for k in (
            "neural_text_active",
            "neural_model_path",
            "neural_weights_sha256",
            "neural_device_used",
            "neural_fallback_reason",
            "neural_encoder_fingerprint",
        ):
            prov[k] = first_rows[0].get(k)
    res["gpu_provenance"] = {
        "cuda_device_name": dev_name,
        "n_unique_notes_encoded": len(unique_texts),
        "encode_stats": enc_stats,
        "peak_vram_allocated_mib": round(peak_alloc_mib, 2),
        "peak_vram_reserved_mib": round(peak_resv_mib, 2),
        **prov,
    }
    print(
        f"[gpu_ablation] Done: active={prov.get('neural_text_active')}, "
        f"device={prov.get('neural_device_used')}, sha={str(prov.get('neural_weights_sha256'))[:12]}, "
        f"peak_alloc={peak_alloc_mib:.1f} MiB, peak_resv={peak_resv_mib:.1f} MiB",
        flush=True,
    )
    return res


def merge_shards(
    shard_paths: Sequence[Path],
    gpu_path: Path | None,
    out_path: Path,
) -> dict[str, Any]:
    """Merge shards + optional GPU ablation and compute paired comparisons & strict strata."""
    laws_order = [lw.law_id for lw in get_repeated_draw_laws()]
    merged_meta: dict[str, Any] = {}
    merged_digests: dict[str, list[str]] = {}
    merged_summary: dict[str, dict[str, Any]] = {}
    merged_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    methods: list[str] = []
    git_head = _git_head()
    total_runtime = 0.0

    for sp in shard_paths:
        data = json.loads(sp.read_text(encoding="utf-8"))
        git_head = data.get("git_head", git_head)
        total_runtime += float(data.get("runtime_sec", 0.0))
        for m in data.get("methods", []):
            if m not in methods:
                methods.append(m)
        merged_meta.update(data["laws_meta"])
        merged_digests.update(data["draw_digests"])
        for lid, smap in data["summary_by_law"].items():
            merged_summary.setdefault(lid, {}).update(smap)
        for lid, rmap in data["per_draw_rows"].items():
            merged_rows.setdefault(lid, {}).update(rmap)

    # Order cleanly by canonical law order
    ordered_meta = {lid: merged_meta[lid] for lid in laws_order if lid in merged_meta}
    ordered_summary = {lid: merged_summary[lid] for lid in laws_order if lid in merged_summary}
    ordered_rows = {lid: merged_rows[lid] for lid in laws_order if lid in merged_rows}
    ordered_digests = {lid: merged_digests[lid] for lid in laws_order if lid in merged_digests}

    strata = {
        "identifiable": [lid for lid, m in ordered_meta.items() if m["identification_stratum"] == "identifiable"],
        "partial_id_stress": [lid for lid, m in ordered_meta.items() if m["identification_stratum"] == "partial_id_stress"],
    }

    gpu_block: dict[str, Any] | None = None
    if gpu_path is not None and gpu_path.exists():
        gdata = json.loads(gpu_path.read_text(encoding="utf-8"))
        # Verify bitwise identical input digests on law07a & law07b!
        for lid in GPU_ABLATION_LAWS:
            if lid in ordered_digests and lid in gdata["draw_digests"]:
                if ordered_digests[lid] != gdata["draw_digests"][lid]:
                    raise RuntimeError(f"Digest mismatch between CPU shard and GPU ablation on {lid}!")
        gpu_m = gdata["methods"][0]
        # Compute paired V3_gpu vs V3_lex on exact same draws
        paired_gpu_rows = {
            lid: {
                gpu_m: gdata["per_draw_rows"][lid][gpu_m],
                "unified_causal_pipeline_v3": ordered_rows[lid]["unified_causal_pipeline_v3"],
            }
            for lid in GPU_ABLATION_LAWS
            if lid in ordered_rows and lid in gdata["per_draw_rows"]
        }
        gpu_paired = paired_method_comparison(
            {"per_draw_rows": paired_gpu_rows},
            gpu_m,
            "unified_causal_pipeline_v3",
        )
        gpu_block = {
            "method_name": gpu_m,
            "runtime_sec": gdata.get("runtime_sec"),
            "gpu_provenance": gdata.get("gpu_provenance", {}),
            "summary_by_law": gdata["summary_by_law"],
            "paired_vs_v3_lex": gpu_paired,
            "per_draw_rows": gdata["per_draw_rows"],
        }

    # Paired head-to-head comparisons across all CPU methods on identical draws (filtered to common draw_idx)
    def _paired_aligned(m_a: str, m_b: str) -> dict[str, dict[str, Any]]:
        aligned_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for lid, rmap in ordered_rows.items():
            if m_a not in rmap or m_b not in rmap:
                continue
            by_d_a = {r["draw_idx"]: r for r in rmap[m_a]}
            by_d_b = {r["draw_idx"]: r for r in rmap[m_b]}
            common = sorted(set(by_d_a) & set(by_d_b))
            if not common:
                continue
            aligned_rows[lid] = {
                m_a: [by_d_a[d] for d in common],
                m_b: [by_d_b[d] for d in common],
            }
        return paired_method_comparison({"per_draw_rows": aligned_rows}, m_a, m_b)

    paired_comparisons = {
        "v3_1_vs_v3": _paired_aligned("unified_causal_pipeline_v3_1", "unified_causal_pipeline_v3"),
        "v3_1_vs_nested_small_baseline": _paired_aligned("unified_causal_pipeline_v3_1", "nested_small_baseline"),
        "v3_1_vs_v2_2": _paired_aligned("unified_causal_pipeline_v3_1", "unified_causal_pipeline_v2_2"),
        "v3_vs_nested_small_baseline": _paired_aligned("unified_causal_pipeline_v3", "nested_small_baseline"),
        "v3_vs_v2_2": _paired_aligned("unified_causal_pipeline_v3", "unified_causal_pipeline_v2_2"),
        "nested_small_baseline_vs_v2_2": _paired_aligned("nested_small_baseline", "unified_causal_pipeline_v2_2"),
        "v3_vs_crossfit_dr_ridge": _paired_aligned("unified_causal_pipeline_v3", "crossfit_dr_ridge"),
    }
    paired_comparisons = {k: v for k, v in paired_comparisons.items() if v}

    # Strip heavyweight per-draw fields slightly? Keep full compact per-draw rows for reproducibility!
    draw_offsets = {m.get("draw_offset", 0) for m in ordered_meta.values()}
    final_obj = {
        "schema_version": "repeated_draw_eval_v1",
        "git_head": git_head,
        "seed": 0,
        "draw_offset": next(iter(draw_offsets)) if len(draw_offsets) == 1 else sorted(draw_offsets),
        "sum_shard_runtime_sec": round(total_runtime, 2),
        "methods": methods,
        "strata": strata,
        "laws_meta": ordered_meta,
        "summary_by_law": ordered_summary,
        "paired_comparisons": paired_comparisons,
        "gpu_tinyoncbert_ablation": gpu_block,
        "per_draw_rows": ordered_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final_obj, indent=2), encoding="utf-8")
    print(f"[merge] Wrote {out_path} ({len(ordered_summary)} laws, {len(methods)} CPU methods, gpu={gpu_block is not None})", flush=True)
    return final_obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Astra §6 repeated-draw independent validation")
    parser.add_argument(
        "--mode",
        choices=("all", "shard_a", "shard_b", "gpu_ablation", "merge"),
        default="all",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--shard-a", type=Path, default=Path("/tmp/rd_shard_a.json"))
    parser.add_argument("--shard-b", type=Path, default=Path("/tmp/rd_shard_b.json"))
    parser.add_argument("--gpu-out", type=Path, default=Path("/tmp/rd_gpu_ablation.json"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draw-offset", type=int, default=0)
    parser.add_argument("--profile", choices=("v3_vs_v22", "v31_fresh"), default="v3_vs_v22")
    args = parser.parse_args()

    if args.mode == "shard_a":
        res = run_laws_subset(
            SHARD_A_LAWS,
            _make_cpu_estimators(args.profile),
            reps_map=DEFAULT_REPS,
            seed=args.seed,
            draw_offset=args.draw_offset,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.mode == "shard_b":
        res = run_laws_subset(
            SHARD_B_LAWS,
            _make_cpu_estimators(args.profile),
            reps_map=DEFAULT_REPS,
            seed=args.seed,
            draw_offset=args.draw_offset,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.mode == "gpu_ablation":
        res = run_gpu_ablation(reps_map=DEFAULT_REPS, seed=args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.mode == "merge":
        merge_shards([args.shard_a, args.shard_b], args.gpu_out if args.gpu_out.exists() else None, args.out)
    else:
        all_ids = [lw.law_id for lw in get_repeated_draw_laws()]
        res = run_laws_subset(
            all_ids,
            _make_cpu_estimators(args.profile),
            reps_map=DEFAULT_REPS,
            seed=args.seed,
            draw_offset=args.draw_offset,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
