#!/usr/bin/env python3
"""Reusable, auditable evaluation driver & summary builder for future frozen sealed suites (Astra 0b017be1 §5.3 / A0B-6).

Governance & Reproducibility Guarantees:
  1. Permanently Retired Suite Guard: Refuses to execute on any of the 5 consumed `sealed_eval`
     suites (`adv_r1_sealed`, `adv_r2_sealed`, `adv_power_sealed`, `adv_r3_sealed`, `adv_r4_sealed`)
     unless explicitly overridden with `--allow-retired-regression-only` (which stamps
     `blind_sealed_status = "RETIRED_CONSUMED_NOT_BLIND"`).
  2. Exact Wall-Time & Concurrency Accounting: Records per-shard `start_utc`, `end_utc`,
     `wall_time_sec`, `cuda_visible_devices`, `worker_concurrency_slot`, and top-level
     `calendar_wall_time_sec` separately from `sum_shard_wall_sec` (NEVER conflating summed
     concurrent shard wall-minutes with exclusive GPU-minutes!).
  3. Verifiable Per-Query Prediction Export: Optional `--save-predictions-dir` saves exact
     per-query arrays (`mu0`, `mu1`, `cate`, `propensity_q`) and summary scalars in `.npz` +
     metadata alongside `prediction_sha256` verification so an independent auditor can recompute
     `CausalPrediction.prediction_sha256()` and every score directly from disk.
  4. Explicit Conditional Denominators & Unconditional MIL Weight Medians: Summarizes every
     conditional metric (`ite_r`, `cate_cal_slope`) alongside its explicit `(n_defined, n_released)`
     denominator, CATE dispersion ratio (`pred_cate_sd / true_cate_sd`), flat-prediction collapse
     frequency, and unconditional MIL stack weights counting `0.0` in all eligible stacks while
     preserving `None` strictly for ineligible stacks (e.g., RMST arm-outcome models).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy
from scripts.swarm.eval_multimodal_mil_baseline import (
    _STANDARD_PLAN_VERSION,
    _build_estimator,
    _extract_record,
    _method_name_for_variant,
    _peak_vram_gib,
    _planned_variants_for_study,
    _reset_peak_vram,
    _sanitize_json,
    _study_has_ctx_notes,
    _validate_and_sig_provenance,
    _validate_record_payload,
    capture_code_provenance,
)

# All five consumed sealed_eval suites permanently retired at 5ba62876 / 0b017be1 (sealed_eval_estimator_runs: 1)
RETIRED_CONSUMED_SEALED_SUITES: frozenset[str] = frozenset(
    {
        "adv_r1_sealed",
        "adv_r2_sealed",
        "adv_power_sealed",
        "adv_r3_sealed",
        "adv_r4_sealed",
    }
)

# Sole active untouched fresh sealed suite for Round 3 one-shot post-freeze evaluation (R5 v1)
ACTIVE_FRESH_SEALED_SUITES: frozenset[str] = frozenset({"adv_r5_sealed"})


def _load_active_sealed_suite_laws(suite_name: str) -> list[Any]:
    if suite_name == "adv_r5_sealed":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import (
            get_adversarial_healthcare_r5_sealed_eval_laws,
        )

        return list(get_adversarial_healthcare_r5_sealed_eval_laws())
    raise ValueError(
        f"Unknown active sealed suite {suite_name!r}; expected one of {sorted(ACTIVE_FRESH_SEALED_SUITES)}"
    )


def _evaluate_frozen_text_controls_for_study(study: FactualStudy, truth: Any, *, law_id: str, draw_idx: int) -> dict[str, Any]:
    """Run BOTH content_free_text_controls and tokenizer_surface_controls on a note-bearing study."""
    from benchmarks.swarm_bench_v1.content_free_text_controls import evaluate_content_free_surface_controls
    from benchmarks.swarm_bench_v1.tokenizer_surface_controls import evaluate_tokenizer_surface_controls

    has_partial_notes = bool(
        study.histories_ctx is not None
        and any(len(h.notes) == 0 for h in study.histories_ctx)
    )
    cf = evaluate_content_free_surface_controls(
        study,
        truth,
        include_note_presence_baseline=has_partial_notes,
        include_within_ctx_oof=True,
    )
    ts = evaluate_tokenizer_surface_controls(
        study,
        truth,
        include_note_presence_baseline=has_partial_notes,
        include_within_ctx_oof=True,
    )
    return _sanitize_json(
        {
            "study_id": study.study_id,
            "law_id": str(law_id),
            "draw_idx": int(draw_idx),
            "content_free_text_controls": cf,
            "tokenizer_surface_controls": ts,
        }
    )


def compute_unconditional_mil_weight_summary(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Compute MIL weight summary preserving explicit 0.0 for eligible MIL stacks and None for non-MIL/ineligible stacks."""
    cfg = rec.get("estimator_config") if isinstance(rec.get("estimator_config"), Mapping) else {}
    is_mil_method = bool(cfg.get("use_neural_mil", False) or "mil" in str(rec.get("method", "")).lower())
    if not is_mil_method:
        return {
            "prop_mil_weight": None,
            "prop_stack_eligible": False,
            "arm0_mil_weight": None,
            "arm0_stack_eligible": False,
            "arm1_mil_weight": None,
            "arm1_stack_eligible": False,
            "cate_mil_weight": None,
            "cate_stack_eligible": False,
        }

    def _stack_mil_sum(wdict: Any) -> tuple[float | None, bool]:
        if not isinstance(wdict, Mapping) or len(wdict) == 0:
            return None, False  # Ineligible / empty stack (e.g., RMST arm-outcome models)
        return float(sum(float(v) for k, v in wdict.items() if "mil" in str(k).lower())), True

    prop_w, prop_elig = _stack_mil_sum(rec.get("prop_weights"))
    arm0_w, arm0_elig = _stack_mil_sum(rec.get("outcome_arm0_weights"))
    arm1_w, arm1_elig = _stack_mil_sum(rec.get("outcome_arm1_weights"))
    cate_w, cate_elig = _stack_mil_sum(rec.get("cate_weights"))
    return {
        "prop_mil_weight": prop_w,
        "prop_stack_eligible": prop_elig,
        "arm0_mil_weight": arm0_w,
        "arm0_stack_eligible": arm0_elig,
        "arm1_mil_weight": arm1_w,
        "arm1_stack_eligible": arm1_elig,
        "cate_mil_weight": cate_w,
        "cate_stack_eligible": cate_elig,
    }


def save_prediction_artifact(
    pred: CausalPrediction,
    out_dir: Path,
    *,
    suite: str,
    study_id: str,
    method: str,
    seed: int,
) -> dict[str, Any]:
    """Persist per-query prediction arrays & digest metadata for exact independent hash/score verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = f"{suite}__{study_id}__{method}__s{int(seed)}".replace("/", "_")
    npz_path = out_dir / f"{safe_stem}.npz"
    ex = pred.extra if isinstance(pred.extra, Mapping) else {}
    digest_extra = {
        "abstained": bool(ex.get("abstained", False)),
        "point_estimate_withheld": bool(ex.get("point_estimate_withheld", False)),
        "abstention_reason": ex.get("abstention_reason"),
        "identification_bounds": ex.get("identification_bounds"),
    }
    has_prop = pred.propensity_q is not None
    np.savez_compressed(
        npz_path,
        mu0=np.asarray(pred.mu0, dtype=np.float64),
        mu1=np.asarray(pred.mu1, dtype=np.float64),
        cate=np.asarray(pred.cate, dtype=np.float64),
        propensity_q=np.asarray(pred.propensity_q, dtype=np.float64) if has_prop else np.zeros(0, dtype=np.float64),
        has_propensity_q=np.asarray([1 if has_prop else 0], dtype=np.int8),
        scalars=np.asarray(
            [float(pred.ate), float(pred.ate_se), float(pred.ate_ci_low), float(pred.ate_ci_high)],
            dtype=np.float64,
        ),
        digest_meta_json=np.asarray(
            json.dumps(
                _sanitize_json({"study_id": study_id, "method": method, "extra": digest_extra}),
                sort_keys=True,
                allow_nan=False,
            )
        ),
    )
    return {
        "file": npz_path.name,
        "study_id": study_id,
        "method": method,
        "prediction_sha256": pred.digest(study_id, method),
        "abstained": bool(digest_extra["abstained"]),
        "n_q": int(len(pred.cate)),
    }


def verify_prediction_artifact(npz_path: Path, expected_sha256: str) -> bool:
    """Recompute CausalPrediction.digest(study_id, method) directly from saved `.npz` arrays & metadata."""
    with np.load(npz_path, allow_pickle=False) as z:
        sc = np.asarray(z["scalars"], dtype=np.float64).reshape(-1)
        has_prop = bool(int(np.asarray(z["has_propensity_q"]).reshape(-1)[0]))
        meta = json.loads(str(z["digest_meta_json"].item()))
        pred = CausalPrediction(
            mu0=np.asarray(z["mu0"], dtype=np.float64),
            mu1=np.asarray(z["mu1"], dtype=np.float64),
            cate=np.asarray(z["cate"], dtype=np.float64),
            propensity_q=np.asarray(z["propensity_q"], dtype=np.float64) if has_prop else None,
            ate=float(sc[0]),
            ate_se=float(sc[1]),
            ate_ci_low=float(sc[2]),
            ate_ci_high=float(sc[3]),
            extra=meta["extra"],
        )
    return pred.digest(meta["study_id"], meta["method"]) == str(expected_sha256)


def summarize_by_hte_power_regime(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Build stratified regime summaries with explicit denominators, dispersion/slope, and unconditional MIL weights."""
    def _norm_reg(r: Mapping[str, Any]) -> str:
        rg = str(r.get("hte_power_regime") or "unclassified")
        return "null" if rg == "null_cate" else rg

    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        grouped[_norm_reg(r)][str(r["method"])].append(r)

    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for reg in sorted(grouped):
        summary[reg] = {}
        for meth in sorted(grouped[reg]):
            rows = grouped[reg][meth]
            rel = [r for r in rows if not r.get("abstained")]
            abst = [r for r in rows if r.get("abstained")]

            def _mean_or_none(vals: list[float]) -> float | None:
                return float(np.mean(vals)) if vals else None

            def _med_or_none(vals: list[float]) -> float | None:
                return float(np.median(vals)) if vals else None

            ite_rs = [float(r["ite_r"]) for r in rel if r.get("ite_r") is not None]
            slopes = [float(r["cate_cal_slope"]) for r in rel if r.get("cate_cal_slope") is not None]
            disp_ratios = [
                float(r["pred_cate_sd"]) / float(r["true_cate_sd"])
                for r in rel
                if r.get("pred_cate_sd") is not None and r.get("true_cate_sd") is not None and float(r["true_cate_sd"]) > 1e-12
            ]
            flat_count = sum(
                1 for r in rel if r.get("pred_cate_sd") is not None and float(r["pred_cate_sd"]) < 1e-12
            )
            pehe_ratios = [
                float(r["pehe"]) / float(r["flat_pehe"])
                for r in rel
                if r.get("pehe") is not None and r.get("flat_pehe") is not None and float(r["flat_pehe"]) > 1e-12
            ]
            pop_covs = [1.0 if r.get("ate_cov_pop") else 0.0 for r in rel if r.get("ate_cov_pop") is not None]
            q_covs = [1.0 if r.get("ate_cov_query") else 0.0 for r in rel if r.get("ate_cov_query") is not None]
            norm_biases = [
                float(r["ate_bias_pop"]) / float(r["outcome_scale"])
                for r in rel
                if r.get("ate_bias_pop") is not None and r.get("outcome_scale")
            ]
            norm_abs = [abs(x) for x in norm_biases]
            manski_covs = [
                1.0 if r.get("manski_covers_ate_pop") else 0.0
                for r in abst
                if r.get("manski_covers_ate_pop") is not None
            ]
            # Unconditional MIL weight medians across ALL eligible stacks (explicitly counting 0.0!)
            mil_prop_all: list[float] = []
            mil_arm_all: list[float] = []
            mil_cate_all: list[float] = []
            for r in rel:
                mws = compute_unconditional_mil_weight_summary(r)
                if mws["prop_stack_eligible"] and mws["prop_mil_weight"] is not None:
                    mil_prop_all.append(float(mws["prop_mil_weight"]))
                if mws["arm0_stack_eligible"] and mws["arm0_mil_weight"] is not None:
                    mil_arm_all.append(float(mws["arm0_mil_weight"]))
                if mws["arm1_stack_eligible"] and mws["arm1_mil_weight"] is not None:
                    mil_arm_all.append(float(mws["arm1_mil_weight"]))
                if mws["cate_stack_eligible"] and mws["cate_mil_weight"] is not None:
                    mil_cate_all.append(float(mws["cate_mil_weight"]))

            runtimes = [float(r["runtime_sec"]) for r in rows if r.get("runtime_sec") is not None]
            summary[reg][meth] = {
                "n_total": len(rows),
                "n_released": len(rel),
                "n_abstained": len(abst),
                "ate_cov_pop_rate": _mean_or_none(pop_covs),
                "ate_cov_pop_hits": int(sum(pop_covs)),
                "ate_cov_query_rate": _mean_or_none(q_covs),
                "ate_cov_query_hits": int(sum(q_covs)),
                "manski_cov_pop_rate": _mean_or_none(manski_covs),
                "manski_cov_n_bounded": len(manski_covs),
                "manski_n_domain_unknown": len(abst) - len(manski_covs),
                "ate_bias_norm_mean": _mean_or_none(norm_biases),
                "ate_abs_err_norm_mean": _mean_or_none(norm_abs),
                "ite_r_n_defined": len(ite_rs),
                "ite_r_n_released": len(rel),
                "ite_r_mean_defined": _mean_or_none(ite_rs),
                "ite_r_median_defined": _med_or_none(ite_rs),
                "flat_prediction_count": flat_count,
                "flat_prediction_rate": float(flat_count) / float(len(rel)) if rel else None,
                "cate_dispersion_ratio_n": len(disp_ratios),
                "cate_dispersion_ratio_median": _med_or_none(disp_ratios),
                "cate_dispersion_below_half_count": sum(1 for x in disp_ratios if x < 0.5),
                "cate_cal_slope_n_defined": len(slopes),
                "cate_cal_slope_median_defined": _med_or_none(slopes),
                "pehe_over_flat_mean": _mean_or_none(pehe_ratios),
                "pehe_over_flat_median": _med_or_none(pehe_ratios),
                "mil_prop_w_n_eligible": len(mil_prop_all),
                "mil_prop_w_median_unconditional": _med_or_none(mil_prop_all),
                "mil_arm_w_n_eligible": len(mil_arm_all),
                "mil_arm_w_median_unconditional": _med_or_none(mil_arm_all),
                "mil_cate_w_n_eligible": len(mil_cate_all),
                "mil_cate_w_median_unconditional": _med_or_none(mil_cate_all),
                "runtime_sec_sum": round(float(sum(runtimes)), 2),
                "runtime_sec_median": _med_or_none(runtimes),
            }
    return summary


def run_laws_shard(
    suite_name: str,
    laws: Sequence[Any],
    *,
    seed: int = 0,
    mil_inner_folds: int = 3,
    n_draws: int = 2,
    save_predictions_dir: Path | None = None,
    worker_concurrency_slot: int = 0,
    total_concurrent_workers_on_device: int = 1,
    allow_retired_regression_only: bool = False,
    include_text_controls: bool = False,
    variants_override: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute one auditable shard with UTC start/stop timing, concurrency metadata, and optional `.npz` export."""
    if suite_name in RETIRED_CONSUMED_SEALED_SUITES and not allow_retired_regression_only:
        raise RuntimeError(
            f"Refusing to run retired consumed sealed_eval suite {suite_name!r}. "
            "All 5 consumed suites (R1..R4, Power) are permanently retired from blind evaluation. "
            "Mint a fresh locked suite or pass --allow-retired-regression-only for explicit non-blind regression."
        )
    prov = capture_code_provenance()
    shard_start_utc = datetime.now(timezone.utc).isoformat()
    t_shard0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    pred_artifacts: list[dict[str, Any]] = []
    text_controls: list[dict[str, Any]] = []

    for law in laws:
        for d in range(int(n_draws)):
            study, truth = law.sample_draw(d)
            has_notes = _study_has_ctx_notes(study)
            if include_text_controls and has_notes:
                text_controls.append(
                    _evaluate_frozen_text_controls_for_study(
                        study, truth, law_id=getattr(law, "law_id", study.study_id), draw_idx=int(d)
                    )
                )
            variants = (
                tuple(variants_override)
                if variants_override is not None
                else _planned_variants_for_study(has_notes)
            )
            for v in variants:
                est, cfg = _build_estimator(v, mil_inner_folds=mil_inner_folds, n_fold_jobs=5)
                mname = _method_name_for_variant(v, mil_inner_folds=mil_inner_folds)
                _reset_peak_vram()
                t0 = time.perf_counter()
                pred = est.fit_predict(study, seed=seed)
                dt = time.perf_counter() - t0
                rec = _extract_record(
                    study,
                    pred,
                    truth,
                    method_name=mname,
                    runtime_sec=dt,
                    peak_vram_gib=_peak_vram_gib(),
                    seed=seed,
                    identification_stratum=getattr(law, "identification_stratum", "identifiable"),
                    estimator_config=cfg,
                    code_provenance=prov,
                    extra_meta={
                        "suite": suite_name,
                        "law_id": getattr(law, "law_id", study.study_id),
                        "draw_idx": int(d),
                    },
                )
                rec["mil_weight_summary"] = compute_unconditional_mil_weight_summary(rec)
                records.append(rec)
                if save_predictions_dir is not None:
                    art = save_prediction_artifact(
                        pred,
                        save_predictions_dir,
                        suite=suite_name,
                        study_id=study.study_id,
                        method=mname,
                        seed=seed,
                    )
                    pred_artifacts.append(art)

    shard_wall_sec = round(time.perf_counter() - t_shard0, 2)
    shard_end_utc = datetime.now(timezone.utc).isoformat()
    return _sanitize_json(
        {
            "schema_version": "auditable_sealed_eval_shard_v2",
            "plan_version": _STANDARD_PLAN_VERSION,
            "suite": suite_name,
            "blind_sealed_status": (
                "RETIRED_CONSUMED_NOT_BLIND" if suite_name in RETIRED_CONSUMED_SEALED_SUITES else "ACTIVE"
            ),
            "n_draws": int(n_draws),
            "seed": int(seed),
            "mil_inner_folds": int(mil_inner_folds),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "pid": int(os.getpid()),
            "worker_concurrency_slot": int(worker_concurrency_slot),
            "total_concurrent_workers_on_device": int(total_concurrent_workers_on_device),
            "start_utc": shard_start_utc,
            "end_utc": shard_end_utc,
            "wall_time_sec": shard_wall_sec,
            "code_provenance": prov,
            "prediction_artifacts": pred_artifacts,
            "frozen_text_controls": text_controls,
            "hte_power_regime_summary": summarize_by_hte_power_regime(records),
            "records": records,
        }
    )


def merge_sealed_shards(
    shard_paths: Sequence[Path],
    out_path: Path,
    *,
    predictions_dir: Path | None = None,
) -> dict[str, Any]:
    """Strictly validate provenance, keys, digests, payloads, and optional `.npz` predictions before merging shards."""
    all_records: list[dict[str, Any]] = []
    all_text_controls: list[dict[str, Any]] = []
    shards_meta: list[dict[str, Any]] = []
    starts: list[datetime] = []
    ends: list[datetime] = []
    provs: list[dict[str, Any]] = []
    prov_sigs: set[tuple[str, ...]] = set()
    seen_keys: set[tuple[str, str, int, str]] = set()
    study_digests: dict[tuple[str, int], str] = {}
    payload_errors: list[str] = []
    pred_artifacts_verified = 0

    for sp in shard_paths:
        d = json.loads(sp.read_text(encoding="utf-8"))
        shard_prov = d.get("code_provenance")
        if shard_prov is not None:
            sig = _validate_and_sig_provenance(shard_prov, context=f"shard:{sp.name}")
            if sig not in prov_sigs:
                prov_sigs.add(sig)
                provs.append(shard_prov)
        st_name = str(d.get("suite") or "")
        recs = d.get("records", [])
        for r in recs:
            r_prov = r.get("code_provenance") or shard_prov
            rsig = _validate_and_sig_provenance(
                r_prov, context=f"record:{r.get('study_id')}:{r.get('method')} in {sp.name}"
            )
            if rsig not in prov_sigs:
                prov_sigs.add(rsig)
                provs.append(r_prov)
            r_suite = str(r.get("suite") or st_name)
            rk = (str(r["study_id"]), str(r["method"]), int(r.get("seed", 0)), r_suite)
            if rk in seen_keys:
                raise ValueError(f"Duplicate merged shard record key {rk} in {sp.name}")
            seen_keys.add(rk)
            dig = str(r.get("input_digest") or "")
            if not dig:
                raise ValueError(f"Missing input_digest for {rk} in {sp.name}")
            sk = (str(r["study_id"]), int(r.get("seed", 0)))
            if sk in study_digests and study_digests[sk] != dig:
                raise ValueError(f"Conflicting input_digest for {sk}: {study_digests[sk]} vs {dig} in {sp.name}")
            study_digests[sk] = dig
            payload_errors.extend(_validate_record_payload(r, context=f"{rk} in {sp.name}"))
            all_records.append(r)
        all_text_controls.extend(d.get("frozen_text_controls", []))

        if predictions_dir is not None:
            for art in d.get("prediction_artifacts", []):
                npz_p = predictions_dir / str(art["file"])
                if not npz_p.exists():
                    raise ValueError(f"Missing prediction artifact {npz_p} referenced in {sp.name}")
                if not verify_prediction_artifact(npz_p, str(art["prediction_sha256"])):
                    raise ValueError(f"Prediction artifact SHA-256 verification failed for {npz_p}")
                pred_artifacts_verified += 1

        if d.get("start_utc"):
            starts.append(datetime.fromisoformat(d["start_utc"]))
        if d.get("end_utc"):
            ends.append(datetime.fromisoformat(d["end_utc"]))
        shards_meta.append(
            {
                "file": sp.name,
                "suite": d.get("suite"),
                "cuda_visible_devices": d.get("cuda_visible_devices"),
                "worker_concurrency_slot": d.get("worker_concurrency_slot"),
                "total_concurrent_workers_on_device": d.get("total_concurrent_workers_on_device"),
                "start_utc": d.get("start_utc"),
                "end_utc": d.get("end_utc"),
                "wall_time_sec": d.get("wall_time_sec"),
                "n_records": len(recs),
                "n_prediction_artifacts": len(d.get("prediction_artifacts", [])),
            }
        )

    if len(all_records) == 0:
        raise ValueError("Refusing to merge empty shard set with 0 records.")
    if len(prov_sigs) != 1:
        raise ValueError(
            f"Refusing to merge shards with mixed or missing code_provenance ({len(prov_sigs)} distinct signatures); "
            "all shards in a frozen evaluation must share identical code, manifest, and encoder provenance."
        )
    if payload_errors:
        raise ValueError(
            f"Refusing to merge shards with {len(payload_errors)} invalid record payload(s), e.g. {payload_errors[:4]}"
        )
    sum_shard_wall_sec = round(sum(float(s.get("wall_time_sec") or 0.0) for s in shards_meta), 2)
    calendar_wall_sec = (
        round((max(ends) - min(starts)).total_seconds(), 2) if (starts and ends) else None
    )
    merged = _sanitize_json(
        {
            "schema_version": "auditable_sealed_eval_merged_v2",
            "plan_version": _STANDARD_PLAN_VERSION,
            "provenance_verified": True,
            "payloads_verified": True,
            "prediction_artifacts_verified": int(pred_artifacts_verified),
            "run_start_utc": min(starts).isoformat() if starts else None,
            "run_end_utc": max(ends).isoformat() if ends else None,
            "calendar_wall_time_sec": calendar_wall_sec,
            "sum_shard_wall_time_sec": sum_shard_wall_sec,
            "runtime_accounting_note": (
                "sum_shard_wall_time_sec adds elapsed times across concurrent shards and is NOT "
                "exclusive GPU time; calendar_wall_time_sec measures wall-clock span from first start to last stop."
            ),
            "code_provenance": provs[0],
            "shards": shards_meta,
            "frozen_text_controls": all_text_controls,
            "hte_power_regime_summary": summarize_by_hte_power_regime(all_records),
            "n_records": len(all_records),
            "records": all_records,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return merged


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auditable Sealed Evaluation Driver & Plan Verifier (A0B-6 / R5).")
    parser.add_argument("--dry-run-plan", action="store_true", help="Print provenance & retired-suite guard without running.")
    parser.add_argument("--suite", type=str, default=None)
    parser.add_argument("--allow-retired-regression-only", action="store_true")
    parser.add_argument(
        "--confirm-frozen-clean-head",
        action="store_true",
        help="Required explicit confirmation to execute an active untouched sealed_eval suite on clean frozen HEAD.",
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--n-draws", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mil-inner-folds", type=int, default=3)
    parser.add_argument("--save-predictions-dir", type=Path, default=None)
    parser.add_argument("--worker-concurrency-slot", type=int, default=0)
    parser.add_argument("--total-concurrent-workers-on-device", type=int, default=1)
    parser.add_argument("--include-text-controls", action="store_true")
    parser.add_argument("--merge", nargs="+", type=Path, default=None)
    parser.add_argument("--predictions-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run_plan:
        plan = _sanitize_json(
            {
                "schema_version": "auditable_sealed_eval_plan_v2",
                "plan_version": _STANDARD_PLAN_VERSION,
                "active_fresh_sealed_suites": sorted(ACTIVE_FRESH_SEALED_SUITES),
                "retired_consumed_sealed_suites": sorted(RETIRED_CONSUMED_SEALED_SUITES),
                "code_provenance": capture_code_provenance(),
            }
        )
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0

    if args.merge:
        if args.json_out is None:
            raise SystemExit("--json-out is required with --merge")
        merge_sealed_shards(args.merge, args.json_out, predictions_dir=args.predictions_dir)
        return 0

    if args.suite in RETIRED_CONSUMED_SEALED_SUITES and not args.allow_retired_regression_only:
        raise SystemExit(
            f"ERROR: Suite {args.suite!r} is permanently retired from blind evaluation. "
            "Do not re-run on consumed sealed_eval splits."
        )
    if args.suite in ACTIVE_FRESH_SEALED_SUITES:
        if not args.confirm_frozen_clean_head:
            raise SystemExit(
                f"ERROR: Refusing to run active untouched sealed suite {args.suite!r} without "
                "--confirm-frozen-clean-head (one-shot post-freeze execution only)."
            )
        prov_now = capture_code_provenance()
        if bool(prov_now.get("git_dirty", True)):
            raise SystemExit(
                f"ERROR: Refusing to run active untouched sealed suite {args.suite!r} on dirty worktree "
                f"(git_dirty=True, modified={prov_now.get('git_modified_count')}). Commit cleanly first."
            )
        if args.json_out is None:
            raise SystemExit("--json-out is required when running a sealed shard")
        all_laws = _load_active_sealed_suite_laws(args.suite)
        shard_laws = [
            law for idx, law in enumerate(all_laws) if idx % max(1, int(args.n_shards)) == int(args.shard_idx)
        ]
        res = run_laws_shard(
            args.suite,
            shard_laws,
            seed=int(args.seed),
            mil_inner_folds=int(args.mil_inner_folds),
            n_draws=int(args.n_draws),
            save_predictions_dir=args.save_predictions_dir,
            worker_concurrency_slot=int(args.worker_concurrency_slot),
            total_concurrent_workers_on_device=int(args.total_concurrent_workers_on_device),
            include_text_controls=bool(args.include_text_controls),
        )
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0
    raise SystemExit("Pass --dry-run-plan, --suite adv_r5_sealed --confirm-frozen-clean-head, or --merge <shards...> --json-out <path>.")


if __name__ == "__main__":
    raise SystemExit(main())
