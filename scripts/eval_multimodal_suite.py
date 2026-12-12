#!/usr/bin/env python3
"""Production explicit-feature and MultimodalTabularPFN evaluation suite.

Evaluates:
  Suite 1: Real OCI Stage-2 extracted all-evidence catalogs (S0/n1000/seed101 & seed102, raw unmasked)
  Suite 2: Full-LLM realistic cohorts (artifacts/llm_eval_cohorts/, N_ctx = 800 and N_ctx = 200)
  Suite 3: Complex out-of-family Full-LLM cohorts (artifacts/llm_eval_cohorts_complex/:
           epistatic_s8, nonparametric_s10, composite_var_width, dense_50_50; N_ctx = 800)
  Suite 4: Complex tabular oracle stress cohorts (/data1/ken/pcori_dev/oci_bench_complex/:
           S7..S12b + 5 non-NSCLC oncology contexts under multi_context/)

Compares SparseTabularCausalPFN (zero-shot explicit multimodal feature presets) head-to-head
against Longitudinal Run 5 and one or more MultimodalTabularPFN checkpoints
(--multimodal-run-dir, repeatable) and optional extra Tabular checkpoints
(--extra-tabular-dir, repeatable).
Derives model version labels and cohort counts dynamically from checkpoint directories
and discovered datasets. Saves structured JSON and a Markdown report.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr
import torch
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from oci.longitudinal.multimodal_pfn import (
    EXPLICIT_FEATURE_PRESETS,
    assemble_explicit_features_from_precomputed,
    load_multimodal_pfn_run,
    precompute_cohort_raw_features,
)
from oci.longitudinal.training import load_run as load_longitudinal_run
from oci.tabular_pfn.model import format_role_summary
from oci.tabular_pfn.preprocessing import TabularPreprocessor
from oci.tabular_pfn.prior import ROLE_NAMES
from oci.tabular_pfn.training import load_tabular_run

_META_TRUE_COLS = frozenset(
    {
        "true_treatment_prob",
        "true_outcome_prob",
        "true_y0_prob",
        "true_y1_prob",
        "true_ite_prob",
        "true_y0",
        "true_y1",
        "true_ite",
    }
)


#: Column prefixes stripped from every row before it reaches a model.
_ORACLE_PREFIXES = ("true_", "oracle_", "ground_truth", "doc_")
#: Label columns stripped from query rows before they reach a model.
_LABEL_COLUMNS = ("treatment_indicator", "outcome_indicator")
#: Classical baselines reported beside the foundation models (benchmarks/baseline_hparams.json).
DEFAULT_SUITE_BASELINES = ("arm_mean", "aipw_constant_enet", "r_learner_hgb", "causal_forest")



def _small_p_fixes(model) -> bool:
    """Whether a tabular model (or Stage-3 tabular head) expects small-P preprocessing."""
    return bool(getattr(getattr(model, "cfg", None), "small_p_fixes", False))

def strip_model_rows(rows: list[dict], *, labels: bool) -> list[dict]:
    """Rows without oracle columns (and, for query rows, without treatment/outcome)."""

    drop = _LABEL_COLUMNS if labels else ()
    return [
        {k: v for k, v in r.items() if not str(k).lower().startswith(_ORACLE_PREFIXES) and k not in drop}
        for r in rows
    ]


def suite4_feature_columns(metadata: dict, columns: list[str]) -> list[str]:
    """Oracle-covariate features of a complex cell: the documented features only.

    Built from ``metadata["features"]`` (as ``true_<name>``), excluding every
    unmeasured confounder's oracle column and any post-treatment column, so
    the model never sees a variable the scenario defines as unobserved.
    """

    excluded = {u.get("oracle_column") for u in metadata.get("unmeasured_confounders") or []}
    post = metadata.get("post_treatment") or []
    if isinstance(post, dict):
        post = list(post.get("columns", [])) + list(post.get("oracle_columns", []))
    for item in post:
        if isinstance(item, dict):
            excluded.update({item.get("oracle_column"), item.get("column")})
        else:
            excluded.add(str(item))
    available = set(columns)
    return [
        f"true_{name}"
        for name in metadata.get("features") or []
        if f"true_{name}" in available and f"true_{name}" not in excluded
        and f"true_{name}" not in _META_TRUE_COLS
    ]


def build_suite_baselines(names: list[str] | tuple[str, ...]) -> list:
    if not names:
        return []
    from oci.evaluation.cate_baselines import build_baselines, load_baseline_spec

    spec, _ = load_baseline_spec()
    chosen = [b for b in build_baselines(spec) if b.name in set(names)]
    missing = set(names) - {b.name for b in chosen}
    if missing:
        raise ValueError(f"unknown baselines {sorted(missing)}")
    return chosen


# ------------------------------------------------------------------------------
# Explicit multimodal features: the reference adapters' requirements, shared encodings
# ------------------------------------------------------------------------------
#: ``precompute_cohort_raw_features`` flags whose outputs are independent additions.
_ADDITIVE_NEEDS = (
    "need_nadir_peak", "need_icd", "need_lex", "need_tfidf", "need_sent", "need_latest_sent",
    "need_num", "need_note_stream", "need_presence",
)
#: Settings that change the text units (and so the sentence, number, and note-stream outputs).
_TEXT_UNIT_NEEDS = ("balanced_sentences", "note_chunk_tokens", "max_sentences", "sent_max_length", "sent_batch_size")


def explicit_feature_needs(cfg, *, need_note_stream: bool = False) -> dict:
    """``precompute_cohort_raw_features`` arguments for one feature config with structured features.

    Mirrors the reference adapters (``oci.evaluation.sealed_fm_methods.PatientEncodingCache``
    and ``oci.longitudinal.multimodal_pfn.extract_explicit_features_and_stream``): presets with
    ``always_include_note_meta`` need the note timeline (16 columns), plus the 10 cadence
    columns when they also use presence features, read with ``note_timeline_day_from_index``.
    """

    meta = bool(cfg.always_include_note_meta)
    return {
        "need_nadir_peak": bool(cfg.include_nadir_peak),
        "need_icd": cfg.icd_svd_dim > 0,
        "need_lex": cfg.lex_svd_dim > 0,
        "need_tfidf": cfg.lex_tfidf_dim > 0,
        "need_sent": cfg.sent_km_k > 0,
        "need_latest_sent": cfg.sent_km_k > 0 and bool(cfg.include_latest_sent_km),
        "need_num": cfg.num_km_k > 0,
        "need_note_stream": bool(need_note_stream),
        "need_note_meta": meta,
        "need_note_cadence": meta and bool(cfg.include_presence_features),
        "need_presence": bool(cfg.include_presence_features),
        "note_day_from_index": meta and bool(cfg.note_timeline_day_from_index),
        "balanced_sentences": bool(cfg.use_balanced_sentences),
        "max_sentences": int(cfg.max_sentences),
        "sent_batch_size": int(cfg.sent_batch_size),
        "sent_max_length": int(cfg.sent_max_length),
        "note_chunk_tokens": int(cfg.note_chunk_tokens),
    }


def _reads_number_batch(needs: dict) -> bool:
    # precompute_cohort_raw_features builds the number batch (which sets the cadence
    # columns' numeric-mention counts) exactly when numbers or the note stream are needed.
    return bool(needs["need_num"] or needs["need_note_stream"])


def _text_unit(needs: dict) -> tuple | None:
    """The text-unit settings a consumer's sentence/number/note-stream outputs depend on."""

    if not (needs["need_sent"] or needs["need_num"] or needs["need_note_stream"]):
        return None
    lossless_or_numbers = needs["balanced_sentences"] or needs["note_chunk_tokens"] > 0 or _reads_number_batch(needs)
    encoder = "notes_and_numbers" if lossless_or_numbers else "sentences"
    return (encoder, *(needs[k] for k in _TEXT_UNIT_NEEDS))


def _note_meta_variant(needs: dict) -> tuple | None:
    if not needs["need_note_meta"]:
        return None
    return (bool(needs["need_note_cadence"]), bool(needs["note_day_from_index"]))


def partition_feature_needs(consumers: dict) -> list[tuple[dict, list]]:
    """Group feature consumers that can share one ``precompute_cohort_raw_features`` call.

    ``consumers`` maps a key to :func:`explicit_feature_needs` output. Consumers share a
    call when every output they read is the one their own reference call would produce:
    the same text units for sentences, numbers, or note streams; the same note timeline
    variant (cadence columns and day source); and, for cadence columns, the same presence
    of the number batch that sets their numeric-mention counts. Additive outputs are
    unioned. Returns ``[(merged_needs, [keys])]`` in first-appearance order.
    """

    groups: list[dict] = []
    for key, needs in consumers.items():
        unit = _text_unit(needs)
        meta = _note_meta_variant(needs)
        cadence_nb = _reads_number_batch(needs) if needs["need_note_cadence"] else None
        for g in groups:
            if unit is not None and g["unit"] is not None and unit != g["unit"]:
                continue
            if meta is not None and g["meta"] is not None and meta != g["meta"]:
                continue
            reads_nb = g["reads_nb"] or _reads_number_batch(needs)
            wanted = [w for w in (g["cadence_nb"], cadence_nb) if w is not None]
            if any(w != reads_nb for w in wanted):
                continue
            break
        else:
            g = {"unit": None, "meta": None, "reads_nb": False, "cadence_nb": None, "needs": None, "keys": []}
            groups.append(g)
        if g["needs"] is None:
            g["needs"] = dict(needs)
        else:
            merged = g["needs"]
            for k in _ADDITIVE_NEEDS:
                merged[k] = bool(merged[k] or needs[k])
            if unit is not None and g["unit"] is None:
                merged.update({k: needs[k] for k in _TEXT_UNIT_NEEDS})
            if meta is not None and g["meta"] is None:
                merged.update(need_note_meta=True, need_note_cadence=needs["need_note_cadence"],
                              note_day_from_index=needs["note_day_from_index"])
        if g["unit"] is None and unit is None:
            # No consumer reads text units yet: keep the call from encoding text at all.
            g["needs"].update(balanced_sentences=False, note_chunk_tokens=0)
        g["unit"] = g["unit"] if g["unit"] is not None else unit
        g["meta"] = g["meta"] if g["meta"] is not None else meta
        g["reads_nb"] = g["reads_nb"] or _reads_number_batch(needs)
        g["cadence_nb"] = g["cadence_nb"] if g["cadence_nb"] is not None else cadence_nb
        g["keys"].append(key)
    return [(g["needs"], g["keys"]) for g in groups]


def precompute_feature_groups(rows: list[dict], device, backbone, tokenizer, groups: list[tuple[dict, list]]) -> dict:
    """``{consumer key: PrecomputedCohortFeatures}``, one encoding per group of :func:`partition_feature_needs`."""

    out: dict = {}
    for needs, keys in groups:
        pre = precompute_cohort_raw_features(rows, device, backbone=backbone, tokenizer=tokenizer, **needs)
        out.update({key: pre for key in keys})
    return out


def assemble_suite_features(pre, ctx_start: int, ctx_end: int, q_start: int, q_end: int, cfg):
    """``assemble_explicit_features_from_precomputed`` (structured features included), refusing
    an encoding that lacks the note timeline/cadence columns the config requires."""

    if cfg.always_include_note_meta:
        from oci.longitudinal.events import NOTE_CADENCE_SIZE
        from oci.longitudinal.mmai_v23 import TIMELINE_META_DIM

        width = TIMELINE_META_DIM + (NOTE_CADENCE_SIZE if cfg.include_presence_features else 0)
        if pre.x_note_meta is None:
            raise ValueError(
                f"the feature config needs {width} note timeline/cadence columns, but the cohort "
                "encoding has none (precompute with need_note_meta=True)"
            )
        if pre.x_note_meta.shape[1] != width:
            raise ValueError(
                f"the feature config needs {width} note timeline/cadence columns, but the cohort "
                f"encoding has {pre.x_note_meta.shape[1]}"
            )
    return assemble_explicit_features_from_precomputed(pre, ctx_start, ctx_end, q_start, q_end, cfg)


def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def baseline_pairs(baselines, Xc, t_ctx, y_ctx, Xq, *, cohort_id: str, truth_rec: dict, suffix: str = ""):
    """(prediction, truth) pairs for each classical baseline on one cohort's matrices."""

    from dataclasses import replace

    from oci.evaluation.cate_baselines import predict_cohort
    from oci.evaluation.cate_metrics import CohortTruth

    t0 = np.asarray(truth_rec["t0"], dtype=np.float64)
    t1 = np.asarray(truth_rec["t1"], dtype=np.float64)
    truth = CohortTruth(cohort_id=cohort_id, true_ite=t1 - t0, true_y0=t0, true_y1=t1,
                        true_prop=truth_rec.get("te"))
    out = []
    for baseline in baselines:
        pred = predict_cohort(baseline, _np(Xc), _np(t_ctx), _np(y_ctx), _np(Xq),
                              cohort_id=cohort_id, seed=0)
        out.append((replace(pred, method=f"{pred.method}{suffix}"), truth))
    return out


def harness_summary(method_records: dict[str, list[dict]], extra_pairs: list | None = None) -> dict:
    """Cohort-level summaries (oci.evaluation.cate_metrics) of every method's records.

    Records of one method are in cohort order, so the i-th record of every
    method belongs to cohort ``cohort_{i}``; each cohort is its own cluster.
    """

    from oci.evaluation.cate_metrics import records_to_pairs, score_cohorts, summarize

    pairs = []
    for method, recs in method_records.items():
        tagged = [{**r, "cohort": f"cohort_{i:04d}"} for i, r in enumerate(recs)]
        pairs.extend(records_to_pairs(tagged, method=method))
    pairs.extend(extra_pairs or [])
    if not pairs:
        return {}
    truths = {truth.cohort_id: truth for _, truth in pairs}
    return summarize(score_cohorts([pred for pred, _ in pairs], truths), n_boot=1000)


_VERSION_TAG_RE = re.compile(r"(?:^|[_\-/])(v\d+[a-z0-9]*)(?:$|[_\-/])", re.IGNORECASE)


def infer_tabular_names(run_dir: Path | str | None) -> tuple[str, str]:
    """Infer human title and short table prefix from a tabular checkpoint directory name."""
    if not run_dir:
        return "Tabular PFN", "PFN"
    name = Path(run_dir).name
    m = _VERSION_TAG_RE.search(name)
    if m:
        ver = m.group(1).lower()
        return f"Tabular {ver}", f"PFN-{ver}"
    return f"Tabular ({name})", f"PFN ({name})"


def infer_multimodal_names(run_dir: Path | str | None) -> tuple[str, str]:
    """Infer human title and short table prefix from a MultimodalTabularPFN checkpoint directory name."""
    if not run_dir:
        return "MultimodalTabularPFN", "MultimodalPFN"
    name = Path(run_dir).name
    m = _VERSION_TAG_RE.search(name)
    if m:
        ver = m.group(1).lower()
        return f"MultimodalTabularPFN ({ver})", f"MultimodalPFN {ver}"
    return f"MultimodalTabularPFN ({name})", f"MultimodalPFN ({name})"


def _suite_cohort_count(suite: dict | None) -> int | None:
    if not suite:
        return None
    overall = suite.get("overall")
    if not isinstance(overall, dict) or not overall:
        return None
    first_val = next(iter(overall.values()))
    if isinstance(first_val, dict):
        if "cohorts" in first_val:
            return int(first_val["cohorts"])
        if first_val:
            inner = next(iter(first_val.values()))
            if isinstance(inner, dict) and "cohorts" in inner:
                return int(inner["cohorts"])
    return None


def summarize_multimodal_records(records: list[dict]) -> dict:
    """Aggregate CATE/risk/propensity/ATE metrics across a list of cohort evaluation dicts."""
    if not records:
        return {}
    p0 = np.concatenate([r["p0"] for r in records])
    p1 = np.concatenate([r["p1"] for r in records])
    t0 = np.concatenate([r["t0"] for r in records])
    t1 = np.concatenate([r["t1"] for r in records])
    cate = p1 - p0
    tcate = t1 - t0
    e = np.concatenate([r["e"] for r in records])
    te = np.concatenate([r["te"] for r in records])
    within_rs, ate_errs = [], []
    for r in records:
        c = r["p1"] - r["p0"]
        tc = r["t1"] - r["t0"]
        ate_errs.append(float(c.mean() - tc.mean()))
        if len(c) > 1 and c.std() > 1e-8 and tc.std() > 1e-8:
            within_rs.append(float(np.corrcoef(c, tc)[0, 1]))
    pool_r = (
        float(np.corrcoef(cate, tcate)[0, 1])
        if len(cate) > 1 and cate.std() > 1e-8 and tcate.std() > 1e-8
        else 0.0
    )
    return {
        "cohorts": len(records),
        "query_patients": int(len(cate)),
        "cate_rmse": float(np.sqrt(np.mean((cate - tcate) ** 2))),
        "within_r": float(np.mean(within_rs)) if within_rs else 0.0,
        "pool_r": pool_r,
        "risk_rmse": float(np.sqrt(0.5 * (np.mean((p0 - t0) ** 2) + np.mean((p1 - t1) ** 2)))),
        "prop_rmse": float(np.sqrt(np.mean((e - te) ** 2))),
        "ate_rmse": float(np.sqrt(np.mean(np.square(ate_errs)))),
        "zero_cate_rmse": float(np.sqrt(np.mean(tcate**2))),
    }


def _stage2_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    mask = np.isfinite(pred) & np.isfinite(truth)
    p, t = pred[mask], truth[mask]
    return {
        "n": int(len(p)),
        "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "mae": float(np.mean(np.abs(p - t))),
        "ate_bias": float(np.mean(p) - np.mean(t)),
        "pred_sd": float(np.std(p)),
        "pearson": float(np.corrcoef(p, t)[0, 1]) if np.std(p) > 1e-8 and np.std(t) > 1e-8 else 0.0,
        "spearman": float(spearmanr(p, t).statistic) if np.std(p) > 1e-8 and np.std(t) > 1e-8 else 0.0,
    }


def average_fold_role_reports(fold_reports: list[list[dict]], n_folds: int) -> list[dict]:
    """Per-feature role probabilities averaged over a model's ``n_folds`` outer folds.

    ``fold_reports`` holds one ``column_role_report`` per fold of the model's own fold
    list (one preprocessing mode), so ``n_folds`` is that list's length. A feature absent
    from some folds counts as zero there; its label shows the folds it appeared in
    (``feature (k/n_folds)``).
    """

    n_folds = int(n_folds)
    if n_folds < 1 or len(fold_reports) != n_folds:
        raise ValueError(f"expected one role report per fold ({n_folds}), got {len(fold_reports)}")
    sums: dict[str, dict[str, float]] = {}
    counts: dict[str, int] = {}
    for rep in fold_reports:
        seen: set[str] = set()
        for row in rep:
            fn = row["feature"]
            if fn in seen:
                raise ValueError(f"feature {fn!r} appears twice in one fold's role report")
            seen.add(fn)
            acc = sums.setdefault(fn, {})
            for k, v in row.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    acc[k] = acc.get(k, 0.0) + float(v)
            counts[fn] = counts.get(fn, 0) + 1
    avg_report = []
    for fn, acc in sums.items():
        avg = {k: float(v / n_folds) for k, v in acc.items()}
        p_sig = float(avg.get("p_signal", 0.0))
        avg["p_signal"] = p_sig
        avg["p_any_confounder"] = float(avg.get("p_confounder", 0.0) + avg.get("p_dual_role", 0.0))
        avg["p_any_modifier"] = float(avg.get("p_modifier", 0.0) + avg.get("p_dual_role", 0.0))
        best_r = max(ROLE_NAMES[1:], key=lambda r: avg.get(f"p_{r}", 0.0)) if p_sig >= 0.5 else "noise"
        avg_report.append({"feature": f"{fn} ({counts[fn]}/{n_folds})", "predicted_role": best_r, **avg})
    return avg_report


@torch.inference_mode()
def _score_tabular_model(model, X_ctx_t, t_ctx_t, y_ctx_t, X_q_t, *, M_ctx_t=None, M_q_t=None):
    ol, pl, sc, _ = model(X_ctx_t, t_ctx_t, y_ctx_t, X_q_t, M_ctx=M_ctx_t, M_q=M_q_t)
    mr, _ = model.risk_stats(ol, sc)
    p0_np, p1_np = mr.float().cpu().unbind(dim=1)
    return p0_np.numpy(), p1_np.numpy(), pl.float().sigmoid().cpu().numpy()


# ==============================================================================
# SUITE 1: REAL OCI STAGE-2 EXTRACTED ALL-EVIDENCE CATALOGS (RAW, UNMASKED)
# ==============================================================================
@torch.inference_mode()
def run_stage2_suite(
    tabular_models: list[tuple[str, object]],
    stage2_dirs: list[Path],
    device: str,
) -> dict:
    out: dict = {}
    for seed_dir in stage2_dirs:
        if not seed_dir.is_dir():
            print(f"[suite1] Skipping missing Stage-2 dir: {seed_dir}", flush=True)
            continue
        stage2_dir = seed_dir / "runs" / "default" / "output" / "stage2"
        pred_csv = stage2_dir / "posthoc_predictions_with_oracle_ite.csv"
        if not pred_csv.is_file():
            print(f"[suite1] Skipping missing {pred_csv}", flush=True)
            continue

        pred_df = pd.read_csv(pred_csv).sort_values("_oci_row_id").reset_index(drop=True)
        meta = json.loads((seed_dir / "data" / "metadata.json").read_text())
        true_confs = [x["name"] for x in meta.get("confounders", [])]
        true_mods = [x["name"] for x in meta.get("effect_modifiers", [])]

        ds = pd.read_parquet(seed_dir / "data" / "dataset.parquet")
        truth_ite = pred_df["true_ite"].to_numpy(dtype=np.float64)
        row_ids = pred_df["_oci_row_id"].to_numpy(dtype=np.int64)
        folds = pred_df["outer_fold"].to_numpy(dtype=np.int64)
        t_all = pred_df["treatment"].to_numpy(dtype=np.float32)
        y_all = pred_df["outcome"].to_numpy(dtype=np.float32)
        tp = ds["true_treatment_prob"].to_numpy(dtype=np.float64)[row_ids]

        # Precompute fold-wise preprocessed matrices once for all models
        # One preprocessing per small-P setting (TabularPreprocessor.for_model_config).
        small_p_flags = sorted({_small_p_fixes(m) for _, m in tabular_models}) or [False]
        fold_data: dict[bool, list] = {flag: [] for flag in small_p_flags}
        for f in sorted(np.unique(folds)):
            csv_path = stage2_dir / f"outer_{f:03d}" / "extraction" / "extracted_features.csv"
            feat_df = pd.read_csv(csv_path, low_memory=False)
            feat_df = feat_df.set_index("_oci_row_id").loc[row_ids].reset_index()
            feat_cols = [
                c for c in feat_df.columns if c != "_oci_row_id" and not c.lower().startswith(_ORACLE_PREFIXES)
            ]
            val_m = folds == f
            tr_m = ~val_m
            tr_tbl = pa.Table.from_pandas(feat_df.loc[tr_m, feat_cols], preserve_index=False)
            va_tbl = pa.Table.from_pandas(feat_df.loc[val_m, feat_cols], preserve_index=False)
            for flag in small_p_flags:
                pre = TabularPreprocessor(keep_presence_only_columns=flag, drop_reference_level=flag)
                X_tr, M_tr = pre.fit_transform(tr_tbl, feat_cols)
                X_va, M_va = pre.transform(va_tbl)
                fold_data[flag].append((val_m, tr_m, X_tr, M_tr, X_va, M_va, list(pre.feature_names)))

        m_s2 = _stage2_metrics(pred_df["estimated_cate"].to_numpy(dtype=np.float64), truth_ite)
        m_s2["prop_rmse"] = float(
            np.sqrt(np.mean((pred_df["propensity"].to_numpy(dtype=np.float64) - tp) ** 2))
        )
        key = str(seed_dir.name)
        if seed_dir.parent.name.startswith("n"):
            key = f"{seed_dir.parent.parent.name}/{seed_dir.parent.name}/{seed_dir.name}"

        seed_res = {
            "true_confounders": true_confs,
            "true_modifiers": true_mods,
            "methods": {"OCI Stage-2 Ensemble": m_s2},
            "role_summaries": {},
        }
        print(f"\n{'=' * 96}\nSUITE 1 — REAL STAGE-2 CATALOG (RAW UNMASKED): {key}")
        print(f"  True confounders: {true_confs} | True modifiers: {true_mods}\n{'=' * 96}")
        print(
            f"  {'OCI Stage-2 Ensemble':<28s} RMSE={m_s2['rmse']:.4f} MAE={m_s2['mae']:.4f} "
            f"ATEbias={m_s2['ate_bias']:+.4f} r={m_s2['pearson']:+.3f} rho={m_s2['spearman']:+.3f} "
            f"PropRMSE={m_s2['prop_rmse']:.4f}"
        )

        for label, tab_model in tabular_models:
            pfn_cate = np.empty(len(pred_df), dtype=np.float64)
            pfn_prop = np.empty(len(pred_df), dtype=np.float64)
            model_folds = fold_data[_small_p_fixes(tab_model)]
            fold_reports: list[list[dict]] = []
            t0 = time.perf_counter()

            for val_m, tr_m, X_tr, M_tr, X_va, M_va, fnames in model_folds:
                mem, scale = tab_model.condition(
                    torch.from_numpy(X_tr).to(device),
                    torch.from_numpy(t_all[tr_m]).to(device),
                    torch.from_numpy(y_all[tr_m]).to(device),
                    M_ctx=torch.from_numpy(M_tr).to(device),
                )
                ol, pl = tab_model.query(
                    torch.from_numpy(X_va).to(device),
                    mem,
                    scale,
                    M_q=torch.from_numpy(M_va).to(device),
                )
                mr, _ = tab_model.risk_stats(ol, scale)
                p0, p1 = mr.float().cpu().unbind(dim=1)
                pfn_cate[val_m] = (p1 - p0).numpy()
                pfn_prop[val_m] = pl.float().sigmoid().cpu().numpy()

                fold_reports.append(tab_model.column_role_report(mem, fnames, calibrated=True))

            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            m = _stage2_metrics(pfn_cate, truth_ite)
            m["prop_rmse"] = float(np.sqrt(np.mean((pfn_prop - tp) ** 2)))
            m["runtime_s"] = round(dt, 2)
            seed_res["methods"][label] = m
            print(
                f"  {label:<28s} RMSE={m['rmse']:.4f} MAE={m['mae']:.4f} "
                f"ATEbias={m['ate_bias']:+.4f} r={m['pearson']:+.3f} rho={m['spearman']:+.3f} "
                f"PredSD={m['pred_sd']:.4f} PropRMSE={m['prop_rmse']:.4f} ({dt:.2f}s)"
            )

            avg_report = average_fold_role_reports(fold_reports, len(model_folds))
            role_txt = format_role_summary(avg_report, top_k=8)
            seed_res["role_summaries"][label] = role_txt
            print(role_txt, flush=True)

        out[key] = seed_res
    return out


# ==============================================================================
# SUITE 2 & 3: FULL-LLM MULTIMODAL COHORT BENCHMARKS (REALISTIC + COMPLEX)
# ==============================================================================
@torch.inference_mode()
def run_multimodal_cohort_suite(
    suite_name: str,
    cohort_items: list[tuple[str, str, Path]],  # (group_tag, cohort_name, parquet_path)
    tab_model,
    tab_label: str,
    backbone,
    tokenizer,
    run5_model,
    run5_label: str,
    multimodal_models: list[tuple[str, object]],
    presets: list[str],
    n_ctx_list: tuple[int, ...],
    device: str,
    *,
    extra_tabular_models: list[tuple[str, object]] | None = None,
    extra_tabular_presets: list[str] | None = None,
    baselines: list | None = None,
) -> dict:
    if not cohort_items:
        return {}
    baselines = list(baselines or [])
    baseline_preset = presets[0] if presets else None
    extra_pairs: dict[int, list] = {n_ctx: [] for n_ctx in n_ctx_list}
    processed = 0

    extra_tab = list(extra_tabular_models or [])
    extra_pres = list(extra_tabular_presets) if extra_tabular_presets else list(presets)
    all_presets = list(dict.fromkeys(list(presets) + (extra_pres if extra_tab else [])))

    method_names = [f"{tab_label} [{p}]" for p in presets]
    for et_label, _ in extra_tab:
        for p in extra_pres:
            method_names.append(f"{et_label} [{p}]")
    if run5_model is not None:
        method_names.append(run5_label)
    for mm_label, _ in multimodal_models:
        method_names.append(mm_label)

    # Track overall and per-group records
    overall: dict[int, dict[str, list[dict]]] = {
        n_ctx: {m: [] for m in method_names} for n_ctx in n_ctx_list
    }
    by_group: dict[str, dict[int, dict[str, list[dict]]]] = {}
    t0 = time.monotonic()
    use_bf16 = str(device).startswith("cuda") and torch.cuda.is_bf16_supported()

    # Each preset and model reads the encoding its reference adapter would build; presets
    # and models with incompatible text units or note timeline variants get separate ones.
    feature_consumers = {("preset", p): explicit_feature_needs(EXPLICIT_FEATURE_PRESETS[p]) for p in all_presets}
    for mm_i, (_, mm_m) in enumerate(multimodal_models):
        feature_consumers[("model", mm_i)] = explicit_feature_needs(
            mm_m.feature_cfg,
            need_note_stream=getattr(getattr(mm_m, "temporal_encoder", None), "has_note_numeric", False),
        )
    feature_groups = partition_feature_needs(feature_consumers)
    if len(feature_groups) > 1:
        print(
            f"  [{suite_name}] {len(feature_groups)} cohort encodings per cohort for incompatible presets/models: "
            + "; ".join(", ".join(str(k[1]) if k[0] == "preset" else multimodal_models[k[1]][0] for k in keys)
                        for _, keys in feature_groups),
            flush=True,
        )

    for idx, (tag, cname, cpath) in enumerate(cohort_items, 1):
        raw_rows = pq.read_table(cpath).to_pylist()
        n_total = len(raw_rows)
        q_start = min(800, max(n_total - 200, int(0.8 * n_total)))
        q_end = n_total
        # Truth is read now and kept apart; models only ever see stripped rows.
        t_all = np.asarray([r["treatment_indicator"] for r in raw_rows], dtype=np.float32)
        y_all = np.asarray([r["outcome_indicator"] for r in raw_rows], dtype=np.float32)
        t0_q = np.asarray([r["true_y0"] for r in raw_rows[q_start:q_end]], dtype=np.float32)
        t1_q = np.asarray([r["true_y1"] for r in raw_rows[q_start:q_end]], dtype=np.float32)
        te_q = np.asarray([r["true_treatment_prob"] for r in raw_rows[q_start:q_end]], dtype=np.float32)
        rows = strip_model_rows(raw_rows[:q_start], labels=False) + strip_model_rows(
            raw_rows[q_start:], labels=True
        )
        del raw_rows
        cohort_id = f"cohort_{processed:04d}"
        processed += 1

        pres = precompute_feature_groups(rows, device, backbone, tokenizer, feature_groups)

        grp_bucket = by_group.setdefault(
            tag, {n_ctx: {m: [] for m in method_names} for n_ctx in n_ctx_list}
        )

        for n_ctx in n_ctx_list:
            eff_ctx = min(n_ctx, q_start)
            t_c = torch.from_numpy(t_all[:eff_ctx]).to(device)
            y_c = torch.from_numpy(y_all[:eff_ctx]).to(device)

            cached_explicit: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for preset in all_presets:
                Xc, Xq, _ = assemble_suite_features(
                    pres[("preset", preset)], 0, eff_ctx, q_start, q_end, EXPLICIT_FEATURE_PRESETS[preset]
                )
                cached_explicit[preset] = (Xc, Xq)

            if baselines and baseline_preset is not None:
                Xc_b, Xq_b = cached_explicit[baseline_preset]
                extra_pairs[n_ctx].extend(
                    baseline_pairs(baselines, Xc_b, t_all[:eff_ctx], y_all[:eff_ctx], Xq_b,
                                   cohort_id=cohort_id,
                                   truth_rec={"t0": t0_q, "t1": t1_q, "te": te_q},
                                   suffix=f" [{baseline_preset}]")
                )

            for preset in presets:
                Xc, Xq = cached_explicit[preset]
                p0, p1, ep = _score_tabular_model(tab_model, Xc, t_c, y_c, Xq)
                rec = {"p0": p0, "p1": p1, "e": ep, "t0": t0_q, "t1": t1_q, "te": te_q}
                mname = f"{tab_label} [{preset}]"
                overall[n_ctx][mname].append(rec)
                grp_bucket[n_ctx][mname].append(rec)

            for et_label, et_model in extra_tab:
                for preset in extra_pres:
                    Xc, Xq = cached_explicit[preset]
                    p0, p1, ep = _score_tabular_model(et_model, Xc, t_c, y_c, Xq)
                    rec = {"p0": p0, "p1": p1, "e": ep, "t0": t0_q, "t1": t1_q, "te": te_q}
                    mname = f"{et_label} [{preset}]"
                    overall[n_ctx][mname].append(rec)
                    grp_bucket[n_ctx][mname].append(rec)

            if run5_model is not None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    ol5, pl5, sc5 = run5_model(rows[:eff_ctx], rows[q_start:q_end])
                m5, _ = run5_model.risk_stats(ol5, sc5)
                p0_5, p1_5 = m5.float().cpu().unbind(dim=1)
                rec5 = {
                    "p0": p0_5.numpy(),
                    "p1": p1_5.numpy(),
                    "e": pl5.float().sigmoid().cpu().numpy(),
                    "t0": t0_q,
                    "t1": t1_q,
                    "te": te_q,
                }
                overall[n_ctx][run5_label].append(rec5)
                grp_bucket[n_ctx][run5_label].append(rec5)

            for mm_i, (mm_label, mm_model) in enumerate(multimodal_models):
                # The precomputed encoding of the model's own feature config (and note stream).
                pre = pres[("model", mm_i)]
                mm_Xc, mm_Xq, _ = assemble_suite_features(
                    pre, 0, eff_ctx, q_start, q_end, mm_model.feature_cfg
                )
                mm_ns = None
                if pre.note_stream is not None and getattr(
                    getattr(mm_model, "temporal_encoder", None), "has_note_numeric", False
                ):
                    ns_ctx = pre.note_stream.slice_patients(0, eff_ctx)
                    ns_q = pre.note_stream.slice_patients(q_start, q_end)
                    # Concatenate context + query note streams cleanly when eff_ctx < q_start
                    if eff_ctx == q_start:
                        mm_ns = pre.note_stream.slice_patients(0, q_end)
                    else:
                        from oci.longitudinal.note_numbers import NoteNumericStreamData

                        n_c_notes = len(ns_ctx.note_embs)
                        mm_ns = NoteNumericStreamData(
                            note_embs=torch.cat([ns_ctx.note_embs, ns_q.note_embs], dim=0),
                            note_times=torch.cat([ns_ctx.note_times, ns_q.note_times], dim=0),
                            note_days=ns_ctx.note_days + ns_q.note_days,
                            note_lengths=ns_ctx.note_lengths + ns_q.note_lengths,
                            mention_ctx=torch.cat([ns_ctx.mention_ctx, ns_q.mention_ctx], dim=0),
                            mention_vals=torch.cat([ns_ctx.mention_vals, ns_q.mention_vals], dim=0),
                            mention_note_idx=torch.cat(
                                [ns_ctx.mention_note_idx, ns_q.mention_note_idx + n_c_notes], dim=0
                            ),
                        )
                ol_b, pl_b, sc_b, _ = mm_model.forward_multimodal_from_explicit(
                    mm_Xc,
                    mm_Xq,
                    rows[:eff_ctx],
                    rows[q_start:q_end],
                    t_ctx=t_c,
                    y_ctx=y_c,
                    note_stream=mm_ns,
                )
                mb, _ = mm_model.risk_stats(ol_b, sc_b)
                p0_b, p1_b = mb.float().cpu().unbind(dim=1)
                recb = {
                    "p0": p0_b.numpy(),
                    "p1": p1_b.numpy(),
                    "e": pl_b.float().sigmoid().cpu().numpy(),
                    "t0": t0_q,
                    "t1": t1_q,
                    "te": te_q,
                }
                overall[n_ctx][mm_label].append(recb)
                grp_bucket[n_ctx][mm_label].append(recb)

        if idx % 4 == 0 or idx == len(cohort_items):
            print(
                f"  [{suite_name} {idx:2d}/{len(cohort_items)}] {tag}/{cname} "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    summary = {
        "overall": {
            str(n_ctx): {m: summarize_multimodal_records(overall[n_ctx][m]) for m in method_names}
            for n_ctx in n_ctx_list
        },
        "by_group": {
            tag: {
                str(n_ctx): {
                    m: summarize_multimodal_records(by_group[tag][n_ctx][m]) for m in method_names
                }
                for n_ctx in n_ctx_list
            }
            for tag in sorted(by_group)
        },
        "harness": {
            str(n_ctx): harness_summary(overall[n_ctx], extra_pairs[n_ctx]) for n_ctx in n_ctx_list
        },
    }

    for n_ctx in n_ctx_list:
        print(f"\n{'=' * 106}")
        print(f"{suite_name} — OVERALL (N_ctx = {n_ctx}, {len(cohort_items)} cohorts)")
        print(f"{'=' * 106}")
        print(f"{'Method':<52s} {'cate':>7s} {'within':>7s} {'pool':>7s} {'risk':>7s} {'prop':>7s} {'ate':>7s}")
        print("-" * 106)
        for m in method_names:
            s = summary["overall"][str(n_ctx)][m]
            print(
                f"{m:<52s} {s['cate_rmse']:7.4f} {s['within_r']:+7.3f} {s['pool_r']:+7.3f} "
                f"{s['risk_rmse']:7.4f} {s['prop_rmse']:7.4f} {s['ate_rmse']:7.4f}"
            )
    if len(by_group) > 1:
        for tag in sorted(by_group):
            n_ctx = n_ctx_list[0]
            print(f"\n--- {suite_name} subgroup: {tag} (N_ctx = {n_ctx}) ---")
            for m in method_names:
                s = summary["by_group"][tag][str(n_ctx)][m]
                print(
                    f"  {m:<50s} cate={s['cate_rmse']:.4f} within={s['within_r']:+.3f} "
                    f"pool={s['pool_r']:+.3f} prop={s['prop_rmse']:.4f} ate={s['ate_rmse']:.4f}"
                )
    return summary


# ==============================================================================
# SUITE 4: COMPLEX OUT-OF-FAMILY TABULAR ORACLE BENCHMARK (S7-S12b + MULTI-CONTEXT)
# ==============================================================================
@torch.inference_mode()
def run_complex_tabular_suite(
    tabular_models: list[tuple[str, object]],
    bench_root: Path,
    device: str,
    baselines: list | None = None,
) -> dict:
    baselines = list(baselines or [])
    extra_pairs: list = []
    processed = 0
    if not bench_root.is_dir():
        print(f"[suite4] Skipping missing complex tabular root: {bench_root}", flush=True)
        return {}

    cells: list[tuple[str, Path]] = []
    # Core S7..S12b at n1000
    for scen in ("S7", "S8", "S9", "S10", "S11", "S12a", "S12b"):
        for pq_path in sorted(bench_root.glob(f"{scen}/n1000/seed*/data/dataset.parquet")):
            cells.append((scen, pq_path))
    # Multi-context oncology S12a/S12b at n1000
    mc_root = bench_root / "multi_context"
    if mc_root.is_dir():
        for ctx_dir in sorted(p for p in mc_root.iterdir() if p.is_dir() and p.name != "corpora"):
            for scen in ("S12a", "S12b"):
                for pq_path in sorted(ctx_dir.glob(f"{scen}/n1000/seed*/data/dataset.parquet")):
                    cells.append((f"mc_{ctx_dir.name}_{scen}", pq_path))

    if not cells:
        return {}

    by_group: dict[str, dict[str, list[dict]]] = {}
    overall: dict[str, list[dict]] = {lbl: [] for lbl, _ in tabular_models}
    t0 = time.monotonic()

    for idx, (group, pq_path) in enumerate(cells, 1):
        tbl = pq.read_table(pq_path)
        n = tbl.num_rows
        n_ctx = min(800, int(0.8 * n))
        metadata = json.loads((pq_path.parent / "metadata.json").read_text(encoding="utf-8"))
        feat_cols = suite4_feature_columns(metadata, tbl.column_names)
        if not feat_cols:
            continue
        cohort_id = f"cohort_{processed:04d}"
        processed += 1
        ctx_tbl = tbl.slice(0, n_ctx)
        q_tbl = tbl.slice(n_ctx, n - n_ctx)
        prepped = {}
        for flag in sorted({_small_p_fixes(m) for _, m in tabular_models}) or [False]:
            pre = TabularPreprocessor(keep_presence_only_columns=flag, drop_reference_level=flag)
            X_ctx, M_ctx = pre.fit_transform(ctx_tbl, feat_cols)
            X_q, M_q = pre.transform(q_tbl)
            prepped[flag] = tuple(torch.from_numpy(a).to(device) for a in (X_ctx, M_ctx, X_q, M_q))
        # Baselines and the progress line use the default (legacy) preprocessing.
        pre = TabularPreprocessor()
        X_ctx, _ = pre.fit_transform(ctx_tbl, feat_cols)
        X_q, _ = pre.transform(q_tbl)

        t_ctx = torch.from_numpy(ctx_tbl["treatment_indicator"].to_numpy(zero_copy_only=False).astype(np.float32)).to(device)
        y_ctx = torch.from_numpy(ctx_tbl["outcome_indicator"].to_numpy(zero_copy_only=False).astype(np.float32)).to(device)

        t0_q = q_tbl["true_y0"].to_numpy(zero_copy_only=False).astype(np.float32)
        t1_q = q_tbl["true_y1"].to_numpy(zero_copy_only=False).astype(np.float32)
        te_q = q_tbl["true_treatment_prob"].to_numpy(zero_copy_only=False).astype(np.float32)

        grp_rec = by_group.setdefault(group, {lbl: [] for lbl, _ in tabular_models})
        for lbl, model in tabular_models:
            X_ctx_t, M_ctx_t, X_q_t, M_q_t = prepped[_small_p_fixes(model)]
            p0, p1, ep = _score_tabular_model(
                model, X_ctx_t, t_ctx, y_ctx, X_q_t, M_ctx_t=M_ctx_t, M_q_t=M_q_t
            )
            rec = {"p0": p0, "p1": p1, "e": ep, "t0": t0_q, "t1": t1_q, "te": te_q}
            overall[lbl].append(rec)
            grp_rec[lbl].append(rec)
        if baselines:
            extra_pairs.extend(
                baseline_pairs(baselines, X_ctx, t_ctx, y_ctx, X_q, cohort_id=cohort_id,
                               truth_rec={"t0": t0_q, "t1": t1_q, "te": te_q})
            )

        if idx % 15 == 0 or idx == len(cells):
            print(
                f"  [suite4 {idx:3d}/{len(cells)}] {group} P={X_ctx.shape[1]} "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    summary = {
        "overall": {lbl: summarize_multimodal_records(overall[lbl]) for lbl, _ in tabular_models},
        "by_group": {
            grp: {lbl: summarize_multimodal_records(by_group[grp][lbl]) for lbl, _ in tabular_models}
            for grp in sorted(by_group)
        },
        "harness": harness_summary(overall, extra_pairs),
        "feature_rule": "metadata features minus unmeasured-confounder and post-treatment oracle columns",
    }
    print(f"\n{'=' * 102}")
    print(f"SUITE 4 — COMPLEX OUT-OF-FAMILY TABULAR BENCHMARK ({len(cells)} cells, N_ctx=800)")
    print(f"{'=' * 102}")
    for lbl, _ in tabular_models:
        s = summary["overall"][lbl]
        print(
            f"  OVERALL {lbl:<32s} cate={s['cate_rmse']:.4f} within={s['within_r']:+.3f} "
            f"pool={s['pool_r']:+.3f} prop={s['prop_rmse']:.4f} ate={s['ate_rmse']:.4f}"
        )
    for grp in sorted(by_group):
        parts = []
        for lbl, _ in tabular_models:
            s = summary["by_group"][grp][lbl]
            parts.append(f"{lbl}: cate={s['cate_rmse']:.4f} wr={s['within_r']:+.3f}")
        print(f"  {grp:<26s} | " + " | ".join(parts))
    return summary


# ==============================================================================
# MARKDOWN REPORT BUILDER
# ==============================================================================
def build_markdown_summary(payload: dict) -> str:
    meta = payload["meta"]
    tab_dir = meta.get("tabular_dir") or meta.get("tabular_v4_dir")
    tab_step = meta.get("tabular_step", meta.get("tabular_v4_step"))
    tab_title, _ = infer_tabular_names(tab_dir)
    if meta.get("tabular_name"):
        tab_title = str(meta["tabular_name"])

    lines = [
        f"# Explicit Multimodal / {tab_title} Evaluation Summary",
        "",
        f"- **{tab_title} checkpoint:** `{tab_dir}` (step `{tab_step}`)",
    ]
    for et in meta.get("extra_tabular_runs") or []:
        et_title = et.get("name") or infer_tabular_names(et.get("dir"))[0]
        lines.append(f"- **{et_title} checkpoint:** `{et['dir']}` (step `{et['step']}`)")
    if meta.get("run5_step") is not None:
        lines.append(
            f"- **Longitudinal Run 5 checkpoint:** `{meta['run5_dir']}` (step `{meta['run5_step']}`)"
        )
    mm_runs = meta.get("multimodal_runs")
    if mm_runs:
        for mm in mm_runs:
            mm_title = mm.get("name") or infer_multimodal_names(mm.get("dir"))[0]
            lines.append(f"- **{mm_title} checkpoint:** `{mm['dir']}` (step `{mm['step']}`)")
    elif meta.get("multimodal_step") is not None:
        mm_title = meta.get("multimodal_name") or infer_multimodal_names(meta.get("multimodal_dir"))[0]
        lines.append(
            f"- **{mm_title} checkpoint:** `{meta['multimodal_dir']}` (step `{meta['multimodal_step']}`)"
        )
    lines.append("")

    if payload.get("suite1_stage2"):
        lines.append("## Suite 1: Real OCI Stage-2 Extracted Catalogs (Raw, Unmasked)")
        lines.append("")
        for key, sres in payload["suite1_stage2"].items():
            lines.append(f"### {key}")
            lines.append("| Method | RMSE | MAE | ATE Bias | Pearson r | Spearman rho | Prop RMSE |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for m, v in sres["methods"].items():
                lines.append(
                    f"| {m} | {v['rmse']:.4f} | {v['mae']:.4f} | {v['ate_bias']:+.4f} | "
                    f"{v['pearson']:+.3f} | {v['spearman']:+.3f} | {v['prop_rmse']:.4f} |"
                )
            lines.append("")

    suite2 = payload.get("suite2_llm_realistic") or payload.get("suite2_llm16")
    for suite, base_title in (
        (suite2, "Suite 2: {n} Full-LLM Realistic Cohorts"),
        (payload.get("suite3_llm_complex"), "Suite 3: {n} Complex Out-of-Family Full-LLM Cohorts"),
    ):
        if not suite:
            continue
        n_coh = _suite_cohort_count(suite)
        title = (
            base_title.format(n=n_coh)
            if n_coh is not None
            else base_title.replace("{n} ", "")
        )
        lines.append(f"## {title}")
        lines.append("")
        for n_ctx, methods in suite["overall"].items():
            lines.append(f"### Overall (`N_ctx = {n_ctx}`)")
            lines.append("| Method | CATE RMSE | Within-r | Pool-r | Risk RMSE | Prop RMSE | ATE RMSE |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for m, s in methods.items():
                lines.append(
                    f"| {m} | {s['cate_rmse']:.4f} | {s['within_r']:+.3f} | {s['pool_r']:+.3f} | "
                    f"{s['risk_rmse']:.4f} | {s['prop_rmse']:.4f} | {s['ate_rmse']:.4f} |"
                )
            lines.append("")
        if len(suite.get("by_group", {})) > 1:
            n_ctx0 = next(iter(suite["overall"]))
            lines.append(f"### Subgroup Breakdown (`N_ctx = {n_ctx0}`)")
            lines.append("| Subgroup | Method | CATE RMSE | Within-r | Pool-r | Prop RMSE | ATE RMSE |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for grp, gdata in suite["by_group"].items():
                for m, s in gdata[n_ctx0].items():
                    lines.append(
                        f"| `{grp}` | {m} | {s['cate_rmse']:.4f} | {s['within_r']:+.3f} | "
                        f"{s['pool_r']:+.3f} | {s['prop_rmse']:.4f} | {s['ate_rmse']:.4f} |"
                    )
            lines.append("")

    if payload.get("suite4_complex_tabular"):
        s4 = payload["suite4_complex_tabular"]
        n_s4 = _suite_cohort_count(s4)
        s4_hdr = (
            f"## Suite 4: {n_s4} Complex Out-of-Family Tabular Stress Cohorts (`S7`–`S12b` + 5 Oncology Contexts)"
            if n_s4 is not None
            else "## Suite 4: Complex Out-of-Family Tabular Stress Cohorts (`S7`–`S12b` + 5 Oncology Contexts)"
        )
        lines.append(s4_hdr)
        lines.append("")
        lines.append("| Group | Method | CATE RMSE | Within-r | Pool-r | Prop RMSE | ATE RMSE |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for m, s in s4["overall"].items():
            lines.append(
                f"| **OVERALL** | {m} | {s['cate_rmse']:.4f} | {s['within_r']:+.3f} | "
                f"{s['pool_r']:+.3f} | {s['prop_rmse']:.4f} | {s['ate_rmse']:.4f} |"
            )
        for grp, gdata in s4["by_group"].items():
            for m, s in gdata.items():
                lines.append(
                    f"| `{grp}` | {m} | {s['cate_rmse']:.4f} | {s['within_r']:+.3f} | "
                    f"{s['pool_r']:+.3f} | {s['prop_rmse']:.4f} | {s['ate_rmse']:.4f} |"
                )
        lines.append("")

    from oci.evaluation.cate_metrics import to_markdown

    harness_sections = [
        ("Suite 2", payload.get("suite2_llm_realistic")),
        ("Suite 3", payload.get("suite3_llm_complex")),
    ]
    for title, suite in harness_sections:
        for n_ctx, table in ((suite or {}).get("harness") or {}).items():
            if table:
                lines += [f"## {title} cohort-level harness (N_ctx = {n_ctx}; mean [95% CI])", "",
                          to_markdown(table), ""]
    s4h = (payload.get("suite4_complex_tabular") or {}).get("harness")
    if s4h:
        lines += ["## Suite 4 cohort-level harness (mean [95% CI])", "", to_markdown(s4h), ""]

    return "\n".join(lines) + "\n"


def _unique_label(base: str, seen: set[str], fallback_tag: str) -> str:
    if base not in seen:
        seen.add(base)
        return base
    alt = f"{base} [{fallback_tag}]"
    i = 2
    while alt in seen:
        alt = f"{base} [{fallback_tag}#{i}]"
        i += 1
    seen.add(alt)
    return alt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multimodal & Tabular PFN complete benchmark suite")
    p.add_argument(
        "--baselines",
        default=",".join(DEFAULT_SUITE_BASELINES),
        help="Comma-separated classical baselines (benchmarks/baseline_hparams.json) for Suites 2-4.",
    )
    p.add_argument("--no-baselines", action="store_true", help="Skip the classical baselines.")
    p.add_argument(
        "--tabular-dir",
        dest="tabular_dir",
        type=Path,
        default=REPO / "artifacts/SparseTabularCausalPFN_2026-12-09",
    )
    p.add_argument(
        "--tabular-checkpoint",
        choices=("final", "best"),
        default="final",
        help="Tabular PFN checkpoint for --tabular-dir and --extra-tabular-dir: checkpoint.pt "
        "(the default) or best_checkpoint.pt when present (explicit opt-in).",
    )
    p.add_argument(
        "--extra-tabular-dir",
        action="append",
        type=Path,
        default=[],
        help="Optional additional Tabular PFN checkpoint directory (repeatable for head-to-head runs).",
    )
    p.add_argument(
        "--extra-tabular-presets",
        nargs="+",
        choices=sorted(EXPLICIT_FEATURE_PRESETS),
        default=None,
        help="Explicit feature presets to evaluate on --extra-tabular-dir models (defaults to --presets / --complex-presets).",
    )
    p.add_argument(
        "--backbone-path",
        type=Path,
        default=REPO / "artifacts/tinyoncbert_6l_384d",
    )
    p.add_argument(
        "--run5-dir",
        type=Path,
        default=REPO / "artifacts/archive/CausalStudyModel_2026-11-18",
    )
    p.add_argument(
        "--multimodal-run-dir",
        action="append",
        type=Path,
        default=[],
        help="Trained MultimodalTabularPFN checkpoint directory (repeatable for head-to-head comparisons).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "artifacts/eval_multimodal_suite",
    )
    p.add_argument(
        "--stage2-roots",
        nargs="*",
        type=Path,
        default=[
            Path("/data1/ken/pcori_dev/oci_bench/S0/n1000/seed101"),
            Path("/data1/ken/pcori_dev/oci_bench/S0/n1000/seed102"),
        ],
    )
    p.add_argument(
        "--llm-realistic-dir",
        "--llm16-dir",
        dest="llm_realistic_dir",
        type=Path,
        default=REPO / "artifacts/llm_eval_cohorts",
    )
    p.add_argument(
        "--llm-complex-dir",
        type=Path,
        default=REPO / "artifacts/llm_eval_cohorts_complex",
    )
    p.add_argument(
        "--complex-tabular-dir",
        type=Path,
        default=Path("/data1/ken/pcori_dev/oci_bench_complex"),
    )
    p.add_argument(
        "--presets",
        nargs="+",
        choices=sorted(EXPLICIT_FEATURE_PRESETS),
        default=[
            "sent_256",
            "struct_only",
            "sent_256_lex_128",
            "explicit_temp128",
            "explicit_full",
            "multimodal_presence_2026-12-09",
        ],
    )
    p.add_argument(
        "--complex-presets",
        nargs="+",
        choices=sorted(EXPLICIT_FEATURE_PRESETS),
        default=["sent_256", "multimodal_presence_2026-12-09"],
    )
    p.add_argument("--skip-stage2", action="store_true")
    p.add_argument(
        "--skip-llm-realistic",
        "--skip-llm16",
        dest="skip_llm_realistic",
        action="store_true",
    )
    p.add_argument("--skip-llm-complex", action="store_true")
    p.add_argument("--skip-complex-tabular", action="store_true")
    p.add_argument("--skip-run5", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dev = args.device
    t0 = time.monotonic()
    seen_labels: set[str] = set()

    tab_prefer_best = args.tabular_checkpoint == "best"
    tab_model, tab_meta = load_tabular_run(args.tabular_dir, dev, prefer_best=tab_prefer_best)
    tab_step = int(tab_meta.get("step", -1))
    tab_title, tab_prefix = infer_tabular_names(args.tabular_dir)
    tab_label = _unique_label(f"{tab_prefix} (s{tab_step})", seen_labels, args.tabular_dir.name)
    print(f"Loaded {tab_title} (step={tab_step}) on {dev} in {time.monotonic() - t0:.1f}s", flush=True)

    extra_tabular_models: list[tuple[str, object]] = []
    extra_tabular_meta: list[dict] = []
    for et_dir in args.extra_tabular_dir:
        if not et_dir.is_dir():
            print(f"[warn] Skipping missing extra tabular dir: {et_dir}", flush=True)
            continue
        et_m, et_meta = load_tabular_run(et_dir, dev, prefer_best=tab_prefer_best)
        et_step = int(et_meta.get("step", -1))
        et_title, et_prefix = infer_tabular_names(et_dir)
        et_label = _unique_label(f"{et_prefix} (s{et_step})", seen_labels, et_dir.name)
        extra_tabular_models.append((et_label, et_m))
        extra_tabular_meta.append(
            {"dir": str(et_dir), "step": et_step, "name": et_title, "label": et_label}
        )
        print(f"Loaded {et_title} ({et_label})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.backbone_path)
    backbone = AutoModel.from_pretrained(args.backbone_path).to(dev).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    run5_model = None
    run5_step = None
    run5_label = ""
    if not args.skip_run5 and args.run5_dir.is_dir():
        ck5_path = args.run5_dir / "best_checkpoint.pt"
        if ck5_path.is_file():
            ck5 = torch.load(ck5_path, map_location="cpu", weights_only=False)
            run5_step = int(ck5["step"])
            run5_model, _ = load_longitudinal_run(args.run5_dir, dev, note_batch_size=128)
            run5_model.load_state_dict(ck5["weights"], strict=True)
            run5_model.eval()
            run5_label = _unique_label(f"Longitudinal Run 5 (s{run5_step})", seen_labels, args.run5_dir.name)
            print(f"Loaded {run5_label}", flush=True)

    multimodal_models: list[tuple[str, object]] = []
    multimodal_meta: list[dict] = []
    for mm_dir in args.multimodal_run_dir:
        if not mm_dir.is_dir():
            print(f"[warn] Skipping missing MultimodalTabularPFN dir: {mm_dir}", flush=True)
            continue
        mm_m, mm_s = load_multimodal_pfn_run(
            mm_dir,
            device=dev,
            prefer_best=False,
            backbone_override=args.backbone_path,
        )
        mm_step = int(mm_s.get("step", -1))
        mm_title, mm_prefix = infer_multimodal_names(mm_dir)
        mm_label = _unique_label(f"{mm_prefix} (s{mm_step})", seen_labels, mm_dir.name)
        multimodal_models.append((mm_label, mm_m))
        multimodal_meta.append(
            {"dir": str(mm_dir), "step": mm_step, "name": mm_title, "label": mm_label}
        )
        print(f"Loaded {mm_title} ({mm_label})", flush=True)

    tabular_models: list[tuple[str, object]] = [(tab_label, tab_model)]
    tabular_models.extend(extra_tabular_models)
    for mm_label, mm_m in multimodal_models:
        tabular_models.append((f"{mm_label} [tab-head]", mm_m.tabular_head))

    first_mm = multimodal_meta[0] if multimodal_meta else None
    payload: dict = {
        "meta": {
            "device": dev,
            "tabular_dir": str(args.tabular_dir),
            "tabular_checkpoint": args.tabular_checkpoint,
            "tabular_step": tab_step,
            "tabular_name": tab_title,
            "tabular_label": tab_label,
            "extra_tabular_runs": extra_tabular_meta,
            "backbone_path": str(args.backbone_path),
            "run5_dir": str(args.run5_dir),
            "run5_step": run5_step,
            "multimodal_dir": first_mm["dir"] if first_mm else None,
            "multimodal_step": first_mm["step"] if first_mm else None,
            "multimodal_name": first_mm["name"] if first_mm else None,
            "multimodal_label": first_mm["label"] if first_mm else None,
            "multimodal_runs": multimodal_meta,
        }
    }

    suite_baselines = build_suite_baselines(
        [] if args.no_baselines else [b.strip() for b in args.baselines.split(",") if b.strip()]
    )

    if not args.skip_stage2:
        payload["suite1_stage2"] = run_stage2_suite(tabular_models, args.stage2_roots, dev)

    if not args.skip_llm_realistic and args.llm_realistic_dir.is_dir():
        cpaths = sorted(Path(p) for p in glob.glob(str(args.llm_realistic_dir / "*/dataset.parquet")))
        items = [("realistic_llm", p.parent.name, p) for p in cpaths]
        payload["suite2_llm_realistic"] = run_multimodal_cohort_suite(
            f"SUITE 2 — {len(items)} FULL-LLM REALISTIC COHORTS",
            items,
            tab_model,
            tab_label,
            backbone,
            tokenizer,
            run5_model,
            run5_label,
            multimodal_models,
            args.presets,
            (800, 200),
            dev,
            extra_tabular_models=extra_tabular_models,
            extra_tabular_presets=args.extra_tabular_presets,
            baselines=suite_baselines,
        )

    if not args.skip_llm_complex and args.llm_complex_dir.is_dir():
        cpaths = sorted(
            Path(p) for p in glob.glob(str(args.llm_complex_dir / "*/*/dataset.parquet"))
        )
        items = [(p.parent.parent.name, p.parent.name, p) for p in cpaths]
        payload["suite3_llm_complex"] = run_multimodal_cohort_suite(
            f"SUITE 3 — {len(items)} COMPLEX FULL-LLM COHORTS",
            items,
            tab_model,
            tab_label,
            backbone,
            tokenizer,
            run5_model,
            run5_label,
            multimodal_models,
            args.complex_presets,
            (800,),
            dev,
            extra_tabular_models=extra_tabular_models,
            extra_tabular_presets=(
                [p for p in args.extra_tabular_presets if p in args.complex_presets]
                or args.extra_tabular_presets
                if args.extra_tabular_presets
                else None
            ),
            baselines=suite_baselines,
        )

    if not args.skip_complex_tabular:
        payload["suite4_complex_tabular"] = run_complex_tabular_suite(
            tabular_models, args.complex_tabular_dir, dev, baselines=suite_baselines
        )

    payload["meta"]["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    json_path = args.output_dir / "results.json"
    md_path = args.output_dir / "summary.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(build_markdown_summary(payload), encoding="utf-8")
    print(f"\nSaved multimodal evaluation outputs:\n  JSON: {json_path}\n  MD:   {md_path}", flush=True)


if __name__ == "__main__":
    main()
