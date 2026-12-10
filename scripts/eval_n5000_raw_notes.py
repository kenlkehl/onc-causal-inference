#!/usr/bin/env python3
"""Evaluate MultimodalTabularPFN checkpoints on S0/n5000/seed101 strictly raw patient notes
(and optionally Stage-2 extracted catalogs) head-to-head against OCI Stage-2 Ensemble and
the frozen tabular PFN baseline on the exact same 5 outer cross-fitting folds.

Supports any MultimodalTabularPFN explicit feature preset (e.g.
``multimodal_presence_2026-12-09`` or ``sent_256_num_128_tfidf_192``), reusing a single frozen
TinyOncBERT encoding pass and caching per-fold SentKM / NumKM projections across models.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import spearmanr
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.longitudinal.events import note_lexical_vector
from oci.longitudinal.mmai_v23 import (
    extract_note_timeline_and_cadence_features,
    extract_note_timeline_features,
    project_cached_sent_km,
)
from oci.longitudinal.model import _fit_lexical_basis
from oci.longitudinal.multimodal_pfn import ExplicitFeatureConfig, load_multimodal_pfn_run
from oci.longitudinal.note_numbers import (
    NoteNumericStreamData,
    NumberMentionBatch,
    encode_cohort_notes_and_numbers,
    extract_dedup_tfidf_features,
    fit_and_project_num_km,
    patient_clinical_ngrams,
)
from oci.tabular_pfn.preprocessing import TabularPreprocessor
from oci.tabular_pfn.training import load_tabular_run



def _small_p_fixes(model) -> bool:
    """Whether a tabular model (or Stage-3 tabular head) expects small-P preprocessing."""
    return bool(getattr(getattr(model, "cfg", None), "small_p_fixes", False))

def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    if p.exists():
        return p.resolve()
    cand = REPO_ROOT / p
    if cand.exists():
        return cand.resolve()
    return p


def _feature_sig(cfg: ExplicitFeatureConfig) -> tuple[Any, ...]:
    return (
        int(cfg.sent_km_k),
        int(cfg.num_km_k),
        round(float(cfg.num_km_tau), 4),
        int(cfg.lex_svd_dim),
        int(cfg.lex_tfidf_dim),
        round(float(cfg.lex_tfidf_max_corr), 4),
        int(cfg.lex_tfidf_cand_vocab),
        bool(cfg.include_presence_features),
        bool(cfg.note_timeline_day_from_index),
    )


def _sig_tag(sig: tuple[Any, ...]) -> str:
    sk, nk, tau, ld, td, tcorr, _, inc_cad, rel_days = sig
    parts: list[str] = []
    if sk > 0:
        parts.append(f"s{sk}")
    if nk > 0:
        parts.append(f"n{nk}(t{tau:.2f})")
    if ld > 0:
        parts.append(f"lex{ld}")
    if td > 0:
        parts.append(f"tfidf{td}(r{tcorr:.2f})")
    parts.append(("meta26" if inc_cad else "meta16") + ("(rel)" if rel_days else ""))
    return "+".join(parts)


def compute_metrics(
    cate: np.ndarray,
    truth_ite: np.ndarray,
    *,
    prop: np.ndarray | None = None,
    true_prop: np.ndarray | None = None,
    mu0: np.ndarray | None = None,
    mu1: np.ndarray | None = None,
    true_y0: np.ndarray | None = None,
    true_y1: np.ndarray | None = None,
) -> dict[str, Any]:
    m = np.isfinite(cate) & np.isfinite(truth_ite)
    p, t = cate[m].astype(np.float64), truth_ite[m].astype(np.float64)
    res: dict[str, Any] = {
        "n": int(len(p)),
        "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "mae": float(np.mean(np.abs(p - t))),
        "ate_pred": float(np.mean(p)),
        "ate_true": float(np.mean(t)),
        "ate_bias": float(np.mean(p) - np.mean(t)),
        "pred_sd": float(np.std(p)),
        "pearson": (
            float(np.corrcoef(p, t)[0, 1])
            if np.std(p) > 1e-8 and np.std(t) > 1e-8
            else 0.0
        ),
        "spearman": (
            float(spearmanr(p, t).statistic)
            if np.std(p) > 1e-8 and np.std(t) > 1e-8
            else 0.0
        ),
    }
    if prop is not None and true_prop is not None:
        pm = np.isfinite(prop) & np.isfinite(true_prop)
        res["prop_rmse"] = float(np.sqrt(np.mean((prop[pm] - true_prop[pm]) ** 2)))
    if (
        mu0 is not None
        and mu1 is not None
        and true_y0 is not None
        and true_y1 is not None
    ):
        rm = (
            np.isfinite(mu0)
            & np.isfinite(mu1)
            & np.isfinite(true_y0)
            & np.isfinite(true_y1)
        )
        res["risk_rmse"] = float(
            np.sqrt(
                0.5
                * (
                    np.mean((mu0[rm] - true_y0[rm]) ** 2)
                    + np.mean((mu1[rm] - true_y1[rm]) ** 2)
                )
            )
        )
    return res


def _build_note_stream_indexer(ns: NoteNumericStreamData):
    n_pats = ns.num_patients
    note_lens = np.asarray(ns.note_lengths, dtype=np.int64)
    note_offs = np.zeros(n_pats + 1, dtype=np.int64)
    note_offs[1:] = np.cumsum(note_lens)
    m_gn = ns.mention_note_idx.to("cpu", dtype=torch.long)
    m_offs = torch.searchsorted(m_gn, torch.from_numpy(note_offs), right=False).numpy()
    return (
        ns.note_embs.cpu(),
        ns.note_times.cpu(),
        ns.note_days,
        note_offs,
        ns.mention_ctx.cpu(),
        ns.mention_vals.cpu(),
        m_gn,
        m_offs,
    )


def _gather_note_stream_by_indices(
    indexer, indices: np.ndarray, device: torch.device
) -> NoteNumericStreamData:
    (
        note_embs_cpu,
        note_times_cpu,
        note_days_all,
        note_offs,
        m_ctx_cpu,
        m_vals_cpu,
        m_gn_cpu,
        m_offs,
    ) = indexer
    dim = int(note_embs_cpu.shape[1])

    ne_list, nt_list, nd_list, nl_list = [], [], [], []
    mc_list, mv_list, mg_list = [], [], []
    note_base = 0
    for p_idx in indices:
        n0, n1 = int(note_offs[p_idx]), int(note_offs[p_idx + 1])
        n_len = n1 - n0
        nl_list.append(n_len)
        nd_list.append(note_days_all[p_idx])
        if n_len > 0:
            ne_list.append(note_embs_cpu[n0:n1])
            nt_list.append(note_times_cpu[n0:n1])
            m0, m1 = int(m_offs[p_idx]), int(m_offs[p_idx + 1])
            if m1 > m0:
                mc_list.append(m_ctx_cpu[m0:m1])
                mv_list.append(m_vals_cpu[m0:m1])
                mg_list.append((m_gn_cpu[m0:m1] - n0) + note_base)
        note_base += n_len

    if ne_list:
        ne_t = torch.cat(ne_list, dim=0).to(device)
        nt_t = torch.cat(nt_list, dim=0).to(device)
    else:
        ne_t = torch.empty((0, dim), device=device, dtype=torch.float32)
        nt_t = torch.empty((0, 3), device=device, dtype=torch.float32)

    if mc_list:
        mc_t = torch.cat(mc_list, dim=0).to(device)
        mv_t = torch.cat(mv_list, dim=0).to(device)
        mg_t = torch.cat(mg_list, dim=0).to("cpu", dtype=torch.long)
    else:
        mc_t = torch.empty((0, dim), device=device, dtype=torch.float32)
        mv_t = torch.empty((0,), device=device, dtype=torch.float32)
        mg_t = torch.empty((0,), device="cpu", dtype=torch.long)

    return NoteNumericStreamData(
        note_embs=ne_t,
        note_times=nt_t,
        note_days=nd_list,
        note_lengths=nl_list,
        mention_ctx=mc_t,
        mention_vals=mv_t,
        mention_note_idx=mg_t,
    )


def _format_row(label: str, m: dict[str, Any]) -> str:
    inf_s = f"{m['inference_s']:.2f}s" if "inference_s" in m else "—"
    return (
        f"| {label:<50s} | {m['rmse']:.4f} | {m['mae']:.4f} | {m['ate_bias']:+.4f} "
        f"| {m['pearson']:+.3f} | {m['spearman']:+.3f} | {m.get('risk_rmse', float('nan')):.4f} "
        f"| {m.get('prop_rmse', float('nan')):.4f} | {inf_s:>7s} |"
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "5-fold strictly-raw-notes (and optional Stage-2 extracted catalog) benchmark "
            "on S0/n5000/seed101 comparing multimodal CausalPFN runs vs OCI Stage-2 Ensemble "
            "and frozen tabular PFN."
        )
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=Path("artifacts/MultimodalTabularPFN_2026-12-09"),
        help="Primary MultimodalTabularPFN run directory.",
    )
    ap.add_argument(
        "--extra-run-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional additional multimodal run directory (repeatable).",
    )
    ap.add_argument(
        "--tabular-dir",
        type=Path,
        default=Path("artifacts/SparseTabularCausalPFN_2026-12-09"),
        help="Frozen SparseTabularCausalPFN baseline run directory.",
    )
    ap.add_argument(
        "--no-tabular-baseline",
        action="store_true",
        help="Skip evaluating the frozen tabular PFN baseline.",
    )
    ap.add_argument(
        "--backbone-path",
        type=Path,
        default=Path("artifacts/tinyoncbert_6l_384d"),
        help="Frozen clinical text encoder path override.",
    )
    ap.add_argument(
        "--cohort-dir",
        type=Path,
        default=Path("artifacts/n5000_h200"),
        help="Cohort root directory containing data/dataset.parquet.",
    )
    ap.add_argument(
        "--stage2-dir",
        type=Path,
        default=None,
        help=(
            "OCI Stage-2 output directory containing cross_fitted_predictions.csv "
            "(default: <cohort-dir>/runs/qwen36_h200/stage2_closed_ontologies/output)."
        ),
    )
    ap.add_argument(
        "--include-latest",
        action="store_true",
        help="Also evaluate checkpoint.pt for each run if its step differs from best_checkpoint.pt.",
    )
    ap.add_argument(
        "--skip-stage2",
        action="store_true",
        help="Skip Part B evaluation on Stage-2 extracted_features.csv / filtered_features.csv.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Batch size for the single frozen TinyOncBERT encoding pass.",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device (default: cuda if available else cpu).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: <run-dir>/eval_n5000_s0_seed101.json).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.monotonic()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    primary_dir = _resolve_path(args.run_dir)
    extra_dirs = [_resolve_path(p) for p in args.extra_run_dir]
    backbone_path = _resolve_path(args.backbone_path)
    cohort_dir = _resolve_path(args.cohort_dir)
    stage2_dir = (
        _resolve_path(args.stage2_dir)
        if args.stage2_dir is not None
        else (cohort_dir / "runs/qwen36_h200/stage2_closed_ontologies/output")
    )
    dataset_pq = cohort_dir / "data/dataset.parquet"
    pred_csv = stage2_dir / "cross_fitted_predictions.csv"
    out_json = (
        _resolve_path(args.output)
        if args.output is not None
        else (primary_dir / "eval_n5000_s0_seed101.json")
    )

    # 1. Load OCI Stage-2 predictions and the model inputs. Oracle columns are
    #    read only after every prediction below is frozen and hashed.
    pred_df = (
        pd.read_csv(pred_csv)
        .sort_values("_oci_row_id")
        .reset_index(drop=True)
    )
    ds = pd.read_parquet(dataset_pq, columns=["patient_id", "clinical_text"]).reset_index(drop=True)
    if not np.array_equal(
        pred_df["_oci_row_id"].to_numpy(dtype=np.int64), np.arange(len(ds))
    ):
        raise RuntimeError("_oci_row_id alignment mismatch between predictions and dataset")
    if not np.array_equal(pred_df["patient_id"].to_numpy(), ds["patient_id"].to_numpy()):
        raise RuntimeError("patient_id alignment mismatch between predictions and dataset")

    folds = pred_df["outer_fold"].to_numpy(dtype=np.int64)
    fold_ids = sorted(np.unique(folds).tolist())
    t_all = pred_df["treatment"].to_numpy(dtype=np.float32)
    y_all = pred_df["outcome"].to_numpy(dtype=np.float32)
    n_patients = len(ds)
    # Every method's out-of-fold predictions, frozen before oracle data is read.
    frozen_preds: dict[str, dict[str, np.ndarray]] = {
        "oci_stage2_ensemble": {
            "cate": pred_df["estimated_cate"].to_numpy(dtype=np.float64),
            "prop": pred_df["propensity"].to_numpy(dtype=np.float64),
            "mu0": pred_df["mu0"].to_numpy(dtype=np.float64),
            "mu1": pred_df["mu1"].to_numpy(dtype=np.float64),
        }
    }

    # 2. Load multimodal models (+ optional frozen tabular baseline)
    all_run_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for rd in [primary_dir, *extra_dirs]:
        if rd not in seen_dirs:
            all_run_dirs.append(rd)
            seen_dirs.add(rd)

    loaded_models: list[dict[str, Any]] = []
    for idx, rd in enumerate(all_run_dirs):
        mm, state = load_multimodal_pfn_run(
            rd, device=str(device), prefer_best=False, backbone_override=backbone_path
        )
        step = int(state.get("step", -1))
        entry = {
            "name": rd.name,
            "run_dir": str(rd),
            "tag": f"{rd.name} (s{step})",
            "is_primary": idx == 0,
            "checkpoint": "final",
            "step": step,
            "model": mm,
            "state": state,
            "sig": _feature_sig(mm.feature_cfg),
            "has_note_stream": bool(
                mm.temporal_encoder is not None and mm.temporal_encoder.has_note_numeric
            ),
        }
        loaded_models.append(entry)
        print(
            f"Loaded {entry['tag']} | sig={_sig_tag(entry['sig'])} | "
            f"note_stream={entry['has_note_stream']} | "
            f"head_drift={state.get('head_drift_rms')}",
            flush=True,
        )
        if args.include_latest and (rd / "best_checkpoint.pt").is_file():
            mm_best, st_best = load_multimodal_pfn_run(
                rd, device=str(device), prefer_best=True, backbone_override=backbone_path
            )
            best_step = int(st_best.get("step", -1))
            if best_step != step:
                best_entry = {
                    "name": rd.name,
                    "run_dir": str(rd),
                    "tag": f"{rd.name} (s{best_step}, best)",
                    "is_primary": False,
                    "checkpoint": "best",
                    "step": best_step,
                    "model": mm_best,
                    "state": st_best,
                    "sig": _feature_sig(mm_best.feature_cfg),
                    "has_note_stream": bool(
                        mm_best.temporal_encoder is not None
                        and mm_best.temporal_encoder.has_note_numeric
                    ),
                }
                loaded_models.append(best_entry)
                print(
                    f"Loaded {best_entry['tag']} | sig={_sig_tag(best_entry['sig'])}",
                    flush=True,
                )

    tab_base = None
    tab_state: dict[str, Any] = {}
    tab_label = ""
    if not args.no_tabular_baseline and args.tabular_dir is not None:
        tab_dir = _resolve_path(args.tabular_dir)
        tab_base, tab_state = load_tabular_run(tab_dir, device=str(device), prefer_best=False)
        tab_label = f"{tab_dir.name} (s{int(tab_state.get('step', -1))})"
        print(f"Loaded frozen tabular baseline: {tab_label}", flush=True)

    unique_sigs: list[tuple[Any, ...]] = []
    for entry in loaded_models:
        if entry["sig"] not in unique_sigs:
            unique_sigs.append(entry["sig"])

    need_lex_svd = any(sig[3] > 0 for sig in unique_sigs)
    need_tfidf = any(sig[4] > 0 for sig in unique_sigs)
    need_sent = any(sig[0] > 0 for sig in unique_sigs)
    need_num = any(sig[1] > 0 for sig in unique_sigs)
    need_note_stream = any(entry["has_note_stream"] for entry in loaded_models)

    # =========================================================================
    # PART A: STRICTLY RAW PATIENT NOTES ONLY (ZERO LLM EXTRACTION)
    # =========================================================================
    texts = ds["clinical_text"].astype(str).tolist()
    rows: list[dict[str, Any]] = []
    # Note-meta blocks keyed by (26-d with cadence, timeline reads day_from_index)
    tl_meta = {
        (inc_cad, rel): np.zeros((n_patients, 26 if inc_cad else 16), dtype=np.float32)
        for inc_cad in (False, True)
        for rel in (False, True)
    }
    lex_list: list[list[float]] = []
    note_ngrams: list[Any] = []
    for i, txt in enumerate(texts):
        parts = [p.strip() for p in txt.split("<new_note>") if p.strip()]
        n_p = len(parts)
        notes = [
            {"text": p, "day_from_index": float(-(n_p - 1 - idx) * 30)}
            for idx, p in enumerate(parts)
        ]
        rows.append({"notes": notes})
        for rel in (False, True):
            tl_meta[(False, rel)][i] = extract_note_timeline_features(notes, use_day_from_index=rel)
            tl_meta[(True, rel)][i] = extract_note_timeline_and_cadence_features(
                notes, use_day_from_index=rel
            )
        if need_lex_svd:
            lex_list.append(note_lexical_vector(notes))
        if need_tfidf:
            note_ngrams.append(patient_clinical_ngrams(notes))
    lex_raw_t = (
        torch.from_numpy(np.asarray(lex_list, dtype=np.float32))
        if need_lex_svd
        else None
    )

    primary_model = loaded_models[0]["model"]
    use_balanced = any(
        bool(e["model"].feature_cfg.use_balanced_sentences) for e in loaded_models
    )
    max_sentences = max(int(e["model"].feature_cfg.max_sentences) for e in loaded_models)
    sent_max_length = max(
        int(e["model"].feature_cfg.sent_max_length) for e in loaded_models
    )

    t_enc = time.monotonic()
    sb_all, _, nb, note_stream_all = encode_cohort_notes_and_numbers(
        rows,
        primary_model.backbone,
        primary_model.tokenizer,
        device,
        need_sent=need_sent,
        need_latest_sent=False,
        need_num=need_num,
        need_note_stream=need_note_stream,
        balanced_sentences=use_balanced,
        max_sentences=max_sentences,
        min_chars=12,
        batch_size=int(args.batch_size),
        max_length=sent_max_length,
    )
    enc_s = time.monotonic() - t_enc
    print(
        f"Raw-note TinyOncBERT pass done in {enc_s:.1f}s | "
        f"sents={len(sb_all.flat_idx) if sb_all is not None else 0:,} "
        f"nums={len(nb.values) if nb is not None else 0:,} "
        f"notes={len(note_stream_all.note_embs) if note_stream_all is not None else 0:,}",
        flush=True,
    )

    sent_embs_np = sent_offsets = None
    if sb_all is not None:
        sent_order = torch.argsort(sb_all.patient_ids, stable=True)
        sent_embs_np = (
            sb_all.unique_embs[sb_all.flat_idx[sent_order]]
            .to(torch.float16)
            .cpu()
            .numpy()
        )
        sent_counts = torch.bincount(sb_all.patient_ids, minlength=n_patients).cpu().numpy()
        sent_offsets = np.zeros(n_patients + 1, dtype=np.int64)
        sent_offsets[1:] = np.cumsum(sent_counts)
        del sb_all

    num_u_embs = num_flat = num_vals = num_pos = num_nidx = num_offsets = uniq_tpls = None
    if nb is not None:
        num_order = torch.argsort(nb.patient_ids, stable=True)
        num_u_embs = nb.unique_embs.cpu()
        num_flat = nb.flat_emb_idx[num_order].cpu()
        num_vals = nb.values[num_order].cpu()
        num_pos = nb.note_pos[num_order].cpu()
        num_nidx = nb.note_idx[num_order].cpu()
        num_counts = torch.bincount(nb.patient_ids, minlength=n_patients).cpu().numpy()
        num_offsets = np.zeros(n_patients + 1, dtype=np.int64)
        num_offsets[1:] = np.cumsum(num_counts)
        uniq_tpls = nb.unique_templates
        del nb

    ns_indexer = (
        _build_note_stream_indexer(note_stream_all)
        if note_stream_all is not None
        else None
    )
    del note_stream_all
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _gather_nb(indices: np.ndarray) -> NumberMentionBatch:
        assert num_u_embs is not None and num_offsets is not None and uniq_tpls is not None
        dim = int(num_u_embs.shape[1])
        f_list, v_list, p_list, pid_list, ni_list = [], [], [], [], []
        for new_p, orig_p in enumerate(indices):
            s0, s1 = int(num_offsets[orig_p]), int(num_offsets[orig_p + 1])
            if s1 > s0:
                f_list.append(num_flat[s0:s1])
                v_list.append(num_vals[s0:s1])
                p_list.append(num_pos[s0:s1])
                ni_list.append(num_nidx[s0:s1])
                pid_list.append(torch.full((s1 - s0,), new_p, dtype=torch.long))
        if not f_list:
            return NumberMentionBatch(
                unique_embs=torch.empty((0, dim), device=device, dtype=torch.float32),
                flat_emb_idx=torch.empty((0,), device=device, dtype=torch.long),
                values=torch.empty((0,), device=device, dtype=torch.float32),
                patient_ids=torch.empty((0,), device=device, dtype=torch.long),
                note_pos=torch.empty((0,), device=device, dtype=torch.float32),
                note_idx=torch.empty((0,), device=device, dtype=torch.long),
                num_patients=len(indices),
                unique_templates=(),
            )
        cat_f = torch.cat(f_list, dim=0)
        used, inv = torch.unique(cat_f, sorted=True, return_inverse=True)
        sub_tpls = tuple(uniq_tpls[int(i)] for i in used.tolist())
        return NumberMentionBatch(
            unique_embs=num_u_embs[used].to(device),
            flat_emb_idx=inv.to(device),
            values=torch.cat(v_list, dim=0).to(device),
            patient_ids=torch.cat(pid_list, dim=0).to(device),
            note_pos=torch.cat(p_list, dim=0).to(device),
            note_idx=torch.cat(ni_list, dim=0).to(device),
            num_patients=len(indices),
            unique_templates=sub_tpls,
        )

    # Precompute strictly context-only fold matrices for each unique feature signature
    fold_cache_by_sig: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {
        sig: [] for sig in unique_sigs
    }
    fold0_names_by_sig: dict[tuple[Any, ...], list[str]] = {}
    t_km = time.monotonic()
    for f in fold_ids:
        val_m = folds == f
        tr_m = ~val_m
        ctx_idx = np.flatnonzero(tr_m)
        q_idx = np.flatnonzero(val_m)


        sent_fold_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        num_fold_cache: dict[tuple[int, float], tuple[torch.Tensor, torch.Tensor, list[str]]] = {}
        lex_fold_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        tfidf_fold_cache: dict[
            tuple[int, float, int], tuple[torch.Tensor, torch.Tensor, list[str]]
        ] = {}

        for sig in unique_sigs:
            sk, nk, tau, ld, td, tcorr, tvocab, inc_cad, rel_days = sig
            c_parts: list[torch.Tensor] = []
            q_parts: list[torch.Tensor] = []
            names: list[str] = []

            if sk > 0:
                if sk not in sent_fold_cache:
                    sent_fold_cache[sk] = project_cached_sent_km(
                        sent_embs_np,
                        sent_offsets,
                        ctx_idx,
                        q_idx,
                        sk,
                        device,
                        max_pool=8192,
                        n_iter=12,
                    )
                s_c, s_q = sent_fold_cache[sk]
                c_parts.append(s_c)
                q_parts.append(s_q)
                if f == fold_ids[0]:
                    names.extend(f"sent_{i}" for i in range(s_c.shape[1]))

            if nk > 0:
                nkey = (nk, tau)
                if nkey not in num_fold_cache:
                    ctx_nb = _gather_nb(ctx_idx)
                    q_nb = _gather_nb(q_idx)
                    num_fold_cache[nkey] = fit_and_project_num_km(
                        ctx_nb, q_nb, nk, tau=tau, return_labels=True
                    )
                n_c, n_q, n_labels = num_fold_cache[nkey]
                c_parts.append(n_c)
                q_parts.append(n_q)
                if f == fold_ids[0]:
                    names.extend(
                        f"num_{i}:{lbl[:42]}" for i, lbl in enumerate(n_labels)
                    )

            if ld > 0:
                assert lex_raw_t is not None
                if ld not in lex_fold_cache:
                    c_lex = lex_raw_t[ctx_idx].to(device)
                    q_lex = lex_raw_t[q_idx].to(device)
                    mu_l, basis_l, rms_l = _fit_lexical_basis(c_lex, ld)
                    lex_fold_cache[ld] = (
                        ((c_lex - mu_l) @ basis_l) / rms_l,
                        ((q_lex - mu_l) @ basis_l) / rms_l,
                    )
                l_c, l_q = lex_fold_cache[ld]
                c_parts.append(l_c)
                q_parts.append(l_q)
                if f == fold_ids[0]:
                    names.extend(f"lex_svd_{i}" for i in range(l_c.shape[1]))

            if td > 0:
                tkey = (td, tcorr, tvocab)
                if tkey not in tfidf_fold_cache:
                    ctx_ng = [note_ngrams[i] for i in ctx_idx]
                    q_ng = [note_ngrams[i] for i in q_idx]
                    tfidf_fold_cache[tkey] = extract_dedup_tfidf_features(
                        ctx_ng,
                        q_ng,
                        device,
                        max_cols=td,
                        max_corr=tcorr,
                        cand_vocab=tvocab,
                    )
                tf_c, tf_q, tf_names = tfidf_fold_cache[tkey]
                c_parts.append(tf_c)
                q_parts.append(tf_q)
                if f == fold_ids[0]:
                    names.extend(tf_names)

            tl_block = tl_meta[(inc_cad, rel_days)]
            tl_c_use = torch.from_numpy(tl_block[ctx_idx]).to(device)
            tl_q_use = torch.from_numpy(tl_block[q_idx]).to(device)
            c_parts.append(tl_c_use)
            q_parts.append(tl_q_use)
            if f == fold_ids[0]:
                names.extend(f"note_meta_{i}" for i in range(tl_c_use.shape[1]))
                fold0_names_by_sig[sig] = names

            X_c = torch.cat(c_parts, dim=1).cpu()
            X_q = torch.cat(q_parts, dim=1).cpu()
            fold_cache_by_sig[sig].append((f, val_m, tr_m, ctx_idx, q_idx, X_c, X_q))

        p_summary = ", ".join(
            f"{_sig_tag(sig)}:P={fold_cache_by_sig[sig][-1][5].shape[1]}"
            for sig in unique_sigs
        )
        print(f"  Built raw-note fold {f} ({p_summary})", flush=True)
    km_s = time.monotonic() - t_km

    raw_results: dict[str, dict[str, Any]] = {}
    fold0_roles: dict[str, list[dict[str, Any]]] = {}

    def _eval_raw_runner(name: str, sig: tuple[Any, ...], runner_fn):
        pred_cate = np.empty(n_patients, dtype=np.float64)
        pred_prop = np.empty(n_patients, dtype=np.float64)
        pred_y0 = np.empty(n_patients, dtype=np.float64)
        pred_y1 = np.empty(n_patients, dtype=np.float64)
        ts = time.perf_counter()
        fold0_mem = None
        for f, val_m, tr_m, ctx_idx, q_idx, Xc_cpu, Xq_cpu in fold_cache_by_sig[sig]:
            Xc = Xc_cpu.to(device)
            Xq = Xq_cpu.to(device)
            tc = torch.from_numpy(t_all[tr_m]).to(device)
            yc = torch.from_numpy(y_all[tr_m]).to(device)
            ol, pl, sc, mem, risk_fn = runner_fn(Xc, Xq, tc, yc, ctx_idx, q_idx)
            mr, _ = risk_fn(ol, sc)
            p0, p1 = mr.float().cpu().unbind(dim=1)
            pred_y0[val_m] = p0.numpy()
            pred_y1[val_m] = p1.numpy()
            pred_cate[val_m] = (p1 - p0).numpy()
            pred_prop[val_m] = pl.float().sigmoid().cpu().numpy()
            if f == fold_ids[0]:
                fold0_mem = mem
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - ts
        frozen_preds[f"raw::{name}"] = {
            "cate": pred_cate, "prop": pred_prop, "mu0": pred_y0, "mu1": pred_y1,
        }
        raw_results[name] = {
            "inference_s": round(dt, 2),
            "feature_sig": _sig_tag(sig),
            "n_explicit_cols": int(fold_cache_by_sig[sig][0][5].shape[1]),
        }
        print(f"  [RAW] {name:<50s} predicted ({dt:.2f}s)", flush=True)
        return fold0_mem

    def _run_e2e(model_obj):
        def _fn(Xc, Xq, tc, yc, ctx_idx, q_idx):
            ns_c = _gather_note_stream_by_indices(ns_indexer, ctx_idx, device)
            ns_q = _gather_note_stream_by_indices(ns_indexer, q_idx, device)
            ol, pl, sc, mem = model_obj.forward_notes_only_from_explicit(
                Xc, Xq, ns_c, ns_q, tc, yc
            )
            return ol, pl, sc, mem, model_obj.risk_stats

        return _fn

    def _run_head(head_obj):
        def _fn(Xc, Xq, tc, yc, ctx_idx, q_idx):
            ol, pl, sc, mem = head_obj(Xc, tc, yc, Xq)
            return ol, pl, sc, mem, head_obj.risk_stats

        return _fn

    print("\n=== PART A: STRICTLY RAW PATIENT NOTES ONLY (ZERO LLM EXTRACTION) ===", flush=True)
    with torch.inference_mode():
        for entry in loaded_models:
            mm = entry["model"]
            sig = entry["sig"]
            if entry["has_note_stream"] and ns_indexer is not None:
                e2e_label = f"{entry['tag']} [E2E]"
                mem_e2e = _eval_raw_runner(e2e_label, sig, _run_e2e(mm))
                if mem_e2e is not None:
                    d_l = int(mm.model_cfg.learned_temporal_dim)
                    all_names = fold0_names_by_sig[sig] + [
                        f"learned_note_num_z_{i}" for i in range(d_l)
                    ]
                    if len(all_names) == mem_e2e.n_features:
                        rep = mm.tabular_head.column_role_report(
                            mem_e2e, all_names, calibrated=True
                        )
                        fold0_roles[e2e_label] = rep[:15]
            _eval_raw_runner(f"{entry['tag']} [tab-head]", sig, _run_head(mm.tabular_head))

        if tab_base is not None:
            for sig in unique_sigs:
                suffix = f" [{_sig_tag(sig)}]" if len(unique_sigs) > 1 else ""
                _eval_raw_runner(f"{tab_label}{suffix}", sig, _run_head(tab_base))

    # Print primary Fold-0 discovered blind roles
    primary_e2e_key = f"{loaded_models[0]['tag']} [E2E]"
    if primary_e2e_key in fold0_roles:
        print(f"\nTop 12 blind raw-note features discovered by {primary_e2e_key} (Fold 0):", flush=True)
        for r in fold0_roles[primary_e2e_key][:12]:
            print(
                f"  {r['feature']:<52s} role={r['predicted_role']:<11s} "
                f"p_sig={r['p_signal']:.3f} p_conf={r['p_any_confounder']:.3f} "
                f"p_mod={r['p_any_modifier']:.3f}",
                flush=True,
            )

    # =========================================================================
    # PART B: STAGE-2 EXTRACTED FEATURES ([tab-head] vs OCI & frozen tabular PFN)
    # =========================================================================
    stage2_results: dict[str, dict[str, Any]] = {}
    if not args.skip_stage2:
        for variant, csv_rel in (
            ("stage2_wide", "extraction/extracted_features.csv"),
            ("stage2_filtered", "feature_selection/filtered_features.csv"),
        ):
            heads_to_eval = [
                (f"{entry['tag']} [tab-head]", entry["model"].tabular_head)
                for entry in loaded_models
            ]
            if tab_base is not None:
                heads_to_eval.append((tab_label, tab_base))
            # One preprocessing per small-P setting (TabularPreprocessor.for_model_config).
            small_p_flags = sorted({_small_p_fixes(head) for _, head in heads_to_eval}) or [False]
            fold_s2: dict[bool, list] = {flag: [] for flag in small_p_flags}
            p_counts = []
            for f in fold_ids:
                csv_path = stage2_dir / f"outer_{f:03d}" / csv_rel
                if not csv_path.is_file():
                    continue
                feat_df = pd.read_csv(csv_path, low_memory=False)
                feat_df = (
                    feat_df.set_index("_oci_row_id")
                    .loc[np.arange(n_patients)]
                    .reset_index()
                )
                feat_cols = [
                    c
                    for c in feat_df.columns
                    if c != "_oci_row_id"
                    and not c.lower().startswith(("true_", "oracle_", "ground_truth"))
                ]
                val_m = folds == f
                tr_m = ~val_m
                tr_tbl = pa.Table.from_pandas(
                    feat_df.loc[tr_m, feat_cols], preserve_index=False
                )
                va_tbl = pa.Table.from_pandas(
                    feat_df.loc[val_m, feat_cols], preserve_index=False
                )
                for flag in small_p_flags:
                    pre = TabularPreprocessor(keep_presence_only_columns=flag, drop_reference_level=flag)
                    X_tr, M_tr = pre.fit_transform(tr_tbl, feat_cols)
                    X_va, M_va = pre.transform(va_tbl)
                    if flag == small_p_flags[0]:
                        p_counts.append(X_tr.shape[1])
                    fold_s2[flag].append((val_m, tr_m, X_tr, M_tr, X_va, M_va))
            if not p_counts:
                continue
            print(
                f"\n=== PART B: STAGE-2 EXTRACTED CATALOG: {variant} "
                f"(mean P={np.mean(p_counts):.0f}) ===",
                flush=True,
            )
            var_res: dict[str, Any] = {"mean_p": float(np.mean(p_counts)), "methods": {}}
            with torch.inference_mode():
                for label, head in heads_to_eval:
                    pc = np.empty(n_patients, dtype=np.float64)
                    pp = np.empty(n_patients, dtype=np.float64)
                    p0_a = np.empty(n_patients, dtype=np.float64)
                    p1_a = np.empty(n_patients, dtype=np.float64)
                    ts = time.perf_counter()
                    for val_m, tr_m, X_tr, M_tr, X_va, M_va in fold_s2[_small_p_fixes(head)]:
                        ol, pl, sc, _ = head(
                            torch.from_numpy(X_tr).to(device),
                            torch.from_numpy(t_all[tr_m]).to(device),
                            torch.from_numpy(y_all[tr_m]).to(device),
                            torch.from_numpy(X_va).to(device),
                            M_ctx=torch.from_numpy(M_tr).to(device),
                            M_q=torch.from_numpy(M_va).to(device),
                        )
                        mr, _ = head.risk_stats(ol, sc)
                        p0, p1 = mr.float().cpu().unbind(dim=1)
                        p0_a[val_m] = p0.numpy()
                        p1_a[val_m] = p1.numpy()
                        pc[val_m] = (p1 - p0).numpy()
                        pp[val_m] = pl.float().sigmoid().cpu().numpy()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt = time.perf_counter() - ts
                    frozen_preds[f"{variant}::{label}"] = {
                        "cate": pc, "prop": pp, "mu0": p0_a, "mu1": p1_a,
                    }
                    var_res["methods"][label] = {"inference_s": round(dt, 2)}
                    print(f"  [S2]  {label:<50s} predicted ({dt:.2f}s)", flush=True)
            stage2_results[variant] = var_res

    # =========================================================================
    # FREEZE: hash every prediction, save them, and only then read the oracle.
    # =========================================================================
    digest = hashlib.sha256()
    for key in sorted(frozen_preds):
        digest.update(key.encode() + b"\x00")
        for field in ("cate", "prop", "mu0", "mu1"):
            digest.update(np.ascontiguousarray(frozen_preds[key][field], dtype="<f8").tobytes())
    prediction_sha256 = digest.hexdigest()
    pred_npz = out_json.with_suffix(".predictions.npz")
    pred_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        pred_npz,
        **{f"{key}|{field}": arr for key, d in frozen_preds.items() for field, arr in d.items()},
    )
    print(f"\nFroze {len(frozen_preds)} prediction sets: sha256={prediction_sha256}", flush=True)

    oracle = pd.read_parquet(
        dataset_pq, columns=["true_ite", "true_treatment_prob", "true_y0", "true_y1"]
    ).reset_index(drop=True)
    truth_ite = oracle["true_ite"].to_numpy(dtype=np.float64)
    true_prop = oracle["true_treatment_prob"].to_numpy(dtype=np.float64)
    true_y0 = oracle["true_y0"].to_numpy(dtype=np.float64)
    true_y1 = oracle["true_y1"].to_numpy(dtype=np.float64)

    def _score(key: str) -> dict[str, Any]:
        d = frozen_preds[key]
        return compute_metrics(d["cate"], truth_ite, prop=d["prop"], true_prop=true_prop,
                               mu0=d["mu0"], mu1=d["mu1"], true_y0=true_y0, true_y1=true_y1)

    oci_ens_m = _score("oci_stage2_ensemble")
    for name in raw_results:
        raw_results[name] = {**_score(f"raw::{name}"), **raw_results[name]}
    for variant, var_res in stage2_results.items():
        for label in var_res["methods"]:
            var_res["methods"][label] = {**_score(f"{variant}::{label}"), **var_res["methods"][label]}
            m = var_res["methods"][label]
            print(
                f"  [S2]  {variant}/{label:<40s} RMSE={m['rmse']:.4f} r={m['pearson']:+.3f} "
                f"rho={m['spearman']:+.3f} Risk={m['risk_rmse']:.4f} Prop={m['prop_rmse']:.4f}",
                flush=True,
            )

    # Fold-level harness: each outer fold's held-out rows are one cohort.
    from oci.evaluation.cate_metrics import CohortPrediction, CohortTruth, score_cohorts, summarize

    harness_truths = {}
    harness_preds = []
    for f in fold_ids:
        val = folds == f
        cid = f"fold_{f}"
        harness_truths[cid] = CohortTruth(cohort_id=cid, true_ite=truth_ite[val], true_y0=true_y0[val],
                                          true_y1=true_y1[val], true_prop=true_prop[val])
        for key, d in frozen_preds.items():
            harness_preds.append(CohortPrediction(cohort_id=cid, method=key, cate=d["cate"][val],
                                                  mu0=d["mu0"][val], mu1=d["mu1"][val],
                                                  prop=d["prop"][val]))
    harness = summarize(score_cohorts(harness_preds, harness_truths), n_boot=1000)

    # Markdown summary table to stdout
    print("\n### Summary — S0/n5000/seed101 (5 Exact Outer Folds, Raw Notes Only)\n", flush=True)
    header = (
        f"| {'Method':<50s} | {'RMSE':>6s} | {'MAE':>6s} | {'Bias':>7s} "
        f"| {'r':>6s} | {'rho':>6s} | {'Risk':>6s} | {'Prop':>6s} | {'Infer':>7s} |"
    )
    sep = f"|{'-' * 52}|{'-' * 8}|{'-' * 8}|{'-' * 9}|{'-' * 8}|{'-' * 8}|{'-' * 8}|{'-' * 8}|{'-' * 9}|"
    print(header, flush=True)
    print(sep, flush=True)
    print(_format_row("OCI Stage-2 Ensemble (Qwen3.6-35B, hours)", oci_ens_m), flush=True)
    for label, m in raw_results.items():
        print(_format_row(label, m), flush=True)

    payload = {
        "cell": "S0/n5000/seed101",
        "cohort_dir": str(cohort_dir),
        "stage2_dir": str(stage2_dir),
        "backbone_path": str(backbone_path),
        "n_patients": int(n_patients),
        "n_folds": int(len(fold_ids)),
        "models": [
            {
                "name": e["name"],
                "run_dir": e["run_dir"],
                "checkpoint": e["checkpoint"],
                "step": e["step"],
                "feature_cfg": asdict(e["model"].feature_cfg),
                "model_cfg": asdict(e["model"].model_cfg),
                "has_note_stream": e["has_note_stream"],
                "head_drift_rms": e["state"].get("head_drift_rms"),
            }
            for e in loaded_models
        ],
        "tabular_baseline": tab_label if tab_base is not None else None,
        "prediction_sha256": prediction_sha256,
        "predictions_file": str(pred_npz),
        "harness_by_fold": harness,
        "oci_stage2_ensemble": oci_ens_m,
        "raw_notes_only": {
            "tinyoncbert_encode_s": round(enc_s, 2),
            "fold_projection_s": round(km_s, 2),
            "methods": raw_results,
            "fold0_top_roles": fold0_roles,
        },
        "stage2_extracted_features": stage2_results,
        "total_elapsed_s": round(time.monotonic() - t0, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        f"\nSaved results to {out_json} (total elapsed: {payload['total_elapsed_s']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
