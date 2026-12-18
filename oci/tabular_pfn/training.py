"""Training, resuming, and high-P stress-test evaluation for SparseTabularCausalPFN."""

from concurrent.futures import ProcessPoolExecutor
import ctypes
from dataclasses import asdict, fields, replace
import gc
import json
import math
import multiprocessing
import os
from collections.abc import Sequence
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from oci.evaluation.cate_metrics import CohortPrediction, CohortTruth, cohort_metrics, score_cohorts, summarize

from .distributed import SINGLE_PROCESS, TrainingGroup
from .model import (
    ZERO_INIT_TABULAR_PREFIXES,
    SparseTabularCausalPFN,
    TabularModelConfig,
    checkpoint_format_version,
)
from .outcomes import (
    SELECTION_METRIC, checkpoint_score, evaluation_scale, format_monitor_cate, gain_vs_constant,
    format_monitor_correlation, pooled_monitor_correlations, sample_training_role_hints, training_monitor_metrics,
)
from .prior import DEFAULT_PRIOR, DGP_FAMILIES, ROLE_TO_ID, PriorConfig, sample_tabular_study

#: Small-P monitor (runs when the prior has a program library): studies per evaluation and the
#: offset of its seeds inside the tier registry's ``selection`` purpose (the main monitor uses
#: the first ``eval_studies`` selection seeds, so the two sets are disjoint).
SMALL_P_MONITOR_STUDIES = 32
SMALL_P_MONITOR_SEED_OFFSET = 256
SMALL_P_MONITOR_MAX_P = 5
#: Large-context monitor (``eval_large_context_size`` > 0): the offset of its seeds inside the
#: ``selection`` purpose, disjoint from the main and small-P monitors.
LARGE_CONTEXT_MONITOR_SEED_OFFSET = 384
LARGE_CONTEXT_MONITOR_MAX_STUDIES = 128
GRAD_PROBE_SEED_OFFSET = SMALL_P_MONITOR_SEED_OFFSET + SMALL_P_MONITOR_STUDIES
GRAD_PROBE_MAX_STUDIES = LARGE_CONTEXT_MONITOR_SEED_OFFSET - GRAD_PROBE_SEED_OFFSET
#: P buckets of ``evaluate_tabular``'s ``by_p_bucket`` (inclusive upper bounds).
P_BUCKETS = (("p_le_5", 5), ("p_6_20", 20), ("p_21_200", 200), ("p_gt_200", None))


def _release_host_memory() -> None:
    """Reclaim Python cycles and ask glibc to return unused arena pages to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def disable_cudnn_attention() -> None:
    """Keep training attention off PyTorch's cuDNN scaled-dot-product-attention backend.

    With PyTorch 2.15 and cuDNN 9.26 on an H200, every training step whose attention ran on
    the cuDNN backend kept about 13 MB of host memory (per episode, independent of its shape),
    which filled a 100 GiB job in about four hours. The flash and memory-efficient backends
    compute the same attention without the leak, and were faster for these models.
    """
    torch.backends.cuda.enable_cudnn_sdp(False)


def _episode_pool(num_workers: int) -> ProcessPoolExecutor:
    # Never fork a live process group (including the rank-zero monitors).
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    ctx = multiprocessing.get_context("spawn") if distributed else None
    return ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx)


def _sample_episode_worker(args):
    seed, n_ctx, n_q, num_features, prior_dict, family, *policy = args
    prior = PriorConfig(**prior_dict)
    if family is not None and family not in DGP_FAMILIES:
        from .program_prior import (
            SMALL_P_MONITOR_FAMILY,
            load_library,
            sample_small_p_monitor_study,
        )

        if family != SMALL_P_MONITOR_FAMILY or prior.library_path is None:
            raise ValueError(f"unknown episode family {family!r}")
        return sample_small_p_monitor_study(
            seed, n_ctx + n_q, library=load_library(prior.library_path), max_p=SMALL_P_MONITOR_MAX_P, n_ctx=n_ctx,
            prior=prior,
        )
    if policy:
        from .unified_prior import sample_unified_study

        episode = sample_unified_study(seed, n_ctx + n_q, n_ctx=n_ctx, num_features=num_features, prior=prior, library=policy[0])
        episode["meta"]["anchor_replay"] = policy[1]
    else:
        episode = sample_tabular_study(
            seed, n_ctx + n_q, n_ctx=n_ctx, num_features=num_features, prior=prior, family=family
        )
    # Preserve the global draw identity when distributing studies across ranks.
    episode["episode_seed"] = seed
    if prior.role_hint_prob > 0.0 and prior.design_split == "train":
        episode["role_hints"] = sample_training_role_hints(
            episode.get("role_targets", episode["roles"]), np.random.default_rng([int(seed), 0x48494E54]), prob=prior.role_hint_prob,
            context=episode["X"][:n_ctx],
        )
    return episode


def p_bucket(p: int) -> str:
    """Name of the :data:`P_BUCKETS` bucket holding ``p`` columns."""
    for name, upper in P_BUCKETS:
        if upper is None or p <= upper:
            return name
    raise AssertionError("unreachable")


def flatten_eval_metrics(ev: dict, prefix: str = "eval_") -> dict:
    """Numeric metrics of :func:`evaluate_tabular` as flat ``metrics.jsonl`` keys.

    Top-level numbers become ``<prefix><key>``; ``by_family`` and ``by_p_bucket`` entries become
    ``<prefix>by_family/<family>/<metric>`` and ``<prefix>by_p/<bucket>/<metric>``.
    """
    row: dict = {}
    for k, v in ev.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            row[f"{prefix}{k}"] = v
    for group, label in (
        ("by_family", "by_family"),
        ("by_p_bucket", "by_p"),
        ("by_outcome_type", "by_outcome"),
        ("by_rmst_horizon_days", "by_rmst_horizon_days"),
    ):
        for name, metrics in (ev.get(group) or {}).items():
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    row[f"{prefix}{label}/{name}/{k}"] = v
    return row


def risk_difference_heterogeneity_metrics(
    records: Sequence[dict],
    structural_null: dict[str, bool] | None = None,
) -> dict:
    """Null-heterogeneity diagnostics on the risk-difference scale, as the shared harness defines them.

    ``records`` are :func:`oci.evaluation.cate_metrics.cohort_metrics` rows of one method (one row
    per study). A study is null on the risk-difference scale when its query true-ITE SD is at most
    ``cate_metrics.NULL_TOL`` (the rows' ``null_cohort``), and a prediction whose SD is below
    ``cate_metrics.COLLAPSE_TOL`` on a non-null study scores a correlation of zero (``collapsed``),
    exactly as in the sealed and round evaluations. The prior's structural constant-effect flag
    instead means a constant effect on the link scale (a constant log odds ratio, for example), whose
    risk differences still vary with baseline risk (and, on the ``rd`` link, with clipping); the
    historical ``null_hte_cate_rmse``, ``non_null_cate_rmse``, and ``within_study_cate_pearson``
    keys keep that structural grouping. ``structural_null`` maps cohort IDs to that flag and adds the
    count of flagged studies and of flagged studies whose risk differences vary.

    Keys: ``rd_null_studies``, ``rd_null_cate_rmse`` and ``rd_non_null_cate_rmse`` (CATE RMSE pooled
    over the query rows of risk-difference-null and non-null studies), ``rd_null_false_het_sd`` (mean
    predicted-CATE SD on risk-difference-null studies), ``rd_within_study_cate_pearson`` (mean
    within-study Pearson r over non-null studies, collapsed predictions scored 0), and
    ``rd_collapsed_studies``; with ``structural_null`` also ``null_hte_studies`` and
    ``null_hte_rd_varying_studies``. Undefined correlations are None. Other empty means are NaN.
    """

    def pooled_rmse(rows: list[dict]) -> float:
        n = sum(int(r["n"]) for r in rows)
        if n == 0:
            return float("nan")
        return float(np.sqrt(sum(float(r["cate_mse"]) * int(r["n"]) for r in rows) / n))

    def mean_or_nan(values: list[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    null_rows = [r for r in records if r["null_cohort"]]
    non_null_rows = [r for r in records if not r["null_cohort"]]
    out = {
        "rd_null_studies": len(null_rows),
        "rd_null_cate_rmse": pooled_rmse(null_rows),
        "rd_non_null_cate_rmse": pooled_rmse(non_null_rows),
        "rd_null_false_het_sd": mean_or_nan([float(r["false_het_sd"]) for r in null_rows]),
        "rd_within_study_cate_pearson": mean_or_nan([float(r["pearson"]) for r in non_null_rows]) if non_null_rows else None,
        "rd_collapsed_studies": int(sum(bool(r["collapsed"]) for r in non_null_rows)),
    }
    if structural_null is not None:
        flagged = [r for r in records if structural_null[str(r["cohort_id"])]]
        out["null_hte_studies"] = len(flagged)
        out["null_hte_rd_varying_studies"] = int(sum(not r["null_cohort"] for r in flagged))
    return out


def resolve_init_checkpoint(path: str | Path) -> Path:
    """Checkpoint file of an ``init_from`` argument: a file as given, or a run directory's final
    ``checkpoint.pt``."""
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.pt"
    if not path.is_file():
        raise FileNotFoundError(f"init_from checkpoint {path} not found")
    return path


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_warm_start_weights(model: SparseTabularCausalPFN, state_dict: dict) -> None:
    """Load ``state_dict`` into ``model`` when every core parameter and buffer matches in name
    and shape; opt-in zero-initialized multi-outcome / role-hint modules listed in
    :data:`ZERO_INIT_TABULAR_PREFIXES` may be absent in older binary checkpoints and stay at
    their zero initialization."""
    target = model.state_dict()
    merged = dict(state_dict)
    # Allow upgrading 3-row outcome-type embeddings (binary/continuous/survival) to
    # 4-row embeddings (+rmst), keeping the new row at its zero initialization.
    for k in ("outcome_type_embed.weight", "col_outcome_type_embed.weight"):
        if k in target and k in merged:
            src_t = merged[k]
            dst_t = target[k]
            if (
                src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.shape[1] == dst_t.shape[1]
                and (src_t.shape[0], dst_t.shape[0]) == (3, 4)
            ):
                up = dst_t.clone()
                up[: src_t.shape[0]] = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
                merged[k] = up
    raw_missing = sorted(set(target) - set(merged))
    allowed_missing = [
        k for k in raw_missing if k.startswith(ZERO_INIT_TABULAR_PREFIXES)
    ]
    missing = [k for k in raw_missing if k not in allowed_missing]
    unexpected = sorted(set(merged) - set(target))
    shapes = sorted(
        f"{k}: source {tuple(merged[k].shape)} vs run {tuple(v.shape)}"
        for k, v in target.items()
        if k in merged and tuple(merged[k].shape) != tuple(v.shape)
    )
    if missing or unexpected or shapes:
        parts = []
        if missing:
            parts.append(f"missing in source: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
        if unexpected:
            parts.append(f"not in this model: {unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}")
        if shapes:
            parts.append(f"shape mismatches: {shapes[:8]}{' ...' if len(shapes) > 8 else ''}")
        raise ValueError(
            "init_from checkpoint is not shape-compatible with this run's model config ("
            + "; ".join(parts) + "); warm starts need the same architecture fields"
        )
    for k in allowed_missing:
        merged[k] = target[k].clone()
    model.load_state_dict(merged, strict=True)


def _prior_library_sha256(prior: PriorConfig) -> str | None:
    if prior.library_path is None:
        return None
    from .program_prior import library_sha256, load_library

    load_library(prior.library_path)  # validate before training starts
    return library_sha256(prior.library_path)


def _auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fast_loocv_ridge_np(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_test: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Exact observational LOO-CV Ridge using economy SVD (fast for any N, P)."""
    n = len(y_fit)
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-6)
    sw = sw / sw.mean()
    w_sum = sw.sum()
    y_mean = float((sw * y_fit).sum() / w_sum)
    yc = y_fit - y_mean

    mu = (sw[:, None] * X_fit).sum(axis=0, keepdims=True) / w_sum
    var = (sw[:, None] * (X_fit - mu) ** 2).sum(axis=0, keepdims=True) / w_sum
    sd = np.sqrt(np.where(var > 1e-10, var, 1.0))
    Xf = (X_fit - mu) / sd
    Xt = (X_test - mu) / sd
    sqrt_w = np.sqrt(sw)
    Xw = Xf * sqrt_w[:, None]
    yw = yc * sqrt_w

    U, s, Vt = np.linalg.svd(Xw, full_matrices=False)
    s2 = s * s
    Uty = U.T @ yw

    best_alpha = alphas[-1]
    best_loo = float("inf")
    best_loo_pred = np.full(n, y_mean, dtype=np.float64)
    for alpha in alphas:
        filt = s2 / (s2 + alpha)
        yhat_w = U @ (filt * Uty)
        h_diag = np.clip((U * U) @ filt + sw / w_sum, 0.0, 0.99)
        resid_w = (yw - yhat_w) / (1.0 - h_diag)
        loo = float(np.mean(resid_w * resid_w))
        if loo < best_loo:
            best_loo = loo
            best_alpha = alpha
            best_loo_pred = y_mean + (yw - resid_w) / np.maximum(sqrt_w, 1e-6)

    beta = Vt.T @ ((s / (s2 + best_alpha)) * Uty)
    return best_loo_pred, y_mean + Xt @ beta


def _baseline_r_learner(
    X_ctx,
    t_ctx,
    y_ctx,
    X_q,
    *,
    screen_k: int | None = None,
    outcome_type: str = "binary",
    event_ctx: np.ndarray | None = None,
):
    """Observational LOO-CV R-learner baseline (dense or top-K observationally screened)."""
    # Fill NaNs with context column means
    nan_c = ~np.isfinite(X_ctx)
    nan_q = ~np.isfinite(X_q)
    obs = (~nan_c).astype(np.float64)
    col_mean = (np.where(nan_c, 0.0, X_ctx) * obs).sum(axis=0) / np.maximum(obs.sum(axis=0), 1.0)
    Xc = np.where(nan_c, col_mean[None, :], X_ctx.astype(np.float64))
    Xq = np.where(nan_q, col_mean[None, :], X_q.astype(np.float64))
    # Standardize both context and query rows with the context mean and SD.
    mu = Xc.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Xc = (Xc - mu) / sd
    Xq = (Xq - mu) / sd

    if outcome_type == "rmst":
        from .outcomes import rmst_working_time

        y_work = rmst_working_time(*(torch.as_tensor(v) for v in (t_ctx, y_ctx, event_ctx))).double().numpy()
        y_scale = 1.0
    elif outcome_type == "survival" and event_ctx is not None:
        from .outcomes import nelson_aalen_cumulative_hazard

        H_na = nelson_aalen_cumulative_hazard(
            torch.from_numpy(y_ctx.astype(np.float32)),
            torch.from_numpy(event_ctx.astype(np.float32)),
        ).numpy().astype(np.float64)
        y_work = (event_ctx.astype(np.float64) - H_na) / np.maximum(H_na, 0.05)
        y_scale = 1.0
    elif outcome_type == "continuous":
        y_f = y_ctx.astype(np.float64)
        y_scale = max(float(y_f.std()), 1e-4)
        y_work = (y_f - float(y_f.mean())) / y_scale
    else:
        y_work = y_ctx.astype(np.float64)
        y_scale = 1.0

    if screen_k is not None and Xc.shape[1] > screen_k:
        # Strictly observational univariate screening on (T, Y)
        t_c = t_ctx - t_ctx.mean()
        y_c = y_work - y_work.mean()
        rt = np.abs(Xc.T @ t_c) / np.maximum(np.linalg.norm(Xc, axis=0) * np.linalg.norm(t_c), 1e-8)
        ry = np.abs(Xc.T @ y_c) / np.maximum(np.linalg.norm(Xc, axis=0) * np.linalg.norm(y_c), 1e-8)
        top = np.argsort(-(rt + 2.0 * ry))[:screen_k]
        Xc = Xc[:, top]
        Xq = Xq[:, top]

    e_loo, _ = _fast_loocv_ridge_np(Xc, t_ctx.astype(np.float64), Xq)
    m_loo, _ = _fast_loocv_ridge_np(Xc, y_work, Xq)
    e_loo = np.clip(e_loo, 0.03, 0.97)
    w_res = t_ctx - e_loo
    y_res = y_work - m_loo
    sw = np.maximum(w_res * w_res, 1e-4)
    pseudo = np.clip(
        y_res / np.where(np.abs(w_res) > 1e-2, w_res, np.sign(w_res + 1e-9) * 1e-2), -5.0, 5.0
    )
    _, tau_q = _fast_loocv_ridge_np(
        Xc,
        pseudo,
        Xq,
        sample_weight=sw,
        alphas=(10.0, 100.0, 500.0, 2000.0, 10000.0, 50000.0, 200000.0),
    )
    if outcome_type == "binary":
        return np.clip(tau_q, -0.95, 0.95)
    if outcome_type == "continuous":
        return tau_q * y_scale
    if outcome_type == "rmst":
        return np.clip(tau_q, -1.0, 1.0)
    return np.clip(tau_q, -4.0, 4.0)


def save_tabular_checkpoint(
    path: Path,
    model: SparseTabularCausalPFN,
    optimizer,
    step: int,
    settings: dict,
    prior: PriorConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format_version": checkpoint_format_version(model.cfg),
            "step": int(step),
            "model": asdict(model.cfg),
            "prior": asdict(prior),
            "settings": settings,
            "prior_library_sha256": settings.get("prior_library_sha256"),
            "weights": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
        },
        tmp,
    )
    os.replace(tmp, path)


def saved_prior_config(saved: dict) -> PriorConfig:
    """A checkpoint's saved ``PriorConfig`` (fields unknown to this version are dropped)."""

    raw = dict(saved.get("prior") or {})
    known = {f.name for f in fields(PriorConfig)}
    kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items() if k in known}
    return PriorConfig(**kwargs)


def load_tabular_run(
    run_dir: str | Path,
    device: str = "cpu",
    *,
    prefer_best: bool = False,
) -> tuple[SparseTabularCausalPFN, dict]:
    """Load a run's final ``checkpoint.pt`` (default) in eval mode.

    ``prefer_best=True`` is the explicit opt-in to ``best_checkpoint.pt`` (falling back to
    ``checkpoint.pt`` when the run has none).
    """
    run_dir = Path(run_dir)
    ckpt_path = run_dir / "best_checkpoint.pt"
    if not prefer_best or not ckpt_path.is_file():
        ckpt_path = run_dir / "checkpoint.pt"
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SparseTabularCausalPFN.from_checkpoint(saved, device)
    model.eval()
    return model, saved


@torch.inference_mode()
def evaluate_tabular(
    model: SparseTabularCausalPFN,
    *,
    studies: int = 64,
    context_size: int = 800,
    query_size: int = 128,
    num_features: int | None = None,
    prior: PriorConfig = DEFAULT_PRIOR,
    family: str | None = None,
    seed: int = 100_001,
    compute_baselines: bool = True,
    num_workers: int = 0,
    episode_seeds: Sequence[int] | None = None,
) -> dict:
    """Evaluate SparseTabularCausalPFN on held-out sparse high-P synthetic studies.

    Episode seeds are odd (training episodes use even seeds): ``episode_seeds``
    when given (normally from ``oci.evaluation.tiers.TierRegistry``), otherwise
    ``2 * (seed + i) + 1`` for ``i < studies``. The result keeps the historical
    pooled keys and adds ``harness``: per-method cohort-level summaries from
    ``oci.evaluation.cate_metrics`` (each study is one bootstrap cluster). The historical
    ``null_hte_cate_rmse``, ``non_null_cate_rmse``, and ``within_study_cate_pearson`` group
    studies by the prior's structural constant-effect flag (a constant effect on the link scale);
    the ``rd_*`` keys of :func:`risk_difference_heterogeneity_metrics` (top level, and
    ``rd_within_study_cate_pearson`` per family and P bucket) group them by the query true-ITE SD
    on the risk-difference scale, as the harness does.
    """
    was_training = model.training
    model.eval()
    device = model.centers.device

    # Strictly enforce held_out design split during evaluation (zero design leakage!)
    eval_prior = replace(prior, design_split="held_out")
    prior_dict = asdict(eval_prior)
    # Odd seeds reserved for held-out evaluation (even seeds for training)
    if episode_seeds is None:
        episode_seeds = [2 * (int(seed) + i) + 1 for i in range(studies)]
    episode_seeds = [int(s) for s in episode_seeds]
    if any(s % 2 == 0 for s in episode_seeds):
        raise ValueError("evaluation episode seeds must be odd; even seeds are training episodes")
    studies = len(episode_seeds)
    tasks = [
        (ep_seed, context_size, query_size, num_features, prior_dict, family)
        for ep_seed in episode_seeds
    ]

    if num_workers > 0 and studies > 1:
        with _episode_pool(num_workers) as pool:
            episodes = list(pool.map(_sample_episode_worker, tasks))
    else:
        episodes = [_sample_episode_worker(t) for t in tasks]

    all_p0, all_p1, all_t0, all_t1 = [], [], [], []
    all_cate, all_tcate, all_e, all_te = [], [], [], []
    all_arm_cate, all_ridge_cate, all_screen_cate = [], [], []
    within_rs, ate_errs = [], []
    null_cates, non_null_cates = [], []
    role_aucs = []
    conf_ge, inst_ge = [], []
    harness_preds: list = []
    harness_truths: dict = {}
    fam_sq: dict[str, list[np.ndarray]] = {}
    fam_wr: dict[str, list[float]] = {}
    fam_arm_sq: dict[str, list[np.ndarray]] = {}
    pb_sq: dict[str, list[np.ndarray]] = {}
    pb_wr: dict[str, list[float]] = {}
    pb_arm_sq: dict[str, list[np.ndarray]] = {}
    pb_auc: dict[str, list[float]] = {}
    monitor_records = []
    study_diagnostics = []
    hinted_norm_sq: list[np.ndarray] = []
    unhinted_matched_norm_sq: list[np.ndarray] = []
    want_hint_diag = bool(float(eval_prior.role_hint_prob) > 0.0)
    study_groups: dict[str, tuple[str, str]] = {}
    structural_null: dict[str, bool] = {}

    for idx_ep, ep in enumerate(episodes, 1):
        X = ep["X"]
        M = ep["M"]
        t = ep["t"]
        y = ep["y"]
        roles = ep.get("role_targets", ep["roles"])
        otype = str(ep["meta"].get("outcome_type", "binary"))
        X_ctx, M_ctx, t_ctx, y_ctx = X[:context_size], M[:context_size], t[:context_size], y[:context_size]
        X_q, M_q = X[context_size:], M[context_size:]
        ev_ctx = ep["event"][:context_size] if otype in ("survival", "rmst") else None
        t0_q = ep["true_y0"][context_size:].copy()
        t1_q = ep["true_y1"][context_size:].copy()
        if otype == "survival":
            eta_obs_ctx = np.where(
                t_ctx > 0.5, ep["true_y1"][:context_size], ep["true_y0"][:context_size]
            )
            ctx_shift = float(eta_obs_ctx.mean())
            t0_q = t0_q - ctx_shift
            t1_q = t1_q - ctx_shift
        tcate_q = ep["true_ite"][context_size:]
        te_q = ep["true_propensity"][context_size:]

        X_ctx_t = torch.from_numpy(X_ctx).to(device)
        M_ctx_t = torch.from_numpy(M_ctx).to(device)
        t_ctx_t = torch.from_numpy(t_ctx).to(device)
        y_ctx_t = torch.from_numpy(y_ctx).to(device)
        ev_ctx_t = None if ev_ctx is None else torch.from_numpy(ev_ctx).to(device)
        X_q_t = torch.from_numpy(X_q).to(device)
        M_q_t = torch.from_numpy(M_q).to(device)

        outcome_logits, prop_logits, scale, mem = model(
            X_ctx_t,
            t_ctx_t,
            y_ctx_t,
            X_q_t,
            M_ctx=M_ctx_t,
            M_q=M_q_t,
            outcome_type=otype,
            event_ctx=ev_ctx_t,
        )
        mean_risk, _ = model.risk_stats(outcome_logits, scale)
        p0, p1 = mean_risk.cpu().unbind(dim=1)
        p0_np, p1_np = p0.numpy(), p1.numpy()
        cate_np = p1_np - p0_np
        e_np = prop_logits.float().sigmoid().cpu().numpy()

        norm_s = evaluation_scale(otype, y_ctx)
        norm_sq_i = ((cate_np - tcate_q) / max(norm_s, 1e-4)) ** 2
        if want_hint_diag and idx_ep <= 8:
            rh_eval = sample_training_role_hints(
                roles,
                np.random.default_rng([int(episode_seeds[idx_ep - 1]), 0x4556414C]),
                prob=1.0, context=X_ctx,
            )
            if rh_eval is not None:
                ol_h, _, sc_h, _ = model(
                    X_ctx_t,
                    t_ctx_t,
                    y_ctx_t,
                    X_q_t,
                    M_ctx=M_ctx_t,
                    M_q=M_q_t,
                    outcome_type=otype,
                    event_ctx=ev_ctx_t,
                    role_hints=rh_eval,
                )
                mh, _ = model.risk_stats(ol_h, sc_h)
                cate_h = (mh[:, 1] - mh[:, 0]).cpu().numpy()
                hinted_norm_sq.append(((cate_h - tcate_q) / max(norm_s, 1e-4)) ** 2)
                unhinted_matched_norm_sq.append(norm_sq_i)

        all_p0.append(p0_np)
        all_p1.append(p1_np)
        all_t0.append(t0_q)
        all_t1.append(t1_q)
        all_cate.append(cate_np)
        all_tcate.append(tcate_q)
        all_e.append(e_np)
        all_te.append(te_q)

        cohort = f"study_{idx_ep:05d}"
        harness_truths[cohort] = CohortTruth(
            cohort_id=cohort, true_ite=tcate_q, true_y0=t0_q, true_y1=t1_q, true_prop=te_q,
            outcome_type=otype, outcome_scale=norm_s,
        )
        harness_preds.append(
            CohortPrediction(cohort_id=cohort, method="tabular_pfn", cate=cate_np,
                             mu0=p0_np, mu1=p1_np, prop=e_np)
        )

        fam = str(ep["meta"].get("family", "sparse_oci"))
        pb = p_bucket(int(X.shape[1]))
        study_groups[cohort] = (fam, pb)
        structural_null[cohort] = bool(ep["meta"].get("is_structural_constant", ep["meta"].get("is_null_hte", False)))
        study_score = cohort_metrics(harness_preds[-1], harness_truths[cohort])
        r_ep = study_score["pearson"]
        baseline_mse = float(np.mean((p0_np - t0_q)**2))
        propensity_mse = float(np.mean((e_np - te_q)**2))
        baseline_gain = gain_vs_constant(p0_np, t0_q)
        propensity_gain = gain_vs_constant(e_np, te_q)
        study_diagnostics.append({
            "seed": int(episode_seeds[idx_ep - 1]), "endpoint": otype, "width": X.shape[1],
            "outcome_scale": norm_s, "baseline_mse": baseline_mse, "propensity_mse": propensity_mse,
            "baseline_gain_vs_constant": baseline_gain, "propensity_gain_vs_constant": propensity_gain,
            "cate_mse": study_score["cate_mse"],
            "constant_mse": study_score["true_sd"]**2 + study_score["ate_bias"]**2,
            "gain_vs_constant": study_score["true_sd"]**2 - study_score["centered_rmse"]**2,
            "true_sd": study_score["true_sd"], "pred_sd": study_score["pred_sd"],
            "null_cohort": study_score["null_cohort"],
        })
        if not structural_null[cohort] and r_ep is not None:
            within_rs.append(r_ep)
            fam_wr.setdefault(fam, []).append(r_ep)
            pb_wr.setdefault(pb, []).append(r_ep)
        ate_errs.append(float(cate_np.mean() - tcate_q.mean()))
        err_sq = (cate_np - tcate_q) ** 2
        fam_sq.setdefault(fam, []).append(err_sq)
        pb_sq.setdefault(pb, []).append(err_sq)
        if structural_null[cohort]:
            null_cates.append(err_sq)
        else:
            non_null_cates.append(err_sq)

        # Role detection AUROC & instrument suppression diagnostic
        role_probs = F.softmax(mem.role_logits.float(), dim=-1).cpu().numpy()
        p_signal = 1.0 - role_probs[:, 0]
        labeled = roles >= 0
        auc_s = _auroc_binary((roles[labeled] != 0).astype(np.float64), p_signal[labeled])
        if math.isfinite(auc_s):
            role_aucs.append(auc_s)
            pb_auc.setdefault(pb, []).append(auc_s)

        p_total = mem.n_features
        full_ge = np.zeros(p_total, dtype=np.float32)
        full_ge[mem.nuis_idx.cpu().numpy()] = mem.max_gate("er").cpu().numpy()
        conf_mask = (roles == ROLE_TO_ID["confounder"]) | (roles == ROLE_TO_ID["dual_role"])
        inst_mask = roles == ROLE_TO_ID["instrument"]
        if conf_mask.any():
            conf_ge.append(float(full_ge[conf_mask].mean()))
        if inst_mask.any():
            inst_ge.append(float(full_ge[inst_mask].mean()))

        # Arm-mean baseline (or unadjusted Cox log-HR for survival)
        if otype in ("survival", "rmst"):
            arm_diff = float((scale.rate[1] - scale.rate[0]).item())
        else:
            y0_bar = float(y_ctx[t_ctx < 0.5].mean()) if (t_ctx < 0.5).any() else float(y_ctx.mean())
            y1_bar = float(y_ctx[t_ctx > 0.5].mean()) if (t_ctx > 0.5).any() else float(y_ctx.mean())
            arm_diff = y1_bar - y0_bar
        arm_ep = np.full_like(tcate_q, arm_diff)
        monitor_records.append(dict(
            outcome_type=otype, outcome_scale=norm_s, pred_ite=cate_np, true_ite=tcate_q,
            baseline_mse=baseline_mse, propensity_mse=propensity_mse,
            baseline_gain=baseline_gain, propensity_gain=propensity_gain,
            arm_mean_err=arm_ep - tcate_q, horizon_days=ep["meta"].get("horizon_days"),
        ))
        all_arm_cate.append(arm_ep)
        fam_arm_sq.setdefault(fam, []).append((arm_ep - tcate_q) ** 2)
        pb_arm_sq.setdefault(pb, []).append((arm_ep - tcate_q) ** 2)
        harness_preds.append(CohortPrediction(cohort_id=cohort, method="arm_mean_raw", cate=arm_ep))

        if compute_baselines:
            # Dense Ridge only when P <= 600 (keep eval snappy); screened top-32 always runs
            if X_ctx.shape[1] <= 600:
                all_ridge_cate.append(
                    _baseline_r_learner(
                        X_ctx, t_ctx, y_ctx, X_q, screen_k=None, outcome_type=otype, event_ctx=ev_ctx
                    )
                )
                harness_preds.append(
                    CohortPrediction(cohort_id=cohort, method="dense_ridge_r", cate=all_ridge_cate[-1])
                )
            all_screen_cate.append(
                _baseline_r_learner(
                    X_ctx, t_ctx, y_ctx, X_q, screen_k=32, outcome_type=otype, event_ctx=ev_ctx
                )
            )
            harness_preds.append(
                CohortPrediction(cohort_id=cohort, method="screened_ridge_r", cate=all_screen_cate[-1])
            )

        if studies >= 50 and idx_ep % 25 == 0:
            print(f"[tabular-eval] {idx_ep}/{studies} studies done", file=sys.stderr, flush=True)

    if was_training:
        model.train()

    p0_a = np.concatenate(all_p0)
    p1_a = np.concatenate(all_p1)
    t0_a = np.concatenate(all_t0)
    t1_a = np.concatenate(all_t1)
    cate_a = np.concatenate(all_cate)
    tcate_a = np.concatenate(all_tcate)
    e_a = np.concatenate(all_e)
    te_a = np.concatenate(all_te)
    arm_a = np.concatenate(all_arm_cate)
    pooled_pearson, pooled_spearman = pooled_monitor_correlations(monitor_records)

    out = {
        "studies": studies,
        "context_size": context_size,
        "num_features": num_features if num_features is not None else "log_uniform",
        "cate_rmse": float(np.sqrt(np.mean((cate_a - tcate_a) ** 2))),
        "risk_rmse": float(np.sqrt(0.5 * (np.mean((p0_a - t0_a) ** 2) + np.mean((p1_a - t1_a) ** 2)))),
        "propensity_rmse": float(np.sqrt(np.mean((e_a - te_a) ** 2))),
        "ate_rmse": float(np.sqrt(np.mean(np.square(ate_errs)))),
        "ate_bias": float(np.mean(ate_errs)),
        "cate_pearson": pooled_pearson,
        "cate_spearman": pooled_spearman,
        "within_study_cate_pearson": float(np.mean(within_rs)) if within_rs else None,
        "null_hte_cate_rmse": float(np.sqrt(np.mean(np.concatenate(null_cates)))) if null_cates else float("nan"),
        "non_null_cate_rmse": float(np.sqrt(np.mean(np.concatenate(non_null_cates)))) if non_null_cates else float("nan"),
        "role_signal_auroc": float(np.mean(role_aucs)) if role_aucs else float("nan"),
        "confounder_prop_gate": float(np.mean(conf_ge)) if conf_ge else float("nan"),
        "instrument_prop_gate": float(np.mean(inst_ge)) if inst_ge else float("nan"),
        "arm_mean_cate_rmse": float(np.sqrt(np.mean((arm_a - tcate_a) ** 2))),
    }
    if all_screen_cate:
        scr_a = np.concatenate(all_screen_cate)
        out["screened_ridge_r_cate_rmse"] = float(np.sqrt(np.mean((scr_a - tcate_a) ** 2)))
    if all_ridge_cate and len(all_ridge_cate) == len(all_tcate):
        rdg_a = np.concatenate(all_ridge_cate)
        out["dense_ridge_r_cate_rmse"] = float(np.sqrt(np.mean((rdg_a - tcate_a) ** 2)))
    out["by_family"] = {
        fam_name: {
            "studies": len(sq_list),
            "cate_rmse": float(np.sqrt(np.mean(np.concatenate(sq_list)))),
            "arm_mean_cate_rmse": float(np.sqrt(np.mean(np.concatenate(fam_arm_sq[fam_name])))),
            "within_study_cate_pearson": float(np.mean(fam_wr[fam_name])) if fam_wr.get(fam_name) else None,
        }
        for fam_name, sq_list in sorted(fam_sq.items())
    }
    out["by_p_bucket"] = {
        name: {
            "studies": len(pb_sq[name]),
            "cate_rmse": float(np.sqrt(np.mean(np.concatenate(pb_sq[name])))),
            "arm_mean_cate_rmse": float(np.sqrt(np.mean(np.concatenate(pb_arm_sq[name])))),
            "within_study_cate_pearson": float(np.mean(pb_wr[name])) if pb_wr.get(name) else None,
            "role_signal_auroc": float(np.mean(pb_auc[name])) if pb_auc.get(name) else float("nan"),
        }
        for name, _ in P_BUCKETS
        if name in pb_sq
    }
    out.update(training_monitor_metrics(monitor_records))
    out["study_diagnostics"] = study_diagnostics
    if "norm_cate_rmse" in out:
        for name, predictions in (("screened_ridge_r", all_screen_cate), ("dense_ridge_r", all_ridge_cate)):
            if len(predictions) == len(monitor_records):
                errors = [(pred - r["true_ite"]) / r["outcome_scale"]
                          for pred, r in zip(predictions, monitor_records, strict=True)]
                out[f"norm_{name}_cate_rmse"] = float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))
    if hinted_norm_sq:
        out["hinted_norm_cate_rmse"] = float(np.sqrt(np.mean(np.concatenate(hinted_norm_sq))))
        out["unhinted_matched_norm_cate_rmse"] = float(
            np.sqrt(np.mean(np.concatenate(unhinted_matched_norm_sq)))
        )
    scored = score_cohorts(harness_preds, harness_truths)
    # Additive risk-difference-scale null diagnostics (the keys above keep the structural flag).
    pfn_rows = [
        r for r in scored if r["method"] == "tabular_pfn" and r["outcome_type"] == "binary"
    ]
    out.update(risk_difference_heterogeneity_metrics(pfn_rows, structural_null))
    for group_key, position in (("by_family", 0), ("by_p_bucket", 1)):
        for name, metrics in out[group_key].items():
            group_rows = [r for r in pfn_rows if study_groups[r["cohort_id"]][position] == name]
            metrics["rd_within_study_cate_pearson"] = risk_difference_heterogeneity_metrics(group_rows)[
                "rd_within_study_cate_pearson"
            ]
    out["episode_seeds"] = [int(episode_seeds[0]), int(episode_seeds[-1])]
    out["harness"] = summarize(scored, n_boot=1000)
    return out


def _small_p_family() -> str:
    from .program_prior import SMALL_P_MONITOR_FAMILY

    return SMALL_P_MONITOR_FAMILY


def selection_episode_seeds(studies: int) -> list[int]:
    """Mid-training monitor seeds (the tier registry's ``selection`` purpose)."""

    from oci.evaluation.tiers import TierRegistry

    return TierRegistry.load().episode_seeds("tabular_prior", "selection", studies)


def small_p_monitor_seeds(studies: int = SMALL_P_MONITOR_STUDIES) -> list[int]:
    """Small-P monitor seeds: ``selection`` seeds ``SMALL_P_MONITOR_SEED_OFFSET ..`` (odd)."""

    from oci.evaluation.tiers import TierRegistry

    seeds = TierRegistry.load().episode_seeds(
        "tabular_prior", "selection", SMALL_P_MONITOR_SEED_OFFSET + int(studies)
    )
    return seeds[SMALL_P_MONITOR_SEED_OFFSET:]


def large_context_monitor_seeds(studies: int) -> list[int]:
    """Large-context monitor seeds: ``selection`` seeds ``LARGE_CONTEXT_MONITOR_SEED_OFFSET ..`` (odd)."""

    if not 0 < int(studies) <= LARGE_CONTEXT_MONITOR_MAX_STUDIES:
        raise ValueError(f"eval_large_studies must be in 1..{LARGE_CONTEXT_MONITOR_MAX_STUDIES}")
    from oci.evaluation.tiers import TierRegistry

    seeds = TierRegistry.load().episode_seeds(
        "tabular_prior", "selection", LARGE_CONTEXT_MONITOR_SEED_OFFSET + int(studies)
    )
    return seeds[LARGE_CONTEXT_MONITOR_SEED_OFFSET:]


def _episode_seed(seed, step, count, index):
    return seed * 100_000 + (step * count + index) * 2


def _tabular_studies(
    rng: np.random.Generator,
    seed: int,
    step: int,
    count: int,
    min_context_size: int,
    context_size: int,
    group: TrainingGroup,
) -> list[tuple[int, int]]:
    """Draw the global step, then select local (episode seed, context size) pairs."""
    studies = []
    costs = []
    for i in range(count):
        ep_seed = _episode_seed(seed, step, count, i)
        log_n = rng.uniform(math.log(min_context_size), math.log(context_size))
        n = int(round(math.exp(log_n)))
        studies.append((int(ep_seed), n))
        # Relative work from a quadratic fit to Round 1 GB300 step times:
        # ~0.185 + 1.43e-4 n + 1.15e-8 n² seconds per study. Scale to
        # integers for deterministic scheduling. Only ratios affect ownership.
        costs.append(16_000_000 + n * (12_500 + n))
    return [studies[i] for i in group.local_indices(costs)]


def parameter_group_name(name: str) -> str:
    """Partition ``SparseTabularCausalPFN`` parameters into interpretable groups.

    Matches the diagnostic partition used in the Round-1 step-15,000 gradient probe
    (``column_encoder``, ``study_encoder``, ``outcome_readout``, ``gates_and_solvers``,
    ``screen_and_role``, ``propensity_readout``), extending it cleanly to the opt-in
    multi-outcome and role-hint modules.
    """
    if name.startswith(
        (
            "study_layers.",
            "cell_proj.",
            "col_to_study.",
            "outcome_token.",
            "outcome_type_embed.",
            "survival_token_proj.",
            "rmst_token_proj.",
        )
    ):
        return "study_encoder"
    if name.startswith(
        (
            "col_in.",
            "col_global_blocks.",
            "nuis_col_layers.",
            "rob_update.",
            "rob_global_block",
            "cate_col_layers.",
            "col_outcome_type_embed.",
            "hint_col_proj.",
            "hint_col2_proj.",
        )
    ):
        return "column_encoder"
    if name.startswith(("head.", "arm_cal.", "rmst_cal_proj.", "attn_residual_scale")):
        return "outcome_readout"
    if name.startswith(("role_head.", "mod_screen_head.", "nuis_screen_head.")):
        return "screen_and_role"
    if name.startswith(("propensity_head.", "prop_cal.", "prop_residual_scale")):
        return "propensity_readout"
    return "gates_and_solvers"


def probe_gradient_balance(
    model: SparseTabularCausalPFN,
    *,
    studies: int = 6,
    context_size: int = 400,
    query_size: int = 64,
    num_features: int | None = 128,
    prior: PriorConfig = DEFAULT_PRIOR,
    seed: int = 900_001,
) -> dict:
    """Measure per-component weighted gradient norms and CATE-outcome alignment without mutating weights.

    Draws ``studies`` odd-seeded held-out episodes (stratified across active outcome types when
    multi-outcome prior probabilities are non-zero), differentiates each attached weighted loss
    component (``outcome``, ``cate``, ``ard_cate``, ``propensity``, ``role``) via
    ``torch.autograd.grad`` without touching ``.grad``, and reports full-model, per-parameter-group,
    and per-outcome-type gradient ratios and cosines.
    """
    was_training = model.training
    device = model.centers.device
    eval_prior = replace(prior, design_split="held_out")

    active_otypes: list[str] = []
    p_cont = float(eval_prior.continuous_outcome_prob)
    p_surv = float(eval_prior.survival_outcome_prob)
    if max(0.0, 1.0 - p_cont - p_surv) > 0.0 or (p_cont <= 0.0 and p_surv <= 0.0):
        active_otypes.append("binary")
    if p_cont > 0.0:
        active_otypes.append("continuous")
    if p_surv > 0.0:
        active_otypes.append("rmst" if eval_prior.survival_estimand == "rmst" else "survival")

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]
    groups = [parameter_group_name(n) for n, _ in named_params]
    uniq_groups = sorted(set(groups))
    total_elems = sum(p.numel() for p in params)
    offsets: list[tuple[int, int, str]] = []
    pos = 0
    for (_, p), g in zip(named_params, groups, strict=True):
        offsets.append((pos, pos + p.numel(), g))
        pos += p.numel()

    group_masks: dict[str, np.ndarray] = {}
    for g in uniq_groups:
        m = np.zeros(total_elems, dtype=bool)
        for lo, hi, gg in offsets:
            if gg == g:
                m[lo:hi] = True
        group_masks[g] = m

    term_keys = ("outcome", "cate", "ard_cate", "propensity", "role")
    agg = {k: np.zeros(total_elems, dtype=np.float64) for k in term_keys}
    by_otype_agg: dict[str, dict[str, np.ndarray]] = {}
    by_otype_count: dict[str, int] = {}

    def _flat_grad(loss_t: torch.Tensor, *, retain: bool) -> np.ndarray:
        if not loss_t.requires_grad:
            return np.zeros(total_elems, dtype=np.float64)
        gs = torch.autograd.grad(loss_t, params, allow_unused=True, retain_graph=retain)
        out_v = np.zeros(total_elems, dtype=np.float64)
        for g_t, (lo, hi, _) in zip(gs, offsets, strict=True):
            if g_t is not None:
                arr = g_t.detach().float().cpu().numpy().reshape(-1)
                if not np.isfinite(arr).all():
                    raise FloatingPointError("Non-finite gradient in the loss-balance probe")
                out_v[lo:hi] = arr
        return out_v

    def _stats_from_vecs(vecs: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
        def _sel(k: str) -> np.ndarray:
            v = vecs[k]
            return v if mask is None else v[mask]

        g_out = _sel("outcome")
        g_cate = _sel("cate")
        g_ard = _sel("ard_cate")
        g_ctot = g_cate + g_ard
        g_prop = _sel("propensity")
        g_role = _sel("role")

        n_out = float(np.linalg.norm(g_out))
        n_cate = float(np.linalg.norm(g_cate))
        n_ard = float(np.linalg.norm(g_ard))
        n_ctot = float(np.linalg.norm(g_ctot))
        n_prop = float(np.linalg.norm(g_prop))
        n_role = float(np.linalg.norm(g_role))

        def _cos(a: np.ndarray, b: np.ndarray, na: float, nb: float) -> float:
            if na <= 1e-12 or nb <= 1e-12:
                return 0.0
            return float(np.dot(a, b) / (na * nb))

        return {
            "norm_outcome": n_out,
            "norm_cate": n_cate,
            "norm_ard_cate": n_ard,
            "norm_cate_total": n_ctot,
            "norm_propensity": n_prop,
            "norm_role": n_role,
            "ratio_cate_to_outcome": n_cate / max(n_out, 1e-12),
            "ratio_ard_to_outcome": n_ard / max(n_out, 1e-12),
            "ratio_cate_total_to_outcome": n_ctot / max(n_out, 1e-12),
            "cos_cate_outcome": _cos(g_cate, g_out, n_cate, n_out),
            "cos_cate_total_outcome": _cos(g_ctot, g_out, n_ctot, n_out),
        }

    n_valid = 0
    try:
        model.train()
        with torch.enable_grad():
            for i in range(max(1, int(studies))):
                ep_seed = 2 * (int(seed) + i) + 1
                target_ot = active_otypes[i % len(active_otypes)]
                if target_ot == "binary":
                    ep_prior = replace(eval_prior, continuous_outcome_prob=0.0, survival_outcome_prob=0.0)
                elif target_ot == "continuous":
                    ep_prior = replace(eval_prior, continuous_outcome_prob=1.0, survival_outcome_prob=0.0)
                else:
                    ep_prior = replace(eval_prior, continuous_outcome_prob=0.0, survival_outcome_prob=1.0)
                st = sample_tabular_study(
                    ep_seed, context_size + query_size, n_ctx=context_size, num_features=num_features, prior=ep_prior
                )
                otype = str(st.get("meta", {}).get("outcome_type", "binary"))
                X_ctx = torch.from_numpy(st["X"][:context_size]).to(device)
                M_ctx = torch.from_numpy(st["M"][:context_size]).to(device)
                t_ctx = torch.from_numpy(st["t"][:context_size]).to(device)
                y_ctx = torch.from_numpy(st["y"][:context_size]).to(device)
                ev_ctx = (
                    torch.from_numpy(st["event"][:context_size]).to(device)
                    if otype in ("survival", "rmst")
                    else None
                )
                X_q = torch.from_numpy(st["X"][context_size:]).to(device)
                M_q = torch.from_numpy(st["M"][context_size:]).to(device)
                rh = None
                if float(eval_prior.role_hint_prob) > 0.0:
                    rh = sample_training_role_hints(
                        st.get("role_targets", st["roles"]),
                        np.random.default_rng([ep_seed, 0x47524144]),
                        prob=float(eval_prior.role_hint_prob), context=st["X"][:context_size],
                    )
                ol, pl, sc, mem = model(
                    X_ctx,
                    t_ctx,
                    y_ctx,
                    X_q,
                    M_ctx=M_ctx,
                    M_q=M_q,
                    outcome_type=otype,
                    event_ctx=ev_ctx,
                    role_hints=rh,
                )
                t0 = st["true_y0"][context_size:]
                t1 = st["true_y1"][context_size:]
                if otype == "survival":
                    eta_obs_ctx = np.where(
                        st["t"][:context_size] > 0.5,
                        st["true_y1"][:context_size],
                        st["true_y0"][:context_size],
                    )
                    c0 = float(eta_obs_ctx.mean())
                    t0 = t0 - c0
                    t1 = t1 - c0
                oracle = torch.stack(
                    [torch.from_numpy(t0).to(device), torch.from_numpy(t1).to(device)], dim=1
                ).float()
                true_prop = torch.from_numpy(st["true_propensity"][context_size:]).to(device).float()
                true_roles = torch.from_numpy(st.get("role_targets", st["roles"])).to(device).long()
                _, parts = model.loss_components(
                    ol,
                    pl,
                    sc,
                    oracle,
                    true_prop,
                    role_logits=mem.role_logits,
                    nuis_screen_logits=mem.nuis_screen_logits,
                    mod_screen_logits=mem.mod_screen_logits,
                    true_roles=true_roles,
                    ard_tau=mem.last_ard_tau,
                    return_attached=True,
                )
                attached = parts["attached"]
                if otype not in by_otype_agg:
                    by_otype_agg[otype] = {k: np.zeros(total_elems, dtype=np.float64) for k in term_keys}
                    by_otype_count[otype] = 0
                active_terms = [k for k in term_keys if attached[k].requires_grad]
                for idx_k, k in enumerate(term_keys):
                    if k in active_terms:
                        is_last = idx_k == max(term_keys.index(ak) for ak in active_terms)
                        g_v = _flat_grad(attached[k], retain=not is_last)
                        agg[k] += g_v
                        by_otype_agg[otype][k] += g_v
                by_otype_count[otype] += 1
                n_valid += 1
    finally:
        model.train(was_training)

    denom = float(max(1, n_valid))
    mean_agg = {k: v / denom for k, v in agg.items()}
    summary = _stats_from_vecs(mean_agg)
    summary["studies"] = n_valid
    summary["by_group"] = {g: _stats_from_vecs(mean_agg, group_masks[g]) for g in uniq_groups}
    summary["by_outcome_type"] = {}
    for ot in sorted(by_otype_agg):
        cnt = float(max(1, by_otype_count[ot]))
        ot_vecs = {k: v / cnt for k, v in by_otype_agg[ot].items()}
        ot_stats = _stats_from_vecs(ot_vecs)
        ot_stats["studies"] = int(by_otype_count[ot])
        summary["by_outcome_type"][ot] = ot_stats
    return summary


def flatten_grad_probe_metrics(probe: dict, prefix: str = "eval_grad/") -> dict[str, float]:
    """Flatten :func:`probe_gradient_balance` output into compact ``metrics.jsonl`` keys."""
    row: dict[str, float] = {}
    for k in (
        "norm_outcome",
        "norm_cate",
        "norm_ard_cate",
        "norm_cate_total",
        "ratio_cate_to_outcome",
        "ratio_ard_to_outcome",
        "ratio_cate_total_to_outcome",
        "cos_cate_outcome",
        "cos_cate_total_outcome",
    ):
        if k in probe:
            row[f"{prefix}{k}"] = float(probe[k])
    for grp, gstats in (probe.get("by_group") or {}).items():
        if grp in ("gates_and_solvers", "outcome_readout"):
            for k in ("ratio_cate_total_to_outcome", "cos_cate_outcome"):
                row[f"{prefix}{grp}/{k}"] = float(gstats[k])
    for ot, ostats in (probe.get("by_outcome_type") or {}).items():
        for k in ("ratio_cate_to_outcome", "ratio_cate_total_to_outcome", "cos_cate_outcome"):
            row[f"{prefix}by_outcome/{ot}/{k}"] = float(ostats[k])
    return row


def run_tabular_training(
    run_dir: str | Path,
    steps: int,
    device: str = "cuda",
    *,
    cfg: TabularModelConfig = TabularModelConfig(),
    prior: PriorConfig = DEFAULT_PRIOR,
    min_context_size: int = 80,
    context_size: int = 3000,
    query_size: int = 64,
    grad_accum_steps: int = 8,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    warmup_steps: int = 100,
    save_every: int = 250,
    recovery_every: int = 0,
    stop_at_step: int | None = None,
    eval_every: int = 250,
    eval_studies: int = 48,
    eval_context_size: int = 800,
    eval_num_features: int | None = 500,
    eval_large_context_size: int = 0,
    eval_large_studies: int = 0,
    grad_probe_studies: int = 0,
    num_workers: int = 0,
    seed: int = 42,
    resume: bool = False,
    init_from: str | Path | None = None,
    outer_loop: dict | None = None,
    group: TrainingGroup = SINGLE_PROCESS,
) -> Path:
    """Train or resume SparseTabularCausalPFN on high-P sparse synthetic causal studies.

    ``init_from`` (a checkpoint file, or a run directory's final ``checkpoint.pt``) warm-starts
    the weights of a fresh run: the model is built from ``cfg`` (this run's architecture and
    numerics flags) and the source weights are loaded only when every tensor's name and shape
    match (:func:`load_warm_start_weights`); the optimizer and schedule start fresh, and the
    checkpoint settings record the source path, step, and SHA-256. With
    ``prior.library_path`` set, the library file's SHA-256 is recorded in every checkpoint and
    a resume refuses a library whose bytes changed; evaluations then also run the small-P
    monitor (:data:`SMALL_P_MONITOR_STUDIES` studies with P <= 5 on
    ``selection`` seeds), logged as ``eval_smallp_*`` keys. Pass a teaching schedule in
    ``outer_loop`` to learn the unified sampling probabilities. The checkpoint restores
    the schedule and the in-progress round. Every evaluation logs its
    ``by_family`` and ``by_p_bucket`` metrics (:func:`flatten_eval_metrics`). With
    ``eval_large_context_size`` and ``eval_large_studies`` both positive, every evaluation also
    runs ``eval_large_studies`` studies at that context size (``eval_num_features`` columns,
    :func:`large_context_monitor_seeds`), logged as ``eval_large_*`` keys.
    """
    # Runtime controls only. Keep the full step horizon for the LR schedule,
    # episode seeds and selection monitors, including on a short benchmark.
    if recovery_every < 0:
        raise ValueError("recovery_every must be nonnegative")
    if stop_at_step is not None and not 1 <= stop_at_step <= steps:
        raise ValueError("stop_at_step must be within the training horizon")
    end_step = steps if stop_at_step is None else stop_at_step
    if (eval_large_context_size > 0) != (eval_large_studies > 0):
        raise ValueError("eval_large_context_size and eval_large_studies must be set together")
    if eval_large_studies > 0:
        large_context_monitor_seeds(eval_large_studies)  # range check before training starts
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be positive")
    disable_cudnn_attention()
    run_dir = Path(run_dir)
    if group.primary:
        run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    start_step = 0
    best_cate = float("inf")
    settings = {
        "selection_metric": SELECTION_METRIC,
        "min_context_size": min_context_size,
        "context_size": context_size,
        "query_size": query_size,
        "grad_accum_steps": grad_accum_steps,
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_steps": warmup_steps,
        "steps": steps,
        "seed": seed,
    }

    if resume:
        saved = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        cfg = TabularModelConfig(**saved["model"])
        prior = saved_prior_config(saved)
        saved_settings = saved.get("settings", {}) or {}
        settings["selection_metric"] = saved_settings.get("selection_metric")
        recorded = saved.get("prior_library_sha256", saved_settings.get("prior_library_sha256"))
        if prior.library_path is not None:
            current = _prior_library_sha256(prior)
            if recorded != current:
                raise ValueError(
                    f"prior library {prior.library_path!r} changed since the run started (recorded "
                    f"sha256 {recorded}, now {current}); refusing to resume"
                )
            settings["prior_library_sha256"] = current
        for key in ("init_from", "init_from_step", "init_from_sha256", "precision_changes"):
            if key in saved_settings:
                settings[key] = saved_settings[key]
        start_step = int(saved["step"])
        best_cate = float(saved.get("settings", {}).get("best_eval_cate_rmse", float("inf")))
        if not math.isfinite(best_cate) and (run_dir / "metrics.jsonl").is_file():
            with (run_dir / "metrics.jsonl").open("r", encoding="utf-8") as fh:
                for line in fh:
                    if "eval_cate_rmse" in line:
                        try:
                            logged = json.loads(line)
                            if int(logged.get("step", 0)) > start_step:
                                continue
                            val_c = checkpoint_score(
                                {k[5:]: v for k, v in logged.items() if k.startswith("eval_")},
                                settings["selection_metric"],
                            )
                            if math.isfinite(val_c) and val_c < best_cate:
                                best_cate = val_c
                        except Exception:
                            pass
        settings["best_eval_cate_rmse"] = best_cate
        model = SparseTabularCausalPFN(cfg).to(dev)
        model.load_state_dict(saved["weights"], strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        if saved.get("optimizer") is not None:
            optimizer.load_state_dict(saved["optimizer"])
    else:
        torch.manual_seed(seed)
        model = SparseTabularCausalPFN(cfg).to(dev)
        if init_from is not None:
            init_path = resolve_init_checkpoint(init_from)
            src = torch.load(init_path, map_location="cpu", weights_only=False)
            load_warm_start_weights(model, src["weights"])
            settings["init_from"] = str(init_path)
            settings["init_from_step"] = int(src.get("step", 0))
            settings["init_from_sha256"] = file_sha256(init_path)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        library_sha = _prior_library_sha256(prior)
        if library_sha is not None:
            settings["prior_library_sha256"] = library_sha

    if stop_at_step is not None and end_step <= start_step:
        raise ValueError("stop_at_step must be after the loaded checkpoint")
    if not 0 <= grad_probe_studies <= GRAD_PROBE_MAX_STUDIES:
        raise ValueError(f"grad_probe_studies must be in [0, {GRAD_PROBE_MAX_STUDIES}] within the selection tier")
    if grad_probe_studies and eval_studies > GRAD_PROBE_SEED_OFFSET:
        raise ValueError("The main evaluation would overlap the gradient probe selection seeds")
    if prior.library_path is not None:
        from .program_prior import load_library
        from .unified_prior import UnifiedPrior, generator_hashes, validate_endpoints

        if isinstance(load_library(prior.library_path), UnifiedPrior):
            validate_endpoints(prior)
            hashes = generator_hashes()
            if resume and saved_settings.get("unified_generator_sha256") != hashes:
                raise ValueError("unified generator code changed since the run started; refusing to resume")
            settings["unified_generator_sha256"] = hashes
    if (prior.continuous_outcome_prob or prior.survival_outcome_prob) and not model.cfg.enable_multi_outcome:
        raise ValueError("Nonbinary training requires enable_multi_outcome=True")
    if prior.survival_outcome_prob and prior.survival_estimand == "rmst" and not model.cfg.enable_rmst:
        raise ValueError("The RMST prior requires enable_rmst=True")
    if prior.role_hint_prob and not model.cfg.enable_role_hints:
        raise ValueError("Training with role hints requires enable_role_hints=True")
    group.sync_model(model)
    settings["world_size"] = group.size
    settings["all_steps_cuda"] = torch.device(device).type == "cuda" and (
        not resume or saved_settings.get("all_steps_cuda", False)
    )
    settings["study_assignment"] = "largest_first" if group.size > 1 else "sequential"
    # Strictly enforce train split for Nemotron oncology designs during training
    prior = replace(prior, design_split="train")
    prior_dict = asdict(prior)
    # The evaluation prior stays fixed. Only training workers see the learned distribution.
    teacher = None
    restored = saved_settings.get("teacher") if resume else None
    if outer_loop is not None or restored is not None:
        from .teaching import Teacher, TeachingConfig

        if resume and restored is None:
            raise ValueError("cannot enable a teaching policy on resume of a fixed-prior run")
        if prior.library_path is None:
            raise ValueError("outer loop requires a unified prior")
        if restored is not None:
            for key in (
                "seed", "grad_accum_steps", "context_size", "min_context_size",
                "query_size", "steps", "lr", "warmup_steps", "weight_decay",
            ):
                if settings[key] != saved_settings[key]:
                    raise ValueError(f"outer-loop resume changed {key}")
        schedule_args = outer_loop if outer_loop is not None else restored["config"]
        if "cases_per_endpoint" in schedule_args:
            raise ValueError("The saved teacher predates balanced panels. Use the matching code to resume it.")
        schedule = TeachingConfig(**schedule_args)
        schedule = replace(schedule, context=min(schedule.context, context_size))
        teacher = Teacher(schedule, load_library(prior.library_path), prior, group, dev, run_dir, restored)
        settings["teacher"] = teacher.state
    # One draw per global episode, even on resume or after changing world size.
    rng = np.random.default_rng(seed)
    rng.bit_generator.advance(start_step * grad_accum_steps)
    metrics_path = run_dir / "metrics.jsonl"
    pool = _episode_pool(num_workers) if num_workers > 0 else None

    def _lr_for_step(s: int) -> float:
        if warmup_steps > 0 and s <= warmup_steps:
            return lr * (s / warmup_steps)
        prog = (s - warmup_steps) / max(steps - warmup_steps, 1)
        prog = min(max(prog, 0.0), 1.0)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def _make_tasks(step_num: int):
        studies = _tabular_studies(
            rng, seed, step_num, grad_accum_steps, min_context_size, context_size, group
        )
        return [
            (ep_seed, n_ctx, query_size, None, prior_dict, None, *(teacher.sample(ep_seed) if teacher else ()))
            for ep_seed, n_ctx in studies
        ]

    t_start = time.time()
    try:
        # 1-step async prefetch so CPU high-P episode synthesis overlaps with GPU forward/backward
        pending_futures = None
        if pool is not None and start_step < end_step:
            pending_futures = [pool.submit(_sample_episode_worker, t) for t in _make_tasks(start_step + 1)]

        for step in range(start_step + 1, end_step + 1):
            cur_lr = _lr_for_step(step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            if pool is not None:
                episodes = [f.result() for f in pending_futures]
                if step < end_step and not (teacher and teacher.boundary(step)):
                    pending_futures = [pool.submit(_sample_episode_worker, t) for t in _make_tasks(step + 1)]
                else:
                    pending_futures = None
            else:
                episodes = [_sample_episode_worker(t) for t in _make_tasks(step)]

            probe = None
            policy_round = teacher.state["rounds"] if teacher else None
            if teacher:
                probe = teacher.before(model, step, episodes)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            acc = {
                "invalid_studies": 0,
                "n_needle_eligible": 0,
                "n_anchor_replay": 0,
                "n_needle": 0,
                "n_wide_one_or_two": 0,
                # All ranks reduce an identical, fixed order of counters even
                # if a rank happens to draw only one endpoint or no studies.
                "n_binary": 0, "n_continuous": 0, "n_rmst": 0, "n_survival": 0,
                "n_role_hints": 0,
                "n_rmst_zero": 0, "n_rmst_homogeneous": 0, "n_rmst_heterogeneous": 0,
                "n_rmst_null_hte": 0,
                "loss": 0.0,
                "outcome_loss": 0.0,
                "cate_loss": 0.0,
                "propensity_loss": 0.0,
                "role_loss": 0.0,
                "ard_cate_loss": 0.0,
                "outcome_kl": 0.0,
                "cate_mse_raw": 0.0,
                "cate_rmse_norm": 0.0,
                "weighted_outcome": 0.0,
                "weighted_cate": 0.0,
                "weighted_ard_cate": 0.0,
                "weighted_propensity": 0.0,
                "weighted_role": 0.0,
                "cate_loss_share": 0.0,
            }
            p_list, n_list, rmst_sd_days = [], [], []
            # One entry per global draw, irrespective of rank assignment.
            study_seeds = [_episode_seed(seed, step, grad_accum_steps, i) for i in range(grad_accum_steps)]
            acc.update(dict.fromkeys(study_seeds, 0.0))
            # Every rank participates, even when it draws no studies of a particular type.
            for axis in ("propensity", "baseline", "effect"):
                for counter in ("targeted", "retried", "missed"):
                    acc[f"n_signal_{axis}_{counter}"] = 0

            for ep in episodes:
                n_ctx = len(ep["t"]) - query_size
                otype = str(ep["meta"].get("outcome_type", "binary"))
                p_list.append(ep["meta"]["p"])
                n_list.append(n_ctx)
                acc[f"n_{otype}"] += 1
                acc["n_anchor_replay"] += int(ep["meta"].get("anchor_replay", False))
                if ep["meta"].get("needle_eligible"):
                    acc["n_needle_eligible"] += 1
                    acc["n_needle"] += int(ep["meta"]["needle"])
                    acc["n_wide_one_or_two"] += int(1 <= ep["meta"]["structural_columns"] <= 2)
                for axis, diagnostic in ep["meta"].get("signals", {}).items():
                    acc[f"n_signal_{axis}_targeted"] += int(diagnostic["floor"] > 0)
                    acc[f"n_signal_{axis}_retried"] += int(diagnostic["attempts"] > 1)
                    acc[f"n_signal_{axis}_missed"] += int(diagnostic["missed"])
                acc["n_role_hints"] += int(model.cfg.enable_role_hints and ep.get("role_hints") is not None)
                if otype == "rmst":
                    meta = ep["meta"]
                    acc["n_rmst_" + meta["rmst"]["effect_structure"]] += 1
                    acc["n_rmst_null_hte"] += int(meta["is_null_hte"])
                    rmst_sd_days.append(meta["ite_sd_days"])
                X_ctx = torch.from_numpy(ep["X"][:n_ctx]).to(dev)
                M_ctx = torch.from_numpy(ep["M"][:n_ctx]).to(dev)
                t_ctx = torch.from_numpy(ep["t"][:n_ctx]).to(dev)
                y_ctx = torch.from_numpy(ep["y"][:n_ctx]).to(dev)
                ev_ctx = (
                    torch.from_numpy(ep["event"][:n_ctx]).to(dev)
                    if otype in ("survival", "rmst")
                    else None
                )
                X_q = torch.from_numpy(ep["X"][n_ctx:]).to(dev)
                M_q = torch.from_numpy(ep["M"][n_ctx:]).to(dev)
                t0_q_np = ep["true_y0"][n_ctx:]
                t1_q_np = ep["true_y1"][n_ctx:]
                if otype == "survival":
                    eta_obs_ctx = np.where(
                        ep["t"][:n_ctx] > 0.5, ep["true_y1"][:n_ctx], ep["true_y0"][:n_ctx]
                    )
                    ctx_shift = float(eta_obs_ctx.mean())
                    t0_q_np = t0_q_np - ctx_shift
                    t1_q_np = t1_q_np - ctx_shift
                oracle = torch.from_numpy(np.stack([t0_q_np, t1_q_np], axis=1)).to(dev)
                t_prop = torch.from_numpy(ep["true_propensity"][n_ctx:]).to(dev)
                roles = torch.from_numpy(ep.get("role_targets", ep["roles"])).to(dev)

                rh = ep.get("role_hints") if model.cfg.enable_role_hints else None

                out_logits, prop_logits, scale, mem = model(
                    X_ctx,
                    t_ctx,
                    y_ctx,
                    X_q,
                    M_ctx=M_ctx,
                    M_q=M_q,
                    outcome_type=otype,
                    event_ctx=ev_ctx,
                    role_hints=rh,
                )
                loss, comps = model.loss_components(
                    out_logits,
                    prop_logits,
                    scale,
                    oracle,
                    t_prop,
                    role_logits=mem.role_logits,
                    nuis_screen_logits=mem.nuis_screen_logits,
                    mod_screen_logits=mem.mod_screen_logits,
                    true_roles=roles,
                    ard_tau=mem.last_ard_tau,
                )
                if torch.isfinite(loss):
                    (loss / grad_accum_steps).backward()
                    units = evaluation_scale(otype, ep["y"][:n_ctx])
                    acc[ep["episode_seed"]] = float(comps.pop("gain_vs_constant_raw").item()) / units**2
                    acc["loss"] += float(loss.item()) / grad_accum_steps
                    for k, v in comps.items():
                        acc[k] = acc.get(k, 0.0) + float(v.item()) / grad_accum_steps
                else:
                    acc["invalid_studies"] += 1
                del ep, X_ctx, M_ctx, t_ctx, y_ctx, ev_ctx, X_q, M_q, oracle, t_prop, roles, rh
                del out_logits, prop_logits, scale, mem, loss, comps
            del episodes

            group.sum_gradients(model.parameters(), dev)
            metrics = group.metrics(dev, acc, {
                "mean_n_ctx": n_list, "mean_p": p_list, "mean_rmst_ite_sd_days": rmst_sd_days,
            })
            if metrics["invalid_studies"]:
                raise FloatingPointError(f"Nonfinite training loss at step {step} in {metrics['invalid_studies']} studies")
            gains = {str(s): metrics.pop(s) for s in study_seeds}
            metrics["study_norm_gain_vs_constant"] = gains
            metrics["norm_gain_vs_constant"] = sum(gains.values()) / grad_accum_steps
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

            if teacher:
                teacher.state["last_used"] = teacher.prior.raw
                metrics["teacher_round"] = policy_round
                metrics["training_prior_sha256"] = teacher.prior.sha256
                if probe is not None:
                    metrics.update(teacher.after(model, step, probe))
                # Defer one prefetch at a boundary. Every rank must draw the
                # next step from the updated policy, including after resume.
                if pool is not None and step < end_step and teacher.boundary(step):
                    pending_futures = [pool.submit(_sample_episode_worker, t) for t in _make_tasks(step + 1)]
            need_eval = eval_every > 0 and (step % eval_every == 0 or step == steps)
            need_save = save_every > 0 and (step % save_every == 0 or step == steps)
            need_save |= (recovery_every > 0 and step % recovery_every == 0) or step == stop_at_step
            need_save |= bool(teacher and (teacher.boundary(step) or step == steps))
            if not group.primary:
                if need_eval or step % 250 == 0:
                    _release_host_memory()
                if need_eval or need_save:
                    group.barrier()
                continue
            row = {
                "step": step,
                "lr": cur_lr,
                **metrics,
                "world_size": group.size,
                "study_assignment": settings["study_assignment"],
                "elapsed_s": round(time.time() - t_start, 2),
            }

            if need_eval:
                ev = evaluate_tabular(
                    model,
                    studies=eval_studies,
                    context_size=eval_context_size,
                    query_size=query_size,
                    num_features=eval_num_features,
                    prior=prior,
                    compute_baselines=True,
                    num_workers=min(num_workers, 4),
                    episode_seeds=selection_episode_seeds(eval_studies),
                )
                row.update(flatten_eval_metrics(ev, "eval_"))
                row["eval_study_diagnostics"] = ev["study_diagnostics"]
                if prior.library_path is not None:
                    ev_small = evaluate_tabular(
                        model,
                        studies=SMALL_P_MONITOR_STUDIES,
                        context_size=eval_context_size,
                        query_size=query_size,
                        num_features=None,
                        prior=prior,
                        family=_small_p_family(),
                        compute_baselines=True,
                        num_workers=min(num_workers, 4),
                        episode_seeds=small_p_monitor_seeds(SMALL_P_MONITOR_STUDIES),
                    )
                    row.update(flatten_eval_metrics(ev_small, "eval_smallp_"))
                    row["eval_smallp_study_diagnostics"] = ev_small["study_diagnostics"]
                if eval_large_studies > 0:
                    ev_large = evaluate_tabular(
                        model,
                        studies=eval_large_studies,
                        context_size=eval_large_context_size,
                        query_size=query_size,
                        num_features=eval_num_features,
                        prior=prior,
                        compute_baselines=True,
                        num_workers=min(num_workers, 4),
                        episode_seeds=large_context_monitor_seeds(eval_large_studies),
                    )
                    row.update(flatten_eval_metrics(ev_large, "eval_large_"))
                    row["eval_large_study_diagnostics"] = ev_large["study_diagnostics"]
                if grad_probe_studies > 0:
                    gp = probe_gradient_balance(
                        model,
                        studies=int(grad_probe_studies),
                        context_size=min(int(eval_context_size), 400),
                        query_size=min(int(query_size), 64),
                        num_features=min(int(eval_num_features), 128) if eval_num_features is not None else 128,
                        prior=prior,
                        # Keep the same study draws across checkpoints, inside the
                        # registered selection range between small-P and large-N.
                        seed=(selection_episode_seeds(GRAD_PROBE_SEED_OFFSET + 1)[-1] - 1) // 2,
                    )
                    row.update(flatten_grad_probe_metrics(gp, "eval_grad/"))
                sel_metric = checkpoint_score(ev, settings["selection_metric"])
                row["eval_selection_score"] = sel_metric
                row["selection_metric"] = settings["selection_metric"]
                if sel_metric < best_cate:
                    best_cate = sel_metric
                    settings["best_eval_cate_rmse"] = float(best_cate)
                    save_tabular_checkpoint(
                        run_dir / "best_checkpoint.pt", model, optimizer, step, settings, prior
                    )
                _release_host_memory()
            elif step % 250 == 0:
                _release_host_memory()

            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

            if step % 25 == 0 or "eval_cate_rmse" in row or step == steps:
                msg = (
                    f"[step {step:4d}/{steps}] loss={row['loss']:.4f} "
                    f"(out={row['outcome_loss']:.3f} cate={row['cate_loss']:.4f} "
                    f"cate_share={100.0 * row.get('cate_loss_share', 0.0):.1f}% "
                    f"prop={row['propensity_loss']:.3f} role={row['role_loss']:.3f}) "
                    f"N={row['mean_n_ctx']:.0f} P={row['mean_p']:.0f}"
                )
                if "eval_large_cate_rmse" in row:
                    msg += f" | N={eval_large_context_size} " + format_monitor_cate(ev_large, "")
                    if "norm_cate_rmse" not in ev_large:
                        msg += f" (arm={ev_large['arm_mean_cate_rmse']:.4f})"
                if "eval_smallp_cate_rmse" in row:
                    msg += " | SMALL-P " + format_monitor_cate(ev_small, "")
                    if "norm_cate_rmse" not in ev_small:
                        msg += f" (arm={ev_small['arm_mean_cate_rmse']:.4f})"
                    msg += f" roleAUC={row['eval_smallp_role_signal_auroc']:.3f}"
                if "eval_cate_rmse" in row:
                    msg += " | EVAL " + format_monitor_cate(ev, "")
                    if "norm_screened_ridge_r_cate_rmse" in ev:
                        msg += f" norm_scrR={ev['norm_screened_ridge_r_cate_rmse']:.4f}"
                    if "norm_cate_rmse" not in ev:
                        msg += (
                            f" (arm={row['eval_arm_mean_cate_rmse']:.4f} "
                            f"scrR={row.get('eval_screened_ridge_r_cate_rmse', float('nan')):.4f}) "
                            f"null={row['eval_null_hte_cate_rmse']:.4f}"
                        )
                    msg += (
                        f" wr={format_monitor_correlation(row.get('eval_within_study_cate_pearson'))} "
                        f"roleAUC={row['eval_role_signal_auroc']:.3f} "
                        f"gE(c/i)={row['eval_confounder_prop_gate']:.2f}/{row['eval_instrument_prop_gate']:.2f}"
                    )
                if "eval_grad/ratio_cate_total_to_outcome" in row:
                    msg += (
                        f" | GRAD gC/gO={row['eval_grad/ratio_cate_to_outcome']:.2f}"
                        f"(tot={row['eval_grad/ratio_cate_total_to_outcome']:.2f}, "
                        f"gates={row.get('eval_grad/gates_and_solvers/ratio_cate_total_to_outcome', float('nan')):.2f}, "
                        f"cos={row.get('eval_grad/cos_cate_outcome', float('nan')):+.2f})"
                    )
                print(msg, flush=True)

            if need_save:
                save_tabular_checkpoint(
                    run_dir / "checkpoint.pt", model, optimizer, step, settings, prior
                )
                if teacher:
                    teacher.export_trained_prior()
            if need_eval or need_save:
                group.barrier()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return run_dir / "checkpoint.pt"
