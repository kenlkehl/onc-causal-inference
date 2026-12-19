"""Independent end-to-end reproduction of Astra's 2026-12-19 unified pipeline audit.

Reproduces EVERY concrete empirical, statistical, and mathematical claim in:
    docs/swarm/independent_unified_pipeline_audit_2026-12-19.md

By default (``--snapshot 446a51036e3ab8dbf5ac6b5db6fb8bc1aaab313b``), extracts the exact
audited snapshot of ``benchmarks/swarm_bench_v1/``, ``scripts/swarm/bench_n20k_scenario.py``,
and ``pyproject.toml`` into an isolated temporary overlay directory via ``git show`` so that
reproduction remains bit-for-bit faithful to Astra's reviewed commit even after fixes land
in the working tree. Pass ``--use-worktree`` to run against the live working tree instead.

Compute rules: strictly single-threaded CPU (``CUDA_VISIBLE_DEVICES=``,
``OPENBLAS_NUM_THREADS=1``, ``OMP_NUM_THREADS=1``, ``MKL_NUM_THREADS=1``).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any
from unittest.mock import patch

# Enforce single-threaded CPU before importing NumPy/SciPy/LightGBM
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path("/data1/ken/pcori_dev/onc-causal-inference-swarm-lab")
AUDITED_COMMIT = "446a51036e3ab8dbf5ac6b5db6fb8bc1aaab313b"

_SNAPSHOT_OVERLAY_PATHS: tuple[str, ...] = (
    "benchmarks/swarm_bench_v1/__init__.py",
    "benchmarks/swarm_bench_v1/anti_cheating.py",
    "benchmarks/swarm_bench_v1/baselines.py",
    "benchmarks/swarm_bench_v1/dgp_core.py",
    "benchmarks/swarm_bench_v1/metrics.py",
    "benchmarks/swarm_bench_v1/oracles.py",
    "benchmarks/swarm_bench_v1/runner.py",
    "benchmarks/swarm_bench_v1/schema.py",
    "benchmarks/swarm_bench_v1/tier1_dev.py",
    "benchmarks/swarm_bench_v1/tier2_locked.py",
    "benchmarks/swarm_bench_v1/tier2_manifest.json",
    "benchmarks/swarm_bench_v1/tier2b_locked.py",
    "benchmarks/swarm_bench_v1/tier2b_manifest.json",
    "benchmarks/swarm_bench_v1/tier2c_locked.py",
    "benchmarks/swarm_bench_v1/tier2c_manifest.json",
    "scripts/swarm/bench_n20k_scenario.py",
    "pyproject.toml",
)


def _materialize_snapshot_overlay(commit: str, tmp_dir: Path) -> Path:
    """Extract exact audited files from git object store into ``tmp_dir``."""
    for rel in _SNAPSHOT_OVERLAY_PATHS:
        data = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "show", f"{commit}:{rel}"]
        )
        dst = tmp_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    # Package init shims so benchmarks.* and scripts.swarm.* resolve to the overlay first
    for pkg in ("benchmarks", "scripts", "scripts/swarm"):
        init_p = tmp_dir / pkg / "__init__.py"
        if not init_p.exists():
            init_p.write_text("", encoding="utf-8")
    return tmp_dir


def _run_all_checks(overlay_root: Path | None, *, skip_20_draws: bool = False) -> dict[str, Any]:
    import numpy as np
    from scipy.special import expit

    from benchmarks.swarm_bench_v1.metrics import _weighted_ece_adaptive
    from benchmarks.swarm_bench_v1.schema import FactualStudy, PatientHistory, PatientNote
    import oci.swarm_pipeline.unified as u1
    import oci.swarm_pipeline.unified_v2 as u2

    base_root = overlay_root if overlay_root is not None else REPO_ROOT
    docs_dir = REPO_ROOT / "docs" / "swarm"
    report: dict[str, Any] = {
        "snapshot_overlay": str(overlay_root) if overlay_root is not None else "worktree",
        "python": sys.version.split()[0],
    }

    # ------------------------------------------------------------------
    # Helpers from Astra's Appendix
    # ------------------------------------------------------------------
    def make_binary(n: int) -> FactualStudy:
        r = np.random.default_rng(71)
        x = r.normal(size=(n, 5))
        a = (r.random(n) < expit(0.6 * x[:, 0])).astype("int8")
        y = (r.random(n) < expit(0.6 * x[:, 0] - 0.5 * x[:, 1] + 0.4 * a * x[:, 2])).astype(float)
        return FactualStudy(
            "audit", "binary", "tabular_only", a, y, 16, x, r.normal(size=(16, 5))
        )

    def inspect_v22(study: FactualStudy) -> dict[str, Any]:
        model = u2.UnifiedCausalPipelineV22(use_neural_text=False)
        stack_returns: list[Any] = []
        orig_stack = u2._nested_stack

        def wrapped_stack(*args: Any, **kwargs: Any) -> Any:
            out = orig_stack(*args, **kwargs)
            stack_returns.append((args, kwargs, out))
            return out

        lofo_returns: list[Any] = []
        orig_lofo = u2._lofo_stack_and_gate_cate

        def wrapped_lofo(*args: Any, **kwargs: Any) -> Any:
            out = orig_lofo(*args, **kwargs)
            lofo_returns.append((args, kwargs, out))
            return out

        with patch.object(u2, "_nested_stack", side_effect=wrapped_stack), \
             patch.object(u2, "_honest_ate_and_ci", wraps=u2._honest_ate_and_ci) as ate_spy, \
             patch.object(u2, "_lofo_stack_and_gate_cate", side_effect=wrapped_lofo):
            pred = model.fit_predict(study, seed=0)

        arm_calls = [item for item in stack_returns if "fit_mask" in item[1]]
        # Propensity stack call is the first _nested_stack call (no fit_mask)
        e_oof_ate = ate_spy.call_args.args[2]
        mu0_ate, mu1_ate = ate_spy.call_args.args[3:5]
        t_plug = lofo_returns[0][0][0]["t_plug_stack"]
        delta_lofo = lofo_returns[0][2]["delta_lofo"]
        return {
            "base_m0": arm_calls[0][0][0],
            "base_m1": arm_calls[1][0][0],
            "pre_pool_m0": arm_calls[0][2][0],
            "pre_pool_m1": arm_calls[1][2][0],
            "e_oof": e_oof_ate,
            "mu0_ate": mu0_ate,
            "mu1_ate": mu1_ate,
            "t_plug": t_plug,
            "delta_lofo": delta_lofo,
            "pred": pred,
        }

    def cyclic_shift_within_arm(y: np.ndarray, a: np.ndarray, mask: np.ndarray) -> np.ndarray:
        y_new = y.copy()
        for arm_val in (0, 1):
            idx = np.where(mask & (a == arm_val))[0]
            if len(idx) >= 2:
                y_new[idx] = np.roll(y[idx], 1)
        return y_new

    # ==================================================================
    # §1.1 Outer-fold non-isolation (held-out perturbation tests)
    # ==================================================================
    print("[§1.1] Running held-out perturbation checks (V22 n=400/160, V1 n=400)...", flush=True)
    sec1_1: dict[str, Any] = {}

    for n_sz in (400, 160):
        s = make_binary(n_sz)
        held = u2._swap_symmetric_folds(s.A_ctx, 5, 17) == 0
        y_flip = s.Y_ctx.copy()
        y_flip[held] = 1.0 - y_flip[held]
        before = inspect_v22(s)
        after_flip = inspect_v22(replace(s, Y_ctx=y_flip))

        entry: dict[str, Any] = {
            "n": n_sz,
            "n_treated": int(np.sum(s.A_ctx == 1)),
            "n_held": int(np.sum(held)),
            "changed_labels": int(np.sum(y_flip != s.Y_ctx)),
            "max_diff_base_m0": float(np.max(np.abs(before["base_m0"][held] - after_flip["base_m0"][held]))),
            "max_diff_base_m1": float(np.max(np.abs(before["base_m1"][held] - after_flip["base_m1"][held]))),
            "max_diff_e_oof": float(np.max(np.abs(before["e_oof"][held] - after_flip["e_oof"][held]))),
            "max_diff_pre_pool_m0": float(np.max(np.abs(before["pre_pool_m0"][held] - after_flip["pre_pool_m0"][held]))),
            "max_diff_pre_pool_m1": float(np.max(np.abs(before["pre_pool_m1"][held] - after_flip["pre_pool_m1"][held]))),
            "max_diff_mu0_ate": float(np.max(np.abs(before["mu0_ate"][held] - after_flip["mu0_ate"][held]))),
            "max_diff_mu1_ate": float(np.max(np.abs(before["mu1_ate"][held] - after_flip["mu1_ate"][held]))),
            "max_diff_t_plug": float(np.max(np.abs(before["t_plug"][held] - after_flip["t_plug"][held]))),
            "max_diff_delta_lofo": float(np.max(np.abs(before["delta_lofo"][held] - after_flip["delta_lofo"][held]))),
            "max_diff_delta_lofo_all": float(np.max(np.abs(before["delta_lofo"] - after_flip["delta_lofo"]))),
        }
        sec1_1[f"v22_flip_n{n_sz}"] = entry

        if n_sz == 400:
            y_cyc = cyclic_shift_within_arm(s.Y_ctx, s.A_ctx, held)
            # Check both roll(+1) and roll(-1) since "one-place cyclic shift" can go either direction
            y_cyc_neg = s.Y_ctx.copy()
            for arm_val in (0, 1):
                idx = np.where(held & (s.A_ctx == arm_val))[0]
                if len(idx) >= 2:
                    y_cyc_neg[idx] = np.roll(s.Y_ctx[idx], -1)
            for tag, y_c in (("roll_plus1", y_cyc), ("roll_minus1", y_cyc_neg)):
                after_c = inspect_v22(replace(s, Y_ctx=y_c))
                sec1_1[f"v22_cyclic_n400_{tag}"] = {
                    "changed_labels": int(np.sum(y_c != s.Y_ctx)),
                    "max_diff_base_m0": float(np.max(np.abs(before["base_m0"][held] - after_c["base_m0"][held]))),
                    "max_diff_base_m1": float(np.max(np.abs(before["base_m1"][held] - after_c["base_m1"][held]))),
                    "max_diff_mu0_ate": float(np.max(np.abs(before["mu0_ate"][held] - after_c["mu0_ate"][held]))),
                    "max_diff_mu1_ate": float(np.max(np.abs(before["mu1_ate"][held] - after_c["mu1_ate"][held]))),
                    "max_diff_t_plug": float(np.max(np.abs(before["t_plug"][held] - after_c["t_plug"][held]))),
                }

    # V1 cyclic shift with pinned original outer fold vector
    s400 = make_binary(400)
    folds_v1 = u1._swap_symmetric_folds(s400.A_ctx, 5, seed=17, Y_bin=s400.Y_ctx)
    held_v1 = folds_v1 == 0
    orig_v1_folds = u1._swap_symmetric_folds

    def inspect_v1(study: FactualStudy) -> dict[str, np.ndarray]:
        model = u1.UnifiedCausalPipeline()
        captured: dict[str, np.ndarray] = {}
        orig_fit_nuis = u1.UnifiedCausalPipeline._fit_nuisances

        def pinned_folds(A: Any, n_folds: int, seed: int, Y_bin: Any = None) -> np.ndarray:
            if len(A) == 400 and n_folds == 5 and seed == 17:
                return folds_v1.copy()
            return orig_v1_folds(A, n_folds, seed, Y_bin=Y_bin)

        def spy_fit_nuis(self_m: Any, *args: Any, **kwargs: Any) -> Any:
            out = orig_fit_nuis(self_m, *args, **kwargs)
            captured["mu0_oof"] = out["mu0_oof"].copy()
            captured["mu1_oof"] = out["mu1_oof"].copy()
            captured["e_oof"] = out["e_oof"].copy()
            return out

        with patch.object(u1, "_swap_symmetric_folds", side_effect=pinned_folds), \
             patch.object(u1.UnifiedCausalPipeline, "_fit_nuisances", autospec=True, side_effect=spy_fit_nuis):
            model.fit_predict(study, seed=0)
        return captured

    v1_before = inspect_v1(s400)
    for tag, shift_dir in (("roll_plus1", 1), ("roll_minus1", -1)):
        y_c = s400.Y_ctx.copy()
        for arm_val in (0, 1):
            idx = np.where(held_v1 & (s400.A_ctx == arm_val))[0]
            if len(idx) >= 2:
                y_c[idx] = np.roll(s400.Y_ctx[idx], shift_dir)
        v1_after = inspect_v1(replace(s400, Y_ctx=y_c))
        sec1_1[f"v1_cyclic_n400_{tag}"] = {
            "changed_labels": int(np.sum(y_c != s400.Y_ctx)),
            "max_diff_mu0_oof": float(np.max(np.abs(v1_before["mu0_oof"][held_v1] - v1_after["mu0_oof"][held_v1]))),
            "max_diff_mu1_oof": float(np.max(np.abs(v1_before["mu1_oof"][held_v1] - v1_after["mu1_oof"][held_v1]))),
            "max_diff_e_oof": float(np.max(np.abs(v1_before["e_oof"][held_v1] - v1_after["e_oof"][held_v1]))),
        }

    report["sec1_1"] = sec1_1

    # ==================================================================
    # §1.2 Incomplete fold outputs, crashes, and silent schema casts
    # ==================================================================
    print("[§1.2] Running incomplete-fold marker, 9-treated crash, schema cast, 1-arm crash...", flush=True)
    sec1_2: dict[str, Any] = {}

    # 1-treated-event-in-120 marker test
    s120 = make_binary(120)
    y1 = s120.Y_ctx.copy()
    y1[s120.A_ctx == 1] = 0.0
    y1[int(np.argmax(s120.A_ctx))] = 1.0
    s_one_ev = replace(s120, Y_ctx=y1)

    orig_empty = np.empty
    marker_results: dict[str, Any] = {}
    for marker in (0.01, 0.99):
        def marked_empty(shape: Any, *args: Any, _m: float = marker, **kwargs: Any) -> np.ndarray:
            z = orig_empty(shape, *args, **kwargs)
            caller = sys._getframe(1)
            if caller.f_code.co_name == "_store" and caller.f_globals is vars(u2):
                z.fill(_m)
            return z

        with patch.object(np, "empty", marked_empty):
            res_m = inspect_v22(s_one_ev)
        treated_base = res_m["base_m1"]
        pred_m = res_m["pred"]
        marker_results[str(marker)] = {
            "unwritten_cells": int(np.sum(treated_base == marker)),
            "treated_base_shape": list(treated_base.shape),
            "mean_pred_mu1": float(np.mean(pred_m.mu1)),
            "ate": float(pred_m.ate),
            "ate_se": float(pred_m.ate_se),
        }
    # Also run unmodified to verify it returns finite values without raising
    unmod_pred = u2.UnifiedCausalPipelineV22(use_neural_text=False).fit_predict(s_one_ev, seed=0)
    sec1_2["one_treated_event_120"] = {
        "markers": marker_results,
        "unmodified_finite": bool(np.all(np.isfinite(unmod_pred.mu1)) and np.isfinite(unmod_pred.ate)),
        "unmodified_mean_mu1": float(np.mean(unmod_pred.mu1)),
        "unmodified_ate": float(unmod_pred.ate),
    }

    # 9-treated-in-120 crash AND detailed diagnosis of WHICH candidate triggers it
    idx120 = np.arange(120)
    s9 = replace(s120, A_ctx=(idx120 < 9).astype("int8"), Y_ctx=(idx120 % 2).astype(float))
    folds_9 = u2._swap_symmetric_folds(s9.A_ctx, 2, 17)
    fold_stats_9 = [
        {
            "fold": int(k),
            "n_tr": int(np.sum(folds_9 != k)),
            "n_tr_treated": int(np.sum((folds_9 != k) & (s9.A_ctx == 1))),
            "n_tr_control": int(np.sum((folds_9 != k) & (s9.A_ctx == 0))),
        }
        for k in np.unique(folds_9)
    ]
    orig_fit_cate = u2.UnifiedCausalPipelineV2._fit_cate_experts
    cate_tr_shapes_9: dict[str, list[int]] = {}

    def spy_cate_9(self_m: Any, *args: Any, **kwargs: Any) -> Any:
        c_oof, c_qf, c_tf = orig_fit_cate(self_m, *args, **kwargs)
        for nm, lst in c_tf.items():
            cate_tr_shapes_9[nm] = [len(arr) for arr in lst]
        return c_oof, c_qf, c_tf

    err_9: str | None = None
    with patch.object(u2.UnifiedCausalPipelineV2, "_fit_cate_experts", autospec=True, side_effect=spy_cate_9):
        try:
            u2.UnifiedCausalPipelineV22(use_neural_text=False).fit_predict(s9, seed=0)
        except Exception as exc:
            err_9 = f"{type(exc).__name__}: {exc}"
    sec1_2["nine_treated_120"] = {
        "n_folds_actual": int(len(np.unique(folds_9))),
        "fold_stats": fold_stats_9,
        "cate_tr_lengths_by_candidate": cate_tr_shapes_9,
        "exception": err_9,
    }

    # Also check 11-treated-in-120 (K=3 -> 7 vs 8 treated in tr!) to verify X-learner has the SAME bug
    s11 = replace(s120, A_ctx=(idx120 < 11).astype("int8"), Y_ctx=(idx120 % 2).astype(float))
    folds_11 = u2._swap_symmetric_folds(s11.A_ctx, 3, 17)
    cate_tr_shapes_11: dict[str, list[int]] = {}

    def spy_cate_11(self_m: Any, *args: Any, **kwargs: Any) -> Any:
        c_oof, c_qf, c_tf = orig_fit_cate(self_m, *args, **kwargs)
        for nm, lst in c_tf.items():
            cate_tr_shapes_11[nm] = [len(arr) for arr in lst]
        return c_oof, c_qf, c_tf

    err_11: str | None = None
    with patch.object(u2.UnifiedCausalPipelineV2, "_fit_cate_experts", autospec=True, side_effect=spy_cate_11):
        try:
            u2.UnifiedCausalPipelineV22(use_neural_text=False).fit_predict(s11, seed=0)
        except Exception as exc:
            err_11 = f"{type(exc).__name__}: {exc}"
    sec1_2["eleven_treated_120_xlearner_check"] = {
        "n_folds_actual": int(len(np.unique(folds_11))),
        "n_tr_treated_per_fold": [int(np.sum((folds_11 != k) & (s11.A_ctx == 1))) for k in np.unique(folds_11)],
        "cate_tr_lengths_by_candidate": cate_tr_shapes_11,
        "exception": err_11,
    }

    # Fractional event_indicator silent cast in B/schema.py
    ev_frac = np.array([0.5, 1.5, 0.2, 0.9, 1.0, 0.0] * 4, dtype=np.float64)
    s_frac = FactualStudy(
        "frac_test", "rmst", "tabular_only",
        np.tile([0, 1], 12).astype("int8"), np.linspace(10.0, 300.0, 24),
        4, np.zeros((24, 2)), np.zeros((4, 2)),
        event_time_ctx=np.linspace(10.0, 300.0, 24),
        event_indicator_ctx=ev_frac,
        rmst_horizon=365.0,
    )
    frac_valid = True
    try:
        s_frac.validate()
    except Exception:
        frac_valid = False
    sec1_2["fractional_event_indicator"] = {
        "input_first_6": ev_frac[:6].tolist(),
        "stored_dtype": str(s_frac.event_indicator_ctx.dtype),
        "stored_first_6": s_frac.event_indicator_ctx[:6].tolist(),
        "validate_passed": frac_valid,
    }

    # 1-arm study passes validate() and crashes in V22 (binary(120) -> eigensolver failure)
    s_one_arm = replace(make_binary(120), A_ctx=np.zeros(120, dtype="int8"))
    one_arm_valid = True
    try:
        s_one_arm.validate()
    except Exception:
        one_arm_valid = False
    one_arm_err: str | None = None
    try:
        u2.UnifiedCausalPipelineV22(use_neural_text=False).fit_predict(s_one_arm, seed=0)
    except Exception as exc:
        one_arm_err = f"{type(exc).__name__}: {exc}"
    sec1_2["one_arm_study"] = {
        "validate_passed": one_arm_valid,
        "exception": one_arm_err,
    }

    report["sec1_2"] = sec1_2

    # ==================================================================
    # §2.1 ATE CI, TMLE boundary, fold covariance, and 20-draw controls
    # ==================================================================
    print("[§2.1] Running 0-events CI, TMLE -8 boundary, fold-variance check, and 20-draw controls...", flush=True)
    sec2_1: dict[str, Any] = {}

    # 0-events-in-200 counterexample
    s200 = make_binary(200)
    s_zero = replace(
        s200,
        A_ctx=np.tile([0, 1], 100).astype("int8"),
        Y_ctx=np.zeros(200, dtype=float),
    )
    p_zero = u2.UnifiedCausalPipelineV22(use_neural_text=False).fit_predict(s_zero, seed=0)
    prob_all_zero = (0.999 ** 100) * (0.995 ** 100)
    sec2_1["zero_events_200"] = {
        "ate": float(p_zero.ate),
        "ate_se": float(p_zero.ate_se),
        "ci_low": float(p_zero.ate_ci_low),
        "ci_high": float(p_zero.ate_ci_high),
        "half_width": float(0.5 * (p_zero.ate_ci_high - p_zero.ate_ci_low)),
        "prob_all_zero_p0_001_p1_005": float(prob_all_zero),
        "max_conditional_coverage_pct": float(100.0 * (1.0 - prob_all_zero)),
    }

    # TMLE -8 boundary hit helper stress test
    A_200 = np.tile([0, 1], 100).astype(float)
    Y_200 = np.zeros(200, dtype=float)
    e_200 = np.full(200, 0.5)
    m0_200 = np.full(200, 0.5)
    m1_200 = np.full(200, 0.99)
    f_200 = np.arange(200) % 5
    tmle_res = u2._honest_ate_and_ci(A_200, Y_200, e_200, m0_200, m1_200, f_200, is_bounded=True)
    psi1_t, mu1_s_t = u2._tmle_arm(Y_200, A_200, m1_200, e_200, is_bounded=True)
    psi0_t, mu0_s_t = u2._tmle_arm(Y_200, 1.0 - A_200, m0_200, 1.0 - e_200, is_bounded=True)
    sec2_1["tmle_minus8_boundary"] = {
        "ate_s": float(tmle_res["ate_s"]),
        "psi0_s": float(psi0_t),
        "psi1_s": float(psi1_t),
        "mean_phi_i": float(np.mean(tmle_res["phi_i"])),
        "arm1_targeting_score_residual": float(np.mean((A_200 / e_200) * (Y_200 - mu1_s_t))),
        "arm0_targeting_score_residual": float(np.mean(((1.0 - A_200) / (1.0 - e_200)) * (Y_200 - mu0_s_t))),
    }

    # Fold-variance covariance identity (exact numerical check)
    K_ex, V_ex, C_ex = 5, 1.0, 0.4
    cov_ex = np.full((K_ex, K_ex), C_ex)
    np.fill_diagonal(cov_ex, V_ex)
    rng_cov = np.random.default_rng(12345)
    draws_cov = rng_cov.multivariate_normal(np.zeros(K_ex), cov_ex, size=200_000)
    v_fold_emp = float(np.mean(np.var(draws_cov, axis=1, ddof=1) / K_ex))
    var_mean_emp = float(np.var(np.mean(draws_cov, axis=1)))
    sec2_1["fold_variance_covariance_identity"] = {
        "K": K_ex, "V": V_ex, "C": C_ex,
        "exact_E_vfold": (V_ex - C_ex) / K_ex,
        "mc_E_vfold": v_fold_emp,
        "exact_var_mean": (V_ex + (K_ex - 1) * C_ex) / K_ex,
        "mc_var_mean": var_mean_emp,
    }

    # Independent 20-draw negative controls
    if not skip_20_draws:
        t_nc0 = time.perf_counter()
        neg_ctrl: dict[str, Any] = {}
        for design in ("randomized", "main", "interaction"):
            rows_d = []
            prop_rmses = []
            ates_d = []
            for i in range(20):
                r = np.random.default_rng(20261219 + i)
                x = r.normal(size=(500, 12))
                q = r.normal(size=(200, 12))
                S = np.prod(np.sign(x[:, :3]), axis=1)
                Sq = np.prod(np.sign(q[:, :3]), axis=1)
                if design == "main":
                    S = np.sign(x[:, 0])
                    Sq = np.sign(q[:, 0])
                e = 0.5 + (0.0 if design == "randomized" else 0.25) * S
                eq = 0.5 + (0.0 if design == "randomized" else 0.25) * Sq
                a = (r.random(500) < e).astype("int8")
                y = S + r.normal(size=500)
                crude = float(np.mean(y[a == 1]) - np.mean(y[a == 0]))
                # Stratified by known S in {-1, +1}
                strat_parts = []
                for sval in (-1.0, 1.0):
                    m = S == sval
                    strat_parts.append(
                        float(np.mean(m)) * (float(np.mean(y[m & (a == 1)])) - float(np.mean(y[m & (a == 0)])))
                    )
                strat = float(sum(strat_parts))
                st_nc = FactualStudy("audit", "continuous", "tabular_only", a, y, 200, x, q)
                p_nc = u2.UnifiedCausalPipelineV22(use_neural_text=False).fit_predict(st_nc, seed=0)
                ates_d.append(float(p_nc.ate))
                prop_rmses.append(float(np.sqrt(np.mean((p_nc.propensity_q - eq) ** 2))))
                rows_d.append([
                    crude, strat, float(p_nc.ate), float(p_nc.ate_se),
                    float(p_nc.ate_ci_low <= 0.0 <= p_nc.ate_ci_high),
                    float(p_nc.extra["gamma_star"] > 0.0),
                    float(p_nc.extra["ess_ate"]),
                ])
            arr_d = np.asarray(rows_d, dtype=float)
            neg_ctrl[design] = {
                "mean_crude_diff": float(np.mean(arr_d[:, 0])),
                "mean_strat_diff": float(np.mean(arr_d[:, 1])),
                "mean_v22_ate": float(np.mean(arr_d[:, 2])),
                "mean_reported_se": float(np.mean(arr_d[:, 3])),
                "zero_in_ci_count": int(np.sum(arr_d[:, 4])),
                "gate_open_count": int(np.sum(arr_d[:, 5])),
                "mean_reported_ess": float(np.mean(arr_d[:, 6])),
                "min_v22_ate": float(np.min(ates_d)),
                "max_v22_ate": float(np.max(ates_d)),
                "mean_query_prop_rmse": float(np.mean(prop_rmses)),
                "true_overlap_ess": 500.0 if design == "randomized" else 4.0 * 500.0 / (1.0 / (0.75 * 0.25)),
            }
        neg_ctrl["runtime_sec"] = round(time.perf_counter() - t_nc0, 2)
        sec2_1["independent_20draw_controls"] = neg_ctrl

    report["sec2_1"] = sec2_1

    # ==================================================================
    # §2.2 RMST heavy-censoring clip bias & within-bin continuous midpoint bias
    # ==================================================================
    print("[§2.2] Running RMST heavy-censoring & within-bin bias checks...", flush=True)
    edges_20 = np.linspace(0.0, 1.0, 21)
    # Case A: Censor at 0.025 (bin 1) w.p. 0.9, else 1.0; event at 0.075 (bin 2) w.p. 0.2, else >1.0
    h_a = np.zeros((3, 20), dtype=float)
    h_a[:, 1] = 0.2
    lc_a = np.zeros((3, 20), dtype=float)
    lc_a[:, 0] = 0.9
    t_a = np.array([0.025, 0.075, 1.0], dtype=float)
    ev_a = np.array([0, 1, 0], dtype=np.int8)
    probs_a = np.array([0.90, 0.02, 0.08], dtype=float)
    mu_a, yrr_a = u2.compute_discrete_rmst_pseudo_outcome(
        t_a, ev_a, edges_20, h_a, lc_a, eta_g=0.05, use_continuous_l=True
    )
    yrr_a_clip = np.clip(yrr_a, -3.0, 4.0)

    # Case B: Event at 0.051 (bin 2) w.p. 0.5 else >1; censor at 0.025 (bin 1) w.p. 0.5; fitted censor hazard 0
    h_b = np.zeros((3, 20), dtype=float)
    h_b[:, 1] = 0.5
    lc_b = np.zeros((3, 20), dtype=float)
    t_b = np.array([0.025, 0.051, 1.0], dtype=float)
    ev_b = np.array([0, 1, 0], dtype=np.int8)
    probs_b = np.array([0.50, 0.25, 0.25], dtype=float)
    mu_b, yrr_b = u2.compute_discrete_rmst_pseudo_outcome(
        t_b, ev_b, edges_20, h_b, lc_b, eta_g=0.05, use_continuous_l=True
    )
    report["sec2_2"] = {
        "heavy_censoring_clip": {
            "pseudo_outcomes": yrr_a.tolist(),
            "probs": probs_a.tolist(),
            "true_rmst": float(0.2 * 0.075 + 0.8 * 1.0),
            "unclipped_mean": float(probs_a @ yrr_a),
            "clipped_minus3_4_mean": float(probs_a @ yrr_a_clip),
        },
        "within_bin_midpoint_bias": {
            "pseudo_outcomes": yrr_b.tolist(),
            "probs": probs_b.tolist(),
            "true_rmst": float(0.5 * 0.051 + 0.5 * 1.0),
            "conditional_midpoint": float(mu_b[0]),
            "production_helper_mean": float(probs_b @ yrr_b),
        },
    }

    # ==================================================================
    # §2.3 Heterogeneity gate threshold, asymmetric skew, & Tier 2C weights
    # ==================================================================
    print("[§2.3] Checking gate thresholds, asymmetric skew, and V22 T-learner weights on 2C nulls...", flush=True)
    m_floor_10 = math.sqrt(10.0)
    thr_v2 = math.sqrt(1.0 + 2.0 * math.log(1.0 + m_floor_10))
    thr_v21 = math.sqrt(1.0 + 0.5 * math.log(1.0 + m_floor_10))
    r_skew = np.array([-1.0, 9.0])
    p_skew = np.array([0.9, 0.1])
    skew_mean = float(p_skew @ r_skew)
    skew_clip3 = float(p_skew @ np.clip(r_skew, -3.0, 3.0))

    # Run V22 on the two Tier 2C continuous nulls to verify Astra's exact reported weights 0.335 & 0.570
    from benchmarks.swarm_bench_v1.tier2c_locked import build_tier2c_study, get_tier2c_specs

    t2c_specs_map = {sp.study_id: sp for sp in get_tier2c_specs()}
    t2c_null_weights: dict[str, Any] = {}
    for sid in ("t2c_null_cont_skew_exp", "t2c_null_cont_t3_outliers"):
        st_n, _ = build_tier2c_study(t2c_specs_map[sid])
        pr_n = u2.UnifiedCausalPipelineV22(use_neural_text=False).fit_predict(st_n, seed=0)
        t2c_null_weights[sid] = {
            "t_plug_stack_weight": pr_n.extra["cate_weights"].get("t_plug_stack"),
            "gamma_eb": float(pr_n.extra["gamma_eb"]),
            "gamma_star": float(pr_n.extra["gamma_star"]),
            "ate": float(pr_n.ate),
            "pred_cate_sd": float(np.std(pr_n.cate)),
        }

    report["sec2_3"] = {
        "delta_lofo_flip_n400_max_diff": sec1_1["v22_flip_n400"]["max_diff_delta_lofo"],
        "gate_threshold_10_cands_v2": thr_v2,
        "gate_threshold_10_cands_v21": thr_v21,
        "asymmetric_skew_mean": skew_mean,
        "asymmetric_skew_clipped_at_3": skew_clip3,
        "t2c_continuous_nulls_v22_t_weights": t2c_null_weights,
    }

    # ==================================================================
    # §2.4 Marginal coherence counterexample
    # ==================================================================
    print("[§2.4] Running marginal coherence counterexample...", flush=True)
    b5 = np.full(5, 0.5)
    tau5 = np.array([1.4, -0.1, -0.1, -0.1, -0.1], dtype=float)
    A5 = np.array([0, 1, 0, 1, 0], dtype=float)
    Y5 = np.array([0, 1, 0, 1, 0], dtype=float)
    e5 = np.full(5, 0.5)
    sec2_4: dict[str, Any] = {"input_mean_tau": float(np.mean(tau5))}
    for ot in ("binary", "rmst"):
        m0_r, m1_r, t_r = u2._calibrate_and_reconstruct_arms(
            b5, b5, tau5, tau5, A5, Y5, e5, 0.4, 0.6, outcome_type=ot
        )
        sec2_4[ot] = {
            "mean_mu0": float(np.mean(m0_r)),
            "mean_mu1": float(np.mean(m1_r)),
            "mean_cate": float(np.mean(t_r)),
            "max_pointwise_coherence_err": float(np.max(np.abs((m1_r - m0_r) - t_r))),
        }
    report["sec2_4"] = sec2_4

    # ==================================================================
    # §2.5 FWL n=60, p0=28, p1=3 correlated-block LOO exception
    # ==================================================================
    print("[§2.5] Running FWL correlated-block LOO exception check...", flush=True)
    rng_fwl = np.random.default_rng(0)
    X_fwl = rng_fwl.normal(size=(60, 28))
    Z_fwl = X_fwl[:, :3] + rng_fwl.normal(size=(60, 3))
    y_fwl = 2.0 * X_fwl[:, 0] + 2.0 * Z_fwl[:, 1] + rng_fwl.normal(size=60)
    bf_fwl = u2._BlockBundle(
        blocks={"manual": X_fwl, "text_svd": Z_fwl},
        feature_names={"manual": [f"x{j}" for j in range(28)], "text_svd": [f"z{j}" for j in range(3)]},
        block_order=("manual", "text_svd"),
    )
    fwl_mod = u2._fit_block_fwl_ridge(bf_fwl, y_fwl, allow_null_primary=True)
    lam0, lam1 = float(fwl_mod.lambdas[0]), float(fwl_mod.lambdas[1])

    def two_stage_ridge_predict(
        X_tr: np.ndarray, Z_tr: np.ndarray, y_tr: np.ndarray,
        X_te: np.ndarray, Z_te: np.ndarray, l0: float, l1: float,
    ) -> np.ndarray:
        ym = float(np.mean(y_tr))
        xm, zm = np.mean(X_tr, axis=0), np.mean(Z_tr, axis=0)
        Xc, Zc, yc = X_tr - xm, Z_tr - zm, y_tr - ym
        b0 = np.linalg.solve(Xc.T @ Xc + l0 * np.eye(Xc.shape[1]), Xc.T @ yc)
        r0 = yc - Xc @ b0
        b1 = np.linalg.solve(Zc.T @ Zc + l1 * np.eye(Zc.shape[1]), Zc.T @ r0)
        return ym + (X_te - xm) @ b0 + (Z_te - zm) @ b1

    full_refit_pred = two_stage_ridge_predict(X_fwl, Z_fwl, y_fwl, X_fwl, Z_fwl, lam0, lam1)
    full_fit_max_diff = float(np.max(np.abs(fwl_mod.predict(bf_fwl) - full_refit_pred)))
    loo_errs = []
    for i in range(60):
        tr = np.arange(60) != i
        p_i = two_stage_ridge_predict(
            X_fwl[tr], Z_fwl[tr], y_fwl[tr], X_fwl[i : i + 1], Z_fwl[i : i + 1], lam0, lam1
        )[0]
        loo_errs.append((y_fwl[i] - p_i) ** 2)
    report["sec2_5"] = {
        "primary_fwl": bool(fwl_mod.primary_fwl),
        "selected_lam0": lam0,
        "selected_lam1": lam1,
        "reported_loo_mse": float(fwl_mod.loo_mse),
        "brute_force_loo_mse": float(np.mean(loo_errs)),
        "full_fit_max_diff": full_fit_max_diff,
    }

    # ==================================================================
    # §3 & §4.4 & §5.2 Saved JSON recomputation & hash verification
    # ==================================================================
    print("[§3 & §4.4 & §5.2] Recomputing saved JSON tables, shares, win/tie/loss, and hashes...", flush=True)

    def load_json(name: str) -> dict[str, Any]:
        return json.loads((docs_dir / name).read_text(encoding="utf-8"))

    j_t2 = load_json("results_tier2_locked.json")
    j_t2b = load_json("results_tier2b_locked.json")
    j_t2c = load_json("results_tier2c_locked.json")
    j_t3_orig = load_json("results_tier3_external_oci.json")
    j_t3_v2 = load_json("results_tier3_external_oci_v2.json")
    j_t3_v22 = load_json("results_tier3_external_oci_v21_v22.json")
    j_n20k = load_json("results_n20k_stress_test.json")

    def get_rows(j: dict[str, Any], method: str) -> list[dict[str, Any]]:
        if "results" in j and isinstance(j["results"], dict) and method in j["results"]:
            return list(j["results"][method]["per_study"])
        if "per_method" in j and method in j["per_method"]:
            return list(j["per_method"][method]["per_study"])
        if "per_study" in j:
            return [r for r in j["per_study"] if r["method"] == method]
        raise KeyError(f"Method {method!r} not found in keys {list(j.keys())}")

    def summarize_astra_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n_s = len(rows)
        hits = int(sum(1 for r in rows if r["ate_ci_covered_pop"] > 0.5))
        pehe_rms = float(np.sqrt(np.mean([r["pehe_norm"] ** 2 for r in rows])))
        non_null = [r for r in rows if not r["null_cate"]]
        nulls = [r for r in rows if r["null_cate"]]
        sse_sum = float(sum(r["het_sse_norm"] for r in non_null))
        sst_sum = float(sum(r["het_sst_norm"] for r in non_null))
        pooled_skill = float(1.0 - sse_sum / sst_sum) if sst_sum > 1e-12 else float("nan")
        macro_skill = float(np.mean([r["het_skill"] for r in non_null])) if non_null else float("nan")
        mean_r2 = float(np.mean([r["cate_r2"] for r in non_null])) if non_null else float("nan")
        null_sd = float(np.sqrt(np.mean([r["null_false_het_sd_norm"] ** 2 for r in nulls]))) if nulls else float("nan")
        flat_cnt = int(sum(1 for r in non_null if r["collapsed"]))
        # Release gate diagnostics
        ate_errs_n = np.array([r["ate_bias_pop"] / r["outcome_scale"] for r in rows], dtype=float)
        eif_ses_n = np.array([r["ate_eif_se"] / r["outcome_scale"] for r in rows], dtype=float)
        rep_ses_n = np.array([r["ate_se_reported"] / r["outcome_scale"] for r in rows], dtype=float)
        ate_rmse_n = float(np.sqrt(np.mean(ate_errs_n ** 2)))
        eif_rms_n = float(np.sqrt(np.mean(eif_ses_n ** 2)))
        rmse_over_eif = float(ate_rmse_n / eif_rms_n)
        emp_sd = float(np.std(ate_errs_n, ddof=1)) if n_s >= 2 else float("nan")
        se_cal = float(np.mean(rep_ses_n) / emp_sd) if emp_sd > 1e-12 else float("nan")
        bin_rows = [r for r in rows if r["outcome_type"] == "binary"]
        bin_arm_ece = float(np.mean([r["arm_ece_mean_norm"] for r in bin_rows])) if bin_rows else float("nan")
        bin_arm_bias = float(np.mean([r["arm_abs_bias_mean_norm"] for r in bin_rows])) if bin_rows else float("nan")
        return {
            "n": n_s,
            "hits": f"{hits}/{n_s}",
            "hits_pct": round(100.0 * hits / n_s, 1),
            "pehe": round(pehe_rms, 4),
            "pooled_skill": round(pooled_skill, 4),
            "macro_skill": round(macro_skill, 4),
            "mean_r2": round(mean_r2, 4),
            "null_sd": round(null_sd, 4) if math.isfinite(null_sd) else None,
            "flat": f"{flat_cnt}/{len(non_null)}",
            "rmse_over_eif": round(rmse_over_eif, 3),
            "se_cal": round(se_cal, 4),
            "bin_arm_ece": round(bin_arm_ece, 4),
            "bin_arm_abs_bias": round(bin_arm_bias, 4),
        }

    r_t2_v1 = get_rows(j_t2, "unified_causal_pipeline")
    r_t2_semi = get_rows(j_t2, "semiparam_block_fwl_tmle")
    r_t2_nl = get_rows(j_t2, "nonlinear_adaptive_causal")
    r_t2b_v2 = get_rows(j_t2b, "unified_causal_pipeline_v2")
    r_t2b_v2lex = get_rows(j_t2b, "unified_causal_pipeline_v2_lexical")
    r_t2b_v1 = get_rows(j_t2b, "unified_causal_pipeline")
    r_t2c_v1 = get_rows(j_t2c, "unified_causal_pipeline")
    r_t2c_v2 = get_rows(j_t2c, "unified_causal_pipeline_v2")
    r_t2c_v21 = get_rows(j_t2c, "unified_causal_pipeline_v2_1")
    r_t2c_v22 = get_rows(j_t2c, "unified_causal_pipeline_v2_2")
    r_t3_v1_16 = get_rows(j_t3_orig, "unified_causal_pipeline")
    r_t3_semi_16 = get_rows(j_t3_orig, "semiparam_block_fwl_tmle")
    r_t3_nl_16 = get_rows(j_t3_orig, "nonlinear_adaptive_causal")
    r_t3_v2 = get_rows(j_t3_v2, "unified_causal_pipeline_v2")
    r_t3_v2lex = get_rows(j_t3_v2, "unified_causal_pipeline_v2_lexical")
    r_t3_v21 = get_rows(j_t3_v22, "unified_causal_pipeline_v2_1")
    r_t3_v22 = get_rows(j_t3_v22, "unified_causal_pipeline_v2_2")

    # ATE/SE/CI invariance across V2, V21, V22 on 16 Tier 2C and 22 Tier 3
    def max_ate_diff(ra: list[dict[str, Any]], rb: list[dict[str, Any]]) -> dict[str, float]:
        ma = {r["study_id"]: r for r in ra}
        mb = {r["study_id"]: r for r in rb}
        ids = sorted(set(ma) & set(mb))
        return {
            "n_matched": len(ids),
            "max_ate": max(abs(ma[i]["ate_pred"] - mb[i]["ate_pred"]) for i in ids),
            "max_se": max(abs(ma[i]["ate_se_reported"] - mb[i]["ate_se_reported"]) for i in ids),
            "max_width": max(abs(ma[i]["ate_ci_width"] - mb[i]["ate_ci_width"]) for i in ids),
        }

    # Tier 2B collider z-values (§2.1)
    t2b_col = {r["study_id"]: r for r in r_t2b_v2}["t2b_collider_het_bin"]
    sec2_1["ate_invariance_v2_v21_v22"] = {
        "t2c_v2_vs_v21": max_ate_diff(r_t2c_v2, r_t2c_v21),
        "t2c_v2_vs_v22": max_ate_diff(r_t2c_v2, r_t2c_v22),
        "t3_v2_vs_v21": max_ate_diff(r_t3_v2, r_t3_v21),
        "t3_v2_vs_v22": max_ate_diff(r_t3_v2, r_t3_v22),
    }
    sec2_1["tier2b_collider_het_z_comparison"] = {
        "z_oracle_eif": abs(t2b_col["ate_bias_pop"]) / t2b_col["ate_eif_se"],
        "z_reported_se": abs(t2b_col["ate_bias_pop"]) / t2b_col["ate_se_reported"],
    }

    # Tier 2C denominator shares and dropping top-2 contributors
    t2c_nn = [r for r in r_t2c_v22 if not r["null_cate"]]
    tot_sst_2c = sum(r["het_sst_norm"] for r in t2c_nn)
    shares_2c = {
        ot: 100.0 * sum(r["het_sst_norm"] for r in t2c_nn if r["outcome_type"] == ot) / tot_sst_2c
        for ot in ("continuous", "binary", "rmst")
    }
    t2c_sorted_sst = sorted(t2c_nn, key=lambda r: r["het_sst_norm"], reverse=True)
    top2_ids_2c = [r["study_id"] for r in t2c_sorted_sst[:2]]
    rem_2c = [r for r in t2c_nn if r["study_id"] not in top2_ids_2c]
    v22_skill_drop2_2c = 1.0 - sum(r["het_sse_norm"] for r in rem_2c) / sum(r["het_sst_norm"] for r in rem_2c)

    # Tier 3 dropping top-2 contributors (V22 vs V21 gap)
    t3_nn_22 = [r for r in r_t3_v22 if not r["null_cate"]]
    t3_nn_21 = {r["study_id"]: r for r in r_t3_v21 if not r["null_cate"]}
    t3_sorted_sst = sorted(t3_nn_22, key=lambda r: r["het_sst_norm"], reverse=True)
    top2_ids_t3 = [r["study_id"] for r in t3_sorted_sst[:2]]
    rem_t3_22 = [r for r in t3_nn_22 if r["study_id"] not in top2_ids_t3]
    rem_t3_21 = [t3_nn_21[r["study_id"]] for r in rem_t3_22]
    t3_gap_all = (
        (1.0 - sum(r["het_sse_norm"] for r in t3_nn_22) / sum(r["het_sst_norm"] for r in t3_nn_22))
        - (1.0 - sum(t3_nn_21[r["study_id"]]["het_sse_norm"] for r in t3_nn_22) / sum(r["het_sst_norm"] for r in t3_nn_22))
    )
    t3_gap_drop2 = (
        (1.0 - sum(r["het_sse_norm"] for r in rem_t3_22) / sum(r["het_sst_norm"] for r in rem_t3_22))
        - (1.0 - sum(r["het_sse_norm"] for r in rem_t3_21) / sum(r["het_sst_norm"] for r in rem_t3_21))
    )

    # Win/tie/loss counts: V22 vs V21 (tol=1e-10) and V22 vs own flat estimated ATE
    def wtl_vs_v21(r22: list[dict[str, Any]], r21: list[dict[str, Any]], tol: float = 1e-10) -> dict[str, int]:
        m21 = {r["study_id"]: r for r in r21}
        win = tie = loss = 0
        for r in r22:
            d = r["pehe"] - m21[r["study_id"]]["pehe"]
            if d < -tol:
                win += 1
            elif d > tol:
                loss += 1
            else:
                tie += 1
        return {"improved": win, "tied": tie, "worsened": loss}

    def wtl_vs_own_flat(r22: list[dict[str, Any]], tol: float = 1e-10) -> dict[str, int]:
        win = tie = loss = 0
        for r in r22:
            flat_mse = (r["true_cate_sd"] ** 2) + (r["ate_bias_query"] ** 2)
            v22_mse = r["pehe"] ** 2
            d = v22_mse - flat_mse
            if d < -tol:
                win += 1
            elif d > tol:
                loss += 1
            else:
                tie += 1
        return {"improved": win, "tied": tie, "worsened": loss}

    # Matched nonsurvival comparisons
    def subset_by_ids(rows: list[dict[str, Any]], ids: set[str]) -> list[dict[str, Any]]:
        return [r for r in rows if r["study_id"] in ids]

    ids_2b_ns = {r["study_id"] for r in r_t2b_v1}
    ids_t3_ns = {r["study_id"] for r in r_t3_v1_16}
    ids_2c_ns = {r["study_id"] for r in r_t2c_v1}

    # Hidden failures table (5 studies + t2c_het_multimodal_zxh_bin)
    t2c_map = {r["study_id"]: r for r in r_t2c_v22}
    t3_map = {r["study_id"]: r for r in r_t3_v22}
    hidden_failures: dict[str, Any] = {}
    for sid, src in (
        ("t2c_null_cont_skew_exp", t2c_map),
        ("t2c_null_cont_t3_outliers", t2c_map),
        ("t2c_null_notes_only_bin", t2c_map),
        ("t2c_het_multimodal_zxh_bin", t2c_map),
        ("oci_cont_null", t3_map),
        ("oci_rmst_null_cov_730", t3_map),
    ):
        r = src[sid]
        half = 0.5 * r["ate_ci_width"]
        hidden_failures[sid] = {
            "true_ate": r["ate_true_pop"],
            "v22_ate": r["ate_pred"],
            "ci_low": r["ate_pred"] - half,
            "ci_high": r["ate_pred"] + half,
            "pred_cate_sd": r["pred_cate_sd"],
            "z_reported": abs(r["ate_bias_pop"]) / r["ate_se_reported"],
        }

    # §4.4 Neural comparison numbers
    aml_v1 = {r["study_id"]: r for r in r_t3_v1_16}["oci_val_long_aml02_null"]
    aml_v2_lex = {r["study_id"]: r for r in r_t3_v2lex}["oci_val_long_aml02_null"]
    aml_v2_gpu = {r["study_id"]: r for r in r_t3_v2}["oci_val_long_aml02_null"]

    def neural_arm_rmse_counts(r_gpu: list[dict[str, Any]], r_lex: list[dict[str, Any]]) -> dict[str, int]:
        ml = {r["study_id"]: r for r in r_lex}
        imp = wor = eq = 0
        for r in r_gpu:
            d = r["arm_rmse"] - ml[r["study_id"]]["arm_rmse"]
            if abs(d) <= 1e-12:
                eq += 1
            elif d < 0:
                imp += 1
            else:
                wor += 1
        return {"improved": imp, "worsened": wor, "unchanged": eq}

    # §5.2 Hash and ledger audit trail verification
    manifest_checks: dict[str, bool] = {}
    for tier_nm, man_file, py_file, key_nm in (
        ("tier2", "tier2_manifest.json", "tier2_locked.py", "tier2_locked_sha256"),
        ("tier2b", "tier2b_manifest.json", "tier2b_locked.py", "tier2b_locked_sha256"),
        ("tier2c", "tier2c_manifest.json", "tier2c_locked.py", "tier2c_locked_sha256"),
    ):
        man = json.loads((base_root / "benchmarks" / "swarm_bench_v1" / man_file).read_text(encoding="utf-8"))
        sha = hashlib.sha256((base_root / "benchmarks" / "swarm_bench_v1" / py_file).read_bytes()).hexdigest()
        manifest_checks[tier_nm] = sha == man[key_nm]

    def check_combined_digests(j: dict[str, Any]) -> bool:
        blocks = j.get("results") or j.get("per_method")
        if isinstance(blocks, dict):
            for entry in blocks.values():
                h = hashlib.sha256()
                for row in entry["per_study"]:
                    h.update(f"{row['study_id']}:{row['prediction_digest']}\n".encode())
                if h.hexdigest() != entry["combined_predictions_sha256"]:
                    return False
            return True
        return False

    def load_ledger(fname: str) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in (docs_dir / fname).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    t2_ledger = load_ledger("tier2_eval_ledger.jsonl")
    t2b_ledger = load_ledger("tier2b_eval_ledger.jsonl")
    t2c_ledger = load_ledger("tier2c_eval_ledger.jsonl")

    def ledger_matches_json(ledger: list[dict[str, Any]], j: dict[str, Any]) -> bool:
        res_map = j["results"]
        return all(
            e["method"] in res_map
            and e["combined_predictions_sha256"] == res_map[e["method"]]["combined_predictions_sha256"]
            for e in ledger
        )

    t3_cohorts_v2 = j_t3_v2["cohorts"]
    t3_cohorts_v22 = j_t3_v22["cohorts"]
    t3_orig_digests = {c["input_digest"] for c in j_t3_orig["cohorts"]}
    t3_v2_digests = {c["input_digest"] for c in t3_cohorts_v2}
    t2_static_null = all(v.get("static_audit") is None and v.get("invariance_probes") is None for v in j_t2["results"].values())

    report["sec3_and_4_4_and_5_2"] = {
        "main_table": {
            "2_V1": summarize_astra_row(r_t2_v1),
            "2B_V2": summarize_astra_row(r_t2b_v2),
            "2C_V2": summarize_astra_row(r_t2c_v2),
            "2C_V21": summarize_astra_row(r_t2c_v21),
            "2C_V22": summarize_astra_row(r_t2c_v22),
            "3_all_V2": summarize_astra_row(r_t3_v2),
            "3_all_V21": summarize_astra_row(r_t3_v21),
            "3_all_V22": summarize_astra_row(r_t3_v22),
        },
        "predecessors": {
            "2_semiparam": summarize_astra_row(r_t2_semi),
            "2_nonlinear": summarize_astra_row(r_t2_nl),
            "3_16_V1": summarize_astra_row(r_t3_v1_16),
            "3_16_semiparam": summarize_astra_row(r_t3_semi_16),
            "3_16_nonlinear": summarize_astra_row(r_t3_nl_16),
        },
        "matched_nonsurvival": {
            "2B_19_V1": summarize_astra_row(r_t2b_v1),
            "2B_19_V2": summarize_astra_row(subset_by_ids(r_t2b_v2, ids_2b_ns)),
            "3_16_V1": summarize_astra_row(r_t3_v1_16),
            "3_16_V2": summarize_astra_row(subset_by_ids(r_t3_v2, ids_t3_ns)),
            "3_16_V21": summarize_astra_row(subset_by_ids(r_t3_v21, ids_t3_ns)),
            "3_16_V22": summarize_astra_row(subset_by_ids(r_t3_v22, ids_t3_ns)),
            "2C_12_V1": summarize_astra_row(r_t2c_v1),
            "2C_12_V22": summarize_astra_row(subset_by_ids(r_t2c_v22, ids_2c_ns)),
        },
        "v22_wtl_vs_v21": {
            "tier2c": wtl_vs_v21(r_t2c_v22, r_t2c_v21),
            "tier3": wtl_vs_v21(r_t3_v22, r_t3_v21),
        },
        "v22_wtl_vs_own_flat": {
            "tier2c": wtl_vs_own_flat(r_t2c_v22),
            "tier3": wtl_vs_own_flat(r_t3_v22),
            "tier3_neg_r2_count": int(sum(1 for r in t3_nn_22 if r["cate_r2"] < 0.0)),
            "tier3_non_null_count": len(t3_nn_22),
        },
        "t2c_denominator_shares_pct": {k: round(v, 2) for k, v in shares_2c.items()},
        "t2c_top2_ids": top2_ids_2c,
        "t2c_v22_skill_drop_top2": round(v22_skill_drop2_2c, 4),
        "t3_top2_ids": top2_ids_t3,
        "t3_v22_minus_v21_all": round(t3_gap_all, 4),
        "t3_v22_minus_v21_drop_top2": round(t3_gap_drop2, 4),
        "hidden_failures": hidden_failures,
        "neural_comparison_4_4": {
            "aml02_v1_ex_brier": round(aml_v1["arm_excess_brier_mean"], 4),
            "aml02_v2_lex_ex_brier": round(aml_v2_lex["arm_excess_brier_mean"], 4),
            "aml02_v2_gpu_ex_brier": round(aml_v2_gpu["arm_excess_brier_mean"], 4),
            "aml02_v2_gpu_ate": round(aml_v2_gpu["ate_pred"], 4),
            "aml02_v2_gpu_ci_low": round(aml_v2_gpu["ate_pred"] - 0.5 * aml_v2_gpu["ate_ci_width"], 4),
            "tier2b_arm_rmse_gpu_vs_lex": neural_arm_rmse_counts(r_t2b_v2, r_t2b_v2lex),
            "tier3_arm_rmse_gpu_vs_lex": neural_arm_rmse_counts(r_t3_v2, r_t3_v2lex),
        },
        "audit_trail_5_2": {
            "manifest_hashes_match": manifest_checks,
            "combined_digests_match": {
                "tier2": check_combined_digests(j_t2),
                "tier2b": check_combined_digests(j_t2b),
                "tier2c": check_combined_digests(j_t2c),
                "tier3_orig": check_combined_digests(j_t3_orig),
                "tier3_v2": check_combined_digests(j_t3_v2),
                "tier3_v21_v22": check_combined_digests(j_t3_v22),
            },
            "t2c_json_code_dirty": j_t2c.get("code_dirty"),
            "t2_ledger_git_dirty_flags": [e.get("git_dirty") for e in t2_ledger],
            "t2b_ledger_git_dirty_flags": [e.get("git_dirty") for e in t2b_ledger],
            "t2c_ledger_git_dirty_flags": [e.get("git_dirty") for e in t2c_ledger],
            "ledgers_match_combined_digests": {
                "tier2": ledger_matches_json(t2_ledger, j_t2),
                "tier2b": ledger_matches_json(t2b_ledger, j_t2b),
                "tier2c": ledger_matches_json(t2c_ledger, j_t2c),
            },
            "tier3_v2_and_v21_v22_cohorts_identical": t3_cohorts_v2 == t3_cohorts_v22,
            "tier3_orig_digest_overlap_count": len(t3_orig_digests & t3_v2_digests),
            "t2_static_and_invariance_null": t2_static_null,
        },
    }

    # ==================================================================
    # §4.1 & §4.3 Tier 2B threshold drift & Tier 2C MAR visible-chart gap
    # ==================================================================
    print("[§4.1 & §4.3] Verifying Tier 2B threshold-per-call drift & Tier 2C MAR ID gap...", flush=True)
    import benchmarks.swarm_bench_v1.tier2b_locked as t2b_mod
    import benchmarks.swarm_bench_v1.tier2c_locked as t2c_mod

    spec_2b_par_cont = {s.study_id: s for s in t2b_mod.get_tier2b_specs()}["t2b_paraphrase_notes_cont"]
    rng_ref_2b = np.random.default_rng([31002, spec_2b_par_cont.seed])
    rng_ctx_2b = np.random.default_rng([31003, spec_2b_par_cont.seed, spec_2b_par_cont.n_ctx])
    rng_q_2b = np.random.default_rng([31004, spec_2b_par_cont.seed])
    _, obs_ref_2b = t2b_mod._simulate_narrative_ehr_cohort(t2b_mod.N_REF_LONG, rng_ref_2b, render_notes=False)
    _, obs_ctx_2b = t2b_mod._simulate_narrative_ehr_cohort(spec_2b_par_cont.n_ctx, rng_ctx_2b, render_notes=True)
    _, obs_q_2b = t2b_mod._simulate_narrative_ehr_cohort(spec_2b_par_cont.n_q, rng_q_2b, render_notes=True)

    # Tier 2C MAR visible-chart identification gap (512 antithetic draws per query row)
    def mar_identification_gap(
        mspec: dict[str, Any],
        X_obs_exposed: np.ndarray,
        eval_full_fn: Any,
        seed_vis: int,
        *,
        n_mc: int = 512,
        extra_obs_mat: np.ndarray | None = None,
    ) -> dict[str, float]:
        X_obs_can = X_obs_exposed[:, mspec["inv_perm"]]
        n_rows, p_cols = X_obs_can.shape
        half = n_mc // 2
        m_tot = 2 * half
        samples = np.broadcast_to(X_obs_can[None, :, :], (m_tot, n_rows, p_cols)).copy()
        for b_idx, (b, S) in enumerate(zip(mspec["blocks"], mspec["cov_blocks"])):
            b_arr = np.asarray(b, dtype=np.int64)
            Xb = X_obs_can[:, b_arr]
            obs_mask = np.isfinite(Xb)
            cache: dict[tuple[bool, ...], tuple[list[int], list[int], np.ndarray, np.ndarray]] = {}
            for i in range(n_rows):
                pat = tuple(bool(v) for v in obs_mask[i])
                if all(pat):
                    continue
                if pat not in cache:
                    o_loc = [j for j, ok in enumerate(pat) if ok]
                    m_loc = [j for j, ok in enumerate(pat) if not ok]
                    S_oo = S[np.ix_(o_loc, o_loc)]
                    S_mo = S[np.ix_(m_loc, o_loc)]
                    S_mm = S[np.ix_(m_loc, m_loc)]
                    W = S_mo @ np.linalg.inv(S_oo)
                    S_cond = 0.5 * ((S_mm - W @ S_mo.T) + (S_mm - W @ S_mo.T).T)
                    S_cond[np.diag_indices_from(S_cond)] += 1e-8
                    cache[pat] = (o_loc, m_loc, W, np.linalg.cholesky(S_cond))
                o_loc, m_loc, W, L_cond = cache[pat]
                mu_cond = Xb[i, o_loc] @ W.T
                z_half = np.random.default_rng([seed_vis, b_idx, i]).standard_normal((half, len(m_loc)))
                z_anti = np.concatenate([z_half, -z_half], axis=0)
                draws = mu_cond[None, :] + z_anti @ L_cond.T
                for idx_m, loc_m in enumerate(m_loc):
                    samples[:, i, b_arr[loc_m]] = draws[:, idx_m]
        flat_x = samples.reshape(m_tot * n_rows, p_cols)
        flat_in = np.hstack([np.tile(extra_obs_mat, (m_tot, 1)), flat_x]) if extra_obs_mat is not None else flat_x
        ev = eval_full_fn(flat_in)
        e_m = ev["prop"].reshape(m_tot, n_rows)
        m0_m = ev["mu0"].reshape(m_tot, n_rows)
        m1_m = ev["mu1"].reshape(m_tot, n_rows)
        obs_contrast = (
            np.mean(e_m * m1_m, axis=0) / np.mean(e_m, axis=0)
            - np.mean((1.0 - e_m) * m0_m, axis=0) / np.mean(1.0 - e_m, axis=0)
        )
        proj_cate = np.mean(m1_m - m0_m, axis=0)
        gap = obs_contrast - proj_cate
        return {
            "mean_gap": float(np.mean(gap)),
            "rms_gap": float(np.sqrt(np.mean(gap ** 2))),
            "max_abs_gap": float(np.max(np.abs(gap))),
        }

    # Intercept _project_mar_visible_oracle inside tier2c_locked to capture exact mspec, X_q_obs, eval_fn!
    mar_gaps: dict[str, Any] = {}
    orig_proj_mar = t2c_mod._project_mar_visible_oracle
    for sid in ("t2c_het_mod_snr_bin_mar", "t2c_het_multimodal_zxh_bin"):
        captured_mar: dict[str, Any] = {}

        def spy_proj(mspec: Any, X_obs: Any, eval_fn: Any, seed_vis: int, **kw: Any) -> Any:
            captured_mar["args"] = (mspec, X_obs, eval_fn, seed_vis, kw.get("extra_obs_mat"))
            return orig_proj_mar(mspec, X_obs, eval_fn, seed_vis, **kw)

        with patch.object(t2c_mod, "_project_mar_visible_oracle", side_effect=spy_proj):
            t2c_mod.build_tier2c_study(t2c_specs_map[sid])
        mspec_c, X_obs_c, eval_fn_c, seed_vis_c, extra_c = captured_mar["args"]
        mar_gaps[sid] = mar_identification_gap(
            mspec_c, X_obs_c, eval_fn_c, seed_vis_c, n_mc=512, extra_obs_mat=extra_c
        )

    report["sec4_1_and_4_3"] = {
        "tier2b_paraphrase_cont_recent_cns_prevalence_pct": {
            "ref": round(100.0 * float(np.mean(obs_ref_2b["recent_cns_spread"])), 2),
            "ctx": round(100.0 * float(np.mean(obs_ctx_2b["recent_cns_spread"])), 2),
            "q": round(100.0 * float(np.mean(obs_q_2b["recent_cns_spread"])), 2),
        },
        "tier2c_mar_visible_chart_id_gap_512mc": mar_gaps,
    }

    # ==================================================================
    # §5.1 & §5.2 20k logit-DGP linear projection, ECE bug, input_digest, pyproject
    # ==================================================================
    print("[§5.1 & §5.2] Verifying 20k projection RMSE, 2-val ECE cancellation, input_digest, pyproject...", flush=True)
    import scripts.swarm.bench_n20k_scenario as b20k

    v2_n20k_map = {
        r["scenario_id"]: r
        for r in j_n20k["results"]
        if r["method"] == "unified_causal_pipeline_v2"
    }
    n20k_proj: dict[str, Any] = {}
    for spec in b20k.SCENARIOS:
        rng_ref = np.random.default_rng(spec.seed + 1000)
        X_ref = rng_ref.standard_normal((b20k.N_REF_DEFAULT, spec.p))
        ev_ref = b20k._eval_dgp(X_ref, nonlinear_modifier=spec.nonlinear_modifier)
        phi = ev_ref["phi_oracle"]
        tau = ev_ref["cate"]
        coef, *_ = np.linalg.lstsq(phi, tau, rcond=None)
        proj_rmse = float(np.sqrt(np.mean((tau - phi @ coef) ** 2)))
        saved_r = v2_n20k_map[spec.scenario_id]
        n20k_proj[spec.scenario_id] = {
            "reported_oracle_pehe": round(float(saved_r["ceilings"]["cramer_rao_pehe_oracle"]), 5),
            "linear_projection_rmse": round(proj_rmse, 5),
            "saved_v2_pehe": round(float(saved_r["metrics"]["pehe"]), 5),
        }

    # 2-unique-value ECE cancellation
    pred_ece = np.array([0.1] * 7 + [0.9] * 13, dtype=float)
    truth_ece = np.array([0.75] * 7 + [0.55] * 13, dtype=float)
    ece_reported = float(_weighted_ece_adaptive(pred_ece, truth_ece, n_bins=10))
    ece_exact = (7.0 / 20.0) * abs(0.1 - 0.75) + (13.0 / 20.0) * abs(0.9 - 0.55)

    # FactualStudy.input_digest() omitting labs
    h_ctx = (PatientHistory(notes=(PatientNote(-10.0, "onc", "note a"),), labs={"cr": ((-5.0, 1.0),)}),)
    h_q1 = (PatientHistory(notes=(PatientNote(-10.0, "onc", "note q"),), labs={"cr": ((-5.0, 1.0),)}),)
    h_q2 = (PatientHistory(notes=(PatientNote(-10.0, "onc", "note q"),), labs={"cr": ((-5.0, 9.9),)}),)
    s_dig1 = FactualStudy(
        "dig", "binary", "multimodal",
        np.array([0], dtype="int8"), np.array([0.0]), 1,
        np.zeros((1, 2)), np.zeros((1, 2)), ("f0", "f1"),
        histories_ctx=h_ctx, histories_q=h_q1,
    )
    s_dig2 = replace(s_dig1, histories_q=h_q2)
    dig_same_when_lab_changed = s_dig1.input_digest() == s_dig2.input_digest()

    # pyproject.toml package discovery excluding benchmarks
    pyproj = tomllib.loads((base_root / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_include = pyproj["tool"]["setuptools"]["packages"]["find"]["include"]

    report["sec5_1_and_5_2"] = {
        "n20k_methods_present": sorted({r["method"] for r in j_n20k["results"]}),
        "n20k_projection_check": n20k_proj,
        "ece_2val_cancellation": {
            "reported_ece": ece_reported,
            "exact_weighted_l1_ece": ece_exact,
        },
        "input_digest_ignores_query_lab_mutation": dig_same_when_lab_changed,
        "pyproject_packages_include": pkg_include,
        "pyproject_excludes_benchmarks": all("benchmark" not in p for p in pkg_include),
    }

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce Astra's 2026-12-19 independent audit.")
    parser.add_argument(
        "--snapshot",
        default=AUDITED_COMMIT,
        help="Git commit SHA to overlay for benchmarks/scripts/pyproject (default: audited 446a510).",
    )
    parser.add_argument(
        "--use-worktree",
        action="store_true",
        help="Run directly against live working tree instead of audited snapshot overlay.",
    )
    parser.add_argument(
        "--skip-20-draws",
        action="store_true",
        help="Skip the 60-run 20-draw negative-control simulation for fast smoke checks.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON reproduction report.",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    if args.use_worktree:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        report = _run_all_checks(None, skip_20_draws=args.skip_20_draws)
    else:
        with tempfile.TemporaryDirectory(prefix="astra_audit_snap_") as td:
            overlay = _materialize_snapshot_overlay(args.snapshot, Path(td))
            sys.path.insert(0, str(REPO_ROOT))
            sys.path.insert(0, str(overlay))
            report = _run_all_checks(overlay, skip_20_draws=args.skip_20_draws)

    report["total_runtime_sec"] = round(time.perf_counter() - t0, 2)
    text = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}", flush=True)
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
