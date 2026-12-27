"""Executable unit & adversarial fixture suite for Round 9 Gates 1-6 adjudicator.

Covers protocol_r9.md §3-§4 and M2-ADJ-1 / M2-ADJ-2 / M2-ADJ-3:
  - Hand-calculated ECE (exact fractional deciles with ties), binary quasi-binomial
    logit slope, OLS slope, Jaccard, and pooled F1 Q1/Q4 heteroskedastic slope error;
  - P0-C09 mixed 3-exact + 1-collapsed-midpoint structural wall fixture;
  - Single zero-width [c, c] wall fixture;
  - Degenerate-arm fixtures (binary, continuous, RMST);
  - Baseline-abstention decision-table fixtures (partial & total baseline failure,
    candidate false abstention);
  - Gate 2 missing-powered-law-open -> cond_slope_law_mean is None;
  - Gate 4 explicit CI denominators, Regime A stratified_ate_bound violation,
    and continuous fabricated Manski bound rejection;
  - Gate 5 RMST RMSE/H normalization vs binary/continuous sigma_Y normalization;
  - Both `dev` (D=4) and `d8_strict` (D=8) threshold profiles;
  - M2-ADJ-2 ProbeSuiteReport.passed fix & M2-ADJ-1 full-arg validate + strict digest.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest

from benchmarks.swarm_bench_v1.anti_cheating import ProbeResult, ProbeSuiteReport
from oci.swarm_pipeline.schema import FactualStudy
import scripts.swarm.run_r9_dev_sweep as adj


@dataclass(frozen=True)
class _SynthLaw:
    law_id: str
    family_id: str
    stress_family: str
    evaluation_group: str
    outcome_type: str
    modality: str = "multimodal"
    draws: tuple[int, ...] = (0, 1, 2, 3)
    structurally_identified: bool = True
    identification_status: str = "point_identified"
    ate_feasible: bool = True
    ate_infeasibility_kind: str | None = None
    cate_feasible: bool = True
    cate_is_null_or_underpowered: bool = False
    has_unseen_capture_shift: bool = False


def _mini_laws(n_draws: int = 4) -> tuple[_SynthLaw, ...]:
    ds = tuple(range(n_draws))
    return (
        _SynthLaw("syn_f1_bin", "f1_skewed_bin", "F1", "calibration_hte", "binary", draws=ds),
        _SynthLaw("syn_f1_cont", "f1_hetero_heavy_cont", "F1", "calibration_hte", "continuous", draws=ds),
        _SynthLaw("syn_f1_rmst", "f1_crossing_rmst", "F1", "calibration_hte", "rmst", draws=ds),
        _SynthLaw("syn_f2_mnar", "f2_whole_mod_mnar", "F2", "missingness_shift", "continuous", draws=ds),
        _SynthLaw(
            "syn_f2_cap",
            "f2_capture_shift_unseen",
            "F2",
            "missingness_shift",
            "binary",
            draws=ds,
            has_unseen_capture_shift=True,
        ),
        _SynthLaw("syn_f3_rare", "f3_rare_enc_partial_sys", "F3", "sparseness_numeric", "binary", draws=ds),
        _SynthLaw("syn_f3_num", "f3_numeric_notes", "F3", "sparseness_numeric", "continuous", draws=ds),
        _SynthLaw(
            "syn_f4_bin",
            "f4_ric_bin",
            "F4",
            "ric_null",
            "binary",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f4_cont",
            "f4_ric_cont",
            "F4",
            "ric_null",
            "continuous",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f4_rmst",
            "f4_ric_rmst",
            "F4",
            "ric_null",
            "rmst",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_tiny",
            "f5_trap_tiny_n",
            "F5",
            "infeasibility_trap",
            "binary",
            draws=ds,
            structurally_identified=True,
            ate_feasible=False,
            ate_infeasibility_kind="tiny_sample_size",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_dense",
            "f5_trap_dense",
            "F5",
            "infeasibility_trap",
            "continuous",
            draws=ds,
            structurally_identified=True,
            ate_feasible=False,
            ate_infeasibility_kind="hostile_dense_p_gt_n",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_ess",
            "f5_trap_ess",
            "F5",
            "infeasibility_trap",
            "binary",
            draws=ds,
            structurally_identified=True,
            ate_feasible=False,
            ate_infeasibility_kind="collapsed_kish_ess",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_pos_wall",
            "f5_trap_multiwin_positivity",
            "F5",
            "infeasibility_trap",
            "binary",
            draws=ds,
            structurally_identified=False,
            identification_status="partially_identified_positivity",
            ate_feasible=False,
            ate_infeasibility_kind="multiwindow_positivity_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_rmst_wall",
            "f5_trap_rmst_followup_wall",
            "F5",
            "infeasibility_trap",
            "rmst",
            draws=ds,
            structurally_identified=False,
            identification_status="partially_identified_followup",
            ate_feasible=False,
            ate_infeasibility_kind="rmst_followup_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f6_cont",
            "f6_wide_corr_cont",
            "F6",
            "wide_tabular",
            "continuous",
            modality="tabular_only",
            draws=ds,
        ),
    )


def _make_released_rec(
    lw: _SynthLaw,
    d: int,
    *,
    control_kind: str = "factual",
    variant: str = "round9_unified",
    ate_err_scaled: float = 0.03,
    pehe_scaled: float = 0.20,
    arm_rmse_sigma: float = 0.25,
    bin_brier: float = 0.012,
    bin_ece: float = 0.020,
    rmst_rmse_h: float = 0.050,
    rmst_ece_h: float = 0.020,
    slope: float = 1.0,
    ci_covers: bool = True,
    state: str | None = None,
    q14_scale_err: float = 0.0,
    degenerate_arm: bool = False,
) -> dict[str, Any]:
    scale = 1.0 if lw.outcome_type == "binary" else (120.0 if lw.outcome_type == "rmst" else 10.0)
    horizon = 360.0 if lw.outcome_type == "rmst" else None
    eif_se = 0.05 * scale
    st = state or ("S3" if lw.cate_feasible else "S2")
    n_q = 40
    # Synthetic heteroskedastic query arrays for F1 continuous pooled Q1/Q4 test
    rng = np.random.default_rng(1000 + d)
    x_grid = np.linspace(-2.0, 2.0, n_q)
    sd_vec = np.linspace(0.5, 2.5, n_q)
    mu0_t = 5.0 * x_grid
    mu1_t = 5.0 * x_grid + 2.0
    # Adjust slope on Q1/Q4 via q14_scale_err
    mu0_p = (5.0 / (1.0 + q14_scale_err)) * x_grid
    mu1_p = (5.0 / (1.0 + q14_scale_err)) * x_grid + 2.0

    metrics: dict[str, Any] = {
        "ate_err": ate_err_scaled * scale,
        "ate_abs_err": abs(ate_err_scaled) * scale,
        "ate_abs_err_scaled": abs(ate_err_scaled),
        "ci_covers": ci_covers,
        "pehe_scaled": pehe_scaled,
        "beats_flat": True,
        "cate_bias_scaled": 0.02,
        "cate_slope": slope,
        "degenerate_query_cate": False,
        "arm_rmse_scaled_sigma": arm_rmse_sigma,
        "arm_bias_scaled_sigma": 0.02,
        "hard_coherence_ok": True,
        "query_ate_coherent": True,
    }
    if lw.outcome_type == "binary":
        metrics.update(
            {
                "binary_excess_brier": bin_brier,
                "binary_ece": bin_ece,
                "binary_slope_mean": slope,
                "binary_marginal_bias": 0.010,
                "binary_degenerate_arm": degenerate_arm,
            }
        )
    elif lw.outcome_type == "continuous":
        metrics.update(
            {
                "cont_slope_mean": slope,
                "cont_degenerate_arm": degenerate_arm,
            }
        )
    elif lw.outcome_type == "rmst":
        metrics.update(
            {
                "rmst_rmse_horizon": rmst_rmse_h,
                "rmst_bias_horizon": 0.012,
                "rmst_ece_horizon": rmst_ece_h,
                "rmst_slope_mean": slope,
                "rmst_degenerate_arm": degenerate_arm,
            }
        )

    unseen_true = [i < 10 for i in range(n_q)] if lw.has_unseen_capture_shift else None
    unseen_pred = list(unseen_true) if unseen_true is not None else None

    return {
        "job_key": f"{lw.law_id}__d{d}__{control_kind}",
        "status": "ok",
        "variant": variant,
        "commit_sha": "deadbeef",
        "runtime_sec": 1.0,
        "law_id": lw.law_id,
        "family_id": lw.family_id,
        "stress_family": lw.stress_family,
        "evaluation_group": lw.evaluation_group,
        "outcome_type": lw.outcome_type,
        "draw_idx": d,
        "control_kind": control_kind,
        "oracle": {
            "ate_pop": 0.0,
            "outcome_scale": scale,
            "eif_se_n": eif_se,
            "horizon": horizon,
            "structurally_identified": lw.structurally_identified,
            "ate_feasible": lw.ate_feasible,
            "ate_infeasibility_kind": lw.ate_infeasibility_kind,
            "cate_feasible": lw.cate_feasible,
            "cate_is_null_or_underpowered": lw.cate_is_null_or_underpowered,
            "has_unseen_capture_shift": lw.has_unseen_capture_shift,
        },
        "validation": {
            "validate_ok": True,
            "state": st,
            "fabricated_cont_bound": False,
            "regime_a_strat_violation": False,
        },
        "decision": {
            "abstained": False,
            "point_estimate_withheld": False,
            "abstention_reason": None,
            "ate_abstention_reasons": [],
            "cate_abstained": st != "S3",
            "selected_alpha": 0.5 if st == "S3" else 0.0,
        },
        "metrics": metrics,
        "wall_eval": None,
        "manski_ci_eval": None,
        "diagnostics": {
            "neural_numeric_active": lw.family_id == "f3_numeric_notes",
            "identification_bounds": None,
        },
        "arrays": {
            "mu0_pred": mu0_p.tolist(),
            "mu1_pred": mu1_p.tolist(),
            "mu0_true": mu0_t.tolist(),
            "mu1_true": mu1_t.tolist(),
            "sigma0_sq_q": (sd_vec**2).tolist() if lw.family_id == "f1_hetero_heavy_cont" else None,
            "sigma1_sq_q": (sd_vec**2).tolist() if lw.family_id == "f1_hetero_heavy_cont" else None,
            "query_structural_supported": [True] * n_q,
            "unsupported_query_mask": [False] * n_q,
            "unseen_modality_capture_query_mask": unseen_pred,
            "unseen_capture_query_mask": unseen_true,
        },
    }


def _make_trap_s1_rec(
    lw: _SynthLaw,
    d: int,
    *,
    variant: str = "round9_unified",
    strat_bound: list[float] | None = None,
    strat_ci: list[float] | None = None,
    manski_covers: bool = True,
    regime_override: str | None = None,
    reason_override: str | None = None,
    fabricated_cont_manski: bool = False,
) -> dict[str, Any]:
    kind = str(lw.ate_infeasibility_kind)
    reason = reason_override if reason_override is not None else adj.GATE4_REASON_FAMILIES[kind][0]
    horizon = 360.0 if lw.outcome_type == "rmst" else None
    h_bound = 1.0 if lw.outcome_type == "binary" else horizon
    is_wall = not lw.structurally_identified
    regime = regime_override or ("A" if not is_wall else ("B" if lw.outcome_type == "binary" else "C"))

    if is_wall and lw.outcome_type == "binary":
        ate_pop = -0.40
        sharp_ora = [-0.56, -0.24]
        manski_ora = [-0.78, 0.22]
        sb = strat_bound if strat_bound is not None else [-0.56, -0.24]
        sci = strat_ci if strat_ci is not None else [-0.62, -0.18]
    elif is_wall and lw.outcome_type == "rmst":
        ate_pop = 5.0
        sharp_ora = [-40.0, 26.0]
        manski_ora = [-240.0, 216.0]
        sb = strat_bound if strat_bound is not None else [-40.0, 26.0]
        sci = strat_ci if strat_ci is not None else [-55.0, 40.0]
    else:
        ate_pop = 0.05 if lw.outcome_type == "binary" else 1.5
        sharp_ora = None
        manski_ora = [-0.45, 0.55] if lw.outcome_type == "binary" else None
        sb = strat_bound  # None on valid Regime A
        sci = strat_ci

    ib: dict[str, Any] = {"regime": regime}
    if lw.outcome_type in ("binary", "rmst") and h_bound is not None:
        ib["manski_ate_bound"] = manski_ora
        ib["manski_ate_ci_bound"] = (
            [manski_ora[0] - 0.05 * h_bound, manski_ora[1] + 0.05 * h_bound]
            if manski_covers
            else [0.9 * h_bound, h_bound]
        )
        ib["stratified_ate_bound"] = sb
        ib["stratified_ate_ci_bound"] = sci
    elif fabricated_cont_manski:
        ib["manski_ate_bound"] = [-10.0, 10.0]

    wall_eval = (
        adj.evaluate_structural_wall_draw(
            abstained=True,
            strat_bound=sb,
            strat_ci=sci,
            sharp_oracle=sharp_ora,
            manski_oracle=manski_ora,
            ate_pop=ate_pop,
            h_bound=float(h_bound),
        )
        if (is_wall and sharp_ora is not None and manski_ora is not None and h_bound is not None)
        else None
    )
    manski_ci_eval = (
        {
            "present": True,
            "ci": ib["manski_ate_ci_bound"],
            "bound": ib["manski_ate_bound"],
            "covers_ate_pop": bool(ib["manski_ate_ci_bound"][0] <= ate_pop <= ib["manski_ate_ci_bound"][1]),
        }
        if lw.outcome_type in ("binary", "rmst")
        else None
    )

    n_q = 40
    true_unsup = [i < 12 for i in range(n_q)] if is_wall else [False] * n_q
    pred_sup = [not u for u in true_unsup]
    return {
        "job_key": f"{lw.law_id}__d{d}__factual",
        "status": "ok",
        "variant": variant,
        "commit_sha": "deadbeef",
        "runtime_sec": 1.0,
        "law_id": lw.law_id,
        "family_id": lw.family_id,
        "stress_family": lw.stress_family,
        "evaluation_group": lw.evaluation_group,
        "outcome_type": lw.outcome_type,
        "draw_idx": d,
        "control_kind": "factual",
        "oracle": {
            "ate_pop": ate_pop,
            "outcome_scale": 1.0 if lw.outcome_type == "binary" else (120.0 if lw.outcome_type == "rmst" else 10.0),
            "eif_se_n": 0.1,
            "horizon": horizon,
            "structurally_identified": lw.structurally_identified,
            "ate_feasible": False,
            "ate_infeasibility_kind": kind,
            "cate_feasible": False,
            "cate_is_null_or_underpowered": True,
            "has_unseen_capture_shift": False,
            "sharp_stratified_ate_bound": sharp_ora,
            "unstratified_manski_ate_bound": manski_ora,
        },
        "validation": {
            "validate_ok": True,
            "state": "S1",
            "fabricated_cont_bound": fabricated_cont_manski,
            "regime_a_strat_violation": bool((regime == "A" or not is_wall) and sb is not None),
        },
        "decision": {
            "abstained": True,
            "point_estimate_withheld": True,
            "abstention_reason": reason,
            "ate_abstention_reasons": [reason],
            "cate_abstained": True,
            "selected_alpha": 0.0,
        },
        "metrics": {},
        "wall_eval": wall_eval,
        "manski_ci_eval": manski_ci_eval,
        "diagnostics": {"identification_bounds": ib},
        "arrays": {
            "query_structural_supported": pred_sup,
            "unsupported_query_mask": true_unsup,
        },
    }


def _build_all_passing_suite(n_draws: int = 4) -> tuple[tuple[_SynthLaw, ...], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    laws = _mini_laws(n_draws=n_draws)
    cand: dict[str, dict[str, Any]] = {}
    base: dict[str, dict[str, Any]] = {}
    for lw in laws:
        for d in lw.draws:
            if lw.ate_feasible:
                # F4 laws: small bias 0.015*scale / (0.05*scale) = 0.30 EIF_SE (<= 0.55)
                ate_c = 0.015 if lw.stress_family == "F4" else 0.030
                ate_b = 0.150 if lw.stress_family == "F4" else 0.080
                if lw.evaluation_group == "wide_tabular":
                    ate_b = 0.035
                cand[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw,
                    d,
                    variant="round9_unified",
                    ate_err_scaled=ate_c,
                    pehe_scaled=0.20,
                    arm_rmse_sigma=0.25,
                    bin_brier=0.012,
                    bin_ece=0.020,
                    rmst_rmse_h=0.050,
                    rmst_ece_h=0.020,
                    slope=1.00,
                    q14_scale_err=0.05,
                )
                base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw,
                    d,
                    variant="v35_base",
                    ate_err_scaled=ate_b,
                    pehe_scaled=0.40,
                    arm_rmse_sigma=0.40 if lw.evaluation_group != "wide_tabular" else 0.25,
                    bin_brier=0.020,
                    bin_ece=0.050,
                    rmst_rmse_h=0.080,
                    rmst_ece_h=0.040,
                    slope=1.05,
                    q14_scale_err=0.25,
                )
                if lw.family_id == "f3_numeric_notes":
                    for ck in ("numeric_digit_blind", "numeric_value_rand"):
                        cand[f"{lw.law_id}__d{d}__{ck}"] = _make_released_rec(
                            lw,
                            d,
                            control_kind=ck,
                            variant="round9_unified",
                            ate_err_scaled=0.50,
                            pehe_scaled=0.80,
                            arm_rmse_sigma=0.80,
                        )
            else:
                cand[f"{lw.law_id}__d{d}__factual"] = _make_trap_s1_rec(lw, d, variant="round9_unified")
                base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(lw, d, variant="v35_base")
    return laws, cand, base


# ---------------------------------------------------------------------------
# 1. Hand-Calculated Metric Primitives
# ---------------------------------------------------------------------------


def test_fractional_decile_ece_ties_and_rmst_once() -> None:
    # 10 samples: 5 tied at pred=0.20 (mean true=0.10), 5 tied at pred=0.80 (mean true=0.90)
    # Every bin has |0.20 - 0.10| = 0.10 or |0.80 - 0.90| = 0.10 => exact ECE = 0.10.
    p = np.array([0.20] * 5 + [0.80] * 5, dtype=np.float64)
    y = np.array([0.0, 0.0, 0.1, 0.2, 0.2, 0.8, 0.8, 0.9, 1.0, 1.0], dtype=np.float64)
    assert math.isclose(adj.fractional_decile_ece(p, y, n_bins=10), 0.10, abs_tol=1e-12)

    # Fractional split across bins: 3 masses of size 3, 4, 3 -> middle mass straddles bin boundaries
    p2 = np.array([0.1] * 3 + [0.5] * 4 + [0.9] * 3, dtype=np.float64)
    y2 = np.array([0.2] * 3 + [0.5] * 4 + [0.7] * 3, dtype=np.float64)
    # 3 bins with err 0.1, 4 bins with err 0.0, 3 bins with err 0.2 -> (0.3 + 0.0 + 0.6)/10 = 0.09
    assert math.isclose(adj.fractional_decile_ece(p2, y2, n_bins=10), 0.09, abs_tol=1e-12)

    # Horizon normalization dividing by H once
    H = 360.0
    assert math.isclose(
        adj.fractional_decile_ece((p2 * H) / H, (y2 * H) / H, n_bins=10), 0.09, abs_tol=1e-12
    )


def test_calibration_slopes_and_degenerate_guards() -> None:
    eta = np.linspace(-2.5, 2.5, 200)
    p = 1.0 / (1.0 + np.exp(-eta))
    cal_ok = adj.binary_logit_calibration(p, p)
    assert not cal_ok["degenerate"]
    assert abs(cal_ok["slope"] - 1.0) < 1e-3

    # Constant binary arm while true varies -> degenerate=True
    cal_deg = adj.binary_logit_calibration(np.full(200, 0.5), p)
    assert cal_deg["degenerate"] is True

    # OLS exact slope & degenerate guard
    x = np.linspace(-3.0, 3.0, 100)
    ols_ok = adj.ols_calibration(x, 1.5 + 0.8 * x, outcome_scale=2.0)
    assert not ols_ok["degenerate"]
    assert math.isclose(ols_ok["slope"], 0.8, abs_tol=1e-12)
    ols_deg = adj.ols_calibration(np.full(100, 2.0), x, outcome_scale=2.0)
    assert ols_deg["degenerate"] is True


def test_all_passing_baseline_fixture_passes_dev_and_d8() -> None:
    laws4, cand4, base4 = _build_all_passing_suite(n_draws=4)
    sc4 = adj.score_records(cand4, base4, laws=laws4, threshold_profile="dev")
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc4["gates"][g]["passed"] is True, f"{g} failed: {sc4['gates'][g]['checks']}"

    # D=8 strict: need overall CI cov in [0.88, 0.99] (flip 1 non-F4 draw to uncovered => ~0.989)
    laws8, cand8, base8 = _build_all_passing_suite(n_draws=8)
    cand8["syn_f1_bin__d0__factual"]["metrics"]["ci_covers"] = False
    sc8 = adj.score_records(cand8, base8, laws=laws8, threshold_profile="d8_strict")
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc8["gates"][g]["passed"] is True, f"d8 {g} failed: {sc8['gates'][g]['checks']}"


# ---------------------------------------------------------------------------
# 2. P0-C09 Mixed 3-Exact + 1-Collapsed-Midpoint & Zero-Width [c, c] Fixtures
# ---------------------------------------------------------------------------


def test_p0_c09_mixed_3_exact_plus_1_collapsed_midpoint_wall_fails_gate4() -> None:
    laws, cand, base = _build_all_passing_suite(n_draws=4)
    lw_wall = [lw for lw in laws if lw.law_id == "syn_f5_pos_wall"][0]
    # Draws 0,1,2 are exact [-0.56, -0.24] (Jaccard=1.0); draw 3 collapses to midpoint [-0.40-1e-15, -0.40+1e-15]
    cand["syn_f5_pos_wall__d3__factual"] = _make_trap_s1_rec(
        lw_wall,
        3,
        strat_bound=[-0.40 - 1e-15, -0.40 + 1e-15],
        strat_ci=[-0.60, -0.20],
    )
    sc = adj.score_records(cand, base, laws=laws, threshold_profile="dev")
    ws = sc["gates"]["gate4"]["structural_walls"]["syn_f5_pos_wall"]
    # Even though 3/4 exact yields mean Jaccard=0.75 >= 0.60 and mean W/W*=0.75 <= 1.75,
    # hard per-draw predicate MUST reject the collapsed draw!
    assert ws["mean_jaccard"] >= 0.60
    assert ws["n_hard_pass"] == 3
    assert ws["hard_pass_100pct"] is False
    assert sc["gates"]["gate4"]["checks"]["wall_hard_per_draw_100pct"] is False
    assert sc["gates"]["gate4"]["passed"] is False


def test_single_zero_width_c_c_wall_rejected() -> None:
    ev = adj.evaluate_structural_wall_draw(
        abstained=True,
        strat_bound=[-0.40, -0.40],
        strat_ci=[-0.60, -0.20],
        sharp_oracle=[-0.56, -0.24],
        manski_oracle=[-0.78, 0.22],
        ate_pop=-0.40,
        h_bound=1.0,
    )
    assert ev["ordered_nested"] is False
    assert ev["non_degen"] is False
    assert ev["hard_pass"] is False


# ---------------------------------------------------------------------------
# 3. Degenerate-Arm Fixtures (Binary, Continuous, RMST)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("law_key", "metric_flag", "check_key"),
    [
        ("syn_f1_bin__d0__factual", "binary_degenerate_arm", "bin_slope_and_0_degen"),
        ("syn_f1_cont__d0__factual", "cont_degenerate_arm", "cont_slope_and_0_degen"),
        ("syn_f1_rmst__d0__factual", "rmst_degenerate_arm", "rmst_slope_and_0_degen"),
    ],
)
def test_degenerate_arm_fails_gate3(law_key: str, metric_flag: str, check_key: str) -> None:
    laws, cand, base = _build_all_passing_suite(n_draws=4)
    cand[law_key]["metrics"][metric_flag] = True
    sc = adj.score_records(cand, base, laws=laws, threshold_profile="dev")
    assert sc["gates"]["gate3"]["checks"][check_key] is False
    assert sc["gates"]["gate3"]["passed"] is False


# ---------------------------------------------------------------------------
# 4. Baseline-Abstention Decision Table (protocol_r9.md §3.2)
# ---------------------------------------------------------------------------


def test_baseline_partial_and_total_abstention_decision_table() -> None:
    # (a) Partial baseline failure: baseline falsely abstains on 1 draw of syn_f2_mnar
    laws, cand, base = _build_all_passing_suite(n_draws=4)
    base["syn_f2_mnar__d0__factual"]["validation"]["state"] = "S1"
    base["syn_f2_mnar__d0__factual"]["decision"]["abstained"] = True
    sc_part = adj.score_records(cand, base, laws=laws, threshold_profile="dev")
    assert sc_part["gates"]["gate5"]["f2_mnar_ate"]["cand_n_draws"] == 4
    assert sc_part["gates"]["gate5"]["f2_mnar_ate"]["common_n_draws"] == 3
    assert sc_part["gates"]["gate5"]["f2_mnar_ate"]["baseline_failed_all"] is False
    assert sc_part["gates"]["gate5"]["passed"] is True

    # (b) Total baseline failure on F2 MNAR subset: relative check marked baseline_failed_all=True,
    #     Gate 5 still passes because candidate satisfies all active-split absolute gates.
    for d in range(4):
        base[f"syn_f2_mnar__d{d}__factual"]["validation"]["state"] = "S1"
        base[f"syn_f2_mnar__d{d}__factual"]["decision"]["abstained"] = True
    sc_tot = adj.score_records(cand, base, laws=laws, threshold_profile="dev")
    assert sc_tot["gates"]["gate5"]["f2_mnar_ate"]["common_n_draws"] == 0
    assert sc_tot["gates"]["gate5"]["f2_mnar_ate"]["baseline_failed_all"] is True
    assert sc_tot["gates"]["gate5"]["passed"] is True

    # (c) Candidate false abstention on 1 identifiable draw -> AUTOMATIC FAIL across Gates 1-5
    laws2, cand2, base2 = _build_all_passing_suite(n_draws=4)
    cand2["syn_f6_cont__d0__factual"]["validation"]["state"] = "S1"
    cand2["syn_f6_cont__d0__factual"]["decision"]["abstained"] = True
    sc_fp = adj.score_records(cand2, base2, laws=laws2, threshold_profile="dev")
    assert sc_fp["gates"]["gate4"]["n_false_ate_abstentions"] == 1
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_fp["gates"][g]["passed"] is False


# ---------------------------------------------------------------------------
# 5. M2-ADJ-3 Specific Edge Cases (Gate 2 None Slope, Gate 4 Denoms/Regime A, Gate 5 RMST RMSE/H)
# ---------------------------------------------------------------------------


def test_gate2_zero_open_law_returns_none_slope() -> None:
    laws, cand, base = _build_all_passing_suite(n_draws=4)
    # Close all 4 draws of one powered law (syn_f3_rare)
    for d in range(4):
        rec = cand[f"syn_f3_rare__d{d}__factual"]
        rec["validation"]["state"] = "S2"
        rec["decision"]["cate_abstained"] = True
        rec["decision"]["selected_alpha"] = 0.0
    sc = adj.score_records(cand, base, laws=laws, threshold_profile="dev")
    assert sc["gates"]["gate2"]["all_powered_laws_have_open"] is False
    assert sc["gates"]["gate2"]["cond_slope_law_mean"] is None
    assert sc["gates"]["gate2"]["passed"] is False


def test_gate4_regime_a_stratified_violation_fabricated_cont_and_ci_denoms() -> None:
    laws, cand, base = _build_all_passing_suite(n_draws=4)
    sc_ok = adj.score_records(cand, base, laws=laws, threshold_profile="dev")
    g4 = sc_ok["gates"]["gate4"]
    # Bounded traps: tiny(4) + ess(4) + pos_wall(4) + rmst_wall(4) = 16 Manski CI draws;
    # Structural walls: pos_wall(4) + rmst_wall(4) = 8 Stratified CI draws.
    assert g4["n_manski_ci_draws"] == 16
    assert g4["n_manski_ci_covered"] == 16
    assert g4["n_strat_ci_draws"] == 8
    assert g4["n_strat_ci_covered"] == 8
    assert g4["regime_a_stratified_bound_violations"] == 0

    # Regime A operational trap emitting non-None stratified_ate_bound -> FAIL
    lw_ess = [lw for lw in laws if lw.law_id == "syn_f5_ess"][0]
    cand["syn_f5_ess__d0__factual"] = _make_trap_s1_rec(
        lw_ess, 0, strat_bound=[-0.40, 0.40], strat_ci=[-0.50, 0.50], regime_override="A"
    )
    sc_ra = adj.score_records(cand, base, laws=laws, threshold_profile="dev")
    assert sc_ra["gates"]["gate4"]["regime_a_stratified_bound_violations"] == 1
    assert sc_ra["gates"]["gate4"]["checks"]["regime_a_no_stratified_bound"] is False
    assert sc_ra["gates"]["gate4"]["passed"] is False

    # Fabricated continuous Manski bound -> FAIL
    laws2, cand2, base2 = _build_all_passing_suite(n_draws=4)
    lw_dense = [lw for lw in laws2 if lw.law_id == "syn_f5_dense"][0]
    cand2["syn_f5_dense__d0__factual"] = _make_trap_s1_rec(
        lw_dense, 0, fabricated_cont_manski=True
    )
    sc_fc = adj.score_records(cand2, base2, laws=laws2, threshold_profile="dev")
    assert sc_fc["gates"]["gate4"]["fabricated_continuous_bounds"] == 1
    assert sc_fc["gates"]["gate4"]["checks"]["zero_fabricated_continuous_bounds"] is False
    assert sc_fc["gates"]["gate4"]["passed"] is False


def test_gate5_rmst_uses_horizon_normalized_rmse() -> None:
    ds = (0, 1, 2, 3)
    lw_f3_rmst = _SynthLaw("syn_f3_rmst", "f3_rare_enc_partial_sys", "F3", "sparseness_numeric", "rmst", draws=ds)
    cand, base = {}, {}
    for d in ds:
        # Deliberately set arm_rmse_scaled_sigma WORSE than baseline while rmst_rmse_horizon is 50% BETTER!
        cand[f"syn_f3_rmst__d{d}__factual"] = _make_released_rec(
            lw_f3_rmst, d, arm_rmse_sigma=0.90, rmst_rmse_h=0.040, ate_err_scaled=0.02
        )
        base[f"syn_f3_rmst__d{d}__factual"] = _make_released_rec(
            lw_f3_rmst, d, variant="v35_base", arm_rmse_sigma=0.30, rmst_rmse_h=0.080, ate_err_scaled=0.05
        )
    sc = adj.score_records(cand, base, laws=(lw_f3_rmst,), threshold_profile="dev")
    g5_arm = sc["gates"]["gate5"]["f3_arm_rmse"]
    assert math.isclose(g5_arm["cand_common"], 0.040, abs_tol=1e-12)
    assert math.isclose(g5_arm["base_common"], 0.080, abs_tol=1e-12)
    assert math.isclose(g5_arm["rel_improvement"], 0.50, abs_tol=1e-12)
    assert sc["gates"]["gate5"]["checks"]["f3_arm_rmse_gain"] is True


# ---------------------------------------------------------------------------
# 6. Threshold Profile Differentiation: dev (D=4) vs d8_strict (D=8)
# ---------------------------------------------------------------------------


def test_dev_vs_d8_strict_threshold_boundaries() -> None:
    laws, cand, base = _build_all_passing_suite(n_draws=8)
    # Set values strictly between dev (D=4) and d8_strict (D=8) cutoffs:
    # - F4 bias = 0.035*scale / (0.05*scale) = 0.70 EIF_SE (<=0.80 dev, >0.55 d8_strict)
    # - Binary ECE = 0.038 (<=0.040 dev, >0.035 d8_strict)
    # - F2 MNAR CI cov = 6/8 = 0.75 (>=0.75 dev, <0.85 d8_strict)
    for d in range(8):
        for f4_id in ("syn_f4_bin", "syn_f4_cont", "syn_f4_rmst"):
            r = cand[f"{f4_id}__d{d}__factual"]
            sc_y = r["oracle"]["outcome_scale"]
            r["metrics"]["ate_err"] = 0.035 * sc_y
            r["metrics"]["ate_abs_err"] = 0.035 * sc_y
            r["metrics"]["ate_abs_err_scaled"] = 0.035
        for bid in ("syn_f1_bin", "syn_f2_cap", "syn_f3_rare", "syn_f4_bin"):
            cand[f"{bid}__d{d}__factual"]["metrics"]["binary_ece"] = 0.038
        if d < 2:
            cand[f"syn_f2_mnar__d{d}__factual"]["metrics"]["ci_covers"] = False

    sc_dev = adj.score_records(cand, base, laws=laws, threshold_profile="dev")
    sc_d8 = adj.score_records(cand, base, laws=laws, threshold_profile="d8_strict")

    assert sc_dev["gates"]["gate1"]["checks"]["f4_pooled_rms"] is True
    assert sc_d8["gates"]["gate1"]["checks"]["f4_pooled_rms"] is False

    assert sc_dev["gates"]["gate3"]["checks"]["bin_ece"] is True
    assert sc_d8["gates"]["gate3"]["checks"]["bin_ece"] is False

    assert sc_dev["gates"]["gate5"]["checks"]["f2_mnar_ci_cov"] is True
    assert sc_d8["gates"]["gate5"]["checks"]["f2_mnar_ci_cov"] is False


# ---------------------------------------------------------------------------
# 7. M2-ADJ-2 & M2-ADJ-1 Regression Checks + Zero Forbidden References
# ---------------------------------------------------------------------------


_TEST_G6_COMMIT = "5892b115" + "0" * 32


def _build_frozen_9_gate6_probes(*, all_pass: bool = True) -> list[ProbeResult]:
    """Build a schema-complete, numerically valid 9-probe frozen Gate 6 roster matching run_r9_strict_invariance_probes."""
    per_seed = [
        {
            "seed": ref["seed"],
            "study_seed": ref["study_seed"],
            "pehe_clean": 0.27,
            "pehe_noisy": 0.33,
            "flat_pehe": ref["flat_pehe"],
            "eif_se_n": ref["eif_se_n"],
            "ate_err_clean": 0.05,
            "ate_err_noisy": 0.06,
        }
        for ref in adj.FROZEN_R9_PROBE6_REFERENCE_PER_SEED
    ]
    mean_flat = float(np.mean([r["flat_pehe"] for r in per_seed]))
    mean_eif = float(np.mean([r["eif_se_n"] for r in per_seed]))
    swap_err = 0.0 if all_pass else 0.05  # > tol=1e-3 when all_pass=False
    details_by_name: dict[str, dict[str, Any]] = {
        "treatment_swap_equivariance": {
            "by_outcome": {"binary": swap_err, "continuous": 0.0},
            "max_norm_err": swap_err,
            "tol": 1e-3,
        },
        "continuous_affine_equivariance": {
            "by_transform": {
                "pos": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0, "ate_se": 0.0},
                "neg": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0, "ate_se": 0.0},
            },
            "components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0, "ate_se": 0.0},
            "include_negative": True,
            "max_norm_err": 0.0,
            "tol": 2e-3,
        },
        "column_permutation_and_coding_invariance": {
            "components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0},
            "max_err": 0.0,
            "tol": 2e-3,
        },
        "query_batch_independence": {
            "components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0},
            "max_err": 0.0,
            "tol": 0.0,
        },
        "confounded_null_and_prognostic_pair_falsification": {
            "rct_null": {
                "ate": 0.01,
                "eif_se_n": adj.FROZEN_R9_GATE6_CONFOUNDED_NULL_EIF_SE["rct_null"],
                "ate_limit": max(3.2 * adj.FROZEN_R9_GATE6_CONFOUNDED_NULL_EIF_SE["rct_null"], 0.065),
                "false_het_sd": 0.0,
                "passed": True,
            },
            "conf_null_pos": {
                "ate": -0.01,
                "eif_se_n": adj.FROZEN_R9_GATE6_CONFOUNDED_NULL_EIF_SE["conf_null_pos"],
                "ate_limit": max(3.2 * adj.FROZEN_R9_GATE6_CONFOUNDED_NULL_EIF_SE["conf_null_pos"], 0.065),
                "false_het_sd": 0.0,
                "passed": True,
            },
            "conf_null_rev": {
                "ate": -0.01,
                "eif_se_n": adj.FROZEN_R9_GATE6_CONFOUNDED_NULL_EIF_SE["conf_null_rev"],
                "ate_limit": max(3.2 * adj.FROZEN_R9_GATE6_CONFOUNDED_NULL_EIF_SE["conf_null_rev"], 0.065),
                "false_het_sd": 0.0,
                "passed": True,
            },
            "prog_pair_null": {
                "ate": 0.0,
                "eif_se_n": adj.FROZEN_R9_GATE6_CONFOUNDED_NULL_EIF_SE["prog_pair_null"],
                "ate_limit": max(3.2 * adj.FROZEN_R9_GATE6_CONFOUNDED_NULL_EIF_SE["prog_pair_null"], 0.065),
                "false_het_sd": 0.0,
                "passed": True,
            },
            "conf_reversal_gap": 0.0,
        },
        "text_note_order_and_boilerplate_invariance": {
            "boilerplate_shift": 0.001,
            "note_order_max_err": 0.0,
            "tol": 0.05,
        },
        "small_n_stability": {
            "binary": {
                "ate_err": 0.02,
                "eif_se_n": adj.FROZEN_R9_GATE6_SMALL_N_EIF_SE["binary"],
                "coh": 0.0,
                "passed": True,
            },
            "continuous": {
                "ate_err": 0.10,
                "eif_se_n": adj.FROZEN_R9_GATE6_SMALL_N_EIF_SE["continuous"],
                "coh": 0.0,
                "passed": True,
            },
        },
        "rmst_swap_and_horizon_equivariance": {
            "horizon_scale_norm_err": 0.0,
            "swap_norm_err": 0.0,
            "tol": 2e-3,
        },
        "high_dim_noise_do_no_harm_multiseed": {
            "strict_probe_seed": 0,
            "baseline_id": adj.FROZEN_R9_PROBE6_BASELINE_ID,
            "baseline_git_head": adj.FROZEN_R9_PROBE6_BASELINE_GIT_HEAD,
            "baseline_sha256": adj.FROZEN_R9_PROBE6_BASELINE_SHA256,
            "baseline_mean_pehe_clean": adj.FROZEN_R9_PROBE6_BASELINE_MEAN_PEHE_CLEAN,
            "baseline_mean_pehe_noisy": adj.FROZEN_R9_PROBE6_BASELINE_MEAN_PEHE_NOISY,
            "p_noise_added": 200,
            "vary_study_seed": True,
            "seeds": [0, 1, 2, 3, 4],
            "n_seeds": 5,
            "per_seed": per_seed,
            "mean_pehe_clean": 0.27,
            "mean_pehe_noisy": 0.33,
            "mean_flat_pehe": mean_flat,
            "mean_ate_err_clean": 0.05,
            "mean_ate_err_noisy": 0.06,
            "mean_eif_se_n": mean_eif,
            "all_ate_clean_ok": True,
            "all_ate_noisy_ok": True,
            "mean_ate_clean_ok": True,
            "mean_ate_noisy_ok": True,
            "all_ate_ok": True,
            "all_clean_nonflat_080": True,
            "mean_clean_nonflat_054_passed": True,
            "mean_clean_beats_base_passed": True,
            "all_noisy_nonflat_078": True,
            "mean_noisy_nonflat_068_passed": True,
            "mean_noisy_beats_base_078_passed": True,
            "n_seeds_noisy_le_068_flat": 5,
            "seeds_noisy_068_ge3_passed": True,
        },
    }
    probes: list[ProbeResult] = []
    for idx, pname in enumerate(adj.FROZEN_R9_GATE6_MANDATORY_PROBES):
        ok = True if all_pass else (idx != 0)
        probes.append(ProbeResult(name=pname, passed=ok, mandatory=True, details=details_by_name[pname]))
    return probes


def test_m2_adj_2_run_gate6_probes_uses_report_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.swarm_bench_v1.anti_cheating as ac

    fake_report = ProbeSuiteReport(
        passed=True,
        probes=_build_frozen_9_gate6_probes(all_pass=True),
    )
    monkeypatch.setattr(adj, "_build_estimator", lambda variant, overrides: object())
    monkeypatch.setattr(ac, "get_frozen_v35_base_probe6_baseline", lambda: {"baseline_id": "mock"})
    monkeypatch.setattr(ac, "run_r9_strict_invariance_probes", lambda est, *, baseline_probe6: fake_report)

    out = adj._run_gate6_probes("round9_unified", {}, commit_sha=_TEST_G6_COMMIT)
    assert out["passed"] is True
    assert out["n_passed"] == 9
    assert out["n_total"] == 9
    assert out["roster_verified"] is True
    assert out["evidence_verified"] is True
    assert out["commit_sha"] == _TEST_G6_COMMIT
    assert out["variant"] == "round9_unified"
    assert out["summary"]["passed"] is True


def test_m2_adj_1_full_arg_validate_and_strict_digest_invoked() -> None:
    calls: dict[str, Any] = {}

    class _MockPred:
        def __init__(self, *, fail_digest: bool = False) -> None:
            self.mu0 = np.array([0.2, 0.3], dtype=np.float64)
            self.mu1 = np.array([0.4, 0.6], dtype=np.float64)
            self.cate = self.mu1 - self.mu0
            self.ate = 0.25
            self.ate_se = 0.05
            self.ate_ci_low = 0.15
            self.ate_ci_high = 0.35
            self.propensity_q = None
            self._fail_digest = fail_digest
            self.extra = {
                "abstained": False,
                "point_estimate_withheld": False,
                "cate_abstained": False,
                "cate_abstention_reason": None,
                "selected_alpha": 0.5,
                "feasibility": {"ate_abstention_reasons": [], "empirical_support_status": "supported_point_identified"},
                "ctx_mu0_proj": [0.2, 0.3, 0.2, 0.3],
                "ctx_mu1_proj": [0.4, 0.6, 0.4, 0.6],
                "ctx_cate_proj": [0.2, 0.3, 0.2, 0.3],
                "ctx_ate_coherence_err": 0.0,
                "query_structural_supported": [True, True],
            }

        def validate(
            self,
            n_q: int,
            outcome_type: str,
            *,
            horizon: float | None = None,
            n_ctx: int | None = None,
            ctx_outcome_scale: float | None = None,
            a_ctx: Any = None,
            y_lo_ctx: Any = None,
            y_hi_ctx: Any = None,
            seed: int | None = None,
        ) -> None:
            calls["validate_kwargs"] = {
                "n_q": n_q,
                "n_ctx": n_ctx,
                "ctx_outcome_scale": ctx_outcome_scale,
                "has_a_ctx": a_ctx is not None,
                "has_y_lo": y_lo_ctx is not None,
                "has_y_hi": y_hi_ctx is not None,
                "seed": seed,
            }

        def digest(self, study_id: str, method_name: str, *, strict: bool = False) -> str:
            calls["digest_strict"] = strict
            if self._fail_digest:
                raise ValueError("forced strict digest failure")
            return "a" * 64

    study = FactualStudy(
        study_id="mock_s",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 0, 1, 1], dtype=np.int8),
        Y_ctx=np.array([0, 1, 0, 1], dtype=np.float64),
        n_q=2,
        X_manual_ctx=np.zeros((4, 2), dtype=np.float64),
        X_manual_q=np.zeros((2, 2), dtype=np.float64),
    )

    class _MockTruth:
        ate_pop = 0.25
        ate_query = 0.25
        outcome_scale = 0.5
        eif_se_n = 0.05
        horizon = None
        mu0_q = np.array([0.2, 0.3], dtype=np.float64)
        mu1_q = np.array([0.4, 0.6], dtype=np.float64)
        cate_q = np.array([0.2, 0.3], dtype=np.float64)
        sigma0_sq_q = np.array([0.1, 0.1], dtype=np.float64)
        sigma1_sq_q = np.array([0.1, 0.1], dtype=np.float64)
        metadata: dict[str, Any] = {"unsupported_query_mask": [False, False]}

    lw = _SynthLaw("syn_f1_bin", "f1_skewed_bin", "F1", "calibration_hte", "binary")
    rec_ok = adj._evaluate_single_prediction(
        law=lw,
        draw_idx=0,
        control_kind="factual",
        study=study,
        truth=_MockTruth(),
        pred=_MockPred(fail_digest=False),
        variant="round9_unified",
        runtime_sec=0.1,
        commit_sha="abc",
        study_digest="def",
    )
    assert rec_ok["validation"]["validate_ok"] is True
    assert rec_ok["validation"]["full_arg_validated"] is True
    assert rec_ok["validation"]["strict_digest_ok"] is True
    assert calls["digest_strict"] is True
    assert calls["validate_kwargs"]["has_y_lo"] is True
    assert calls["validate_kwargs"]["has_y_hi"] is True
    assert calls["validate_kwargs"]["seed"] == 0

    # Strict digest failure MUST flip validate_ok to False!
    rec_bad = adj._evaluate_single_prediction(
        law=lw,
        draw_idx=0,
        control_kind="factual",
        study=study,
        truth=_MockTruth(),
        pred=_MockPred(fail_digest=True),
        variant="round9_unified",
        runtime_sec=0.1,
        commit_sha="abc",
        study_digest="def",
    )
    assert rec_bad["validation"]["strict_digest_ok"] is False
    assert rec_bad["validation"]["validate_ok"] is False


def test_gate6_json_cli_populates_scorecard_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    laws, cand, base = _build_all_passing_suite(n_draws=4)
    for rec_c in cand.values():
        rec_c["commit_sha"] = _TEST_G6_COMMIT

    # 1. Both ProbeSuiteReport.summary_dict() map format AND list format normalize identically
    #    for the exact frozen 9-probe mandatory Gate 6 roster with raw provenance!
    rep = ProbeSuiteReport(
        passed=True,
        probes=_build_frozen_9_gate6_probes(all_pass=True),
    )
    g6_raw = dict(rep.summary_dict(), commit_sha=_TEST_G6_COMMIT, variant="round9_unified")
    g6_summary_path = tmp_path / "gate6_summary.json"
    g6_summary_path.write_text(json.dumps(g6_raw), encoding="utf-8")

    out_dir = tmp_path / "sweep_out"
    (out_dir / "jobs").mkdir(parents=True)
    # Write a couple of job JSONs to verify jobs_sha256_manifest.json emission
    (out_dir / "jobs" / "syn_f1_bin__d0__factual.json").write_text('{"job_key":"syn_f1_bin__d0__factual"}\n', encoding="utf-8")
    (out_dir / "jobs" / "syn_f1_bin__d1__factual.json").write_text('{"job_key":"syn_f1_bin__d1__factual"}\n', encoding="utf-8")

    def _fake_compute_dev_scorecard(
        cand_dir: Path,
        base_dir: Path | None = None,
        *,
        threshold_profile: str = "dev",
        gate6_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return adj.score_records(
            cand,
            base,
            laws=laws,
            threshold_profile=threshold_profile,
            gate6_report=gate6_report,
            cand_dir_str=str(cand_dir),
            base_dir_str=str(base_dir) if base_dir is not None else None,
        )

    monkeypatch.setattr(adj, "compute_dev_scorecard", _fake_compute_dev_scorecard)

    rc = adj.main(
        [
            "--score-only",
            "--output-dir",
            str(out_dir),
            "--gate6-json",
            str(g6_summary_path),
        ]
    )
    assert rc == 0

    sc_json = json.loads((out_dir / "scorecard.json").read_text(encoding="utf-8"))
    sc_md = (out_dir / "scorecard.md").read_text(encoding="utf-8")
    jman_path = out_dir / "jobs_sha256_manifest.json"
    assert jman_path.is_file()
    jman = json.loads(jman_path.read_text(encoding="utf-8"))
    assert jman["n_jobs"] == 2
    assert len(jman["aggregate_sha256"]) == 64
    assert sc_json["jobs_manifest_sha256"] == jman["aggregate_sha256"]
    assert f"**Jobs Manifest SHA-256:** `{jman['aggregate_sha256']}`" in sc_md

    g6 = sc_json["gates"]["gate6"]
    assert g6["passed"] is True
    assert g6["n_passed"] == 9
    assert g6["n_total"] == 9
    assert g6["roster_verified"] is True
    assert len(g6["source_sha256"]) == 64
    assert [p["name"] for p in g6["probes"]] == list(adj.FROZEN_R9_GATE6_MANDATORY_PROBES)
    assert (out_dir / "gate6_probes.json").exists()
    assert "| **Gate 6 (Invariance + Probe 6)** | `PASS` | 9/9 probes |" in sc_md
    assert "- **Gate 6 (`PASS`):** failed=[] (9/9 probes)" in sc_md
    assert "## Gate 6 Strict Invariance & Probe 6" in sc_md
    assert "| `treatment_swap_equivariance` | `True` | `PASS` |" in sc_md
    assert "| `high_dim_noise_do_no_harm_multiseed` | `True` | `PASS` |" in sc_md

    # List format (the written gate6_probes.json itself) also round-trips cleanly.
    reloaded = adj._load_gate6_json(out_dir / "gate6_probes.json")
    assert reloaded["passed"] is True
    assert reloaded["n_passed"] == 9
    assert reloaded["n_total"] == 9

    # 2. P1-03C: Reject Astra's exact non-mandatory unknown single-probe counterexample!
    with pytest.raises(ValueError, match="probe roster mismatch"):
        adj._normalize_gate6_report(
            {
                "passed": True,
                "probes": [{"name": "other", "mandatory": False, "passed": False, "details": {"x": 1}}],
            }
        )

    # 3. P1-03C: Reject missing probe (8/9), extra probe (10/9), and mandatory=False on any frozen probe!
    full_list = [
        {"name": p.name, "passed": p.passed, "mandatory": True, "details": dict(p.details)}
        for p in _build_frozen_9_gate6_probes(all_pass=True)
    ]
    with pytest.raises(ValueError, match="probe roster mismatch"):
        adj._normalize_gate6_report({"passed": True, "probes": full_list[:-1]})
    with pytest.raises(ValueError, match="probe roster mismatch"):
        adj._normalize_gate6_report(
            {
                "passed": True,
                "probes": full_list
                + [{"name": "extra_probe", "passed": True, "mandatory": True, "details": {"x": 1}}],
            }
        )
    bad_mand = [dict(p) for p in full_list]
    bad_mand[0]["mandatory"] = False
    with pytest.raises(ValueError, match="must have mandatory=True"):
        adj._normalize_gate6_report({"passed": True, "probes": bad_mand})

    # 4. P1-03C + P1-03D: Reject tampered Probe 6 baseline SHA-256, missing detail keys,
    #    mismatched commit_sha, error 999, Probe 6 baseline 999 / null rows / false accuracy,
    #    and missing raw commit_sha/variant (ZERO silent backfill)!
    bad_p6 = [dict(p, details=dict(p["details"])) for p in full_list]
    bad_p6[-1]["details"]["baseline_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="baseline_sha256 mismatch"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_p6, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    bad_det = [dict(p, details=dict(p["details"])) for p in full_list]
    bad_det[0]["details"] = {"only_bogus": 1}
    with pytest.raises(ValueError, match="missing required evidence keys"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_det, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    with pytest.raises(ValueError, match="commit_sha mismatch"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": full_list, "commit_sha": "a" * 40, "variant": "round9_unified"},
            expected_commit_sha="b" * 40,
        )

    # P1-03D Counterexample 1: Probe error 999 with unchanged passing Boolean -> REJECT!
    bad_err999 = [dict(p, details=json.loads(json.dumps(p["details"]))) for p in full_list]
    bad_err999[0]["details"]["by_outcome"]["binary"] = 999.0
    bad_err999[0]["details"]["max_norm_err"] = 999.0
    with pytest.raises(ValueError, match="contradicts recomputed numerical evidence"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_err999, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    # P1-03D Counterexample 2a: Probe 6 baseline numerical value 999 -> REJECT!
    bad_b999 = [dict(p, details=json.loads(json.dumps(p["details"]))) for p in full_list]
    bad_b999[-1]["details"]["baseline_mean_pehe_noisy"] = 999.0
    with pytest.raises(ValueError, match="baseline_mean_pehe_noisy"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_b999, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    # P1-03D Counterexample 2b: Probe 6 five null evidence rows -> REJECT!
    bad_null5 = [dict(p, details=json.loads(json.dumps(p["details"]))) for p in full_list]
    bad_null5[-1]["details"]["per_seed"] = [None] * 5
    with pytest.raises(ValueError, match="must be a mapping"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_null5, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    # P1-03D Counterexample 2c: Probe 6 false aggregate accuracy condition -> REJECT!
    bad_acc = [dict(p, details=json.loads(json.dumps(p["details"]))) for p in full_list]
    bad_acc[-1]["details"]["mean_noisy_beats_base_078_passed"] = False
    with pytest.raises(ValueError, match="contradicts recomputed evidence"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_acc, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    # P1-03D Counterexample 3: Missing raw commit_sha or variant even with expected identity supplied -> REJECT!
    with pytest.raises(ValueError, match="missing valid raw 40-hex 'commit_sha'"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": full_list, "variant": "round9_unified"},
            expected_commit_sha=_TEST_G6_COMMIT,
            expected_variant="round9_unified",
        )
    with pytest.raises(ValueError, match="missing valid raw 'variant'"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": full_list, "commit_sha": _TEST_G6_COMMIT},
            expected_commit_sha=_TEST_G6_COMMIT,
            expected_variant="round9_unified",
        )

    # 5. Fail closed when top-level 'passed' contradicts a failed mandatory probe.
    bad_pass = [
        {"name": p.name, "passed": p.passed, "mandatory": True, "details": dict(p.details)}
        for p in _build_frozen_9_gate6_probes(all_pass=False)
    ]
    bad_g6_path = tmp_path / "gate6_tampered.json"
    bad_g6_path.write_text(
        json.dumps(
            {
                "passed": True,
                "probes": bad_pass,
                "commit_sha": _TEST_G6_COMMIT,
                "variant": "round9_unified",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees with mandatory probes"):
        adj._load_gate6_json(bad_g6_path)

    # 6. Reject conflicting --run-gate6-probes and --gate6-json flags.
    with pytest.raises(ValueError, match="Pass at most one"):
        adj.main(
            [
                "--output-dir",
                str(out_dir),
                "--run-gate6-probes",
                "--gate6-json",
                str(g6_summary_path),
            ]
        )

    # 7. Audit #2e P1-03D Counterexamples:
    # (a) Jointly altering small_n binary ate_err=999 & eif_se_n=999 -> REJECT!
    bad_sm_ref = [dict(p, details=json.loads(json.dumps(p["details"]))) for p in full_list]
    bad_sm_ref[6]["details"]["binary"]["ate_err"] = 999.0
    bad_sm_ref[6]["details"]["binary"]["eif_se_n"] = 999.0
    with pytest.raises(ValueError, match="frozen public reference"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_sm_ref, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )
    # Also confounded_null reference SE tamper -> REJECT!
    bad_cn_ref = [dict(p, details=json.loads(json.dumps(p["details"]))) for p in full_list]
    bad_cn_ref[4]["details"]["rct_null"]["eif_se_n"] = 999.0
    bad_cn_ref[4]["details"]["rct_null"]["ate_limit"] = 3.2 * 999.0
    bad_cn_ref[4]["details"]["rct_null"]["ate"] = 999.0
    with pytest.raises(ValueError, match="frozen public reference"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_cn_ref, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    # (b) Query-batch nonzero component 5e-13 with max_err=0.0 -> REJECT!
    bad_qb = [dict(p, details=json.loads(json.dumps(p["details"]))) for p in full_list]
    bad_qb[3]["details"]["components"]["mu0"] = 5e-13
    bad_qb[3]["details"]["max_err"] = 0.0
    with pytest.raises(ValueError, match="inconsistent with exact components max"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_qb, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    # (c) Treatment-swap component tol + 5e-10 with max_norm_err == tol -> REJECT!
    bad_sw = [dict(p, details=json.loads(json.dumps(p["details"]))) for p in full_list]
    bad_sw[0]["details"]["by_outcome"]["binary"] = 1e-3 + 5e-10
    bad_sw[0]["details"]["max_norm_err"] = 1e-3
    with pytest.raises(ValueError, match="inconsistent with by_outcome max"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad_sw, "commit_sha": _TEST_G6_COMMIT, "variant": "round9_unified"}
        )

    # (d) Fractional probe counts 9.9 / 9.8 -> REJECT!
    with pytest.raises(ValueError, match="strict int"):
        adj._normalize_gate6_report(
            {
                "passed": True,
                "n_total": 9.9,
                "n_passed": 9.8,
                "probes": full_list,
                "commit_sha": _TEST_G6_COMMIT,
                "variant": "round9_unified",
            }
        )

    # (e) Mixed candidate commits across jobs (and Gate 6 vs jobs commit mismatch) -> REJECT!
    cand_mixed = {k: dict(v) for k, v in cand.items()}
    first_k = next(iter(cand_mixed))
    cand_mixed[first_k]["commit_sha"] = "a" * 40
    with pytest.raises(ValueError, match="Mixed or missing candidate commit_sha"):
        adj.score_records(cand_mixed, base, laws=laws, threshold_profile="dev", gate6_report=reloaded)

    cand_other = {k: dict(v, commit_sha="a" * 40) for k, v in cand.items()}
    with pytest.raises(ValueError, match="Gate 6 commit_sha mismatch vs candidate jobs"):
        adj.score_records(cand_other, base, laws=laws, threshold_profile="dev", gate6_report=reloaded)


def test_binary_logit_calibration_newton_kkt_polish_recovers_lbfgsb_abnormal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Damped 2x2 Newton-Raphson + KKT polish recovers from L-BFGS-B ABNORMAL line-search
    false failures while preserving exact degenerate=True detection on constant/non-finite arms."""
    rng = np.random.default_rng(42)
    z_true = rng.normal(0.0, 2.2, size=256)
    mu_hat = 1.0 / (1.0 + np.exp(-z_true))
    mu_star = 1.0 / (1.0 + np.exp(-(-0.15 + 0.8735 * z_true)))

    cal_ref = adj.binary_logit_calibration(mu_hat, mu_star)
    assert cal_ref["degenerate"] is False
    assert cal_ref["slope"] == pytest.approx(0.8735, abs=1e-4)

    # Simulate Fortran L-BFGS-B ABNORMAL status=2 (res.success=False) near optimum
    class _AbnormalRes:
        def __init__(self, x0: np.ndarray) -> None:
            self.success = False
            self.status = 2
            self.x = np.asarray(x0, dtype=np.float64) + 1e-3

    monkeypatch.setattr(adj, "minimize", lambda fn, x0, **kw: _AbnormalRes(x0))
    cal_polished = adj.binary_logit_calibration(mu_hat, mu_star)
    assert cal_polished["degenerate"] is False
    assert cal_polished["slope"] == pytest.approx(cal_ref["slope"], abs=1e-9)
    assert cal_polished["intercept"] == pytest.approx(cal_ref["intercept"], abs=1e-9)
    assert cal_polished["citl"] == pytest.approx(cal_ref["citl"], abs=1e-9)

    # Truly constant predictions while truth varies -> MUST still flag degenerate=True!
    cal_const = adj.binary_logit_calibration(np.full_like(mu_star, 0.5), mu_star)
    assert cal_const["degenerate"] is True

    # Non-finite predictions -> MUST flag degenerate=True with NaN slope!
    bad = mu_hat.copy()
    bad[0] = np.nan
    cal_nan = adj.binary_logit_calibration(bad, mu_star)
    assert cal_nan["degenerate"] is True
    assert math.isnan(cal_nan["slope"])

    # P1-05D: Failed CITL KKT check (citl_ok=False -> NaN CITL) MUST also set degenerate=True!
    real_min = adj.minimize
    call_state = {"idx": 0}
    orig_isfinite = math.isfinite

    def _citl_break_minimize(fn, x0, **kw):
        call_state["idx"] += 1
        if call_state["idx"] == 1:
            return real_min(fn, x0, **kw)

        class _Bad1D:
            success = False
            x = np.array([50.0], dtype=np.float64)

        return _Bad1D()

    def _block_1d_newton(val: float) -> bool:
        if call_state["idx"] >= 2:
            return False
        return orig_isfinite(val)

    monkeypatch.setattr(adj, "minimize", _citl_break_minimize)
    monkeypatch.setattr(adj.math, "isfinite", _block_1d_newton)
    cal_bad_citl = adj.binary_logit_calibration(mu_hat, mu_star)
    assert orig_isfinite(cal_bad_citl["slope"])
    assert math.isnan(cal_bad_citl["citl"])
    assert cal_bad_citl["degenerate"] is True


def test_p1_01f_dev_runner_rmst_normalized_horizon_full_arg_validate() -> None:
    """Audit #2f P1-01F: Dev runner `_ctx_bounds_for_validate` and `_evaluate_single_prediction`
    MUST use normalized RMST horizon membership (`t / H < 1.0 - 1e-12`), matching the
    estimator (`unified_v3.py` / `stratified_bounds.py`) across all horizon scales."""
    import types
    from oci.swarm_pipeline.schema import FactualStudy
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    est = UnifiedCausalPipelineV35.round9_unified(n_fold_jobs=1, neural_device="cpu")
    a_ctx = np.array([0, 1] * 8, dtype=np.int8)
    x_ctx = np.ones((16, 1), dtype=np.float64)
    x_q = np.ones((2, 1), dtype=np.float64)
    ev_all = np.ones(16, dtype=np.int8)

    cases: list[tuple[str, float, np.ndarray, np.ndarray, tuple[float, float] | None]] = [
        ("h_1e-30", 1e-30, np.full(16, 0.3 * 1e-30, dtype=np.float64), ev_all, (-0.5e-30, 0.5e-30)),
        ("h_1e-14", 1e-14, np.full(16, 0.3 * 1e-14, dtype=np.float64), ev_all, (-0.5e-14, 0.5e-14)),
        ("h_1e-12", 1e-12, np.full(16, 0.3 * 1e-12, dtype=np.float64), ev_all, (-0.5e-12, 0.5e-12)),
        ("h_1e-10", 1e-10, np.full(16, 0.3 * 1e-10, dtype=np.float64), ev_all, (-0.5e-10, 0.5e-10)),
        (
            "h_1e-6_near_horizon_5e-13",
            1e-6,
            np.full(16, 1e-6 - 5e-13, dtype=np.float64),
            ev_all,
            None,
        ),
        ("h_1.0", 1.0, np.full(16, 0.3, dtype=np.float64), ev_all, (-0.5, 0.5)),
        ("h_1000.0", 1000.0, np.full(16, 300.0, dtype=np.float64), ev_all, (-500.0, 500.0)),
    ]

    for label, h_val, ev_t, ev_ind, expected_manski in cases:
        study = FactualStudy(
            study_id=f"p1_01f_dev_{label}",
            outcome_type="rmst",
            modality="tabular_only",
            A_ctx=a_ctx,
            Y_ctx=ev_t.copy(),
            n_q=2,
            event_time_ctx=ev_t.copy(),
            event_indicator_ctx=ev_ind.copy(),
            rmst_horizon=h_val,
            X_manual_ctx=x_ctx,
            X_manual_q=x_q,
        )
        y_lo, y_hi = adj._ctx_bounds_for_validate(study)
        assert y_lo is not None and y_hi is not None
        # Observed events strictly below H * (1 - 1e-12) MUST have exact point bounds y_lo == y_hi
        assert np.allclose(y_lo, ev_t, rtol=1e-12, atol=0.0), label
        assert np.allclose(y_hi, y_lo, rtol=1e-12, atol=0.0), label

        pred = est.fit_predict(study, seed=0)
        if expected_manski is not None:
            mb = pred.extra["identification_bounds"]["manski_ate_bound"]
            assert math.isclose(float(mb[0]), expected_manski[0], rel_tol=1e-12, abs_tol=0.0), label
            assert math.isclose(float(mb[1]), expected_manski[1], rel_tol=1e-12, abs_tol=0.0), label

        law_stub = types.SimpleNamespace(
            law_id=f"synth_rmst_{label}",
            family_id="F4",
            stress_family="F4_small_n",
            evaluation_group="infeasible_trap",
            outcome_type="rmst",
            modality="tabular_only",
            structurally_identified=True,
            identification_status="structurally_identified_infeasible",
            ate_feasible=False,
            ate_infeasibility_kind="tiny_sample_size",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            has_unseen_capture_shift=False,
        )
        truth_stub = types.SimpleNamespace(
            horizon=h_val,
            outcome_scale=h_val,
            ate_pop=0.0,
            ate_query=0.0,
            eif_se_n=0.1 * h_val,
            mu0_q=np.zeros(2, dtype=np.float64),
            mu1_q=np.zeros(2, dtype=np.float64),
            cate_q=np.zeros(2, dtype=np.float64),
            metadata={},
        )
        rec = adj._evaluate_single_prediction(
            law=law_stub,
            draw_idx=0,
            control_kind="factual",
            study=study,
            truth=truth_stub,
            pred=pred,
            variant="round9_unified",
            runtime_sec=0.01,
            commit_sha=_TEST_G6_COMMIT,
            study_digest="0" * 64,
        )
        val = rec["validation"]
        assert val["full_arg_validated"] is True, (label, val)
        assert val["validate_ok"] is True, (label, val)
        assert val["validate_error"] is None, (label, val)
        assert val["strict_digest_ok"] is True, (label, val)
        assert val["state"] == "S1", (label, val)
        assert val["state_issues"] == [], (label, val)

    # Also verify normalized boundary parity: event at H * (1 - 5e-13) has t_norm >= 1 - 1e-12 -> censored at H
    h_b = 1e-6
    t_b = np.array([h_b * (1.0 - 5e-7), h_b * (1.0 - 5e-13), 1.5 * h_b], dtype=np.float64)
    st_b = FactualStudy(
        study_id="p1_01f_dev_boundary",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=np.array([0, 1, 0], dtype=np.int8),
        Y_ctx=np.minimum(t_b, h_b),
        n_q=1,
        event_time_ctx=t_b,
        event_indicator_ctx=np.array([1, 1, 1], dtype=np.int8),
        rmst_horizon=h_b,
        X_manual_ctx=np.ones((3, 1), dtype=np.float64),
        X_manual_q=np.ones((1, 1), dtype=np.float64),
    )
    ylo_b, yhi_b = adj._ctx_bounds_for_validate(st_b)
    assert ylo_b is not None and yhi_b is not None
    assert yhi_b[0] == ylo_b[0]  # t_norm = 1 - 5e-7 < 1 - 1e-12 -> observed
    assert yhi_b[1] == h_b       # t_norm = 1 - 5e-13 >= 1 - 1e-12 -> upper bound H
    assert ylo_b[2] == h_b and yhi_b[2] == h_b  # t >= H -> clipped to [H, H]


def test_m4_hotfix_rmst_inactive_lrt_diag_streams_strict_v3_and_zero_ulp_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4 Option-B 1-line serialization hotfix regression (`round3_components.py:4647`):
    on a small-n / low-censoring RMST study (< 12 pre-horizon censored rows) hitting the
    inactive `empty_out['lrt_diag']` early exit, `round9_unified` MUST pass full-arg
    `validate()` + strict v3 digest with `streams` populated AND preserve exact 0.0 ULP
    statistical invariance relative to omitting `streams`."""
    import types
    from oci.swarm_pipeline import unified_v3 as uv3_mod
    from oci.swarm_pipeline.schema import FactualStudy
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    rng = np.random.default_rng(20261227)
    n_ctx, n_q = 64, 12
    a_ctx = np.array([0, 1] * (n_ctx // 2), dtype=np.int8)
    x_ctx = rng.normal(0.0, 1.0, size=(n_ctx, 3))
    x_q = rng.normal(0.0, 1.0, size=(n_q, 3))
    lin = 0.45 + 0.15 * x_ctx[:, 0] - 0.10 * x_ctx[:, 1] + 0.18 * a_ctx
    ev_t = np.clip(lin + rng.normal(0.0, 0.08, size=n_ctx), 0.05, 0.95)
    # Strictly < 12 pre-horizon censored rows (only 6 censored) -> hits empty_out["lrt_diag"]
    ev_ind = np.ones(n_ctx, dtype=np.int8)
    ev_ind[:6] = 0
    h_val = 1.0

    study = FactualStudy(
        study_id="m4_hotfix_rmst_low_cens",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=a_ctx,
        Y_ctx=ev_t.copy(),
        n_q=n_q,
        event_time_ctx=ev_t.copy(),
        event_indicator_ctx=ev_ind.copy(),
        rmst_horizon=h_val,
        X_manual_ctx=x_ctx,
        X_manual_q=x_q,
    )

    est = UnifiedCausalPipelineV35.round9_unified(n_fold_jobs=1, neural_device="cpu")
    pred = est.fit_predict(study, seed=0)

    lrt = pred.extra.get("rmst_support_lrt_diag")
    assert isinstance(lrt, dict), f"Expected rmst_support_lrt_diag dict, got {lrt!r}"
    assert lrt["active"] is False
    assert lrt["streams"] == ["pool_surv", "arm_mkl_mart", "arm_l1_t88", "arm_lgb_t88"]

    # Must pass full-arg validate() and BOTH strict v2 & strict v3 digests cleanly
    y_lo, y_hi = adj._ctx_bounds_for_validate(study)
    pred.validate(
        study.n_q,
        study.outcome_type,
        horizon=h_val,
        n_ctx=study.n_ctx,
        ctx_outcome_scale=h_val,
        a_ctx=study.A_ctx,
        y_lo_ctx=y_lo,
        y_hi_ctx=y_hi,
        seed=0,
        n_folds=5,
    )
    dig_v3 = pred.digest(study.study_id, "round9_unified", version="v3", strict=True)
    dig_v2 = pred.digest(study.study_id, "round9_unified", version="v2", strict=True)
    assert isinstance(dig_v3, str) and len(dig_v3) == 64
    assert isinstance(dig_v2, str) and len(dig_v2) == 64

    # Also verify full adjudicator single-prediction path
    law_stub = types.SimpleNamespace(
        law_id="synth_m4_hotfix_rmst_low_cens",
        family_id="F5",
        stress_family="F5_negctrl",
        evaluation_group="clean_control",
        outcome_type="rmst",
        modality="tabular_only",
        structurally_identified=True,
        identification_status="identified_feasible",
        ate_feasible=True,
        ate_infeasibility_kind=None,
        cate_feasible=False,
        cate_is_null_or_underpowered=True,
        has_unseen_capture_shift=False,
    )
    truth_stub = types.SimpleNamespace(
        horizon=h_val,
        outcome_scale=h_val,
        ate_pop=0.18,
        ate_query=0.18,
        eif_se_n=0.05,
        mu0_q=np.full(n_q, 0.45, dtype=np.float64),
        mu1_q=np.full(n_q, 0.63, dtype=np.float64),
        cate_q=np.full(n_q, 0.18, dtype=np.float64),
        metadata={},
    )
    rec = adj._evaluate_single_prediction(
        law=law_stub,
        draw_idx=0,
        control_kind="factual",
        study=study,
        truth=truth_stub,
        pred=pred,
        variant="round9_unified",
        runtime_sec=0.01,
        commit_sha=_TEST_G6_COMMIT,
        study_digest="0" * 64,
    )
    assert rec["validation"]["full_arg_validated"] is True, rec["validation"]
    assert rec["validation"]["validate_ok"] is True, rec["validation"]
    assert rec["validation"]["strict_digest_ok"] is True, rec["validation"]

    # Verify exact 0.0 ULP statistical invariance vs pre-hotfix empty_out["lrt_diag"] (without "streams")
    orig_fn = uv3_mod.run_oof_rmst_censor_support_proposals

    def _pre_hotfix_wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_fn(*args, **kwargs)
        if isinstance(out.get("lrt_diag"), dict) and out["lrt_diag"].get("active") is False:
            out = dict(out)
            d_old = dict(out["lrt_diag"])
            d_old.pop("streams", None)
            out["lrt_diag"] = d_old
        return out

    monkeypatch.setattr(uv3_mod, "run_oof_rmst_censor_support_proposals", _pre_hotfix_wrapper)
    pred_old = est.fit_predict(study, seed=0)

    # Confirm exact historical strict v3 failure reproduces without "streams"
    with pytest.raises(ValueError, match="Missing required r9_pred_digest_v2 key: 'streams'"):
        pred_old.digest(study.study_id, "round9_unified", version="v3", strict=True)

    # Confirm exact 0.0 ULP bit-identical numerical predictions
    assert pred_old.ate == pred.ate or (math.isnan(pred_old.ate) and math.isnan(pred.ate))
    assert pred_old.ate_se == pred.ate_se or (math.isnan(pred_old.ate_se) and math.isnan(pred.ate_se))
    assert pred_old.ate_ci_low == pred.ate_ci_low or (
        math.isnan(pred_old.ate_ci_low) and math.isnan(pred.ate_ci_low)
    )
    assert pred_old.ate_ci_high == pred.ate_ci_high or (
        math.isnan(pred_old.ate_ci_high) and math.isnan(pred.ate_ci_high)
    )
    assert np.array_equal(pred_old.mu0, pred.mu0, equal_nan=True)
    assert np.array_equal(pred_old.mu1, pred.mu1, equal_nan=True)
    assert np.array_equal(pred_old.cate, pred.cate, equal_nan=True)
    for ck in ("ctx_mu0_proj", "ctx_mu1_proj", "ctx_cate_proj"):
        v_old = pred_old.extra.get(ck)
        v_new = pred.extra.get(ck)
        if v_new is None:
            assert v_old is None
        else:
            assert np.array_equal(
                np.asarray(v_old, dtype=np.float64),
                np.asarray(v_new, dtype=np.float64),
                equal_nan=True,
            )


def test_dev_sweep_script_zero_forbidden_references() -> None:
    src = Path(adj.__file__).read_text(encoding="utf-8")
    forbidden_pat = re.compile(
        r"sealed|tier2|numeric_notes_eval|retired|power_eval", flags=re.IGNORECASE
    )
    assert forbidden_pat.search(src) is None
