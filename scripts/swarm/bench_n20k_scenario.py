"""Standalone n_ctx=20,000 empirical scaling & theoretical-ceiling benchmark.

Tests strictly unmodified ``UnifiedCausalPipelineV2(use_neural_text=False)`` vs
``CrossFitDRRidgeBaseline`` on 3 clean binary scenarios at ``n_ctx = 20,000``,
``n_q = 2,000`` (``seed = 0``, CPU-only single-threaded BLAS):

1. ``clean_p6_linear_mod``: 5 confounders + 1 linear modifier (p = 6).
2. ``cluttered_p50_linear_mod``: same 5 confounders + 1 linear modifier + 44 noise cols (p = 50).
3. ``nonlinear_p20_single_mod``: 5 confounders + 1 nonlinear modifier (smooth threshold + quadratic)
   + 14 noise cols (p = 20).

Computes exact theoretical oracle ceilings on N_ref = 100,000 (EIF ATE SE,
oracle-support & full-generating-basis Cramer-Rao CATE PEHE/R^2 bounds,
clearly separated raw-linear specification diagnostic for nonlinear scenarios,
and Bayes Brier/KL/AUROC),
scores frozen predictions via ``benchmarks.swarm_bench_v1.metrics.score_prediction``,
and records isolated per-run peak RSS RAM and per-stage wall-clock timings.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.special import expit

from benchmarks.swarm_bench_v1.baselines import CrossFitDRRidgeBaseline
from benchmarks.swarm_bench_v1.metrics import score_prediction
from benchmarks.swarm_bench_v1.oracles import (
    binary_arm_oracles,
    exact_eif_ate_bounds,
    exact_logit_cramer_rao_cate_pehe,
)
from benchmarks.swarm_bench_v1.schema import FactualStudy, OracleTruth
import oci.swarm_pipeline.unified_v2 as u2_mod
from oci.swarm_pipeline.unified_v2 import UnifiedCausalPipelineV2

N_CTX_DEFAULT = 20_000
N_Q_DEFAULT = 2_000
N_REF_DEFAULT = 100_000

_BETA_E = np.array([0.55, -0.50, 0.45, -0.35, 0.35], dtype=np.float64)
_BETA_E = _BETA_E / np.linalg.norm(_BETA_E)  # exact logit SD = 1.0

_BETA_Y = np.array([0.55, 0.45, -0.45, 0.40, -0.35], dtype=np.float64)
_BETA_Y = _BETA_Y / np.linalg.norm(_BETA_Y)  # exact baseline logit SD = 1.0


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    description: str
    p: int
    nonlinear_modifier: bool
    seed: int


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        scenario_id="clean_p6_linear_mod",
        description="5 confounders + 1 linear modifier (p=6)",
        p=6,
        nonlinear_modifier=False,
        seed=20001,
    ),
    ScenarioSpec(
        scenario_id="cluttered_p50_linear_mod",
        description="5 confounders + 1 linear modifier + 44 noise cols (p=50)",
        p=50,
        nonlinear_modifier=False,
        seed=20002,
    ),
    ScenarioSpec(
        scenario_id="nonlinear_p20_single_mod",
        description="5 confounders + 1 nonlinear (threshold+quad) modifier + 14 noise cols (p=20)",
        p=20,
        nonlinear_modifier=True,
        seed=20003,
    ),
)


def _eval_dgp(X: np.ndarray, *, nonlinear_modifier: bool) -> dict[str, np.ndarray]:
    """Exact closed-form binary DGP with moderate confounding & single modifier."""
    Xc = X[:, :5]
    xm = X[:, 5]
    eta_e = Xc @ _BETA_E  # logit SD = 1.0 -> e ~ [0.10, 0.90], ESS ~ 74%
    prop = expit(eta_e)

    eta0 = -0.48 + Xc @ _BETA_Y  # mean(mu0) ~ 0.40, q05-q95 ~ [0.11, 0.76]
    if not nonlinear_modifier:
        mod_term = xm
        phi_oracle = np.column_stack([np.ones(len(X)), xm])
        phi_full_generating = np.column_stack([np.ones(len(X)), X])
    else:
        # Smooth threshold + quadratic single-modifier contrast, unit-variance standardized
        raw_t = np.tanh(1.8 * (xm - 0.3))
        raw_q = xm * xm - 1.0
        # Exact moments under xm ~ N(0, 1) (deterministic population constants)
        raw = raw_t + 0.35 * raw_q
        # Standardize cleanly with analytical/fixed constants matching N(0,1)
        mod_term = (raw - (-0.1846)) / 0.8736
        phi_oracle = np.column_stack([np.ones(len(X)), raw_t, raw_q])
        # Exact full-width generating basis containing all p raw features plus nonlinear modifier terms
        phi_full_generating = np.column_stack([np.ones(len(X)), X, raw_t, raw_q])

    # ATE ~ +7pp, SD(tau) ~ 9.2pp
    eta1 = eta0 + 0.34 + 0.48 * mod_term
    mu0 = expit(eta0)
    mu1 = expit(eta1)
    tau = mu1 - mu0
    return {
        "prop": prop,
        "mu0": mu0,
        "mu1": mu1,
        "cate": tau,
        "sigma0_sq": mu0 * (1.0 - mu0),
        "sigma1_sq": mu1 * (1.0 - mu1),
        "phi_oracle": phi_oracle,
        "phi_full_generating": phi_full_generating,
    }


def build_scenario(
    spec: ScenarioSpec,
    *,
    n_ctx: int = N_CTX_DEFAULT,
    n_q: int = N_Q_DEFAULT,
    n_ref: int = N_REF_DEFAULT,
) -> tuple[FactualStudy, OracleTruth, dict[str, Any]]:
    """Build factual study, exact oracle truth, and theoretical ceiling summary."""
    rng_ref = np.random.default_rng(spec.seed + 1000)
    X_ref = rng_ref.standard_normal((n_ref, spec.p))
    ev_ref = _eval_dgp(X_ref, nonlinear_modifier=spec.nonlinear_modifier)

    eif = exact_eif_ate_bounds(
        ev_ref["mu0"], ev_ref["mu1"], ev_ref["prop"],
        ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx,
    )
    # Exact joint logistic Fisher-information Cramer-Rao PEHE propagated through the
    # risk-difference Jacobian (parametric logit-oracle bound for the correctly specified
    # generating family, NOT a misspecified linear-RD projection).
    phi_base_oracle = np.column_stack([np.ones(n_ref), X_ref[:, :5]])
    pehe_cr_oracle = exact_logit_cramer_rao_cate_pehe(
        phi_base_oracle, ev_ref["phi_oracle"], ev_ref["prop"], ev_ref["mu0"], ev_ref["mu1"], n_ctx,
    )
    phi_raw_linear = np.column_stack([np.ones(n_ref), X_ref])
    phi_full_gen = ev_ref["phi_full_generating"]
    pehe_cr_full_generating = exact_logit_cramer_rao_cate_pehe(
        phi_full_gen, phi_full_gen, ev_ref["prop"], ev_ref["mu0"], ev_ref["mu1"], n_ctx,
    )
    # Specification diagnostic on the raw linear basis [1, X]:
    # On linear scenarios this equals pehe_cr_full_generating; on nonlinear scenarios it is
    # MISSPECIFIED and explicitly NOT a lower bound (its irreducible linear-RD projection error
    # is reported separately as spec_diagnostic_raw_linear_approx_rmse).
    spec_diag_raw_lin_fisher_rmse = exact_logit_cramer_rao_cate_pehe(
        phi_raw_linear, phi_raw_linear, ev_ref["prop"], ev_ref["mu0"], ev_ref["mu1"], n_ctx,
    )
    coef_lin_rd, _, _, _ = np.linalg.lstsq(phi_raw_linear, ev_ref["cate"], rcond=None)
    spec_diag_raw_lin_approx_rmse = float(np.sqrt(np.mean((ev_ref["cate"] - phi_raw_linear @ coef_lin_rd) ** 2)))
    pehe_cr_full_linear = pehe_cr_full_generating if not spec.nonlinear_modifier else None
    true_tau_sd = float(np.std(ev_ref["cate"]))
    var_tau = true_tau_sd * true_tau_sd

    # Sample context and query strictly independently from reference
    rng_data = np.random.default_rng(spec.seed)
    X_ctx = rng_data.standard_normal((n_ctx, spec.p))
    ev_ctx = _eval_dgp(X_ctx, nonlinear_modifier=spec.nonlinear_modifier)
    A_ctx = rng_data.binomial(1, ev_ctx["prop"]).astype(np.int64)
    p_y_ctx = np.where(A_ctx == 1, ev_ctx["mu1"], ev_ctx["mu0"])
    Y_ctx = rng_data.binomial(1, p_y_ctx).astype(np.float64)

    X_q = rng_data.standard_normal((n_q, spec.p))
    ev_q = _eval_dgp(X_q, nonlinear_modifier=spec.nonlinear_modifier)

    study = FactualStudy(
        study_id=spec.scenario_id,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j}" for j in range(spec.p)),
    )
    study.validate()

    truth = OracleTruth(
        study_id=spec.scenario_id,
        tier="n20k_stress_test",
        regime=spec.scenario_id,
        outcome_type="binary",
        modality="tabular_only",
        n_ctx=n_ctx,
        n_q=n_q,
        mu0_q=ev_q["mu0"],
        mu1_q=ev_q["mu1"],
        cate_q=ev_q["cate"],
        prop_q=ev_q["prop"],
        sigma0_sq_q=ev_q["sigma0_sq"],
        sigma1_sq_q=ev_q["sigma1_sq"],
        ate_pop=eif["ate_pop"],
        ate_query=float(np.mean(ev_q["cate"])),
        eif_var_pop=eif["eif_var_pop"],
        eif_se_n=eif["eif_se_n"],
        kappa_ess=eif["kappa_ess"],
        ess_n=eif["ess_n"],
        outcome_scale=1.0,
        cramer_rao_pehe=pehe_cr_oracle,
        active_manual_cols=(0, 1, 2, 3, 4, 5),
    )

    orac0 = binary_arm_oracles(ev_q["mu0"])
    orac1 = binary_arm_oracles(ev_q["mu1"])
    r2_cr_oracle = float(1.0 - (pehe_cr_oracle**2) / var_tau) if pehe_cr_oracle is not None else float("nan")
    r2_cr_full_gen = (
        float(1.0 - (pehe_cr_full_generating**2) / var_tau)
        if pehe_cr_full_generating is not None
        else float("nan")
    )
    r2_cr_full_lin = r2_cr_full_gen if not spec.nonlinear_modifier else None
    ceilings = {
        "n_ctx": n_ctx,
        "n_q": n_q,
        "p": spec.p,
        "nonlinear_modifier": spec.nonlinear_modifier,
        "prop_q05_q95": [float(np.quantile(ev_ref["prop"], 0.05)), float(np.quantile(ev_ref["prop"], 0.95))],
        "ess_fraction": float(eif["ess_n"] / n_ctx),
        "ess_n": float(eif["ess_n"]),
        "mu0_mean": float(np.mean(ev_ref["mu0"])),
        "mu0_q05_q95": [float(np.quantile(ev_ref["mu0"], 0.05)), float(np.quantile(ev_ref["mu0"], 0.95))],
        "ate_pop": float(eif["ate_pop"]),
        "eif_se_n": float(eif["eif_se_n"]),
        "true_cate_sd": true_tau_sd,
        # Exact parametric Cramer-Rao PEHE & R^2 bounds for the correctly specified generating family
        "cramer_rao_pehe_oracle": pehe_cr_oracle,
        "cramer_rao_r2_oracle": r2_cr_oracle,
        "cramer_rao_pehe_full_generating": pehe_cr_full_generating,
        "cramer_rao_r2_full_generating": r2_cr_full_gen,
        # Populated ONLY when raw linear [1, X] is correctly specified; None on nonlinear scenarios
        "cramer_rao_pehe_full_linear": pehe_cr_full_linear,
        "cramer_rao_r2_full_linear": r2_cr_full_lin,
        # Misspecified raw-linear specification diagnostic (explicitly NOT a lower bound when nonlinear)
        "spec_diagnostic_raw_linear_is_lower_bound": bool(not spec.nonlinear_modifier),
        "spec_diagnostic_raw_linear_fisher_var_rmse": spec_diag_raw_lin_fisher_rmse,
        "spec_diagnostic_raw_linear_approx_rmse": spec_diag_raw_lin_approx_rmse,
        "bayes_brier_mean": 0.5 * (orac0["bayes_brier"] + orac1["bayes_brier"]),
        "bayes_auroc_mean": 0.5 * (orac0["bayes_auroc"] + orac1["bayes_auroc"]),
    }
    return study, truth, ceilings


def _peak_rss_mb() -> float:
    # Linux ru_maxrss is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _run_single_worker(
    scenario_id: str,
    method: str,
    *,
    n_ctx: int,
    n_q: int,
    seed: int,
) -> dict[str, Any]:
    spec = {s.scenario_id: s for s in SCENARIOS}[scenario_id]
    study, truth, ceilings = build_scenario(spec, n_ctx=n_ctx, n_q=n_q)

    stage_times: dict[str, float] = {}

    if method == "crossfit_dr_ridge":
        est = CrossFitDRRidgeBaseline()
        t0 = time.perf_counter()
        pred = est.fit_predict(study, seed=seed)
        total_sec = float(time.perf_counter() - t0)
        extra_diag: dict[str, Any] = {}
    elif method == "unified_causal_pipeline_v2":
        est = UnifiedCausalPipelineV2(use_neural_text=False)

        # Non-invasive timing wrappers around v2 stages (does NOT modify unified_v2.py on disk)
        def _wrap_method(obj: Any, attr: str, key: str) -> Callable[..., Any]:
            orig = getattr(obj, attr)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                ts = time.perf_counter()
                out = orig(*args, **kwargs)
                stage_times[key] = stage_times.get(key, 0.0) + float(time.perf_counter() - ts)
                return out
            setattr(obj, attr, wrapped)
            return orig

        def _wrap_mod_fn(mod: Any, attr: str, key: str) -> Callable[..., Any]:
            orig = getattr(mod, attr)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                ts = time.perf_counter()
                out = orig(*args, **kwargs)
                stage_times[key] = stage_times.get(key, 0.0) + float(time.perf_counter() - ts)
                return out
            setattr(mod, attr, wrapped)
            return orig

        _wrap_method(est, "_fit_propensity_fold", "stage2a_propensity")
        _wrap_method(est, "_fit_arm_outcome_fold", "stage2b_arm_outcomes")
        _wrap_method(est, "_fit_cate_experts", "stage4a_cate_experts")
        _wrap_method(est, "_fit_pooled_midpoint", "stage5a_pooled_midpoint")
        orig_ate = _wrap_mod_fn(u2_mod, "_honest_ate_and_ci", "stage3_tmle_ate")
        orig_lofo = _wrap_mod_fn(u2_mod, "_lofo_stack_and_gate_cate", "stage4b_lofo_gate")
        orig_cal = _wrap_mod_fn(u2_mod, "_calibrate_and_reconstruct_arms", "stage5b_box_tmle_arms")
        try:
            t0 = time.perf_counter()
            pred = est.fit_predict(study, seed=seed)
            total_sec = float(time.perf_counter() - t0)
        finally:
            u2_mod._honest_ate_and_ci = orig_ate
            u2_mod._lofo_stack_and_gate_cate = orig_lofo
            u2_mod._calibrate_and_reconstruct_arms = orig_cal

        extra_diag = {
            k: (
                {wk: round(float(wv), 4) for wk, wv in v.items()}
                if isinstance(v, dict)
                else (float(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) else v)
            )
            for k, v in pred.extra.items()
        }
    else:
        raise ValueError(f"Unknown method: {method!r}")

    pred.validate(study.n_q, study.outcome_type)
    digest = pred.digest(study.study_id, est.name)
    scored = score_prediction(pred, truth, method_name=est.name, prediction_digest=digest)
    peak_rss_mb = _peak_rss_mb()

    tracked = sum(stage_times.values())
    if stage_times:
        stage_times["other_featurize_stack"] = max(0.0, total_sec - tracked)

    return {
        "scenario_id": spec.scenario_id,
        "description": spec.description,
        "method": est.name,
        "runtime_sec": total_sec,
        "peak_rss_mb": peak_rss_mb,
        "stage_times_sec": {k: round(v, 3) for k, v in stage_times.items()},
        "ceilings": ceilings,
        "metrics": scored,
        "v2_diagnostics": extra_diag,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="n_ctx=20,000 stress test for UnifiedCausalPipelineV2.")
    parser.add_argument("--n-ctx", type=int, default=N_CTX_DEFAULT)
    parser.add_argument("--n-q", type=int, default=N_Q_DEFAULT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/results_n20k_stress_test.json"),
    )
    parser.add_argument("--worker-scenario", default=None)
    parser.add_argument("--worker-method", default=None)
    args = parser.parse_args(argv)

    if args.worker_scenario is not None and args.worker_method is not None:
        res = _run_single_worker(
            args.worker_scenario,
            args.worker_method,
            n_ctx=args.n_ctx,
            n_q=args.n_q,
            seed=args.seed,
        )
        print("__JSON_RESULT__" + json.dumps(res, default=str))
        return 0

    all_results: list[dict[str, Any]] = []
    methods = ("crossfit_dr_ridge", "unified_causal_pipeline_v2")
    for spec in SCENARIOS:
        for method in methods:
            cmd = [
                sys.executable,
                __file__,
                "--n-ctx", str(args.n_ctx),
                "--n-q", str(args.n_q),
                "--seed", str(args.seed),
                "--worker-scenario", spec.scenario_id,
                "--worker-method", method,
            ]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            marker = "__JSON_RESULT__"
            payload = None
            for line in proc.stdout.splitlines():
                if line.startswith(marker):
                    payload = json.loads(line[len(marker):])
            if payload is None:
                raise RuntimeError(f"Worker failed to emit JSON for {spec.scenario_id}/{method}:\n{proc.stderr}")
            all_results.append(payload)
            m = payload["metrics"]
            c = payload["ceilings"]
            print(
                f"[{spec.scenario_id:24s} | {method:26s}] "
                f"t={payload['runtime_sec']:6.1f}s rss={payload['peak_rss_mb']:6.0f}MB | "
                f"ATE={m['ate_pred']:+.4f} (true {c['ate_pop']:+.4f}, err {m['ate_bias_pop']:+.4f}, "
                f"SE {m['ate_se_reported']:.4f} vs EIF {c['eif_se_n']:.4f}, cov={int(m['ate_ci_covered_pop'])}) | "
                f"PEHE={m['pehe']:.4f} (CR {c['cramer_rao_pehe_oracle']:.4f}) HS={m['het_skill']:+.3f} "
                f"R2={m['cate_r2']:+.3f} Sp={m['spearman']:+.3f} Qini={m['qini_ratio']:+.3f} Slp={m['cate_cal_slope']:.2f} | "
                f"ExBr={m['arm_excess_brier_mean']:.5f} AURr={m['arm_auroc_ratio_mean']:.3f} LSlp={m['arm_slope_logit_mean']:.3f} aECE={m['arm_ece_mean_norm']:.4f}",
                flush=True,
            )
            if payload["stage_times_sec"]:
                print(f"    stages: {payload['stage_times_sec']}", flush=True)
            if payload["v2_diagnostics"]:
                vd = payload["v2_diagnostics"]
                print(
                    f"    v2_diag: gamma_eb={vd.get('gamma_eb'):.4f} gamma_star={vd.get('gamma_star'):.4f} "
                    f"t_het={vd.get('t_het'):.2f} m_gate={vd.get('m_gate'):.2f} nu_het={vd.get('nu_het'):.1f} "
                    f"weights={vd.get('cate_weights')}",
                    flush=True,
                )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({"results": all_results}, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nSaved JSON to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
