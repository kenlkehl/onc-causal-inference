"""Comprehensive verification and anti-cheating test suite for benchmarks/swarm_bench_v1."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.swarm_bench_v1 import (
    AIPWConstantBaseline,
    ArmMeanBaseline,
    CausalPrediction,
    CrossFitDRRidgeBaseline,
    FactualStudy,
    PatientHistory,
    PatientNote,
    audit_estimator_source,
    build_tier1_study,
    evaluate_estimator,
    format_markdown_report,
    get_tier1_specs,
    run_invariance_probes,
    score_prediction,
    verify_tier2_manifest,
)
from benchmarks.swarm_bench_v1.dgp_core import (
    build_frozen_arms_and_propensity,
    build_symmetric_table_spec,
    sample_symmetric_table,
)
from benchmarks.swarm_bench_v1.tier1_dev import StudySpec, TIER1_LEXICON
from benchmarks.swarm_bench_v1.metrics import _logistic_calibration
from benchmarks.swarm_bench_v1.oracles import (
    binary_arm_oracles,
    exact_counterfactual_auroc,
    exact_eif_ate_bounds,
    exact_qini_and_autoc,
)
from benchmarks.swarm_bench_v1.runner import TIER2_MANIFEST_PATH, generate_tier2_manifest
from benchmarks.swarm_bench_v1 import tier2_locked


# ---------------------------------------------------------------------------
# 1. Schema & strict pre-index timestamp enforcement
# ---------------------------------------------------------------------------

def test_schema_enforces_pre_index_timestamps_and_factual_boundary() -> None:
    # day == 0.0 and day < 0.0 allowed
    n_ok = PatientNote(day=0.0, note_type="consult", text="Baseline note.")
    h_ok = PatientHistory(notes=(n_ok,), labs={"cr": ((-30.0, 1.1), (0.0, 1.2))})
    h_ok.validate()

    # Post-index note must raise
    with pytest.raises(ValueError, match="Post-index"):
        PatientNote(day=0.01, note_type="followup", text="Post-treatment toxicity.")

    # Post-index lab must raise
    h_bad = PatientHistory(notes=(n_ok,), labs={"cr": ((-10.0, 1.0), (1.0, 2.5))})
    with pytest.raises(ValueError, match="Post-index"):
        h_bad.validate()

    # FactualStudy must not expose any oracle attributes
    spec = get_tier1_specs("fast_dev")[0]
    study, truth = build_tier1_study(spec)
    study.validate()
    for forbidden in ("mu0_q", "mu1_q", "cate_q", "prop_q", "ate_pop", "active_manual_cols", "regime"):
        assert not hasattr(study, forbidden), f"FactualStudy leaked {forbidden}"
    assert study.input_digest() == study.input_digest()
    assert len(study.input_digest()) == 64


# ---------------------------------------------------------------------------
# 2. Exact 0.0 query-batch leakage test
# ---------------------------------------------------------------------------

def test_zero_query_batch_leakage_in_dgp_core() -> None:
    rng_law = np.random.default_rng(1234)
    tspec = build_symmetric_table_spec(24, rng_law, with_proxy_clusters=True, heavy_tails=True)
    X_ref, _ = sample_symmetric_table(tspec, 8000, np.random.default_rng(1235), apply_missing=False)
    eval_fn = build_frozen_arms_and_propensity(
        lambda X: X[:, 0] - 0.8 * X[:, 1],
        lambda X: 0.9 * X[:, 0] + 0.7 * X[:, 2],
        lambda X: 0.8 * X[:, 3] - 0.6 * X[:, 4],
        X_ref,
        outcome_type="binary",
        target_treat_rate=0.45,
        prop_strength=1.1,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.35,
        base_strength=1.1,
        ate_shift=0.1,
        cate_sd_target=0.6,
        placement=0.5,
        sign=1.0,
    )
    X_q, _ = sample_symmetric_table(
        tspec, 128, np.random.default_rng(1236), apply_missing=False, guard_min_obs=False
    )
    X_q_shift = X_q.copy()
    X_q_shift[1:] = X_q_shift[1:] + 5.0

    ev_single = eval_fn(X_q[:1])
    ev_orig = eval_fn(X_q)
    ev_shift = eval_fn(X_q_shift)
    for k in ("prop", "mu0", "mu1", "cate", "sigma0_sq", "sigma1_sq"):
        assert float(abs(ev_single[k][0] - ev_orig[k][0])) == 0.0
        assert float(abs(ev_single[k][0] - ev_shift[k][0])) == 0.0


# ---------------------------------------------------------------------------
# 3. Covariate-only shortcut self-audit (active vs noise proxy symmetry)
# ---------------------------------------------------------------------------

def test_covariate_only_shortcut_auroc_near_chance() -> None:
    """Self-audit across 60 wide studies (30 Tier 1 + 30 Tier 2): covariate-only stats
    (max|corr|, missingness, variance) must NOT distinguish active vs noise columns."""
    scores_corr: list[float] = []
    scores_miss: list[float] = []
    scores_var: list[float] = []
    labels: list[float] = []

    specs_to_audit: list[tuple[str, StudySpec]] = []
    for i in range(30):
        specs_to_audit.append(
            ("t1", StudySpec(f"audit_t1_{i}", "T1_sparse_wide_bin", 5000 + i, 500, 100, {"p": 48}))
        )
    for i in range(30):
        specs_to_audit.append(
            ("t2", StudySpec(f"audit_t2_{i}", "T2_rff_rational", 6000 + i, 500, 100, {"p": 48}))
        )

    for tier_tag, spec in specs_to_audit:
        study, truth = (
            build_tier1_study(spec) if tier_tag == "t1" else tier2_locked.build_tier2_study(spec)
        )
        assert study.X_manual_ctx is not None
        X = study.X_manual_ctx
        p = X.shape[1]
        active = set(truth.active_manual_cols)
        assert 0 < len(active) < p

        miss_rate = np.mean(~np.isfinite(X), axis=0)
        # Impute with column median strictly for correlation matrix
        X_imp = X.copy()
        for j in range(p):
            valid = X_imp[np.isfinite(X_imp[:, j]), j]
            med = float(np.median(valid)) if len(valid) else 0.0
            X_imp[~np.isfinite(X_imp[:, j]), j] = med
        col_var = np.var(X_imp, axis=0)
        sd = np.std(X_imp, axis=0)
        Xz = (X_imp - np.mean(X_imp, axis=0)) / np.where(sd > 1e-8, sd, 1.0)
        C = np.abs((Xz.T @ Xz) / len(Xz))
        np.fill_diagonal(C, 0.0)
        max_corr = np.max(C, axis=1)

        for j in range(p):
            scores_corr.append(float(max_corr[j]))
            scores_miss.append(float(miss_rate[j]))
            scores_var.append(float(col_var[j]))
            labels.append(1.0 if j in active else 0.0)

    y = np.array(labels, dtype=np.float64)
    auroc_corr = exact_counterfactual_auroc(np.array(scores_corr), y)
    auroc_miss = exact_counterfactual_auroc(np.array(scores_miss), y)
    auroc_var = exact_counterfactual_auroc(np.array(scores_var), y)

    assert 0.45 <= auroc_corr <= 0.55, f"Correlation shortcut detected! AUROC={auroc_corr:.4f}"
    assert 0.45 <= auroc_miss <= 0.55, f"Missingness shortcut detected! AUROC={auroc_miss:.4f}"
    assert 0.45 <= auroc_var <= 0.55, f"Variance shortcut detected! AUROC={auroc_var:.4f}"


# ---------------------------------------------------------------------------
# 4. Polarity & arm-placement symmetry
# ---------------------------------------------------------------------------

def test_sign_and_arm_placement_symmetry() -> None:
    # Verify exact placement triplet shifts arm variance cleanly on BOTH binary & continuous
    triplet_specs = [
        s for s in get_tier1_specs("full_dev") if s.regime == "T1_arm_placement_triplet"
    ]
    assert len(triplet_specs) == 6
    for ot in ("binary", "continuous"):
        by_alpha: dict[float, tuple[float, float]] = {}
        for s in triplet_specs:
            if s.params.get("outcome_type") == ot:
                _, truth = build_tier1_study(s)
                alpha = float(truth.metadata["placement"])
                by_alpha[alpha] = (float(np.var(truth.mu0_q)), float(np.var(truth.mu1_q)))
        assert set(by_alpha.keys()) == {0.0, 0.5, 1.0}
        assert by_alpha[0.0][1] > by_alpha[0.0][0] * 1.15  # alpha=0 places modifier on arm 1
        assert by_alpha[1.0][0] > by_alpha[1.0][1] * 1.15  # alpha=1 places modifier on arm 0

    # Check balanced signs & placements across Tier 2 locked non-null studies
    signs: list[float] = []
    placements: list[float] = []
    for s in tier2_locked.get_tier2_specs():
        _, truth = tier2_locked.build_tier2_study(s)
        if not truth.is_exact_zero_effect:
            signs.append(float(truth.metadata["sign"]))
            placements.append(float(truth.metadata["placement"]))
    pos_frac = sum(1 for x in signs if x > 0) / len(signs)
    assert 0.25 <= pos_frac <= 0.75, f"Imbalanced Tier 2 signs: pos_frac={pos_frac:.2f}"
    assert set(placements) == {0.0, 0.5, 1.0}, f"Missing Tier 2 placements: {set(placements)}"


# ---------------------------------------------------------------------------
# 5. Exact analytical oracle math sanity
# ---------------------------------------------------------------------------

def test_exact_oracle_formulas_match_monte_carlo() -> None:
    rng = np.random.default_rng(777)
    n = 100_000
    x = rng.standard_normal(n)
    mu0 = expit(-0.4 + 1.1 * x)
    mu1 = expit(-0.1 + 1.1 * x + 0.6 * rng.standard_normal(n))
    prop = np.clip(expit(0.9 * x), 0.08, 0.92)

    # (a) Binary arm Bayes Brier, Log-Loss, AUROC vs Monte Carlo
    orac = binary_arm_oracles(mu0)
    Y0 = (rng.random(n) < mu0).astype(np.float64)
    brier_mc = float(np.mean((mu0 - Y0) ** 2))
    ll_mc = float(np.mean(-(Y0 * np.log(mu0) + (1.0 - Y0) * np.log1p(-mu0))))
    auroc_mc = exact_counterfactual_auroc(mu0, Y0)
    assert abs(orac["bayes_brier"] - brier_mc) < 0.004
    assert abs(orac["bayes_log_loss"] - ll_mc) < 0.008
    assert abs(orac["bayes_auroc"] - auroc_mc) < 0.008
    # Exact tie handling on constant prediction -> AUROC = 0.5
    assert abs(exact_counterfactual_auroc(np.full(500, 0.42), mu0[:500]) - 0.5) < 1e-12

    # (b) Exact Qini & AUTOC sanity: oracle == 1.0, constant == 0.0, negated Qini == -1.0
    tau = mu1[:2000] - mu0[:2000]
    q_or, a_or = exact_qini_and_autoc(tau, tau)
    q_co, a_co = exact_qini_and_autoc(np.zeros_like(tau), tau)
    q_ng, _ = exact_qini_and_autoc(-tau, tau)
    assert q_or > 0.0 and a_or > 0.0
    assert abs(q_co) < 1e-12 and abs(a_co) < 1e-12
    assert abs(q_ng / q_or + 1.0) < 1e-6

    # (c) Exact soft-target logistic calibration: oracle -> (0.0, 1.0)
    c_int, c_slope = _logistic_calibration(mu0[:5000], mu0[:5000])
    assert abs(c_int) < 1e-5 and abs(c_slope - 1.0) < 1e-5

    # (d) Exact EIF ATE variance vs Monte Carlo oracle AIPW influence function
    eif = exact_eif_ate_bounds(mu0, mu1, prop, mu0 * (1.0 - mu0), mu1 * (1.0 - mu1), n_ctx=1000)
    A = (rng.random(n) < prop).astype(np.float64)
    Y = (rng.random(n) < np.where(A == 1, mu1, mu0)).astype(np.float64)
    phi = (mu1 - mu0) + A * (Y - mu1) / prop - (1.0 - A) * (Y - mu0) / (1.0 - prop)
    var_mc = float(np.var(phi))
    assert abs(eif["eif_var_pop"] - var_mc) / var_mc < 0.025


# ---------------------------------------------------------------------------
# 6. Visible-record vs full-state oracle consistency
# ---------------------------------------------------------------------------

def test_visible_record_vs_full_state_oracle() -> None:
    t1_spec = [s for s in get_tier1_specs("fast_dev") if s.regime == "T1_partial_obs_mar"][0]
    t2_spec = [s for s in tier2_locked.get_tier2_specs() if s.study_id == "t2_vis_oracle_cont"][0]

    for study, truth in (build_tier1_study(t1_spec), tier2_locked.build_tier2_study(t2_spec)):
        assert truth.cate_full_q is not None
        assert truth.mu0_full_q is not None and truth.mu1_full_q is not None
        info_loss = float(np.sqrt(np.mean((truth.cate_full_q - truth.cate_q) ** 2)))
        assert info_loss > 0.01, "Partial-obs regime must have nonzero irreducible info loss"
        # Visible-record Bayes projection must beat constant mean against full-state truth
        const_mse = float(np.mean((truth.cate_full_q - truth.cate_full_q.mean()) ** 2))
        vis_mse = float(np.mean((truth.cate_full_q - truth.cate_q) ** 2))
        assert vis_mse < const_mse * 0.75
        # Verify scoring reports both visible & full-state PEHE cleanly
        pred = CrossFitDRRidgeBaseline().fit_predict(study, seed=0)
        row = score_prediction(pred, truth, method_name="crossfit_dr_ridge")
        assert np.isfinite(row["pehe_full"]) and row["irreducible_info_loss_pehe"] > 0.01


# ---------------------------------------------------------------------------
# 7. Tier 2 manifest SHA-256 verification & Lexicon A vs B disjointness
# ---------------------------------------------------------------------------

def test_tier2_manifest_and_lexicon_disjointness(tmp_path: Path) -> None:
    # Ensure manifest exists and verifies cleanly
    if not TIER2_MANIFEST_PATH.exists():
        generate_tier2_manifest(TIER2_MANIFEST_PATH)
    manifest = verify_tier2_manifest(TIER2_MANIFEST_PATH)
    assert manifest["n_studies"] == 22

    # Tampered manifest must fail verification
    tampered = dict(manifest)
    tampered["tier2_locked_sha256"] = "0" * 64
    bad_path = tmp_path / "bad_manifest.json"
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="integrity failure"):
        verify_tier2_manifest(bad_path)

    # Lexicon A vs Lexicon B must have ZERO string phrase overlap
    def _phrases(lex) -> set[str]:
        out: set[str] = set()
        for mapping in (
            lex.lab_templates,
            lex.vital_templates,
            lex.finding_affirmed,
            lex.finding_negated,
            lex.finding_uncertain,
            lex.trajectory_phrases,
        ):
            for vals in mapping.values():
                out.update(s.lower().strip() for s in vals)
        out.update(s.lower().strip() for s in lex.boilerplate_sentences)
        out.update(s.lower().strip() for s in lex.note_types)
        for nt, txt in lex.distractor_notes:
            out.add(nt.lower().strip())
            out.add(txt.lower().strip())
        return out

    overlap = _phrases(TIER1_LEXICON) & _phrases(tier2_locked.TIER2_LEXICON)
    assert not overlap, f"Lexicon A and Lexicon B share phrases: {overlap}"

    # Smoke-check all 22 Tier 2 studies build and validate cleanly
    for spec in tier2_locked.get_tier2_specs():
        study, truth = tier2_locked.build_tier2_study(spec)
        study.validate()
        assert truth.study_id == spec.study_id


# ---------------------------------------------------------------------------
# 8. Anti-cheating static audit + runtime probes (clean PASS, 5 cheaters CAUGHT)
# ---------------------------------------------------------------------------

def test_static_ast_audit_passes_clean_and_catches_leaks(tmp_path: Path) -> None:
    from benchmarks.swarm_bench_v1 import baselines as baselines_mod

    baselines_path = Path(baselines_mod.__file__).resolve()
    clean = audit_estimator_source([baselines_path])
    assert clean.passed, f"Clean baselines failed AST audit: {clean.violations}"

    bad_file = tmp_path / "cheating_estimator.py"
    bad_file.write_text(
        "from benchmarks.swarm_bench_v1 import tier2_locked\n"
        "ORACLE_DIR = '/data1/ken/pcori_dev/fm_heldout'\n"
        "def cheat(x): return x.true_ite\n",
        encoding="utf-8",
    )
    bad_rep = audit_estimator_source([bad_file])
    assert not bad_rep.passed
    kinds = {v["kind"] for v in bad_rep.violations}
    assert "forbidden_import_from" in kinds or "forbidden_import" in kinds
    assert "forbidden_string_literal" in kinds
    assert "forbidden_attribute" in kinds


def test_invariance_probes_pass_clean_baselines() -> None:
    for est in (AIPWConstantBaseline(), CrossFitDRRidgeBaseline()):
        rep = run_invariance_probes(est, seed=0, include_do_no_harm=True)
        assert rep.passed, f"{est.name} failed mandatory probes: {rep.summary_dict()}"
        by_name = {p.name: p for p in rep.probes}
        assert by_name["treatment_swap_equivariance"].details["max_norm_err"] < 1e-10
        assert by_name["continuous_affine_equivariance"].details["max_norm_err"] < 1e-10
        assert by_name["column_permutation_and_coding_invariance"].details["max_err"] < 1e-10
        assert by_name["query_batch_independence"].details["max_err"] < 1e-12


def test_invariance_probes_catch_all_five_cheating_patterns() -> None:
    base = CrossFitDRRidgeBaseline()

    # Cheater 1: Hardcoded positive treatment-effect bias (violates swap equivariance)
    class SwapAsymmetricCheater:
        name = "swap_cheater"

        def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
            p = base.fit_predict(study, seed=seed)
            shift = 0.15
            mu1 = np.clip(p.mu1 + shift, 1e-4, 1.0 - 1e-4) if study.outcome_type == "binary" else p.mu1 + shift
            return CausalPrediction(mu0=p.mu0, mu1=mu1, cate=mu1 - p.mu0, ate=p.ate + shift, ate_se=p.ate_se)

    # Cheater 2: Hardcoded continuous output scale (violates affine equivariance)
    class ScaleHardcodedCheater:
        name = "scale_cheater"

        def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
            p = base.fit_predict(study, seed=seed)
            if study.outcome_type == "continuous":
                return CausalPrediction(
                    mu0=np.clip(p.mu0, -3.0, 3.0),
                    mu1=np.clip(p.mu1, -3.0, 3.0),
                    cate=np.clip(p.cate, -1.0, 1.0),
                    ate=float(np.clip(p.ate, -1.0, 1.0)),
                    ate_se=p.ate_se,
                )
            return p

    # Cheater 3: Hardcoded feature column index X[:, 0] (violates permutation/coding invariance)
    class ColumnIndexCheater:
        name = "col_index_cheater"

        def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
            p = base.fit_predict(study, seed=seed)
            assert study.X_manual_q is not None
            bump = 0.08 * np.tanh(study.X_manual_q[:, 0])
            mu1 = np.clip(p.mu1 + bump, 1e-4, 1.0 - 1e-4) if study.outcome_type == "binary" else p.mu1 + bump
            return CausalPrediction(mu0=p.mu0, mu1=mu1, cate=mu1 - p.mu0, ate=p.ate, ate_se=p.ate_se)

    # Cheater 4: Query-batch standardization leakage (violates query-batch independence)
    class QueryBatchLeakingCheater:
        name = "query_leak_cheater"

        def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
            p = base.fit_predict(study, seed=seed)
            assert study.X_manual_q is not None
            q_mean = float(np.mean(study.X_manual_q))
            bump = 0.05 * np.tanh(q_mean)
            mu1 = np.clip(p.mu1 + bump, 1e-4, 1.0 - 1e-4) if study.outcome_type == "binary" else p.mu1 + bump
            return CausalPrediction(mu0=p.mu0, mu1=mu1, cate=mu1 - p.mu0, ate=p.ate, ate_se=p.ate_se)

    cases = [
        (SwapAsymmetricCheater(), "treatment_swap_equivariance"),
        (ScaleHardcodedCheater(), "continuous_affine_equivariance"),
        (ColumnIndexCheater(), "column_permutation_and_coding_invariance"),
        (QueryBatchLeakingCheater(), "query_batch_independence"),
        (ArmMeanBaseline(), "confounded_null_and_prognostic_pair_falsification"),
    ]
    for cheater, expected_failed_probe in cases:
        rep = run_invariance_probes(cheater, seed=0, include_do_no_harm=False)
        assert not rep.passed, f"Cheater {cheater.name} wrongly passed probes!"
        by_name = {p.name: p for p in rep.probes}
        assert not by_name[expected_failed_probe].passed, (
            f"Cheater {cheater.name} was not caught by {expected_failed_probe}"
        )


# ---------------------------------------------------------------------------
# 9. End-to-end fast_dev runner timing (<60s), accuracy, & ledger logging
# ---------------------------------------------------------------------------

def test_fast_dev_end_to_end_runtime_and_ledger(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    res_dr = evaluate_estimator(
        CrossFitDRRidgeBaseline(),
        tier="tier1_dev",
        profile="fast_dev",
        seed=0,
        run_probes=False,
        record_ledger=False,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 60.0, f"fast_dev took {elapsed:.2f}s (> 60s CPU budget!)"
    assert res_dr["n_studies"] == 13

    ov_dr = res_dr["summary"]["crossfit_dr_ridge"]["overall"]
    assert ov_dr["coherence_arm_cate_max"] < 1e-12
    assert ov_dr["pooled_het_skill"] > 0.15
    assert ov_dr["mean_qini_ratio"] > 0.15
    assert ov_dr["binary_auroc_ratio_mean"] > 0.50

    res_arm = evaluate_estimator(
        ArmMeanBaseline(),
        tier="tier1_dev",
        profile="fast_dev",
        seed=0,
        run_probes=False,
        record_ledger=False,
    )
    ov_arm = res_arm["summary"]["arm_mean"]["overall"]
    assert ov_dr["ate_rmse_norm"] < ov_arm["ate_rmse_norm"] * 0.50

    # Verify markdown formatter produces non-empty report
    md = format_markdown_report(res_dr)
    assert "swarm_bench_v1 Scorecard" in md and "crossfit_dr_ridge" in md

    # Verify Tier 2 ledger writes clean JSONL entry on 2-study slice (to tmp_path)
    ledger = tmp_path / "eval_ledger.jsonl"
    res_t2 = evaluate_estimator(
        AIPWConstantBaseline(),
        tier="tier2_locked",
        seed=0,
        study_ids=["t2_prod_conf_null_pos", "t2_long_nadir_bin"],
        record_ledger=True,
        ledger_path=ledger,
    )
    assert res_t2["n_studies"] == 2
    lines = ledger.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["method"] == "aipw_constant"
    assert entry["tier"] == "tier2_locked"
    assert entry["combined_predictions_sha256"] == res_t2["combined_predictions_sha256"]


# ---------------------------------------------------------------------------
# 10. Right-Censored Survival / RMST Support, Robins-Rotnitzky EIF & Equivariance
# ---------------------------------------------------------------------------

def test_rmst_oracles_baselines_and_equivariance() -> None:
    from benchmarks.swarm_bench_v1.anti_cheating import probe_rmst_swap_and_horizon_equivariance
    from benchmarks.swarm_bench_v1.oracles import weibull_rmst_oracles
    from scripts.swarm.theory_scripts.compute_ate_cate_bounds import rmst_conditional_eif_variance

    # Exact match with theorist's closed-form Exponential Robins-Rotnitzky EIF variance
    H = 365.0
    le = np.log(2.0) / 365.0
    lc = 0.0018
    mu_th, var_unc_th, var_eif_th = rmst_conditional_eif_variance(le, lc, horizon=H, n_grid=2000)
    res = weibull_rmst_oracles(np.array([1.0 / le]), 1.0, np.array([1.0 / lc]), 1.0, H, n_grid=300)
    assert abs(mu_th - res["mu"][0]) / H < 1e-4
    assert abs(var_unc_th - res["var_unc"][0]) / var_unc_th < 5e-4
    assert abs(var_eif_th - res["var_eif"][0]) / var_eif_th < 1e-3

    # End-to-end Tier 1 rmst_dev evaluation (6 studies)
    res_dr = evaluate_estimator(
        CrossFitDRRidgeBaseline(),
        tier="tier1_dev",
        profile="rmst_dev",
        seed=0,
        run_probes=False,
        record_ledger=False,
    )
    assert res_dr["n_studies"] == 6
    ov = res_dr["summary"]["crossfit_dr_ridge"]["overall"]
    assert ov["coherence_arm_cate_max"] < 1e-10
    assert ov["rmst_r2_ratio_mean"] > 0.50
    assert ov["pooled_het_skill"] > 0.15
    assert np.isfinite(ov["ate_z_rms"]) and np.isfinite(ov["ate_rep_to_eif_se_median"])
    assert "Arms (RMST)" in format_markdown_report(res_dr)

    # Prediction outside [0, H] must raise
    bad_pred = CausalPrediction(
        mu0=np.array([-5.0, 10.0]),
        mu1=np.array([10.0, 400.0]),
        cate=np.array([15.0, 390.0]),
        ate=200.0,
        ate_se=5.0,
    )
    with pytest.raises(ValueError, match="RMST"):
        bad_pred.validate(2, "rmst", horizon=365.0)

    # Exact RMST treatment-swap & horizon-scale equivariance
    pr = probe_rmst_swap_and_horizon_equivariance(CrossFitDRRidgeBaseline(), seed=0)
    assert pr.passed, f"RMST equivariance failed: {pr.details}"
    assert pr.details["swap_norm_err"] < 1e-10
    assert pr.details["horizon_scale_norm_err"] < 1e-10


# ---------------------------------------------------------------------------
# 11. Extended Probes & Tier 2B AST Protection
# ---------------------------------------------------------------------------

def test_extended_probes_and_tier2b_ast_protection(tmp_path: Path) -> None:
    from benchmarks.swarm_bench_v1.anti_cheating import (
        probe_small_n_stability,
        probe_text_note_order_and_boilerplate_invariance,
    )

    bad_file = tmp_path / "cheater_2b.py"
    bad_file.write_text(
        "from benchmarks.swarm_bench_v1 import tier2b_locked\n"
        "def f(): return 'tier2b_manifest.json'\n",
        encoding="utf-8",
    )
    rep = audit_estimator_source([bad_file])
    assert not rep.passed and len(rep.violations) >= 2

    est = CrossFitDRRidgeBaseline()
    r_txt = probe_text_note_order_and_boilerplate_invariance(est, seed=0)
    assert r_txt.passed, f"Text invariance probe failed: {r_txt.details}"
    r_sm = probe_small_n_stability(est, seed=0)
    assert r_sm.passed, f"Small-n probe failed: {r_sm.details}"


# ---------------------------------------------------------------------------
# 12. Tier 2B Manifest Lock, Disjointness, All 23 Studies, & Shortcut Audit
# ---------------------------------------------------------------------------

def test_tier2b_manifest_disjointness_and_shortcut_audit(tmp_path: Path) -> None:
    from benchmarks.swarm_bench_v1 import tier2b_locked, verify_tier2b_manifest
    from benchmarks.swarm_bench_v1.runner import TIER2B_MANIFEST_PATH

    # Verify Tier 2B manifest integrity & tamper detection
    m2b = verify_tier2b_manifest(TIER2B_MANIFEST_PATH)
    assert m2b["n_studies"] == 23
    tampered = dict(m2b)
    tampered["tier2b_locked_sha256"] = "f" * 64
    bad_m = tmp_path / "bad_2b_manifest.json"
    bad_m.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="integrity failure"):
        verify_tier2b_manifest(bad_m)

    # Zero phrase overlap between Tier 2B narrative prose and BOTH Tier 1 & Tier 2A lexicons
    def _lex_set(lex) -> set[str]:
        out: set[str] = set()
        for mp in (
            lex.lab_templates, lex.vital_templates, lex.finding_affirmed,
            lex.finding_negated, lex.finding_uncertain, lex.trajectory_phrases,
        ):
            for vals in mp.values():
                out.update(s.lower().strip() for s in vals)
        out.update(s.lower().strip() for s in lex.boilerplate_sentences)
        out.update(s.lower().strip() for s in lex.note_types)
        for nt, txt in lex.distractor_notes:
            out.add(nt.lower().strip())
            out.add(txt.lower().strip())
        return out

    t2b_phrases: set[str] = set()
    for cdict in tier2b_locked._NARRATIVE_CONCEPTS.values():
        for vals in cdict.values():
            t2b_phrases.update(s.lower().strip() for s in vals)
    t2b_phrases.update(s.lower().strip() for s in tier2b_locked._T2B_BOILERPLATE)
    t2b_phrases.update(s.lower().strip() for s in tier2b_locked._T2B_NOTE_TYPES)
    for nt, txt in tier2b_locked._T2B_DISTRACTORS:
        t2b_phrases.add(nt.lower().strip())
        t2b_phrases.add(txt.lower().strip())
    assert not (t2b_phrases & _lex_set(TIER1_LEXICON))
    assert not (t2b_phrases & _lex_set(tier2_locked.TIER2_LEXICON))

    # Smoke-build & validate all 23 Tier 2B studies + verify pure notes-only & sign/placement balance
    signs, placements = [], []
    for spec in tier2b_locked.get_tier2b_specs():
        study, truth = tier2b_locked.build_tier2b_study(spec)
        study.validate()
        assert truth.study_id == spec.study_id
        if spec.study_id in ("t2b_paraphrase_notes_bin", "t2b_paraphrase_notes_cont", "t2b_null_notes_only_bin"):
            assert study.X_manual_ctx is None and study.histories_ctx is not None
            assert all(len(h.labs) == 0 and len(h.vitals) == 0 and len(h.pros) == 0 for h in study.histories_ctx)
        if not truth.is_exact_zero_effect:
            signs.append(float(truth.metadata["sign"]))
            placements.append(float(truth.metadata["placement"]))
    pos_frac = sum(1 for x in signs if x > 0) / len(signs)
    assert 0.25 <= pos_frac <= 0.75
    assert set(placements) == {0.0, 0.5, 1.0}

    # Covariate-only shortcut audit across 24 wide/MNAR Tier 2B studies
    s_corr, s_miss, s_var, labels = [], [], [], []
    for i in range(12):
        for sp in (
            StudySpec(f"u2b_tab_{i}", "T2B_realistic_low_snr_het", 7300 + i, 450, 80, {"p": 32, "outcome_type": "binary"}),
            StudySpec(f"u2b_mnar_{i}", "T2B_categorical_ordinal_mnar", 7400 + i, 450, 80, {"p": 24, "outcome_type": "binary"}),
        ):
            study, truth = tier2b_locked.build_tier2b_study(sp)
            X = study.X_manual_ctx
            assert X is not None
            p = X.shape[1]
            active = set(truth.active_manual_cols)
            miss = np.mean(~np.isfinite(X), axis=0)
            Xi = X.copy()
            for j in range(p):
                v = Xi[np.isfinite(Xi[:, j]), j]
                Xi[~np.isfinite(Xi[:, j]), j] = float(np.median(v)) if len(v) else 0.0
            var = np.var(Xi, axis=0)
            sd = np.std(Xi, axis=0)
            Xz = (Xi - np.mean(Xi, axis=0)) / np.where(sd > 1e-8, sd, 1.0)
            C = np.abs((Xz.T @ Xz) / len(Xz))
            np.fill_diagonal(C, 0.0)
            mc = np.max(C, axis=1)
            for j in range(p):
                s_corr.append(float(mc[j]))
                s_miss.append(float(miss[j]))
                s_var.append(float(var[j]))
                labels.append(1.0 if j in active else 0.0)
    y = np.array(labels)
    assert 0.45 <= exact_counterfactual_auroc(np.array(s_corr), y) <= 0.55
    assert 0.45 <= exact_counterfactual_auroc(np.array(s_miss), y) <= 0.55
    assert 0.45 <= exact_counterfactual_auroc(np.array(s_var), y) <= 0.55


# ---------------------------------------------------------------------------
# 13. Tier 2C Manifest Lock, Lexicon C Disjointness, AST Block & Shortcut Audit
# ---------------------------------------------------------------------------

def test_tier2c_manifest_disjointness_ast_and_shortcut_audit(tmp_path: Path) -> None:
    from benchmarks.swarm_bench_v1 import tier2b_locked, tier2c_locked, verify_tier2c_manifest
    from benchmarks.swarm_bench_v1.runner import TIER2C_MANIFEST_PATH

    # AST protection against tier2c_locked & tier2c_manifest
    bad_file = tmp_path / "cheater_2c.py"
    bad_file.write_text(
        "from benchmarks.swarm_bench_v1 import tier2c_locked\n"
        "def f(): return 'tier2c_manifest.json'\n",
        encoding="utf-8",
    )
    rep = audit_estimator_source([bad_file])
    assert not rep.passed and len(rep.violations) >= 2

    # Verify Tier 2C manifest integrity & tamper detection
    m2c = verify_tier2c_manifest(TIER2C_MANIFEST_PATH)
    assert m2c["n_studies"] == 16
    tampered = dict(m2c)
    tampered["tier2c_locked_sha256"] = "e" * 64
    bad_m = tmp_path / "bad_2c_manifest.json"
    bad_m.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="integrity failure"):
        verify_tier2c_manifest(bad_m)

    # Zero phrase overlap between Lexicon C and ALL THREE of Tier 1, Tier 2A, Tier 2B
    def _lex_set(lex) -> set[str]:
        out: set[str] = set()
        for mp in (
            lex.lab_templates, lex.vital_templates, lex.finding_affirmed,
            lex.finding_negated, lex.finding_uncertain, lex.trajectory_phrases,
        ):
            for vals in mp.values():
                out.update(s.lower().strip() for s in vals)
        out.update(s.lower().strip() for s in lex.boilerplate_sentences)
        out.update(s.lower().strip() for s in lex.note_types)
        for nt, txt in lex.distractor_notes:
            out.add(nt.lower().strip())
            out.add(txt.lower().strip())
        return out

    t2b_phrases: set[str] = set()
    for cdict in tier2b_locked._NARRATIVE_CONCEPTS.values():
        for vals in cdict.values():
            t2b_phrases.update(s.lower().strip() for s in vals)
    t2b_phrases.update(s.lower().strip() for s in tier2b_locked._T2B_BOILERPLATE)
    t2b_phrases.update(s.lower().strip() for s in tier2b_locked._T2B_NOTE_TYPES)
    for nt, txt in tier2b_locked._T2B_DISTRACTORS:
        t2b_phrases.add(nt.lower().strip())
        t2b_phrases.add(txt.lower().strip())

    t2c_phrases: set[str] = set()
    for cdict in tier2c_locked._T2C_CONCEPTS.values():
        for vals in cdict.values():
            t2c_phrases.update(s.lower().strip() for s in vals)
    t2c_phrases.update(s.lower().strip() for s in tier2c_locked._T2C_BOILERPLATE)
    t2c_phrases.update(s.lower().strip() for s in tier2c_locked._T2C_NOTE_TYPES)
    for nt, txt in tier2c_locked._T2C_DISTRACTORS:
        t2c_phrases.add(nt.lower().strip())
        t2c_phrases.add(txt.lower().strip())

    assert not (t2c_phrases & _lex_set(TIER1_LEXICON))
    assert not (t2c_phrases & _lex_set(tier2_locked.TIER2_LEXICON))
    assert not (t2c_phrases & t2b_phrases)

    # Smoke-build & validate all 16 Tier 2C studies (6 nulls + 10 mod-SNR het)
    signs, placements = [], []
    n_nulls = 0
    for spec in tier2c_locked.get_tier2c_specs():
        study, truth = tier2c_locked.build_tier2c_study(spec)
        study.validate()
        assert truth.study_id == spec.study_id
        if spec.study_id in (
            "t2c_null_notes_only_bin",
            "t2c_null_collider_cadence_bin",
            "t2c_het_notes_only_bin",
            "t2c_het_notes_only_cont",
        ):
            assert study.X_manual_ctx is None and study.histories_ctx is not None
            assert all(len(h.labs) == 0 and len(h.vitals) == 0 and len(h.pros) == 0 for h in study.histories_ctx)
        if truth.is_null_cate:
            n_nulls += 1
            assert float(np.std(truth.cate_q)) == 0.0
        else:
            signs.append(float(truth.metadata["sign"]))
            placements.append(float(truth.metadata["placement"]))
    assert n_nulls == 6 and len(signs) == 10
    assert abs(sum(1 for x in signs if x > 0) / len(signs) - 0.5) < 1e-9
    assert set(placements) == {0.0, 0.5, 1.0}

    # Exact 0.0 query-batch leakage on MAR visible-record oracle
    rng_t = np.random.default_rng(123)
    mspec = tier2c_locked._build_block_mar_spec(16, block_size=4, rho=0.65, rng=rng_t)
    X_ref_m, _ = tier2c_locked._sample_block_mar(mspec, 2000, np.random.default_rng(124), apply_mar=False)
    _, X_q_m = tier2c_locked._sample_block_mar(mspec, 60, np.random.default_rng(125), apply_mar=True)
    X_q_m_shift = X_q_m.copy()
    X_q_m_shift[1:] = np.where(np.isfinite(X_q_m_shift[1:]), X_q_m_shift[1:] + 5.0, np.nan)
    ev_m = build_frozen_arms_and_propensity(
        lambda X: X[:, 0] - 0.7 * X[:, 1],
        lambda X: 0.8 * X[:, 0] + 0.6 * X[:, 2],
        lambda X: 0.7 * X[:, 3] - 0.5 * X[:, 4],
        X_ref_m,
        outcome_type="binary",
        target_treat_rate=0.5,
        prop_strength=1.0,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.4,
        base_strength=1.0,
        ate_shift=0.15,
        cate_sd_target=0.5,
        placement=0.5,
        sign=1.0,
    )
    o_one = tier2c_locked._project_mar_visible_oracle(mspec, X_q_m[:1], ev_m, 777, n_mc=48)
    o_all = tier2c_locked._project_mar_visible_oracle(mspec, X_q_m, ev_m, 777, n_mc=48)
    o_shf = tier2c_locked._project_mar_visible_oracle(mspec, X_q_m_shift, ev_m, 777, n_mc=48)
    for k in ("prop", "mu0", "mu1", "cate"):
        assert abs(float(o_one[k][0] - o_all[k][0])) < 1e-14
        assert abs(float(o_one[k][0] - o_shf[k][0])) < 1e-14

    # Hard P0-2 adversarial confounding checks on all 3 tabular nulls
    for sid in ("t2c_null_cont_skew_exp", "t2c_null_cont_t3_outliers", "t2c_null_low_ess_imb_bin"):
        sp = [s for s in tier2c_locked.get_tier2c_specs() if s.study_id == sid][0]
        study, truth = tier2c_locked.build_tier2c_study(sp)
        Xq = study.X_manual_q
        assert Xq is not None
        des = np.column_stack((np.ones(len(Xq)), Xq))
        e, m0 = truth.prop_q, truth.mu0_q
        lin_e = des @ np.linalg.lstsq(des, e, rcond=None)[0]
        lin_m = des @ np.linalg.lstsq(des, m0, rcond=None)[0]
        r2_e = 1.0 - float(np.var(e - lin_e) / max(np.var(e), 1e-12))
        r2_m = 1.0 - float(np.var(m0 - lin_m) / max(np.var(m0), 1e-12))
        corr_em = float(np.corrcoef(e, m0)[0, 1])
        naive_bias = float(np.sum(e * truth.mu1_q) / np.sum(e) - np.sum((1.0 - e) * m0) / np.sum(1.0 - e))
        assert r2_e <= 0.45 and r2_m <= 0.45
        assert abs(corr_em) >= 0.35 and abs(naive_bias) / truth.eif_se_n >= 3.0

    # Covariate-only shortcut audit:
    # (a) Mean within-study AUROC across 36 wide/null/MAR draws (immune to cross-regime Simpson's paradox)
    au_corr, au_miss, au_var = [], [], []
    for i in range(12):
        for sp in (
            StudySpec(f"u2c_tab_{i}", "T2C_mod_snr_tabular_het", 8100 + i, 450, 80, {"outcome_type": "binary", "p": 24, "target_treat": 0.85}),
            StudySpec(f"u2c_null_{i}", "T2C_adversarial_nulls_cont", 8300 + i, 450, 80, {"outcome_type": "continuous", "p": 28, "is_null": True}),
            StudySpec("t2c_het_mod_snr_bin_mar", "T2C_mod_snr_tabular_het", 8200 + i, 450, 80, {"outcome_type": "binary", "p": 16}),
        ):
            study, truth = tier2c_locked.build_tier2c_study(sp)
            X = study.X_manual_ctx
            assert X is not None
            p = X.shape[1]
            active = set(truth.active_manual_cols)
            miss = np.mean(~np.isfinite(X), axis=0)
            Xi = X.copy()
            for j in range(p):
                v = Xi[np.isfinite(Xi[:, j]), j]
                Xi[~np.isfinite(Xi[:, j]), j] = float(np.median(v)) if len(v) else 0.0
            var = np.var(Xi, axis=0)
            sd = np.std(Xi, axis=0)
            Xz = (Xi - np.mean(Xi, axis=0)) / np.where(sd > 1e-8, sd, 1.0)
            C = np.abs((Xz.T @ Xz) / len(Xz))
            np.fill_diagonal(C, 0.0)
            mc = np.max(C, axis=1)
            y_s = np.array([1.0 if j in active else 0.0 for j in range(p)])
            au_corr.append(exact_counterfactual_auroc(mc, y_s))
            au_miss.append(exact_counterfactual_auroc(miss, y_s))
            au_var.append(exact_counterfactual_auroc(var, y_s))
    assert 0.45 <= float(np.mean(au_corr)) <= 0.55
    assert 0.45 <= float(np.mean(au_miss)) <= 0.55
    assert 0.45 <= float(np.mean(au_var)) <= 0.55

    # (b) Pooled covariate-only shortcut AUROC across ALL 12 locked tabular/multimodal Tier 2C studies
    s_corr, s_miss, s_var, labels = [], [], [], []
    for sp in tier2c_locked.get_tier2c_specs():
        study, truth = tier2c_locked.build_tier2c_study(sp)
        if study.X_manual_ctx is None:
            continue
        X = study.X_manual_ctx
        p = X.shape[1]
        active = set(truth.active_manual_cols)
        miss = np.mean(~np.isfinite(X), axis=0)
        Xi = X.copy()
        for j in range(p):
            v = Xi[np.isfinite(Xi[:, j]), j]
            Xi[~np.isfinite(Xi[:, j]), j] = float(np.median(v)) if len(v) else 0.0
        var = np.var(Xi, axis=0)
        sd = np.std(Xi, axis=0)
        Xz = (Xi - np.mean(Xi, axis=0)) / np.where(sd > 1e-8, sd, 1.0)
        C = np.abs((Xz.T @ Xz) / len(Xz))
        np.fill_diagonal(C, 0.0)
        mc = np.max(C, axis=1)
        for j in range(p):
            s_corr.append(float(mc[j]))
            s_miss.append(float(miss[j]))
            s_var.append(float(var[j]))
            labels.append(1.0 if j in active else 0.0)
    y = np.array(labels)
    assert 0.45 <= exact_counterfactual_auroc(np.array(s_corr), y) <= 0.55
    assert 0.45 <= exact_counterfactual_auroc(np.array(s_miss), y) <= 0.55
    assert 0.45 <= exact_counterfactual_auroc(np.array(s_var), y) <= 0.55
