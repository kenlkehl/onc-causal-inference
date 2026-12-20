"""Tests for audit fixes (#136): packaging/schema, scoring/oracles, external OCI RMST, and repeated-draw harness."""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.baselines import AIPWConstantBaseline, CrossFitDRRidgeBaseline
from benchmarks.swarm_bench_v1.metrics import (
    _weighted_ece_adaptive,
    aggregate_results,
    clopper_pearson_ci,
    score_prediction,
)
from benchmarks.swarm_bench_v1.oracles import (
    exact_cramer_rao_cate_pehe,
    exact_logit_cramer_rao_cate_pehe,
)
from benchmarks.swarm_bench_v1.repeated_draw_eval import (
    _LEXICON_D_BOILERPLATE,
    _LEXICON_D_CONCEPTS,
    _LEXICON_D_DISTRACTORS,
    _LEXICON_D_NOTE_TYPES,
    get_repeated_draw_laws,
    paired_method_comparison,
    run_repeated_draw_comparison,
    summarize_repeated_law,
)
from benchmarks.swarm_bench_v1.schema import (
    CausalPrediction as BenchCausalPrediction,
    FactualStudy as BenchFactualStudy,
    OracleTruth,
)
from oci.swarm_pipeline.schema import (
    STUDY_HASH_VERSION,
    CausalPrediction,
    FactualStudy,
    NumericPoint,
    PatientHistory,
    PatientNote,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Packaging & FactualStudy Schema Validation / Canonical Digest (§1.2, §5.2)
# ---------------------------------------------------------------------------


def test_oci_schema_has_zero_benchmarks_dependency_and_identity_reexport() -> None:
    """oci.swarm_pipeline.schema must never import benchmarks; benchmarks re-exports exact types."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = (
        "import sys; import oci.swarm_pipeline.schema as s; "
        "bad = [m for m in sys.modules if m == 'benchmarks' or m.startswith('benchmarks.')]; "
        "assert not bad, f'Found benchmarks imports: {bad}'; "
        "print(s.STUDY_HASH_VERSION)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.stdout.strip() == STUDY_HASH_VERSION
    assert FactualStudy is BenchFactualStudy
    assert CausalPrediction is BenchCausalPrediction


def test_factual_study_rejects_fractional_indicators_and_single_arm_before_casting() -> None:
    """Fractional binary/event/treatment values must fail BEFORE int8 casting; single-arm fails."""
    n_ctx, n_q = 20, 5
    X_ctx = np.zeros((n_ctx, 3), dtype=np.float64)
    X_q = np.zeros((n_q, 3), dtype=np.float64)
    A_ok = np.array([0, 1] * (n_ctx // 2), dtype=np.int8)
    Y_bin_ok = np.zeros(n_ctx, dtype=np.float64)  # All-zero rare binary outcome MUST be valid

    # Rare-event all-zero binary study with both arms MUST pass
    rare_ok = FactualStudy(
        study_id="rare_ok",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A_ok,
        Y_ctx=Y_bin_ok,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
    )
    rare_ok.validate()

    # Fractional event_indicator_ctx (e.g. 0.5) must be rejected BEFORE int8 truncation to 0!
    ev_bad = np.ones(n_ctx, dtype=np.float64)
    ev_bad[0] = 0.5
    with pytest.raises(ValueError, match="event_indicator_ctx"):
        FactualStudy(
            study_id="bad_ev",
            outcome_type="rmst",
            modality="tabular_only",
            A_ctx=A_ok,
            Y_ctx=np.full(n_ctx, 100.0),
            n_q=n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            event_time_ctx=np.full(n_ctx, 100.0),
            event_indicator_ctx=ev_bad,
            rmst_horizon=365.0,
        )

    # Fractional A_ctx must be rejected BEFORE int8 casting
    A_bad = np.array([0.0, 0.5] * (n_ctx // 2), dtype=np.float64)
    with pytest.raises(ValueError, match="A_ctx"):
        FactualStudy(
            study_id="bad_a",
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_bad,
            Y_ctx=np.zeros(n_ctx),
            n_q=n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
        )

    # Fractional binary Y_ctx must be rejected
    Y_bad = np.zeros(n_ctx, dtype=np.float64)
    Y_bad[3] = 0.25
    with pytest.raises(ValueError, match="Y_ctx"):
        FactualStudy(
            study_id="bad_y",
            outcome_type="binary",
            modality="tabular_only",
            A_ctx=A_ok,
            Y_ctx=Y_bad,
            n_q=n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
        )

    # Single-arm study must fail validate()
    single_arm = FactualStudy(
        study_id="single_arm",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=np.zeros(n_ctx, dtype=np.int8),
        Y_ctx=np.zeros(n_ctx, dtype=np.float64),
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
    )
    with pytest.raises(ValueError, match="single-arm"):
        single_arm.validate()


def test_input_digest_covers_labs_vitals_pros_feature_names_and_exact_float64_days() -> None:
    """FactualStudy.input_digest() must hash ALL inputs without truncation or omission."""

    def _make_study(
        *,
        lab_val: float = 12.5,
        vital_val: float = 120.0,
        pro_val: float = 2.0,
        note_day: float = -10.0,
        feat_names: tuple[str, ...] = ("f0", "f1"),
    ) -> FactualStudy:
        h_ctx = tuple(
            PatientHistory(
                notes=(PatientNote(day=-5.0, note_type="onc", text="Stable."),),
                labs={"hgb": ((-5.0, 11.0),)},
                vitals={"sbp": ((-5.0, 118.0),)},
                pros={"fatigue": ((-5.0, 1.0),)},
            )
            for _ in range(4)
        )
        h_q = (
            PatientHistory(
                notes=(PatientNote(day=note_day, note_type="onc", text="Query."),),
                labs={"hgb": ((-3.0, lab_val),)},
                vitals={"sbp": ((-3.0, vital_val),)},
                pros={"fatigue": ((-3.0, pro_val),)},
            ),
        )
        return FactualStudy(
            study_id="digest_test",
            outcome_type="continuous",
            modality="multimodal",
            A_ctx=np.array([0, 1, 0, 1], dtype=np.int8),
            Y_ctx=np.array([1.0, 2.0, 1.5, 2.5], dtype=np.float64),
            n_q=1,
            X_manual_ctx=np.array([[0.0, np.nan], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
            X_manual_q=np.array([[0.5, np.nan]]),
            manual_feature_names=feat_names,
            histories_ctx=h_ctx,
            histories_q=h_q,
        )

    base = _make_study()
    same = _make_study()
    d_base = base.input_digest()
    assert d_base == same.input_digest()
    assert d_base != _make_study(lab_val=12.6).input_digest()
    assert d_base != _make_study(vital_val=121.0).input_digest()
    assert d_base != _make_study(pro_val=3.0).input_digest()
    assert d_base != _make_study(feat_names=("f0", "f1_renamed")).input_digest()
    # Sub-millisecond day shift (1e-5) used to be lost under :.3f formatting!
    assert d_base != _make_study(note_day=-10.00001).input_digest()


# ---------------------------------------------------------------------------
# 2. Scoring & Oracle Fixes (§2.1, §3, §5.1, §5.2)
# ---------------------------------------------------------------------------


def test_weighted_ece_fixes_two_unique_value_cancellation_bug() -> None:
    """Astra §5.1 counterexample: 7x0.1 (y=0.75) + 13x0.9 (y=0.55) -> exact 0.455."""
    pred = np.array([0.1] * 7 + [0.9] * 13, dtype=np.float64)
    target = np.array([0.75] * 7 + [0.55] * 13, dtype=np.float64)
    w = np.ones_like(pred)
    ece = _weighted_ece_adaptive(pred, target, w, n_bins=10)
    expected = (7 * abs(0.1 - 0.75) + 13 * abs(0.9 - 0.55)) / 20.0
    assert abs(expected - 0.455) < 1e-12
    assert abs(ece - 0.455) < 1e-12


def test_metrics_emits_per_arm_ece_macro_het_flat_pehe_and_raw_se_vs_tcrit() -> None:
    """Verify all newly added diagnostic keys in score_prediction() and aggregate_results()."""
    rng = np.random.default_rng(42)
    n_q = 200
    mu0 = expit(rng.normal(0.0, 0.8, n_q))
    cate = 0.25 * rng.normal(0.0, 1.0, n_q)
    mu1 = np.clip(mu0 + cate, 0.02, 0.98)
    cate = mu1 - mu0
    truth = OracleTruth(
        study_id="m_test",
        tier="test",
        regime="het_bin",
        outcome_type="binary",
        modality="tabular_only",
        n_ctx=400,
        n_q=n_q,
        mu0_q=mu0,
        mu1_q=mu1,
        cate_q=cate,
        prop_q=np.full(n_q, 0.5),
        sigma0_sq_q=mu0 * (1.0 - mu0),
        sigma1_sq_q=mu1 * (1.0 - mu1),
        ate_pop=0.02,
        ate_query=float(np.mean(cate)),
        eif_var_pop=0.8,
        eif_se_n=float(np.sqrt(0.8 / 400.0)),
        kappa_ess=1.0,
        ess_n=400.0,
        outcome_scale=1.0,
        is_null_cate=False,
    )
    ate_hat = 0.03
    se_raw = 0.045
    t_crit = 2.45
    pred_cate = 0.6 * cate + (ate_hat - 0.6 * float(np.mean(cate)))
    pred_mu0 = np.clip(mu0 + 0.05, 0.01, 0.99)
    pred_mu1 = np.clip(pred_mu0 + pred_cate, 0.01, 0.99)
    pred_cate = pred_mu1 - pred_mu0
    pred = CausalPrediction(
        ate=ate_hat,
        ate_se=se_raw * (t_crit / 1.959963984540054),
        ate_ci_low=ate_hat - t_crit * se_raw,
        ate_ci_high=ate_hat + t_crit * se_raw,
        cate=pred_cate,
        mu0=pred_mu0,
        mu1=pred_mu1,
        extra={"ate_se_raw": se_raw, "ate_t_crit": t_crit},
    )
    row = score_prediction(pred, truth, method_name="dummy")
    assert abs(row["ate_se_raw"] - se_raw) < 1e-12
    assert abs(row["ate_t_crit"] - t_crit) < 1e-12
    assert abs(row["ate_abs_err_over_eif_se"] - abs(ate_hat - truth.ate_pop) / truth.eif_se_n) < 1e-12
    assert row["pehe"] < row["flat_est_ate_pehe"]
    assert row["pehe_gain_vs_flat_est_ate"] > 0.0
    assert row["cate_skill_vs_flat_est_ate"] > 0.0
    assert row["arm0_ece_norm"] >= 0.0 and row["arm1_ece_norm"] >= 0.0

    agg_all = aggregate_results([row])
    agg = agg_all["dummy"]["overall"]
    for k in (
        "arm0_ece_mean_norm",
        "arm1_ece_mean_norm",
        "macro_het_skill",
        "flat_est_ate_pehe_norm_rms",
        "mean_cate_skill_vs_flat_est_ate",
        "n_beats_flat_est_ate",
        "n_ties_flat_est_ate",
        "n_worse_flat_est_ate",
        "ate_z_raw_rms",
        "ate_raw_se_to_eif_median",
        "ate_rmse_over_eif_se",
        "ate_rmse_query_norm",
        "ate_mean_bias_query_norm",
    ):
        assert k in agg and np.isfinite(agg[k]), f"Missing or non-finite aggregate key: {k}"
    assert agg["n_beats_flat_est_ate"] == 1


def test_exact_logit_cramer_rao_cate_pehe_matches_mle_and_fixes_n20k_bound() -> None:
    """Exact joint logistic Cramér–Rao PEHE matches Monte Carlo logistic MLE and fixes n=20k bound."""
    rng = np.random.default_rng(2026)
    p = 4
    beta0 = np.array([-0.4, 1.1, -0.9, 0.7, -0.5])
    theta = np.array([0.2, 0.6, -0.5, 0.3, -0.4])

    # Large reference population for exact Fisher information
    X_ref = rng.standard_normal((40_000, p))
    phi_ref = np.column_stack([np.ones(len(X_ref)), X_ref])
    e_ref = expit(0.5 * X_ref[:, 0] - 0.4 * X_ref[:, 1])
    mu0_ref = expit(phi_ref @ beta0)
    mu1_ref = expit(phi_ref @ (beta0 + theta))

    n_ctx = 4_000
    cr_logit = exact_logit_cramer_rao_cate_pehe(phi_ref, phi_ref, e_ref, mu0_ref, mu1_ref, n_ctx)
    cr_lin = exact_cramer_rao_cate_pehe(
        phi_ref, e_ref, mu0_ref * (1.0 - mu0_ref), mu1_ref * (1.0 - mu1_ref), n_ctx
    )
    assert cr_logit > 0.0 and np.isfinite(cr_logit)

    # Monte Carlo unregularized logistic MLE PEHE on 24 draws
    X_q = rng.standard_normal((2_000, p))
    phi_q = np.column_stack([np.ones(len(X_q)), X_q])
    tau_q = expit(phi_q @ (beta0 + theta)) - expit(phi_q @ beta0)
    pehes = []
    for rep in range(24):
        rr = np.random.default_rng(9000 + rep)
        Xc = rr.standard_normal((n_ctx, p))
        phic = np.column_stack([np.ones(n_ctx), Xc])
        ec = expit(0.5 * Xc[:, 0] - 0.4 * Xc[:, 1])
        Ac = (rr.random(n_ctx) < ec).astype(np.float64)
        p_y = expit(phic @ beta0 + Ac * (phic @ theta))
        Yc = (rr.random(n_ctx) < p_y).astype(np.int64)
        Z_tr = np.column_stack([Xc, Ac, Ac[:, None] * Xc])
        clf = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")
        clf.fit(Z_tr, Yc)
        Z_q0 = np.column_stack([X_q, np.zeros(len(X_q)), np.zeros_like(X_q)])
        Z_q1 = np.column_stack([X_q, np.ones(len(X_q)), X_q])
        tau_hat = clf.predict_proba(Z_q1)[:, 1] - clf.predict_proba(Z_q0)[:, 1]
        pehes.append(float(np.sqrt(np.mean((tau_hat - tau_q) ** 2))))
    mc_rms_pehe = float(np.sqrt(np.mean(np.square(pehes))))
    ratio = mc_rms_pehe / cr_logit
    assert 0.85 <= ratio <= 1.20, f"MC MLE PEHE {mc_rms_pehe:.5f} vs exact logit CR {cr_logit:.5f} (ratio={ratio:.3f})"
    # Verify linear-projection oracle (which ignores logit nonlinearity & unknown mu0 coupling) differs cleanly
    assert abs(cr_logit - cr_lin) > 1e-4

    # Verify bench_n20k_scenario uses exact logistic CR PEHE (consistent joint Fisher + RD Jacobian)
    from scripts.swarm.bench_n20k_scenario import SCENARIOS, build_scenario

    _, _, ceilings = build_scenario(SCENARIOS[0], n_ctx=20_000, n_q=500, n_ref=20_000)
    assert 0.006 < ceilings["cramer_rao_pehe_oracle"] < 0.012
    assert ceilings["cramer_rao_pehe_full_linear"] > ceilings["cramer_rao_pehe_oracle"]
    _, _, ceilings_p50 = build_scenario(SCENARIOS[1], n_ctx=20_000, n_q=500, n_ref=20_000)
    assert ceilings_p50["cramer_rao_pehe_full_linear"] > 0.025


def test_external_oci_rmst_g_floor_telescoping_consistency() -> None:
    """_estimate_rmst_pool_oracles must stay finite and well-behaved when censoring hits G=0.05 floor."""
    from scripts.swarm.eval_external_oci_cohorts import _estimate_rmst_pool_oracles

    rng = np.random.default_rng(77)
    n = 3000
    H = 365.0
    t_pool = rng.integers(0, 2, size=n).astype(np.int8)
    # Heavy censoring so Kaplan-Meier G(u) drops well below 0.05 before H
    T = rng.exponential(scale=500.0, size=n)
    C = rng.exponential(scale=90.0, size=n)
    y_pool = np.minimum(T, C)
    e_pool = (T <= C).astype(np.int8)
    mu0 = np.full(n, float(np.mean(np.minimum(T, H))))
    mu1 = mu0.copy()
    prop = np.full(n, 0.5)

    s0_var, s1_var, rr_eif = _estimate_rmst_pool_oracles(t_pool, y_pool, e_pool, mu0, mu1, prop, H, n_bins=20)
    assert np.isfinite(s0_var) and s0_var > 0.0
    assert np.isfinite(s1_var) and s1_var > 0.0
    assert np.isfinite(rr_eif) and rr_eif > 0.0
    # Must not blow up astronomically from double-counting censored terms at the G=0.05 floor
    assert math.sqrt(rr_eif) < 10.0 * H


# ---------------------------------------------------------------------------
# 3. Repeated-Draw Independent Validation Harness Self-Audit (§6)
# ---------------------------------------------------------------------------


def test_lexicon_d_has_zero_overlap_with_all_four_prior_lexicons() -> None:
    """Lexicon D must share ZERO strings with Tier 1, Tier 2A, Tier 2B, or Tier 2C lexicons."""
    from benchmarks.swarm_bench_v1 import tier2_locked, tier2b_locked, tier2c_locked
    from benchmarks.swarm_bench_v1.tier1_dev import TIER1_LEXICON

    def _lex_set(lex) -> set[str]:
        out: set[str] = set()
        for mp in (
            lex.lab_templates,
            lex.vital_templates,
            lex.finding_affirmed,
            lex.finding_negated,
            lex.finding_uncertain,
            lex.trajectory_phrases,
        ):
            for vals in mp.values():
                out.update(s.lower().strip() for s in vals)
        out.update(s.lower().strip() for s in lex.boilerplate_sentences)
        out.update(s.lower().strip() for s in lex.note_types)
        for nt, txt in lex.distractor_notes:
            out.add(nt.lower().strip())
            out.add(txt.lower().strip())
        return out

    def _bank_set(concepts, boilerplate, note_types, distractors) -> set[str]:
        out: set[str] = set()
        for cdict in concepts.values():
            for vals in cdict.values():
                out.update(s.lower().strip() for s in vals)
        out.update(s.lower().strip() for s in boilerplate)
        out.update(s.lower().strip() for s in note_types)
        for nt, txt in distractors:
            out.add(nt.lower().strip())
            out.add(txt.lower().strip())
        return out

    lex_d = _bank_set(_LEXICON_D_CONCEPTS, _LEXICON_D_BOILERPLATE, _LEXICON_D_NOTE_TYPES, _LEXICON_D_DISTRACTORS)
    lex_t1 = _lex_set(TIER1_LEXICON)
    lex_t2a = _lex_set(tier2_locked.TIER2_LEXICON)
    lex_t2b = _bank_set(
        tier2b_locked._NARRATIVE_CONCEPTS,
        tier2b_locked._T2B_BOILERPLATE,
        tier2b_locked._T2B_NOTE_TYPES,
        tier2b_locked._T2B_DISTRACTORS,
    )
    lex_t2c = _bank_set(
        tier2c_locked._T2C_CONCEPTS,
        tier2c_locked._T2C_BOILERPLATE,
        tier2c_locked._T2C_NOTE_TYPES,
        tier2c_locked._T2C_DISTRACTORS,
    )

    assert len(lex_d) >= 70
    assert not (lex_d & lex_t1), f"Overlap with Tier 1: {lex_d & lex_t1}"
    assert not (lex_d & lex_t2a), f"Overlap with Tier 2A: {lex_d & lex_t2a}"
    assert not (lex_d & lex_t2b), f"Overlap with Tier 2B: {lex_d & lex_t2b}"
    assert not (lex_d & lex_t2c), f"Overlap with Tier 2C: {lex_d & lex_t2c}"


def test_repeated_draw_laws_concealment_stratification_and_notes_purity() -> None:
    """All 11 laws build/validate cleanly, conceal IDs, stratify partial-ID, and keep pure notes empty."""
    laws = get_repeated_draw_laws()
    assert len(laws) == 11
    ident = [lw for lw in laws if lw.identification_stratum == "identifiable"]
    partial = [lw for lw in laws if lw.identification_stratum == "partial_id_stress"]
    assert len(ident) == 10 and len(partial) == 1
    assert partial[0].law_id == "law09_partial_id_collider"

    forbidden_hints = ("null", "het", "collider", "mar", "rare", "skew", "rmst", "notes", "rand")
    for law in laws:
        for d in (0, 1):
            study, truth = law.sample_draw(d)
            study.validate()
            assert truth.study_id == study.study_id
            sid_low = study.study_id.lower()
            assert not any(tok in sid_low for tok in forbidden_hints), f"Leaked hint in study_id: {study.study_id}"
            if law.is_null_cate:
                assert float(np.std(truth.cate_q)) < 1e-12
            else:
                assert float(np.std(truth.cate_q)) > 0.01 * truth.outcome_scale
            if law.modality == "longitudinal_text_only":
                assert study.X_manual_ctx is None and study.X_manual_q is None
                assert study.histories_ctx is not None and study.histories_q is not None
                assert all(
                    len(h.labs) == 0 and len(h.vitals) == 0 and len(h.pros) == 0
                    for h in study.histories_ctx
                )
                assert all(
                    len(h.labs) == 0 and len(h.vitals) == 0 and len(h.pros) == 0
                    for h in study.histories_q
                )


def test_law08_identifiable_visible_chart_mar_has_exact_zero_id_gap() -> None:
    """In Law 8a/8b, A is strictly measurable w.r.t. exposed visible chart W=(X_obs, M) -> zero ID gap."""
    laws = {lw.law_id: lw for lw in get_repeated_draw_laws()}
    est = CrossFitDRRidgeBaseline()
    for lid in ("law08_bin_vis_mar_het", "law08_cont_vis_mar_het"):
        law = laws[lid]
        biases = []
        miss_rates = []
        eif_se = 0.0
        for d in range(8):
            study, truth = law.sample_draw(d)
            assert study.X_manual_ctx is not None and study.X_manual_q is not None
            miss_rates.append(float(np.mean(~np.isfinite(study.X_manual_ctx))))
            assert float(np.std(truth.cate_q)) > 0.03 * truth.outcome_scale
            pred = est.fit_predict(study, seed=d)
            biases.append(float(pred.ate - truth.ate_pop))
            eif_se = truth.eif_se_n
        assert 0.18 <= float(np.mean(miss_rates)) <= 0.32
        # Over 8 draws, identifiable visible-chart MAR must be unbiased within 3.5 * eif_se / sqrt(8)
        mean_bias = float(np.mean(biases))
        mc_tol = max(3.5 * eif_se / math.sqrt(len(biases)), 0.06 * truth.outcome_scale)
        assert abs(mean_bias) < mc_tol, f"{lid} mean bias {mean_bias:.4f} exceeded tol {mc_tol:.4f}"


def test_repeated_draw_comparison_end_to_end_smoke() -> None:
    """Smoke-run run_repeated_draw_comparison across all 11 laws on 2 baselines with reps_override=2."""
    est_a = AIPWConstantBaseline()
    est_b = CrossFitDRRidgeBaseline()
    res = run_repeated_draw_comparison([est_a, est_b], reps_override=2, seed=0)

    assert res["schema_version"] == "repeated_draw_eval_v1"
    assert len(res["strata"]["identifiable"]) == 10
    assert res["strata"]["partial_id_stress"] == ["law09_partial_id_collider"]

    for law_id, methods_map in res["summary_by_law"].items():
        for mname in (est_a.name, est_b.name):
            sm = methods_map[mname]
            assert sm["n_draws"] == 2
            for k in (
                "ate_bias_mean",
                "ate_bias_mc_se",
                "ate_emp_sd",
                "ate_rmse",
                "ate_raw_se_mean",
                "ate_t_crit_mean",
                "ate_cov95_pop",
                "ate_cov95_pop_mc_se",
                "gate_open_rate",
                "pehe_mean",
                "flat_est_ate_pehe_mean",
                "arm0_ece_mean",
                "arm1_ece_mean",
                "coherence_max",
            ):
                assert np.isfinite(sm[k]), f"Non-finite {k} on {law_id} / {mname}: {sm[k]}"
            assert sm["coherence_max"] < 1e-6

    paired = paired_method_comparison(res, est_b.name, est_a.name)
    assert len(paired) == 11
    for law_id, prow in paired.items():
        assert prow["n_draws"] == 2
        assert prow["pehe_a_wins"] + prow["pehe_ties"] + prow["pehe_b_wins"] == 2
        assert np.isfinite(prow["pehe_diff_mean"]) and np.isfinite(prow["pehe_diff_mc_se"])


# ---------------------------------------------------------------------------
# 4. Follow-Up Audit §6 Scoring, Pairing, Anti-Cheating & n20k Oracle Fixes
# ---------------------------------------------------------------------------


def test_clopper_pearson_ci_and_legacy_v22_raw_se_reconstruction() -> None:
    """Clopper-Pearson CIs are non-degenerate at 0/10 & 10/10; V2.2 raw SE is reconstructed cleanly."""
    from scipy.stats import t as t_dist

    lo0, hi0 = clopper_pearson_ci(0, 10)
    lo10, hi10 = clopper_pearson_ci(10, 10)
    assert lo0 == 0.0 and abs(hi0 - (1.0 - 0.025 ** (1.0 / 10.0))) < 1e-12
    assert hi10 == 1.0 and abs(lo10 - (0.025 ** (1.0 / 10.0))) < 1e-12

    n_q = 40
    mu0 = np.full(n_q, 0.3)
    mu1 = np.full(n_q, 0.4)
    truth = OracleTruth(
        study_id="v22_rec",
        tier="test",
        regime="test",
        outcome_type="binary",
        modality="tabular_only",
        n_ctx=200,
        n_q=n_q,
        mu0_q=mu0,
        mu1_q=mu1,
        cate_q=mu1 - mu0,
        prop_q=np.full(n_q, 0.5),
        sigma0_sq_q=mu0 * (1.0 - mu0),
        sigma1_sq_q=mu1 * (1.0 - mu1),
        ate_pop=0.1,
        ate_query=0.1,
        eif_var_pop=0.8,
        eif_se_n=math.sqrt(0.8 / 200.0),
        kappa_ess=1.0,
        ess_n=200.0,
        outcome_scale=1.0,
    )
    # Legacy V2.2 convention: nu_eff=10.0 -> t_crit > 1.96, ate_se=(t_crit/Z_975)*se_raw, no ate_se_raw key
    nu_eff = 10.0
    t_crit = float(t_dist.ppf(0.975, df=nu_eff))
    se_raw_true = 0.05
    z975 = 1.959963984540054
    pred_v22 = CausalPrediction(
        ate=0.12,
        ate_se=(t_crit / z975) * se_raw_true,
        ate_ci_low=0.12 - t_crit * se_raw_true,
        ate_ci_high=0.12 + t_crit * se_raw_true,
        cate=np.full(n_q, 0.12),
        mu0=np.full(n_q, 0.30),
        mu1=np.full(n_q, 0.42),
        extra={"nu_eff": nu_eff},
    )
    r_v22 = score_prediction(pred_v22, truth, method_name="v22_legacy")
    assert r_v22["ate_se_raw_source"] == "reconstructed_from_nu_eff"
    assert abs(r_v22["ate_se_raw"] - se_raw_true) < 1e-12
    assert abs(r_v22["ate_t_crit"] - t_crit) < 1e-12
    assert r_v22["cov95_pop_ate"] == 1.0
    assert r_v22["descriptive_query_ate_hit"] == 1.0

    # Non-Wald / undocumented inflation without nu_eff or ate_se_raw must NOT masquerade as raw SE
    pred_unk = CausalPrediction(
        ate=0.12,
        ate_se=0.07,
        ate_ci_low=0.12 - 0.25,
        ate_ci_high=0.12 + 0.25,
        cate=np.full(n_q, 0.12),
        mu0=np.full(n_q, 0.30),
        mu1=np.full(n_q, 0.42),
        extra={},
    )
    r_unk = score_prediction(pred_unk, truth, method_name="unknown_ci")
    assert r_unk["ate_se_raw_source"] == "unavailable"
    assert math.isnan(r_unk["ate_se_raw"])

    # Abstained prediction separated strictly in aggregate_results
    pred_abs = CausalPrediction(
        ate=0.0,
        ate_se=0.40,
        ate_ci_low=-0.8,
        ate_ci_high=0.8,
        cate=np.zeros(n_q),
        mu0=np.full(n_q, 0.5),
        mu1=np.full(n_q, 0.5),
        extra={"abstained": True},
    )
    r_abs = score_prediction(pred_abs, truth, method_name="v22_legacy")
    assert r_abs["abstained"] is True and math.isnan(r_abs["ate_se_raw"])

    agg = aggregate_results([r_v22, r_abs])["v22_legacy"]["overall"]
    assert agg["n_total"] == 2 and agg["n_scored"] == 1 and agg["n_abstained"] == 1
    assert agg["abstention_rate"] == 0.5 and agg["failure_rate"] == 0.0
    assert agg["cov95_pop_ate"] == 1.0
    assert 0.0 < agg["cov95_ci_low"] < 0.05 and agg["cov95_ci_high"] == 1.0


def test_paired_method_comparison_strict_key_inner_join_and_abstention_accounting() -> None:
    """paired_method_comparison must inner-join on (draw_idx, input_digest), never positional zip."""
    law = get_repeated_draw_laws()[0]
    row_a0 = {"draw_idx": 0, "study_id": "s0", "input_digest": "dig0", "outcome_scale": 1.0, "pehe": 0.10, "ate_bias_pop": 0.02, "ate_ci_covered_pop": 1.0, "abstained": False, "failed": False}
    row_a1 = {"draw_idx": 1, "study_id": "s1", "input_digest": "dig1", "outcome_scale": 1.0, "pehe": 0.30, "ate_bias_pop": 0.04, "ate_ci_covered_pop": 0.0, "abstained": False, "failed": False}
    row_a2 = {"draw_idx": 2, "study_id": "s2", "input_digest": "dig2", "outcome_scale": 1.0, "pehe": 0.50, "ate_bias_pop": 0.05, "ate_ci_covered_pop": 1.0, "abstained": True, "failed": False}

    # Reversed order + missing draw 0 in method B: positional zip would wrongly pair a0 with b2!
    row_b2 = {"draw_idx": 2, "study_id": "s2", "input_digest": "dig2", "outcome_scale": 1.0, "pehe": 0.20, "ate_bias_pop": 0.01, "ate_ci_covered_pop": 1.0, "abstained": False, "failed": False}
    row_b1 = {"draw_idx": 1, "study_id": "s1", "input_digest": "dig1", "outcome_scale": 1.0, "pehe": 0.25, "ate_bias_pop": 0.01, "ate_ci_covered_pop": 1.0, "abstained": False, "failed": False}

    res = {"per_draw_rows": {law.law_id: {"A": [row_a0, row_a1, row_a2], "B": [row_b2, row_b1]}}}
    paired = paired_method_comparison(res, "A", "B")[law.law_id]
    assert paired["n_paired_total"] == 2
    assert paired["n_unmatched_a"] == 1 and paired["n_unmatched_b"] == 0
    assert paired["n_excluded_abstained_or_failed_a"] == 1
    assert paired["n_draws"] == 1
    assert abs(paired["pehe_diff_mean"] - (0.30 - 0.25)) < 1e-12

    # Mismatched input_digest on same draw_idx must raise ValueError immediately
    bad_b1 = dict(row_b1, input_digest="WRONG_DIGEST")
    with pytest.raises(ValueError, match="Input digest mismatch"):
        paired_method_comparison({"per_draw_rows": {law.law_id: {"A": [row_a1], "B": [bad_b1]}}}, "A", "B")

    # summarize_repeated_law separates abstention_rate, failure_rate, and Clopper-Pearson CI
    full_row_ok = {
        "ate_bias_pop": 0.01, "ate_ci_covered_pop": 1.0, "ate_ci_covered_query": 1.0,
        "ate_se_reported": 0.05, "ate_se_raw": 0.05, "ate_t_crit": 1.96, "ate_ci_width": 0.196,
        "ate_eif_se": 0.05, "outcome_scale": 1.0, "pred_cate_sd": 0.0, "selected_alpha": 0.0,
        "pehe": 0.02, "flat_est_ate_pehe": 0.02, "cate_skill_vs_flat_est_ate": 0.0,
        "arm0_ece_adaptive": 0.01, "arm1_ece_adaptive": 0.01, "coherence_arm_cate_max_err": 0.0,
        "arm_excess_brier_mean": 0.001, "arm_auroc_ratio_mean": 0.9, "arm_r2_ratio_mean": 0.9,
        "abstained": False, "failed": False,
    }
    full_row_abs = dict(full_row_ok, abstained=True)
    full_row_fail = {"failed": True, "abstained": False, "outcome_scale": 1.0}
    sm = summarize_repeated_law([full_row_ok, full_row_abs, full_row_fail], law)
    assert sm["n_draws_total"] == 3 and sm["n_draws"] == 1
    assert abs(sm["abstention_rate"] - 1.0 / 3.0) < 1e-12
    assert abs(sm["failure_rate"] - 1.0 / 3.0) < 1e-12
    assert sm["cov95_ci_low"] > 0.0 and sm["cov95_ci_high"] == 1.0
    assert sm["alpha_open_rate"] == 0.0 and sm["nonflat_cate_rate"] == 0.0


def test_anti_cheating_blocks_numeric_note_eval_modules(tmp_path: Path) -> None:
    """anti_cheating static AST scanner must block numeric_notes_eval & numeric_notes_transfer_eval."""
    bad1 = tmp_path / "cheat_num.py"
    bad1.write_text("from benchmarks.swarm_bench_v1.numeric_notes_eval import get_numeric_note_laws\n", encoding="utf-8")
    rep1 = audit_estimator_source([bad1])
    assert not rep1.passed

    bad2 = tmp_path / "cheat_txf.py"
    bad2.write_text("x = 'numeric_notes_transfer_eval'\n", encoding="utf-8")
    rep2 = audit_estimator_source([bad2])
    assert not rep2.passed


def test_bench_n20k_nonlinear_scenario_uses_exact_generating_basis_and_drops_r_heuristic() -> None:
    """Astra §6 fix: nonlinear_p20_single_mod reports exact generating-basis CR bound & relabels raw-linear."""
    from scripts.swarm.bench_n20k_scenario import SCENARIOS, build_scenario

    nl_spec = [s for s in SCENARIOS if s.scenario_id == "nonlinear_p20_single_mod"][0]
    _, _, ceilings = build_scenario(nl_spec, n_ctx=20_000, n_q=500, n_ref=20_000)
    assert "cramer_rao_r_oracle" not in ceilings
    assert ceilings["cramer_rao_pehe_full_linear"] is None
    assert ceilings["spec_diagnostic_raw_linear_is_lower_bound"] is False
    assert ceilings["cramer_rao_pehe_full_generating"] > ceilings["cramer_rao_pehe_oracle"]
    # Misspecified linear-RD approximation floor must be clearly positive (~0.075)
    assert ceilings["spec_diagnostic_raw_linear_approx_rmse"] > 0.05
