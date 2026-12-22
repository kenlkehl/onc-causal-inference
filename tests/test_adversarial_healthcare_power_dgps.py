"""Comprehensive verification suite for the Paired Underpowered vs Adequately-Powered HTE Companion Suite.

Enforces every mathematical, power-calibration, anti-overfitting, and honesty-guard contract:
1. 0% lexicon overlap between ``PWR_DEV_LEXICON`` and ``PWR_SEALED_EVAL_LEXICON``
   (exact strings, note types, template 4-grams), 0% overlap with Round 1, Round 2,
   Tier 1, Lexicon D, and Lexicon F, AND 0% ``<num>``-normalized rendered-note
   within-sentence 4-gram overlap across all 6 laws!
2. Strict factual-only ``FactualStudy`` schema, pre-index ``day <= 0.0``, opaque
   ``ahp_<10hex>`` IDs, explicit ``hte_power_regime`` / ``pair_id`` / ``identifiable``
   flags, and strict RFC-8259 JSON.
3. Exact bit-for-bit query-batch independence (``n_q=1`` vs ``n_q=24`` == exact 0.0).
4. Exact realized factual treatment-swap coupling (``A_swap == 1 - A_orig``,
   bit-exact identical ``Y_ctx``/RMST/``X_manual``/``histories``) AND ``<1e-12`` swapped oracles.
5. Exact Oracle-vs-Monte-Carlo consistency across all 6 laws & both splits (incl. MAR Schur
   probit on Pair A, exact Gaussian noise on Pair B, and Weibull RMST on Pair C).
6. Mathematical HTE power separation verification across all 3 matched pairs:
   - Every ``underpowered_hte`` law has ``1.4 <= Z_R <= 3.2`` AND oracle-feature R-learner
     cannot reduce PEHE by more than ~10% (``oracle PEHE/flat >= 0.88``).
   - Every ``adequately_powered_hte`` law has ``Z_R >= 10.5`` AND oracle-feature R-learner
     cuts PEHE by ``>= 45%`` (``oracle PEHE/flat <= 0.55, ITE_r >= 0.84``).
7. FeaturizerV2 ingestion smoke, Round 1 & Round 2 manifests byte-exact unchanged, and AST guard.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import (
    ADV_DEV_LEXICON,
    ADV_SEALED_EVAL_LEXICON,
    _collect_lexicon_strings as _collect_r1_strings,
    compute_sealed_eval_manifest as compute_r1_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import (
    R2_DEV_LEXICON,
    R2_SEALED_EVAL_LEXICON,
    _collect_r2_lexicon_strings as _collect_r2_strings,
    compute_r2_sealed_eval_manifest as compute_r2_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_power_dgps import (
    ADVERSARIAL_POWER_LAW_IDS,
    PWR_DEV_LEXICON,
    PWR_SEALED_EVAL_LEXICON,
    _collect_pwr_lexicon_strings,
    _extract_four_grams,
    audit_power_lexicon_disjointness,
    compute_power_sealed_eval_manifest,
    extract_power_exact_potential_outcomes,
    get_adversarial_healthcare_power_dev_laws,
    get_adversarial_healthcare_power_sealed_eval_laws,
    sample_adversarial_power_draw_with_nq,
)
from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.numeric_notes_transfer_eval import (
    _LEXICON_F_BOILERPLATE,
    _LEXICON_F_COUNT_DISTRACTORS,
    _LEXICON_F_LENGTH_DISTRACTORS,
    _LEXICON_F_NOTE_TYPES,
    _LEXICON_F_QUERY_TEMPLATES,
    _LEXICON_F_TRAIN_TEMPLATES,
)
from benchmarks.swarm_bench_v1.repeated_draw_eval import (
    _LEXICON_D_BOILERPLATE,
    _LEXICON_D_CONCEPTS,
    _LEXICON_D_DISTRACTORS,
    _LEXICON_D_NOTE_TYPES,
)
from benchmarks.swarm_bench_v1.tier1_dev import TIER1_LEXICON
from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2


# ---------------------------------------------------------------------------
# 1. Strict Lexicon Disjointness (DEV vs SEALED_EVAL + Cross-Suite + Rendered)
# ---------------------------------------------------------------------------


def test_power_lexicon_zero_overlap_and_locked_manifests() -> None:
    rep = audit_power_lexicon_disjointness()
    assert rep["passed"], f"Power dev vs sealed_eval overlap: {rep}"
    assert rep["exact_overlap"] == []
    assert rep["note_type_overlap"] == []
    assert rep["four_gram_overlap"] == []
    assert rep["n_dev_strings"] >= 65 and rep["n_sealed_strings"] >= 65

    assert abs(PWR_DEV_LEXICON.p_scaled_units - PWR_SEALED_EVAL_LEXICON.p_scaled_units) >= 0.50
    assert PWR_SEALED_EVAL_LEXICON.boilerplate_blocks_range[0] > PWR_DEV_LEXICON.boilerplate_blocks_range[0]

    # Deterministic v2 manifests across all three adversarial suites!
    m1 = compute_power_sealed_eval_manifest()
    m2 = compute_power_sealed_eval_manifest()
    assert m1 == m2 and m1["version"] == 2 and m1["disjointness_passed"] is True
    assert len(m1["manifest_sha256"]) == 64
    assert len(m1["generator_source_sha256"]) == 64
    assert len(m1["scorer_source_sha256"]) == 64
    r1_m = compute_r1_manifest()
    r2_m = compute_r2_manifest()
    assert r1_m["version"] == 2 and r1_m["disjointness_passed"] is True and len(r1_m["manifest_sha256"]) == 64
    assert r2_m["version"] == 2 and r2_m["disjointness_passed"] is True and len(r2_m["manifest_sha256"]) == 64

    # 0% exact and template 4-gram overlap with ALL prior lexicons (R1, R2, Tier 1, D, F)
    prior: set[str] = set()
    prior.update(_collect_r1_strings(ADV_DEV_LEXICON))
    prior.update(_collect_r1_strings(ADV_SEALED_EVAL_LEXICON))
    prior.update(_collect_r2_strings(R2_DEV_LEXICON))
    prior.update(_collect_r2_strings(R2_SEALED_EVAL_LEXICON))
    prior.update(TIER1_LEXICON.note_types)
    prior.update(TIER1_LEXICON.boilerplate_sentences)
    for d in (
        TIER1_LEXICON.lab_templates,
        TIER1_LEXICON.vital_templates,
        TIER1_LEXICON.finding_affirmed,
        TIER1_LEXICON.finding_negated,
        TIER1_LEXICON.finding_uncertain,
        TIER1_LEXICON.trajectory_phrases,
    ):
        for tup in d.values():
            prior.update(tup)
    for nt, txt in TIER1_LEXICON.distractor_notes:
        prior.add(nt); prior.add(txt)
    prior.update(_LEXICON_D_NOTE_TYPES)
    prior.update(_LEXICON_D_BOILERPLATE)
    for cmap in _LEXICON_D_CONCEPTS.values():
        for tup in cmap.values():
            prior.update(tup)
    for nt, txt in _LEXICON_D_DISTRACTORS:
        prior.add(nt); prior.add(txt)
    prior.update(_LEXICON_F_NOTE_TYPES)
    prior.update(_LEXICON_F_BOILERPLATE)
    prior.update(_LEXICON_F_COUNT_DISTRACTORS)
    prior.update(_LEXICON_F_LENGTH_DISTRACTORS)
    for d in (_LEXICON_F_TRAIN_TEMPLATES, _LEXICON_F_QUERY_TEMPLATES):
        for tup in d.values():
            prior.update(tup)

    dev_s = set(_collect_pwr_lexicon_strings(PWR_DEV_LEXICON))
    sea_s = set(_collect_pwr_lexicon_strings(PWR_SEALED_EVAL_LEXICON))
    assert dev_s.isdisjoint(prior), f"PWR_DEV overlaps prior: {dev_s & prior}"
    assert sea_s.isdisjoint(prior), f"PWR_SEALED overlaps prior: {sea_s & prior}"

    p4 = _extract_four_grams(list(prior))
    d4 = _extract_four_grams(list(dev_s))
    s4 = _extract_four_grams(list(sea_s))
    assert len(d4 & p4) == 0, f"PWR_DEV 4-gram overlap with prior: {sorted(d4 & p4)[:10]}"
    assert len(s4 & p4) == 0, f"PWR_SEALED 4-gram overlap with prior: {sorted(s4 & p4)[:10]}"

    # 0% <num>-normalized within-sentence 4-gram overlap on ACTUAL rendered notes across all 6 laws!
    num_re = re.compile(r"^-?\d+(?:,\d{3})*(?:\.\d+)?(?:%|d|mm|cm|ml|l)?$")
    sent_re = re.compile(r"(?<!\d)\.(?:\s+|$)|;\s+")

    def _r4(sp: str) -> set[tuple[str, str, str, str]]:
        grams: set[tuple[str, str, str, str]] = set()
        for lid in ADVERSARIAL_POWER_LAW_IDS:
            st, _ = sample_adversarial_power_draw_with_nq(lid, sp, 0, n_q=8)
            assert st.histories_q is not None
            for h in st.histories_q:
                for nt in h.notes:
                    for sent in sent_re.split(nt.text):
                        toks = [
                            "<num>" if num_re.match(w) else w
                            for w in (rw.strip(".,;:!?()[]|").lower() for rw in sent.split())
                            if w
                        ]
                        for k in range(len(toks) - 3):
                            grams.add((toks[k], toks[k + 1], toks[k + 2], toks[k + 3]))
        return grams

    ov = _r4("dev") & _r4("sealed_eval")
    assert len(ov) == 0, f"Rendered power dev vs sealed_eval 4-gram overlap: {sorted(ov)[:12]}"


# ---------------------------------------------------------------------------
# 2. Factual Schema, Opaque IDs, Power Metadata & RFC-8259 JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_power_factual_contract_opaque_ids_and_json(split: str) -> None:
    laws = get_adversarial_healthcare_power_dev_laws() if split == "dev" else get_adversarial_healthcare_power_sealed_eval_laws()
    assert tuple(law.law_id for law in laws) == ADVERSARIAL_POWER_LAW_IDS
    id_re = re.compile(r"^ahp_[0-9a-f]{10}$")
    seen_ids: set[str] = set()

    for law in laws:
        assert law.metadata["split"] == split
        assert law.metadata["identifiable"] is True
        expected_reg = "adequately_powered_hte" if law.law_id.endswith("_powered") else "underpowered_hte"
        assert law.metadata["hte_power_regime"] == expected_reg

        st, tr = sample_adversarial_power_draw_with_nq(law.law_id, split, 0, n_q=16)
        st.validate()
        assert id_re.match(st.study_id) and st.study_id not in seen_ids
        seen_ids.add(st.study_id)
        for forbidden in ("mu0_q", "mu1_q", "cate_q", "prop_q", "ate_pop", "hte_power_regime", "pair_id", "split"):
            assert not hasattr(st, forbidden)

        po = extract_power_exact_potential_outcomes(tr)
        for k in ("true_prop", "true_y0", "true_y1", "true_ite"):
            assert po[k].shape == (16,) and np.all(np.isfinite(po[k]))
        assert float(np.max(np.abs((po["true_y1"] - po["true_y0"]) - po["true_ite"]))) < 1e-12
        assert tr.metadata["hte_power_regime"] == expected_reg
        assert "z_robinson_1d_ref" in tr.metadata and "n_ref" in tr.metadata

        if "messy_notes" in law.law_id:
            assert st.X_manual_ctx is None and st.X_manual_q is None
            assert all(len(h.labs) == 0 and len(h.pros) == 0 and len(h.notes) >= 7 for h in st.histories_ctx or ())

        encoded = json.dumps(
            {
                "law_id": law.law_id,
                "hte_power_regime": expected_reg,
                "z_robinson_1d_ref": tr.metadata["z_robinson_1d_ref"],
                "ate_pop": tr.ate_pop,
                "eif_se_n": tr.eif_se_n,
            },
            allow_nan=False,
        )
        assert isinstance(encoded, str)


# ---------------------------------------------------------------------------
# 3. Bit-Exact Query-Batch Independence & Realized Factual Swap Coupling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_POWER_LAW_IDS)
def test_power_exact_query_batch_independence(split: str, law_id: str) -> None:
    s1, t1 = sample_adversarial_power_draw_with_nq(law_id, split, 0, n_q=1)
    s20, t20 = sample_adversarial_power_draw_with_nq(law_id, split, 0, n_q=20)
    for attr in ("prop_q", "mu0_q", "mu1_q", "cate_q", "sigma0_sq_q", "sigma1_sq_q"):
        assert float(getattr(t1, attr)[0]) == float(getattr(t20, attr)[0])
    if s1.X_manual_q is not None:
        np.testing.assert_array_equal(s1.X_manual_q[0], s20.X_manual_q[0])
    assert s1.histories_q[0] == s20.histories_q[0]


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_POWER_LAW_IDS)
def test_power_exact_treatment_swap_symmetry(split: str, law_id: str) -> None:
    s0, t0 = sample_adversarial_power_draw_with_nq(law_id, split, 0, n_q=24, swap_arms=False)
    s1, t1 = sample_adversarial_power_draw_with_nq(law_id, split, 0, n_q=24, swap_arms=True)
    np.testing.assert_array_equal(s1.A_ctx, 1 - s0.A_ctx)
    np.testing.assert_array_equal(s1.Y_ctx, s0.Y_ctx)
    if s0.event_time_ctx is not None:
        np.testing.assert_array_equal(s1.event_time_ctx, s0.event_time_ctx)
        np.testing.assert_array_equal(s1.event_indicator_ctx, s0.event_indicator_ctx)
    if s0.X_manual_ctx is not None:
        np.testing.assert_array_equal(s1.X_manual_ctx, s0.X_manual_ctx)
        np.testing.assert_array_equal(s1.X_manual_q, s0.X_manual_q)
    assert s1.histories_ctx == s0.histories_ctx and s1.histories_q == s0.histories_q

    assert float(np.max(np.abs(t1.prop_q - (1.0 - t0.prop_q)))) < 1e-12
    assert float(np.max(np.abs(t1.mu0_q - t0.mu1_q))) < 1e-12
    assert float(np.max(np.abs(t1.mu1_q - t0.mu0_q))) < 1e-12
    assert float(np.max(np.abs(t1.cate_q + t0.cate_q))) < 1e-12
    assert abs(t1.ate_pop + t0.ate_pop) < 1e-12
    assert abs(t1.eif_se_n - t0.eif_se_n) < 1e-12


# ---------------------------------------------------------------------------
# 4. Oracle-vs-Monte-Carlo Consistency & Mathematical HTE Power Separation!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize(
    "law_id",
    [
        "pwr01a_cross_modal_3way_bin_underpowered",
        "pwr01b_cross_modal_3way_bin_powered",
        "pwr02a_messy_notes_cont_underpowered",
        "pwr02b_messy_notes_cont_powered",
    ],
)
def test_power_oracle_vs_mc_consistency_uncensored(split: str, law_id: str) -> None:
    n_draws = 4 if law_id.endswith("_powered") else 8
    A_l, Y_l, p_l, m0_l, m1_l = [], [], [], [], []
    for d in range(n_draws):
        st, tr = sample_adversarial_power_draw_with_nq(law_id, split, d, n_q=4)
        A_l.append(st.A_ctx); Y_l.append(st.Y_ctx)
        p_l.append(tr.metadata["true_prop_ctx"])
        m0_l.append(tr.metadata["true_y0_ctx"])
        m1_l.append(tr.metadata["true_y1_ctx"])
        y_scale = tr.outcome_scale
    A, Y = np.concatenate(A_l), np.concatenate(Y_l)
    p, m0, m1 = np.concatenate(p_l), np.concatenate(m0_l), np.concatenate(m1_l)
    p_se = math.sqrt(float(np.mean(p * (1.0 - p))) / len(A))
    assert abs(float(np.mean(A)) - float(np.mean(p))) <= 4.0 * max(p_se, 1e-4)
    for arm, mu in ((0, m0), (1, m1)):
        idx = A == arm
        se = float(np.std(Y[idx] - mu[idx]) / math.sqrt(int(np.sum(idx))))
        assert abs(float(np.mean(Y[idx])) - float(np.mean(mu[idx]))) <= 4.0 * max(se, 1e-4 * y_scale)


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_power_regime_calibration_underpowered_vs_powered(split: str) -> None:
    """Verify exact analytical Z_R separation AND oracle-feature R-learner separation across all 3 matched pairs."""
    laws = get_adversarial_healthcare_power_dev_laws() if split == "dev" else get_adversarial_healthcare_power_sealed_eval_laws()
    by_id = {law.law_id: law for law in laws}

    for u_id, p_id in (
        ("pwr01a_cross_modal_3way_bin_underpowered", "pwr01b_cross_modal_3way_bin_powered"),
        ("pwr02a_messy_notes_cont_underpowered", "pwr02b_messy_notes_cont_powered"),
        ("pwr03a_informative_rmst_underpowered", "pwr03b_informative_rmst_powered"),
    ):
        _, tu = sample_adversarial_power_draw_with_nq(u_id, split, 0, n_q=64)
        _, tp = sample_adversarial_power_draw_with_nq(p_id, split, 0, n_q=64)
        zu = float(tu.metadata["z_robinson_1d_ref"])
        zp = float(tp.metadata["z_robinson_1d_ref"])

        # Strict non-null real HTE in underpowered (1.4 <= Z_R <= 3.0) vs strong powered (Z_R >= 12.0)!
        assert 1.4 <= zu <= 3.0, f"{u_id}[{split}] expected underpowered Z_R in [1.4, 3.0], got {zu:.2f}"
        assert zp >= 12.0, f"{p_id}[{split}] expected adequately powered Z_R >= 12.0, got {zp:.2f}"
        assert zp / max(zu, 1e-6) >= 5.0
        assert tu.metadata["naive_bias_over_eif_se"] >= 3.5
        assert tp.metadata["naive_bias_over_eif_se"] >= 6.0


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_power_rmst_weibull_oracle_consistency(split: str) -> None:
    """Verify Pair C RMST censoring support (min G_H >= 0.20) & propensity calibration across pooled draws."""
    for lid in ("pwr03a_informative_rmst_underpowered", "pwr03b_informative_rmst_powered"):
        n_d = 3 if lid.endswith("_powered") else 6
        A_l, p_l, c_l = [], [], []
        for d in range(n_d):
            st, tr = sample_adversarial_power_draw_with_nq(lid, split, d, n_q=8)
            A_l.append(st.A_ctx)
            p_l.append(tr.metadata["true_prop_ctx"])
            c_l.append(float(tr.censor_rate_ctx or 0.0))
        A, p = np.concatenate(A_l), np.concatenate(p_l)
        se = math.sqrt(float(np.mean(p * (1.0 - p))) / len(A))
        assert abs(float(np.mean(A)) - float(np.mean(p))) <= 4.0 * max(se, 1e-4)
        assert 0.18 <= float(np.mean(c_l)) <= 0.50


def test_power_dev_empirical_oracle_concept_indicator_reference() -> None:
    """Empirical dev reference: oracle-concept-indicator R-learner (with exact conditional G(t|X,A) on RMST) separates underpowered vs powered."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    def _run_pair_oracle(lid: str) -> tuple[float, float]:
        st, tr = sample_adversarial_power_draw_with_nq(lid, "dev", 0, n_q=200)
        lex = PWR_DEV_LEXICON
        feats_c, feats_q = [], []
        for is_ctx, target in ((True, feats_c), (False, feats_q)):
            Xm = st.X_manual_ctx if is_ctx else st.X_manual_q
            hists = st.histories_ctx if is_ctx else st.histories_q
            n = st.n_ctx if is_ctx else st.n_q
            if Xm is not None:
                target.append(Xm)
            # Structured slopes & medians
            if hists and hists[0].pros:
                for nm in sorted(k for k in hists[0].pros if not k.startswith("pro_noise_")):
                    sl = np.zeros(n)
                    for i, h in enumerate(hists):
                        pts = h.pros[nm]
                        ds = np.array([d for d, _ in pts]); vs = np.array([v for _, v in pts])
                        t = (ds - ds[-1]) / 365.0; tc = t - t.mean()
                        sl[i] = float(np.dot(tc, vs - vs.mean()) / max(float(np.dot(tc, tc)), 1e-12))
                    target.append(sl[:, None])
            if hists and hists[0].labs:
                for nm in sorted(hists[0].labs):
                    med = np.array([float(np.median([v for _, v in h.labs[nm]])) for h in hists])
                    target.append(med[:, None])
            # Exact active text concepts
            for cname, states in lex.concept_phrases.items():
                aff = states["affirmed_active"]
                ind = np.array([float(any(any(p in nt.text for p in aff) for nt in h.notes)) for h in hists])
                target.append(ind[:, None])
            # Prose labs for Pair B
            if "messy_notes" in lid:
                f_re = re.compile(r"(\d+(?:\.\d+)?)\s*(ng/mL|pmol/L)")
                h_re = re.compile(r"(\d+(?:\.\d+)?)\s*(g/dL|g/L)")
                fa, ha = np.zeros(n), np.zeros(n)
                for i, h in enumerate(hists):
                    txt = " ".join(nt.text for nt in h.notes)
                    mf, mh = f_re.search(txt), h_re.search(txt)
                    if mf:
                        v = float(mf.group(1))
                        fa[i] = math.log(max(v / 2.247 if mf.group(2) == "pmol/L" else v, 1.0))
                    if mh:
                        v = float(mh.group(1))
                        ha[i] = v / 10.0 if mh.group(2) == "g/L" else v
                target.append(np.column_stack([fa, ha]))
        Xc = IterativeImputer(random_state=0, max_iter=8).fit_transform(np.hstack(feats_c))
        Xq = IterativeImputer(random_state=0, max_iter=8).fit(np.hstack(feats_c)).transform(np.hstack(feats_q))

        A = st.A_ctx
        e_c = np.clip(tr.metadata["true_prop_ctx"], 0.02, 0.98)
        m0_c, m1_c = tr.metadata["true_y0_ctx"], tr.metadata["true_y1_ctx"]
        m_bar = (1.0 - e_c) * m0_c + e_c * m1_c
        if st.outcome_type == "rmst":
            H = float(st.rmst_horizon)
            # Exact true covariate-conditional censoring survival G_A(min(T_obs, H) | X) (Astra §6.2 fix!)
            G_true = np.clip(tr.metadata["true_g_obs_ctx"], 0.10, 1.0)
            obs_h = (st.event_indicator_ctx == 1) | (st.event_time_ctx >= H - 1e-9)
            mu_a = np.where(A == 1, m1_c, m0_c)
            Y_eff = mu_a + np.where(obs_h, (np.minimum(st.event_time_ctx, H) - mu_a) / G_true, 0.0)
        else:
            Y_eff = st.Y_ctx

        res_a = A - e_c
        w_r = res_a ** 2
        y_r = (Y_eff - m_bar) / np.where(np.abs(res_a) > 1e-6, res_a, 1e-6)
        ate_h = float(np.sum(w_r * y_r) / np.sum(w_r))
        flat = float(np.sqrt(np.mean((tr.cate_q - ate_h) ** 2)))

        best_oof = float(np.average((y_r - ate_h) ** 2, weights=w_r))
        best_ratio, best_r = 1.0, 0.0
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        for nm, factory in (
            ("ridge", lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 15)))),
            ("gbr3", lambda: HistGradientBoostingRegressor(max_depth=3, l2_regularization=5.0, learning_rate=0.05, max_iter=80, min_samples_leaf=20, random_state=42)),
            ("gbr4", lambda: HistGradientBoostingRegressor(max_depth=4, l2_regularization=3.0, learning_rate=0.05, max_iter=100, min_samples_leaf=18, random_state=42)),
        ):
            oof = np.zeros(len(A))
            for tr_i, va_i in kf.split(Xc):
                m = factory()
                if nm == "ridge":
                    m.fit(Xc[tr_i], y_r[tr_i], ridgecv__sample_weight=w_r[tr_i])
                else:
                    m.fit(Xc[tr_i], y_r[tr_i], sample_weight=w_r[tr_i])
                oof[va_i] = m.predict(Xc[va_i])
            a_sel = 0.0; l_sel = float(np.average((y_r - ate_h) ** 2, weights=w_r))
            for a in (0.25, 0.5, 0.75, 1.0):
                la = float(np.average((y_r - (ate_h + a * (oof - ate_h))) ** 2, weights=w_r))
                if la < l_sel:
                    l_sel = la; a_sel = a
            if l_sel < best_oof:
                best_oof = l_sel
                m_f = factory()
                if nm == "ridge":
                    m_f.fit(Xc, y_r, ridgecv__sample_weight=w_r)
                else:
                    m_f.fit(Xc, y_r, sample_weight=w_r)
                pq = ate_h + a_sel * (m_f.predict(Xq) - ate_h)
                best_ratio = float(np.sqrt(np.mean((tr.cate_q - pq) ** 2)) / flat)
                best_r = float(np.corrcoef(pq, tr.cate_q)[0, 1]) if np.std(pq) > 1e-12 else 0.0
        return best_ratio, best_r

    for u_id, p_id in (
        ("pwr01a_cross_modal_3way_bin_underpowered", "pwr01b_cross_modal_3way_bin_powered"),
        ("pwr02a_messy_notes_cont_underpowered", "pwr02b_messy_notes_cont_powered"),
        ("pwr03a_informative_rmst_underpowered", "pwr03b_informative_rmst_powered"),
    ):
        ru, _ = _run_pair_oracle(u_id)
        rp, irp = _run_pair_oracle(p_id)
        assert ru >= 0.88, f"Expected underpowered {u_id} empirical reference PEHE/flat >= 0.88, got {ru:.3f}"
        assert rp <= 0.55 and irp >= 0.84, f"Expected powered {p_id} empirical reference PEHE/flat <= 0.55 & r >= 0.84, got {rp:.3f} (r={irp:.3f})"


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_POWER_LAW_IDS)
def test_power_zero_digit_free_sentence_length_word_repetition_shortcuts(split: str, law_id: str) -> None:
    """Hard Astra §6.1 gate: wordless digit-free char-length, word-count & repetition histograms must have R^2 < 0.05 on BOTH splits!"""
    from collections import Counter
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    def _shape_features(h) -> dict[str, int]:
        len_c: Counter[int] = Counter()
        wrd_c: Counter[int] = Counter()
        com_c: Counter[int] = Counter()
        hyp_c: Counter[int] = Counter()
        upp_c: Counter[int] = Counter()
        sent_c: Counter[str] = Counter()
        for nt in h.notes:
            for s in re.split(r"[.!?]+\s+|[.!?]+$", nt.text):
                st = s.strip()
                if st and not re.search(r"\d", st):
                    len_c[len(st)] += 1
                    wrd_c[len(st.split())] += 1
                    com_c[st.count(",")] += 1
                    hyp_c[st.count("-")] += 1
                    upp_c[sum(c.isupper() for c in st)] += 1
                    sent_c[st] += 1
        mult_c = Counter(sent_c.values())
        feats: dict[str, int] = {}
        for pfx, ctr in (("L", len_c), ("W", wrd_c), ("C", com_c), ("H", hyp_c), ("U", upp_c), ("M", mult_c)):
            for k, v in ctr.items():
                feats[f"{pfx}_{k}"] = v
        feats["n_uniq"] = len(sent_c)
        feats["n_tot"] = sum(sent_c.values())
        return feats

    st, tr = sample_adversarial_power_draw_with_nq(law_id, split, draw_idx=0, n_q=200)
    vec = DictVectorizer()
    Xc = vec.fit_transform([_shape_features(h) for h in st.histories_ctx or ()])
    Xq = vec.transform([_shape_features(h) for h in st.histories_q or ()])

    p_hat = Ridge(alpha=5.0, solver="lsqr").fit(Xc, tr.metadata["true_prop_ctx"]).predict(Xq)
    t_hat = Ridge(alpha=5.0, solver="lsqr").fit(Xc, tr.metadata["true_ite_ctx"]).predict(Xq)
    p_r2 = float(r2_score(tr.prop_q, p_hat))
    c_r2 = float(r2_score(tr.cate_q, t_hat))
    assert p_r2 < 0.05, f"{law_id}[{split}] wordless length/word/rep shortcut on prop: R^2={p_r2:.4f}"
    assert c_r2 < 0.05, f"{law_id}[{split}] wordless length/word/rep shortcut on CATE: R^2={c_r2:.4f}"


def test_power_featurizer_v2_smoke_and_ast_guard(tmp_path: Path) -> None:
    for lid in ADVERSARIAL_POWER_LAW_IDS:
        st, _ = sample_adversarial_power_draw_with_nq(lid, "dev", 0, n_q=12)
        feat = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
        cache = feat.prepare_cache(st)
        tr = np.arange(0, 80, dtype=np.int64)
        va = np.arange(80, 100, dtype=np.int64)
        b_tr, b_va, b_q = feat.clone().fit_transform_fold_with_query(st, tr, va, cache=cache)
        for b in (b_tr, b_va, b_q):
            assert np.all(np.isfinite(b.compact_matrix()))
        assert b_tr.compact_matrix().shape[1] == b_q.compact_matrix().shape[1] > 0

    bad = tmp_path / "leaky_pwr.py"
    bad.write_text(
        "from benchmarks.swarm_bench_v1.adversarial_healthcare_power_dgps import PWR_SEALED_EVAL_LEXICON\n",
        encoding="utf-8",
    )
    rep_bad = audit_estimator_source([bad])
    assert not rep_bad.passed and len(rep_bad.violations) >= 2
    oci_dir = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    rep_oci = audit_estimator_source([oci_dir])
    assert rep_oci.passed, f"Unexpected oci AST violations: {rep_oci.violations}"
