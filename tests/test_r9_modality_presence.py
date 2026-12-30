"""Unit and end-to-end tests for Round 9 modality presence, capture-state shift,
encounter rich stabilization, numeric text parsing, and protected X_manual (Track A).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.encounter_features import fit_encounter_features
from oci.swarm_pipeline.modality_presence import (
    MODALITY_STREAMS,
    NestedModalityPresence,
    compute_capture_state_shift,
    fit_modality_presence_map,
    prepare_modality_presence_cache,
)
from oci.swarm_pipeline.neural_numeric import (
    _extract_masked_clause_mentions_full,
    canonicalize_note_units_text,
    parse_patient_numeric_mentions,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientEncounter, PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35


def test_modality_presence_static_hygiene() -> None:
    repo = Path(__file__).resolve().parents[1]
    mp_file = repo / "oci" / "swarm_pipeline" / "modality_presence.py"
    ef_file = repo / "oci" / "swarm_pipeline" / "encounter_features.py"
    nn_file = repo / "oci" / "swarm_pipeline" / "neural_numeric.py"
    for p in (mp_file, ef_file, nn_file):
        assert "np.empty(" not in p.read_text(encoding="utf-8")
    report = audit_estimator_source([str(mp_file), str(ef_file), str(nn_file)])
    assert report.passed and report.violations == [], f"AST violations: {report}"


def test_modality_presence_zero_cols_on_complete_and_active_on_partial() -> None:
    # Complete-modality cohort: zero variance on every presence indicator -> 0 columns!
    rng = np.random.default_rng(11)
    n_c, n_q = 40, 10
    X = rng.normal(size=(n_c + n_q, 4))
    hists = tuple(
        PatientHistory(
            notes=(PatientNote(-5.0, "clinic", "stable exam"),),
            labs={"hgb": ((-4.0, 12.0),)},
            vitals={"sbp": ((-3.0, 120.0),)},
            pros={"fatigue": ((-2.0, 3.0),)},
            encounters=(PatientEncounter(day=-5.0, setting="outpatient", icd10cm=("I10",), cpt=("99213",)),),
        )
        for _ in range(n_c + n_q)
    )
    st_full = FactualStudy(
        "full", "continuous", "multimodal",
        (np.arange(n_c) % 2).astype(np.int8), rng.normal(size=n_c), n_q,
        X[:n_c], X[n_c:], histories_ctx=hists[:n_c], histories_q=hists[n_c:],
    )
    cache_full = prepare_modality_presence_cache(st_full)
    mp_full = fit_modality_presence_map(cache_full.ctx)
    assert len(mp_full.names) == 0
    assert mp_full.transform(cache_full.query).shape == (n_q, 0)

    # Partial whole-modality missingness + capture-state shift on query:
    # In context: 100% have PROs, 50% have notes; in query: first 4 lack PROs (unseen capture state!)
    h_ctx = tuple(
        PatientHistory(
            notes=((PatientNote(-5.0, "clinic", "note"),) if i % 2 == 0 else ()),
            labs={"hgb": ((-4.0, 12.0),)},
            vitals={},
            pros={"fatigue": ((-2.0, 3.0),)},
            encounters=None,
        )
        for i in range(n_c)
    )
    h_q = tuple(
        PatientHistory(
            notes=((PatientNote(-5.0, "clinic", "note"),) if i % 2 == 0 else ()),
            labs={"hgb": ((-4.0, 12.0),)},
            vitals={},
            pros=({} if i < 4 else {"fatigue": ((-2.0, 3.0),)}),
            encounters=None,
        )
        for i in range(n_q)
    )
    st_shift = FactualStudy(
        "shift", "continuous", "longitudinal_text_only",
        (np.arange(n_c) % 2).astype(np.int8), rng.normal(size=n_c), n_q,
        histories_ctx=h_ctx, histories_q=h_q,
    )
    c_sh = prepare_modality_presence_cache(st_shift)
    mp_sh = fit_modality_presence_map(c_sh.ctx)
    assert "mod__has_notes" in mp_sh.names
    assert "mod__has_pros" not in mp_sh.names  # constant in ctx -> dropped cleanly!

    shift_rep = compute_capture_state_shift(c_sh)
    assert set(shift_rep["per_stream"].keys()) == set(MODALITY_STREAMS)
    assert shift_rep["unseen_modality_capture_query_mask"] == [True] * 4 + [False] * (n_q - 4)
    assert shift_rep["any_unseen_query_capture_state"] is True
    assert shift_rep["cohort_shift_warning"] is True
    assert shift_rep["per_stream"]["pros"]["unseen_q_count"] == 4

    # Strictly row-independent mask check (singleton query == batched query!)
    for qi in (0, 3, 4, 9):
        st_1 = FactualStudy(
            "shift", "continuous", "longitudinal_text_only",
            (np.arange(n_c) % 2).astype(np.int8), rng.normal(size=n_c), 1,
            histories_ctx=h_ctx, histories_q=(h_q[qi],),
        )
        rep_1 = compute_capture_state_shift(prepare_modality_presence_cache(st_1))
        assert rep_1["unseen_modality_capture_query_mask"][0] == shift_rep["unseen_modality_capture_query_mask"][qi]
        assert rep_1["unseen_joint_pattern_query_mask"][0] == shift_rep["unseen_joint_pattern_query_mask"][qi]


def test_encounter_rich_partial_missingness_cap_and_observed_rate() -> None:
    # Patient with 19 uncoded visits + 1 coded I10 visit vs patient with 20 coded I10 visits
    h_sparse_sys = PatientHistory(
        encounters=(
            *(PatientEncounter(day=-float(k + 2), setting="outpatient", icd10cm=None, cpt=None) for k in range(19)),
            PatientEncounter(day=-1.0, setting="outpatient", icd10cm=("I10",), cpt=("99213",)),
        )
    )
    h_all_obs = PatientHistory(
        encounters=tuple(
            PatientEncounter(day=-float(k + 1), setting="outpatient", icd10cm=("I10",), cpt=("99213",))
            for k in range(20)
        )
    )
    h_all_obs_older = PatientHistory(
        encounters=tuple(
            PatientEncounter(day=-float(5 * (k + 1)), setting="outpatient", icd10cm=("I10",), cpt=("99213",))
            for k in range(5)
        )
    )
    h_zero = PatientHistory(
        encounters=tuple(
            PatientEncounter(day=-float(k + 1), setting="outpatient", icd10cm=("E119",), cpt=("99214",))
            for k in range(5)
        )
    )
    train = (h_sparse_sys, h_all_obs, h_all_obs_older, h_zero) * 8
    fmap = fit_encounter_features(train, mode="sequence", rich=True)
    # Check bounded observed rate column exists and capped extrapolation prevents 20x blow-up
    rate_cols = [j for j, nm in enumerate(fmap.names) if "__rate_" in nm]
    assert rate_cols, f"Expected bounded observed-visit rate columns in rich mode: {fmap.names}"
    supp = fmap.support_values((h_sparse_sys, h_all_obs, h_all_obs_older, h_zero))
    # Find icd I10 slot from vocabulary_metadata
    meta = fmap.vocabulary_metadata()
    i10_slot = next(slot for slot, (src, code) in meta.items() if src == "icd" and code == "I10")
    i10_col = fmap.names.index(f"encounter__bag__{i10_slot}")
    # With 4.0 cap: log1p(1 * 4.0) = log1p(4) = 1.6094 instead of log1p(20) = 3.0445!
    assert abs(float(supp[0, i10_col]) - np.log1p(4.0)) < 1e-10
    assert abs(float(supp[1, i10_col]) - np.log1p(20.0)) < 1e-10
    # Verify EB-shrunk observed rate stabilizes obs=1 toward training prevalence prior (m0 = 2.0)
    i10_rate_col = fmap.names.index(f"encounter__bag__rate_{i10_slot}")
    # Across (h_sparse_sys: 1/1, h_all_obs: 20/20, h_all_obs_older: 5/5, h_zero: 0/5): tot_counts=26, tot_obs=31
    p_bar_i10 = 26.0 / 31.0
    assert abs(float(supp[0, i10_rate_col]) - (1.0 + 2.0 * p_bar_i10) / 3.0) < 1e-10
    assert abs(float(supp[1, i10_rate_col]) - (20.0 + 2.0 * p_bar_i10) / 22.0) < 1e-10
    assert abs(float(supp[3, i10_rate_col]) - (0.0 + 2.0 * p_bar_i10) / 7.0) < 1e-10
    # age3 column exists and captures 3rd-most-recent occurrence cleanly for any continuous window
    age3_cols = [j for j, nm in enumerate(fmap.names) if f"age3_{i10_slot}" in nm]
    assert len(age3_cols) == 1
    assert np.isnan(supp[0, age3_cols[0]])  # only 1 I10 visit -> undefined age3
    assert abs(float(supp[1, age3_cols[0]]) - np.log1p(3.0)) < 1e-10  # visits at -1, -2, -3 -> 3rd-most-recent = -3!
    assert abs(float(supp[2, age3_cols[0]]) - np.log1p(15.0)) < 1e-10  # visits at -5, -10, -15 -> 3rd-most-recent = -15!


def test_neural_numeric_spelled_si_units_compound_rates_and_date_safety() -> None:
    def _p(text: str) -> list[tuple[float, str]]:
        t = canonicalize_note_units_text(text, extended_units=True, allow_kv_ratios=True)
        return [
            (round(v.value, 4), v.unit_family)
            for v in parse_patient_numeric_mentions(
                PatientHistory(notes=(PatientNote(-3.0, "clinic", t),)),
                use_paraphrase_numkm=True,
            )
        ]

    # Spelled-out SI units & SI Gray match abbreviated equivalents identically
    assert _p("Lesion 3.8 centimeters") == _p("Lesion 38 mm") == [(3.8, "length")]
    assert _p("Weight 72 kilograms") == _p("Weight 72 kg") == [(72000.0, "mass")]
    assert _p("Dose 150 milligrams") == _p("Dose 150 mg") == [(0.15, "mass")]
    assert _p("Delivered 60 Gy") == _p("Delivered 6000 cGy") == [(60.0, "absorbed_dose")]
    assert _p("Level 12 ng/mL") == _p("Level 12 ug/L")
    # Compound rate/BSA unit does NOT leak 1.73 as a separate measurement!
    egfr = _p("eGFR 42 mL/min/1.73m2")
    assert egfr == [(42.0, "vol_rate_bsa")]
    assert _p("Clearance 54 mL/min") == [(54.0, "vol_rate")]
    # Explicit colon/equals key-value ratio parses cleanly while dates stay excluded!
    assert _p("rating: 7/10") == [(7.0, "unknown"), (10.0, "unknown")]
    assert _p("score = 4/5") == [(4.0, "unknown"), (5.0, "unknown")]
    assert _p("Follow up 3/20") == []
    assert _p("return for f/u 3/20") == []
    assert _p("n/v 3/10") == []
    assert _p("dated: 3/10") == []
    assert _p("CT chest/abdomen/pelvis 03/20/2025") == []


def test_e2e_whole_modality_informative_missingness_improves_and_respects_exclude_cadence() -> None:
    rng = np.random.default_rng(7)
    n_ctx, n_q = 360, 120
    n = n_ctx + n_q
    z_lab = rng.normal(size=n)
    has_pro = (rng.uniform(size=n) > 0.45).astype(float)
    pro_val = rng.normal(size=n)
    e = expit(0.5 * z_lab + 1.8 * (has_pro - 0.5) + 0.5 * has_pro * pro_val)
    A = (rng.uniform(size=n) < e).astype(np.int8)
    # Strong nonlinear interaction between whole-modality missingness (has_pro) and z_lab^2!
    mu = 1.0 * z_lab + 3.0 * (has_pro - 0.5) + 1.5 * has_pro * pro_val + 1.5 * has_pro * (z_lab ** 2 - 1.0)
    Y = mu[:n_ctx] + rng.normal(0.0, 0.8, size=n_ctx)

    hists = tuple(
        PatientHistory(
            notes=(),
            labs={"hgb": ((-10.0, float(z_lab[i])),)},
            vitals={},
            pros=({"fatigue": ((-5.0, float(pro_val[i])),)} if has_pro[i] > 0.5 else {}),
        )
        for i in range(n)
    )
    st = FactualStudy(
        "r9_mod_miss", "continuous", "longitudinal_text_only",
        A[:n_ctx], Y, n_q, histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx:],
    )
    p_base = UnifiedCausalPipelineV35.v35_base(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, use_modality_presence=False
    ).fit_predict(st, seed=0)
    p_mod = UnifiedCausalPipelineV35.v35_base(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, use_modality_presence=True
    ).fit_predict(st, seed=0)

    rmse_base = float(np.sqrt(np.mean((p_base.mu0 - mu[n_ctx:]) ** 2)))
    rmse_mod = float(np.sqrt(np.mean((p_mod.mu0 - mu[n_ctx:]) ** 2)))
    assert rmse_mod < rmse_base * 0.80, f"Expected >=20% arm RMSE reduction on nonlinear whole-modality missingness: {rmse_mod:.4f} vs {rmse_base:.4f}"
    assert "capture_state_shift" in p_mod.extra
    assert p_mod.extra["capture_state_shift"]["any_unseen_query_capture_state"] is False

    # exclude_cadence=True strips modality_presence cleanly -> exact parity with BASE exclude_cadence=True
    p_ex_base = UnifiedCausalPipelineV35.v35_base(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False,
        exclude_cadence=True, use_modality_presence=False,
    ).fit_predict(st, seed=0)
    p_ex_mod = UnifiedCausalPipelineV35.v35_base(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False,
        exclude_cadence=True, use_modality_presence=True,
    ).fit_predict(st, seed=0)
    assert abs(p_ex_base.ate - p_ex_mod.ate) < 1e-12
    assert float(np.max(np.abs(p_ex_base.mu0 - p_ex_mod.mu0))) < 1e-12
