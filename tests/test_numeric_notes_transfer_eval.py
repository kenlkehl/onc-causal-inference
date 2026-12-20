"""Tests for unseen-template & overlapping-unit numeric-note transfer benchmark (Lexicon F)."""
from __future__ import annotations

import math
import re

import numpy as np

from benchmarks.swarm_bench_v1.metrics import score_prediction
from benchmarks.swarm_bench_v1.numeric_notes_transfer_eval import (
    _LEXICON_F_BOILERPLATE,
    _LEXICON_F_COUNT_DISTRACTORS,
    _LEXICON_F_LENGTH_DISTRACTORS,
    _LEXICON_F_NOTE_TYPES,
    _LEXICON_F_QUERY_TEMPLATES,
    _LEXICON_F_TRAIN_TEMPLATES,
    StructuredOracleControl,
    UnitsOnlyParserControl,
    evaluate_extraction_fidelity,
    extract_units_only_features,
    get_numeric_transfer_laws,
)


def test_lexicon_f_zero_overlap_with_all_six_prior_lexicons_and_disjoint_train_query() -> None:
    """Lexicon F shares ZERO phrases with Tiers 1/2A/2B/2C + Lexicons D/E, and train vs query are disjoint."""
    from benchmarks.swarm_bench_v1 import tier2_locked, tier2b_locked, tier2c_locked
    from benchmarks.swarm_bench_v1.numeric_notes_eval import (
        _LEXICON_E_BOILERPLATE,
        _LEXICON_E_NOTE_TYPES,
        _LEXICON_E_TEMPLATES,
    )
    from benchmarks.swarm_bench_v1.repeated_draw_eval import (
        _LEXICON_D_BOILERPLATE,
        _LEXICON_D_CONCEPTS,
        _LEXICON_D_DISTRACTORS,
        _LEXICON_D_NOTE_TYPES,
    )
    from benchmarks.swarm_bench_v1.tier1_dev import TIER1_LEXICON

    # 1. Strictly disjoint train vs query phrasing templates for every factor
    all_train: set[str] = set()
    all_query: set[str] = set()
    for fn in _LEXICON_F_TRAIN_TEMPLATES:
        tr_s = {s.lower().strip() for s in _LEXICON_F_TRAIN_TEMPLATES[fn]}
        q_s = {s.lower().strip() for s in _LEXICON_F_QUERY_TEMPLATES[fn]}
        assert len(tr_s) == 4 and len(q_s) == 4
        assert not (tr_s & q_s), f"Train/query template overlap for {fn}: {tr_s & q_s}"
        all_train |= tr_s
        all_query |= q_s
    assert not (all_train & all_query)

    # 2. Zero overlap against all six prior lexicons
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

    lex_e: set[str] = set()
    for tmpls in _LEXICON_E_TEMPLATES.values():
        lex_e.update(s.lower().strip() for s in tmpls)
    lex_e.update(s.lower().strip() for s in _LEXICON_E_BOILERPLATE)
    lex_e.update(s.lower().strip() for s in _LEXICON_E_NOTE_TYPES)

    lex_f = (
        all_train
        | all_query
        | {s.lower().strip() for s in _LEXICON_F_BOILERPLATE}
        | {s.lower().strip() for s in _LEXICON_F_NOTE_TYPES}
        | {s.lower().strip() for s in _LEXICON_F_COUNT_DISTRACTORS}
        | {s.lower().strip() for s in _LEXICON_F_LENGTH_DISTRACTORS}
    )
    prior_sets = {
        "Tier1": _lex_set(TIER1_LEXICON),
        "Tier2A": _lex_set(tier2_locked.TIER2_LEXICON),
        "Tier2B": _bank_set(
            tier2b_locked._NARRATIVE_CONCEPTS,
            tier2b_locked._T2B_BOILERPLATE,
            tier2b_locked._T2B_NOTE_TYPES,
            tier2b_locked._T2B_DISTRACTORS,
        ),
        "Tier2C": _bank_set(
            tier2c_locked._T2C_CONCEPTS,
            tier2c_locked._T2C_BOILERPLATE,
            tier2c_locked._T2C_NOTE_TYPES,
            tier2c_locked._T2C_DISTRACTORS,
        ),
        "LexiconD": _bank_set(
            _LEXICON_D_CONCEPTS,
            _LEXICON_D_BOILERPLATE,
            _LEXICON_D_NOTE_TYPES,
            _LEXICON_D_DISTRACTORS,
        ),
        "LexiconE": lex_e,
    }
    for name, pset in prior_sets.items():
        assert not (lex_f & pset), f"Lexicon F overlaps with {name}: {lex_f & pset}"


def test_transfer_laws_opaque_ids_unit_shift_missing_visits_and_disjoint_rendered_templates() -> None:
    """Verify opaque randomized IDs, train->query template & unit shift, missing visits, and distractors."""
    laws = get_numeric_transfer_laws()
    assert [lw.law_id for lw in laws] == [
        "lawT1_transfer_overlap_bin_het",
        "lawT2_transfer_overlap_bin_null",
        "lawT3_transfer_overlap_cont_het",
    ]
    forbidden_hints = ("null", "het", "bin", "cont", "overlap", "anc", "lymph", "spleen", "liver", "t01", "t02", "t03")

    seen_sids: set[str] = set()
    for law in laws:
        assert law.n_ctx == 500 and law.n_q == 200 and law.default_reps == 5
        assert law.metadata["naive_bias_over_eif_se"] >= 4.0

        study, truth = law.sample_draw(0)
        study.validate()
        assert truth.study_id == study.study_id
        assert study.study_id not in seen_sids
        seen_sids.add(study.study_id)
        assert re.fullmatch(r"txf_[0-9a-f]{10}", study.study_id)
        assert not any(tok in study.study_id.lower() for tok in forbidden_hints)
        assert truth.active_manual_cols == ()
        assert study.histories_ctx is not None and study.histories_q is not None

        # Verify train-only stems appear in ctx (never q) and query-only stems appear in q (never ctx)
        ctx_corpus = "\n".join(nt.text for h in study.histories_ctx for nt in h.notes)
        q_corpus = "\n".join(nt.text for h in study.histories_q for nt in h.notes)
        assert "Neutrophil differential yielded an ANC of" in ctx_corpus
        assert "Neutrophil differential yielded an ANC of" not in q_corpus
        assert "Polymorphonuclear leukocyte reserve checked at" in q_corpus
        assert "Polymorphonuclear leukocyte reserve checked at" not in ctx_corpus
        assert "Craniocaudal spleen length spanned" in ctx_corpus
        assert "Craniocaudal spleen length spanned" not in q_corpus
        assert "Spleen pole-to-pole dimension checked at" in q_corpus
        assert "Spleen pole-to-pole dimension checked at" not in ctx_corpus

        # Verify mixed equivalent units + distribution shift (more K/uL & mm in query than ctx!)
        ctx_k_frac = len(re.findall(r"(?:K/uL|x10\^3/uL)", ctx_corpus)) / max(
            1, len(re.findall(r"(?:K/uL|x10\^3/uL|cells/uL|/uL)", ctx_corpus))
        )
        q_k_frac = len(re.findall(r"(?:K/uL|x10\^3/uL)", q_corpus)) / max(
            1, len(re.findall(r"(?:K/uL|x10\^3/uL|cells/uL|/uL)", q_corpus))
        )
        assert q_k_frac > ctx_k_frac + 0.15, f"Expected unit shift ctx={ctx_k_frac:.2f} -> q={q_k_frac:.2f}"

        # Verify irregular visit counts (2..5) & missing factor mentions (some 1-mention delta==0)
        vis_counts = {len(h.notes) for h in study.histories_ctx[:80]}
        assert {2, 3, 4, 5}.issubset(vis_counts)
        obs_anc = truth.metadata["exact_features_ctx"]["obs_count_anc_count"]
        assert float(np.mean(obs_anc == 1.0)) > 0.05

        # Verify historical/negated same-unit distractors rendered
        assert "no current hematologic alert" in ctx_corpus or "cytopenia denied" in ctx_corpus
        assert "absent today" in q_corpus or "no current mass" in q_corpus

        # Verify non-degeneracy vs exact null
        if law.is_null_cate:
            assert float(np.std(truth.cate_q)) == 0.0
            assert abs(truth.ate_pop) < 1e-12
        elif law.outcome_type == "binary":
            assert float(np.std(truth.cate_q)) >= 0.14
        else:
            assert float(np.std(truth.cate_q)) >= 0.90


def test_units_only_parser_fails_same_unit_separation_while_structured_oracle_succeeds() -> None:
    """Core §7.1 proof: units-only parser fails same-unit contrasts & causal PEHE vs structured oracle."""
    laws = {lw.law_id: lw for lw in get_numeric_transfer_laws()}
    law = laws["lawT1_transfer_overlap_bin_het"]
    study, truth = law.sample_draw(0)
    assert study.histories_ctx is not None and study.histories_q is not None

    # 1. Extraction fidelity check: units-only parser collapses same-unit difference Z(f1) - Z(f2)!
    U_ctx, _ = extract_units_only_features(study.histories_ctx)
    U_q, _ = extract_units_only_features(study.histories_q)
    fid_units = evaluate_extraction_fidelity(
        U_ctx,
        U_q,
        truth.metadata["exact_features_ctx"],
        truth.metadata["exact_features_q"],
        distractor_features_q=truth.metadata["distractor_features_q"],
    )
    assert fid_units["mean_same_unit_diff_probe_r2_q"] < 0.12, (
        f"Units-only parser unexpectedly recovered same-unit diff: {fid_units}"
    )

    # Oracle exact features achieve R^2 == 1.0, false_join_rate == 0.0, low distractor leakage!
    O_ctx = np.column_stack([truth.metadata["exact_features_ctx"][k] for k in truth.metadata["oracle_feature_names"]])
    O_q = np.column_stack([truth.metadata["exact_features_q"][k] for k in truth.metadata["oracle_feature_names"]])
    fid_oracle = evaluate_extraction_fidelity(
        O_ctx,
        O_q,
        truth.metadata["exact_features_ctx"],
        truth.metadata["exact_features_q"],
        distractor_features_q=truth.metadata["distractor_features_q"],
    )
    assert fid_oracle["mean_last_probe_r2_q"] > 0.999
    assert fid_oracle["mean_same_unit_diff_probe_r2_q"] > 0.999
    assert fid_oracle["same_unit_false_join_rate"] == 0.0
    assert fid_oracle["distractor_max_abs_r_q"] < 0.25

    # 2. Causal control comparison over 3 draws: StructuredOracleControl dramatically beats UnitsOnlyParserControl
    units_ctrl = UnitsOnlyParserControl()
    oracle_ctrl = StructuredOracleControl()
    pehe_u, pehe_o, ate_err_u, ate_err_o = [], [], [], []
    for d in range(3):
        st, tr = law.sample_draw(d)
        pu = units_ctrl.fit_predict(st, seed=0)
        po = oracle_ctrl.fit_predict_with_oracle(st, tr, seed=0)
        ru = score_prediction(pu, tr, method_name=units_ctrl.name)
        ro = score_prediction(po, tr, method_name=oracle_ctrl.name)
        pehe_u.append(ru["pehe"])
        pehe_o.append(ro["pehe"])
        ate_err_u.append(abs(ru["ate_bias_pop"]))
        ate_err_o.append(abs(ro["ate_bias_pop"]))

    assert float(np.mean(pehe_o)) < float(np.mean(pehe_u)) - 0.04, (
        f"Oracle PEHE {np.mean(pehe_o):.4f} did not clearly beat units-only {np.mean(pehe_u):.4f}"
    )
    assert float(np.mean(ate_err_o)) < float(np.mean(ate_err_u)) - 0.08, (
        f"Oracle |ATE err| {np.mean(ate_err_o):.4f} did not clearly beat units-only {np.mean(ate_err_u):.4f}"
    )


def test_extraction_fidelity_noise_control_and_exact_factual_y_scale() -> None:
    """Regression for Astra §5.3 (Gaussian noise must fail same_unit_false_join_rate) & §6.3 (exact Y SD)."""
    laws = {lw.law_id: lw for lw in get_numeric_transfer_laws()}
    law_t3 = laws["lawT3_transfer_overlap_cont_het"]
    study, truth = law_t3.sample_draw(0)

    # §5.3: 50 independent Gaussian noise columns must score 1.00 failure (never 0.03!)
    rng = np.random.default_rng(20261220)
    noise_ctx = rng.standard_normal((study.n_ctx, 50))
    noise_q = rng.standard_normal((study.n_q, 50))
    fid_noise = evaluate_extraction_fidelity(
        noise_ctx,
        noise_q,
        truth.metadata["exact_features_ctx"],
        truth.metadata["exact_features_q"],
    )
    assert fid_noise["same_unit_false_join_rate"] == 1.0
    assert fid_noise["same_unit_recovered_separation_rate"] == 0.0

    # §6.3: continuous outcome_scale must include E[e(1-e) tau^2] and match empirical SD of factual Y
    ys = []
    for d in range(12):
        st_d, _ = law_t3.sample_draw(d)
        ys.append(st_d.Y_ctx)
    emp_sd = float(np.std(np.concatenate(ys)))
    assert abs(truth.outcome_scale - emp_sd) / emp_sd < 0.04, (
        f"truth.outcome_scale={truth.outcome_scale:.4f} deviates from empirical factual Y SD={emp_sd:.4f}"
    )
