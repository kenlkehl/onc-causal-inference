"""Tests for independent paraphrased numeric-note benchmark (benchmarks/swarm_bench_v1/numeric_notes_eval.py)."""
from __future__ import annotations

import math
import re

import numpy as np

from benchmarks.swarm_bench_v1.baselines import CrossFitDRRidgeBaseline
from benchmarks.swarm_bench_v1.metrics import score_prediction
from benchmarks.swarm_bench_v1.numeric_notes_eval import (
    _LEXICON_E_BOILERPLATE,
    _LEXICON_E_NOTE_TYPES,
    _LEXICON_E_TEMPLATES,
    get_numeric_note_laws,
)


def test_lexicon_e_zero_overlap_with_all_five_prior_lexicons() -> None:
    """Lexicon E must share ZERO phrases or note types with Tier 1, 2A, 2B, 2C, and Lexicon D."""
    from benchmarks.swarm_bench_v1 import tier2_locked, tier2b_locked, tier2c_locked
    from benchmarks.swarm_bench_v1.repeated_draw_eval import (
        _LEXICON_D_BOILERPLATE,
        _LEXICON_D_CONCEPTS,
        _LEXICON_D_DISTRACTORS,
        _LEXICON_D_NOTE_TYPES,
    )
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

    lex_e: set[str] = set()
    for tmpls in _LEXICON_E_TEMPLATES.values():
        lex_e.update(s.lower().strip() for s in tmpls)
    lex_e.update(s.lower().strip() for s in _LEXICON_E_BOILERPLATE)
    lex_e.update(s.lower().strip() for s in _LEXICON_E_NOTE_TYPES)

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
    }
    for name, pset in prior_sets.items():
        assert not (lex_e & pset), f"Lexicon E overlaps with {name}: {lex_e & pset}"


def test_numeric_note_laws_contract_concealment_and_distractors() -> None:
    """All 3 laws validate, conceal IDs, have zero structured labs, and render realistic numeric syntax."""
    laws = get_numeric_note_laws()
    assert [lw.law_id for lw in laws] == [
        "lawN1_paraphrased_num_het",
        "lawN2_paraphrased_num_null",
        "lawN3_paraphrased_num_cont_het",
    ]
    forbidden_hints = ("null", "het", "num", "paraphras", "ldh", "plt", "lesion", "cont", "bin")

    for law in laws:
        assert law.identification_stratum == "identifiable"
        assert law.n_ctx == 600 and law.n_q == 200 and law.default_reps == 10
        assert law.metadata["naive_bias_over_eif_se"] >= 4.0

        study, truth = law.sample_draw(0)
        study.validate()
        assert truth.study_id == study.study_id
        assert not any(tok in study.study_id.lower() for tok in forbidden_hints)
        assert truth.active_manual_cols == ()
        assert study.X_manual_ctx is not None and study.X_manual_ctx.shape == (600, 6)
        assert study.histories_ctx is not None and study.histories_q is not None

        # Strictly zero structured labs/vitals/pros & 3-5 distinct pre-index visits per patient
        all_texts: list[str] = []
        for h in study.histories_ctx[:40]:
            assert len(h.labs) == 0 and len(h.vitals) == 0 and len(h.pros) == 0
            assert 3 <= len(h.notes) <= 5
            days = [nt.day for nt in h.notes]
            assert all(d <= 0.0 for d in days) and len(set(days)) == len(days)
            all_texts.extend(nt.text for nt in h.notes)

        corpus = "\n".join(all_texts)
        assert re.search(r"\b\d{2,3},\d{3}\b", corpus), "Expected comma-formatted thousands (e.g. 145,000)"
        assert re.search(r"\b\d+\.\dcm\b", corpus), "Expected attached cm units (e.g. 4.2cm)"
        assert re.search(r"-\d+\.\d%", corpus), "Expected signed negative percentage (unary minus)"
        assert "[Day -" in corpus, "Expected [Day -N] visit headers"
        assert "MRN " in corpus, "Expected 8-digit MRN distractors"
        assert "12.0-16.0" in corpus or "150,000-400,000" in corpus, "Expected normal range distractors"
        assert any(code in corpus for code in ("R05.9", "T2N0M0", "BRCA1")), "Expected clinical ID distractors"

        # Non-degeneracy vs exact null
        if law.is_null_cate:
            assert float(np.std(truth.cate_q)) == 0.0
            assert abs(truth.ate_pop) < 1e-12
        elif law.outcome_type == "binary":
            assert float(np.std(truth.cate_q)) >= 0.14
        else:
            assert float(np.std(truth.cate_q)) >= 0.80


def test_numeric_note_laws_zero_manual_shortcut_and_exact_oracle_mc() -> None:
    """Manual tabular columns must be independent of causal surfaces; oracle ATE/EIF matches MC."""
    laws = {lw.law_id: lw for lw in get_numeric_note_laws()}
    for lid in ("lawN1_paraphrased_num_het", "lawN2_paraphrased_num_null", "lawN3_paraphrased_num_cont_het"):
        law = laws[lid]
        xs, props, mu0s, cates = [], [], [], []
        q_ates = []
        for d in range(8):
            st, tr = law.sample_draw(d)
            assert st.X_manual_q is not None
            xs.append(st.X_manual_q)
            props.append(tr.prop_q)
            mu0s.append(tr.mu0_q)
            cates.append(tr.cate_q)
            q_ates.append(tr.ate_query)

        X_all = np.vstack(xs)
        prop_all = np.concatenate(props)
        mu0_all = np.concatenate(mu0s)
        cate_all = np.concatenate(cates)

        for j in range(X_all.shape[1]):
            assert abs(float(np.corrcoef(X_all[:, j], prop_all)[0, 1])) < 0.08
            assert abs(float(np.corrcoef(X_all[:, j], mu0_all)[0, 1])) < 0.08
            if not law.is_null_cate:
                assert abs(float(np.corrcoef(X_all[:, j], cate_all)[0, 1])) < 0.08

        # Mean query ATE over 1,600 query draws must match analytical population ATE closely
        ate_mc = float(np.mean(q_ates))
        ate_se = float(np.std(q_ates, ddof=1) / math.sqrt(len(q_ates)))
        tol = max(4.0 * ate_se, 0.02 * tr.outcome_scale)
        assert abs(ate_mc - tr.ate_pop) < tol, f"{lid}: query ATE MC {ate_mc:.4f} vs pop {tr.ate_pop:.4f}"


def test_numeric_note_laws_smoke_with_baseline() -> None:
    """Verify baseline estimator fits and scores cleanly across all 3 numeric-note laws."""
    est = CrossFitDRRidgeBaseline()
    for law in get_numeric_note_laws():
        study, truth = law.sample_draw(0)
        pred = est.fit_predict(study, seed=0)
        row = score_prediction(pred, truth, method_name=est.name)
        assert np.isfinite(row["pehe"]) and np.isfinite(row["ate_bias_pop"])
        assert row["coherence_arm_cate_max_err"] < 1e-6
