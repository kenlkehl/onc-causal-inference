"""Simulated (unrendered) rich records meet the contract's rate and length targets.

The contract checks the rate targets on 2,000 simulated patients per context; three contexts with
different settings (an established-disease lung question, a young testicular question, and a
myeloma question with marrow involvement) take about a minute.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from synthetic_data.rich_records.cohorts import build_cohorts
from synthetic_data.rich_records.compose import Composer
from synthetic_data.rich_records.contract import NOTE_TYPES, WINDOW_END, WINDOW_START
from synthetic_data.rich_records.simulate import simulate_patient
from synthetic_data.rich_records.stats import profile

CONTEXTS = ("lung_q01", "testis_q01", "myeloma_q01")
PATIENTS = 2000
SEED = 20261211


@pytest.fixture(scope="module")
def simulated():
    rows = []
    for cohort in build_cohorts(list(CONTEXTS)):
        for i in range(PATIENTS):
            sim = simulate_patient(cohort, i, SEED)
            rows.append((cohort.id, sim, Composer(sim, SEED).build()))
    return rows


def test_note_type_lengths_and_shares(simulated):
    notes = [{"patient_id": sim.patient_id, "note_type": p.note_type, "words": p.target_words,
              "narrative_words": p.planned_narrative_words()} for _c, sim, plans in simulated for p in plans]
    patients = [{"patient_id": sim.patient_id, "cohort": c} for c, sim, _ in simulated]
    prof = profile(notes, patients)
    for name, checks in prof["acceptance"]["note_types"].items():
        assert all(checks.values()), (name, prof["per_type"][name])
    assert set(prof["acceptance"]["note_types"]) == set(NOTE_TYPES)
    assert prof["acceptance"]["patient_notes_median_in_range"], prof["per_patient"]["notes"]
    assert prof["acceptance"]["patient_words_median_in_range"], prof["per_patient"]["words"]
    pp = prof["per_patient"]
    assert 60 <= pp["notes"]["p90"] <= 95
    assert pp["notes"]["max"] > 150  # repeated admissions
    assert pp["words"]["min"] < 6000 and pp["words"]["max"] > 60000
    assert 0.40 <= pp["llm_share"] <= 0.60
    for cohort in CONTEXTS:
        sub = [n for n in notes if n["patient_id"] // 10_000_000 == simulated_ordinal(simulated, cohort)]
        per = Counter(n["patient_id"] for n in sub)
        assert 25 <= np.median(list(per.values())) <= 45, cohort


def simulated_ordinal(simulated, cohort_id):
    for c, sim, _ in simulated:
        if c == cohort_id:
            return sim.patient_id // 10_000_000
    raise KeyError(cohort_id)


def test_event_rates_and_timing(simulated):
    pre_rates, post_rates = [], []
    for _c, sim, plans in simulated:
        d, consult = sim.diagnosis_day, sim.consult_day
        kinds = Counter(p.note_type for p in plans)
        days = [p.day for p in plans]
        assert all(WINDOW_START <= day <= WINDOW_END for day in days)
        assert days == sorted(days)
        assert kinds["oncology_consult"] == 1
        pc = [p for p in plans if p.note_type == "primary_care"]
        assert 2 <= len(pc) <= 6 and all(p.day < consult for p in pc)
        progress = [p for p in plans if p.note_type == "oncology_progress"]
        assert 3 <= len(progress) <= 10 and all(p.day > consult for p in progress)
        assert 1 <= kinds["nursing"] <= 5
        assert kinds["social_work"] <= 4
        diagnostic = [p for p in plans if p.note_type == "diagnostic_report"]
        # The tissue diagnosis is the diagnosis day; a workup study may precede it, the staging study follows.
        assert [p.day for p in diagnostic if p.subtype == "pathology"] == [d]
        workup = [p.day for p in diagnostic if p.subtype == "imaging_workup"]
        staging = [p.day for p in diagnostic if p.subtype == "imaging_staging"]
        assert len(workup) == (1 if sim.cohort.profile.workup else 0) and all(w < d for w in workup)
        assert len(staging) == 1 and d < staging[0] < consult
        later = [p for p in diagnostic if p.subtype == "imaging_interval"]
        assert len(later) <= 3 and all(p.day > consult for p in later)
        assert kinds["admission_hp"] == kinds["discharge_summary"] == len(sim.stays)
        assert kinds["inpatient_progress"] == sum(s.discharge - s.admit - 1 for s in sim.stays)
        for p in plans:
            assert p.pre_diagnosis == (p.day < d)
        calls = [p for p in plans if p.note_type == "phone_portal"]
        reasons = {p.subtype for p in calls}
        assert reasons <= {"symptom_triage", "refill", "result_notification", "scheduling", "financial",
                           "portal_message"}
        pre_days = d - WINDOW_START
        if pre_days >= 60:
            pre_rates.append(30 * sum(1 for p in calls if p.day < d) / pre_days)
        post_rates.append(30 * sum(1 for p in calls if p.day >= d) / (WINDOW_END - d + 1))
    assert 0.2 <= np.mean(pre_rates) <= 0.45
    assert 2.0 <= np.median(post_rates) <= 6.0
    assert 1.0 <= np.quantile(post_rates, 0.1) and np.quantile(post_rates, 0.9) <= 8.0


def test_cadence_responds_to_burden_and_barriers(simulated):
    rows = []
    for _c, sim, plans in simulated:
        calls = sum(1 for p in plans if p.note_type == "phone_portal" and p.day >= sim.diagnosis_day)
        span = WINDOW_END - sim.diagnosis_day + 1
        sw = sum(1 for p in plans if p.note_type == "social_work")
        sched = sum(1 for p in plans if p.subtype == "scheduling")
        fin = sum(1 for p in plans if p.subtype == "financial")
        rows.append((sim.latent.burden, sim.static.ses_barrier_score, 30 * calls / span, sw,
                     sim.static.barriers["transport_barrier"], sched, sim.static.barriers["financial_distress"]
                     or sim.static.insurance_tier == 2, fin, len(sim.stays), sim.latent.frailty))
    a = np.array(rows, dtype=float)
    assert np.corrcoef(a[:, 0], a[:, 2])[0, 1] > 0.1            # burden -> telephone cadence
    assert a[a[:, 1] >= 2, 3].mean() > a[a[:, 1] == 0, 3].mean() + 0.5   # SES barriers -> social work
    assert a[a[:, 4] == 1, 5].mean() > a[a[:, 4] == 0, 5].mean()         # transport -> scheduling calls
    assert a[a[:, 6] == 1, 7].mean() > a[a[:, 6] == 0, 7].mean()         # financial or tier 2 -> financial calls
    assert np.corrcoef(a[:, 9], a[:, 8])[0, 1] > 0.05           # frailty -> admissions


def test_pro_dropout_and_missing_forms(simulated):
    with_forms = [sim for _c, sim, _ in simulated if sim.pros]
    without = [sim for _c, sim, _ in simulated if not sim.pros]
    assert 0.15 <= len(without) / len(simulated) <= 0.7
    dropped = [sim for sim in with_forms if sim.latent.pro_dropout_day is not None]
    assert dropped, "informative dropout never happens"
    for sim in with_forms:
        days = [d for d, _ in sim.pros]
        assert days == sorted(days) and len(set(days)) == len(days)
        assert all(d <= WINDOW_END for d in days)
