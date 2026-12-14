"""Rich training records: contract copies, schema constants, composition, QC, and the writer guard."""

from __future__ import annotations

import ast
import json
import re
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from synthetic_data.rich_records import contract
from synthetic_data.rich_records.cohorts import build_cohorts, study_terms
from synthetic_data.rich_records.compose import COPIED, IMPORTED, NARRATIVE, Composer, imaging_regions
from synthetic_data.rich_records.prompts import PromptState, build_messages, patient_header, timeline_entry
from synthetic_data.rich_records.qc import CHECKS, check_note, negated, parse_sections, truth_for, value_mentions
from synthetic_data.rich_records.simulate import simulate_patient
from synthetic_data.rich_records.writer import (
    FakeWriter,
    HTTPWriter,
    WriterRefused,
    WriterRequest,
    WriterSettings,
    writer_family,
)

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "synthetic_data" / "rich_records"
CONTRACT_DOC = REPO / "docs" / "design_notes" / "record_realism_targets_2026-12-11.md"
SEED = 20261211


@pytest.fixture(scope="module")
def cohort():
    return build_cohorts(["lung_q01"])[0]


@pytest.fixture(scope="module")
def patients(cohort):
    out = []
    for i in range(12):
        sim = simulate_patient(cohort, i, SEED)
        out.append((sim, Composer(sim, SEED).build(), truth_for(sim, cohort)))
    return out


def fake(plan, seed=1):
    return FakeWriter().complete(WriterRequest([], seed, plan=plan))


def inject(raw: str, key: str, text: str) -> str:
    """Append ``text`` to section ``key`` of a delimited response."""
    marker = f"<<<{key}>>>\n"
    start = raw.index(marker) + len(marker)
    end = raw.index("\n<<<", start)
    return raw[:end] + " " + text + raw[end:]


def find(patients, pred):
    for sim, plans, truth in patients:
        for plan in plans:
            if pred(sim, plan):
                return sim, plan, truth
    pytest.skip("no matching note in the sample")


# ---------------------------------------------------------------- copies of the contract and the row schema


def _contract_note_rows():
    text = CONTRACT_DOC.read_text()
    section = text[text.index("## Note types"):text.index("### Telephone and portal encounters")]
    rows = {}
    for line in section.splitlines():
        m = re.match(r"^\| ([^|]+?) \| [^|]+ \| ([\d,]+) \[([\d,]+)–([\d,]+)\] \| (0\.\d+) \|$", line)
        if m:
            label, med, lo, hi, share = m.groups()
            rows[label] = (int(med.replace(",", "")), int(lo.replace(",", "")), int(hi.replace(",", "")),
                           float(share))
    return rows


def test_note_type_targets_match_the_contract():
    rows = _contract_note_rows()
    assert len(rows) == len(contract.NOTE_TYPES) == 11
    for t in contract.NOTE_TYPES.values():
        (label,) = [k for k in rows if k == t.label or k.startswith(t.label + ":") or k.startswith(t.label + " (")
                    or k.startswith(t.label + ",")]
        assert rows[label] == (t.median_words, t.min_words, t.max_words, t.llm_share), t.name


def test_documented_columns_match_the_contract():
    from tests.test_record_realism_contract import contract_columns

    assert {c.name: (c.type, c.heavy_tailed) for c in contract.DOCUMENTED_COLUMNS} == contract_columns()
    assert len(contract.DOCUMENTED_NAMES) == 70
    assert contract.NULLABLE_COLUMNS <= set(contract.DOCUMENTED_NAMES)


def test_row_schema_constants_match_the_longitudinal_featurizer():
    from oci.longitudinal import events
    from synthetic_data import longitudinal
    from synthetic_data.rich_records.record import RECORD_SCHEMA

    assert contract.MODALITIES == events.MODALITIES
    assert contract.CANONICAL_PANELS == events.PANELS
    assert contract.DAYS_PER_YEAR == events.DAYS_PER_YEAR
    assert contract.PRO_INSTRUMENT == events.PRO_INSTRUMENT
    assert contract.RECALL_DAYS == events.RECALL_DAYS
    assert dict(contract.PRO_ATTRIBUTES) == dict(events.PRO_ATTRIBUTES)
    assert tuple(contract.PRO_ITEMS) == tuple(events.PRO_ITEMS)
    assert contract.VITAL_FIELDS == tuple(events.VITAL_SCALES)
    assert contract.NOTE_SEPARATOR == longitudinal.NOTE_SEPARATOR
    for name, (unit, lo, hi) in contract.LAB_RANGES.items():
        if name == "ldh":
            assert name not in events.LAB_UNITS
            continue
        assert events.LAB_UNITS[name] == unit, name
        if name in events._CANONICAL_LAB_RANGES:
            assert events._CANONICAL_LAB_RANGES[name] == (unit, lo, hi), name
    for panel in contract.CANONICAL_PANELS:
        assert all(c in events.LAB_INDEX for c in contract.PANEL_COMPONENTS[panel]), panel
    reference = longitudinal._schema([], include_pros=True)
    for name in contract.MODALITIES:
        assert RECORD_SCHEMA.field(name).type == reference.field(name).type, name
    assert RECORD_SCHEMA.field("patient_id").type == reference.field("patient_id").type
    assert tuple(RECORD_SCHEMA.names) == contract.ROW_COLUMNS


def test_package_imports_neither_oci_nor_heldout_bench():
    allowed_roots = {"numpy", "pandas", "pyarrow", "scipy", "causal_programs", "synthetic_data"}
    for path in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue
                roots = [(node.module or "").split(".")[0]]
            else:
                continue
            for root in roots:
                assert root not in ("oci", "heldout_bench"), (path.name, root)
                import sys

                assert root in allowed_roots or root in sys.stdlib_module_names, (path.name, root)


def test_held_out_questions_are_refused():
    with pytest.raises(ValueError, match="Held-out"):
        build_cohorts(["breast_q02"])
    with pytest.raises(ValueError, match="Unknown"):
        build_cohorts(["no_such_question"])
    cohorts = build_cohorts()
    assert len(cohorts) == 80
    assert len({c.question["cancer"] for c in cohorts}) == 17


def test_cohort_features_and_terms(cohort):
    assert len(cohort.features) == 8
    assert {f.category for f in cohort.features} <= {"pathology", "imaging", "consultation"}
    assert all(f.column == f"{cohort.id}.{f.name}" for f in cohort.features)
    treatment, outcome = study_terms(cohort.question)
    assert tuple(treatment) == tuple(cohort.treatment_terms)
    text = " ".join(f.present + f.absent for f in cohort.features).lower()
    assert not any(t.lower() in text for t in (*cohort.treatment_terms, *cohort.outcome_terms))
    again = build_cohorts(["lung_q01"])[0]
    assert [f.column for f in again.features] == [f.column for f in cohort.features]


# ---------------------------------------------------------------- composition


def test_imported_sections_equal_the_planned_values(patients):
    from synthetic_data.rich_records.qc import verify_imported

    seen = 0
    for sim, plans, truth in patients:
        for plan in plans:
            for s in plan.sections:
                if s.source == IMPORTED and s.kind in ("labs", "vitals"):
                    assert verify_imported(plan, s, truth) == []
                    seen += 1
                if s.source == IMPORTED and s.kind == "labs":
                    rows = re.findall(r"^\s+(.+?) (\d+(?:\.\d+)?) (\S+) \(ref ", s.text, re.MULTILINE)
                    day = {c: v for panel in sim.labs[plan.day].values() for c, v in panel.items()}
                    assert len(rows) <= len(day)
                if s.source == IMPORTED and s.key == "meds":
                    lines = [x for x in s.text.splitlines() if x.strip()]
                    expected = sim.static.medication_count
                    assert (len(lines) == expected) or (expected == 0 and "No current" in s.text)
    assert seen > 100


def test_tampered_imported_values_fail(patients):
    sim, plan, truth = find(patients, lambda sim, p: any(s.source == IMPORTED and s.kind == "vitals"
                                                        for s in p.sections))
    s = next(s for s in plan.sections if s.source == IMPORTED and s.kind == "vitals")
    original = s.text
    try:
        s.text = re.sub(r"Pulse (\d+) bpm", lambda m: f"Pulse {int(m.group(1)) + 7} bpm", s.text)
        result = check_note(plan, fake(plan), truth)
        assert not result.checks["imported_exact"]
    finally:
        s.text = original


def test_copied_sections_are_verbatim_and_value_free(patients):
    copies = 0
    for _sim, plans, _truth in patients:
        for plan in plans:
            for s in plan.sections:
                if s.source != COPIED:
                    continue
                copies += 1
                source = plans[s.copied_from]
                assert source.family == plan.family and source.index < plan.index
                match = [x for x in source.sections if x.key == s.key and x.source != NARRATIVE]
                assert match and match[0].text == s.text
                assert not any(m.kind in ("lab", "vital", "ecog", "weight") for m in value_mentions(s.text))
                assert not re.search(r"\d+\.\d+", s.text)
    assert copies > 50


def test_pre_diagnosis_notes_never_mention_the_cancer(patients, cohort):
    for sim, plans, truth in patients:
        for plan in plans:
            if plan.pre_diagnosis:
                result = check_note(plan, fake(plan), truth)
                assert result.checks["pre_diagnosis_cancer"], plan.title
                assert cohort.question["cancer"].lower() not in plan.render().lower()
        for e in sim.encounters:
            assert (cohort.question["icd10cm"] in e["icd10cm"]) == (e["day_from_index"] >= sim.diagnosis_day)


def test_imported_lab_share_routes_lab_facts(cohort):
    sim = simulate_patient(cohort, 3, SEED)

    def narrative_labs(share):
        plans = Composer(sim, SEED, imported_lab_share=share).build()
        return sum(1 for p in plans if p.subtype != "result_notification"
                   for s in p.narrative_sections for f in s.facts if f.kind == "lab")

    assert narrative_labs(1.0) == 0
    assert narrative_labs(0.0) > narrative_labs(0.75) > 0


def test_prompts_have_a_stable_prefix_and_never_include_code_sections(patients):
    sim, plans, truth = patients[0]
    state = PromptState(patient_header(sim), [])
    previous_day = None
    prompts = []
    for plan in plans[:12]:
        prompts.append(build_messages(state, plan, None, previous_day)[1]["content"])
        user = prompts[-1]
        for s in plan.sections:
            if s.source != NARRATIVE and len(s.text) > 40:
                assert s.text not in user, s.key
        for s in plan.narrative_sections:
            assert f"<<<{s.key}>>>" in user
            for f in s.facts:
                assert f.text in user
        state.timeline.append(timeline_entry(plan, previous_day))
        previous_day = plan.day
    for a, b in zip(prompts, prompts[1:], strict=False):
        prefix = a[:a.index("\n\nPREVIOUS ")]
        assert b.startswith(prefix)
    assert sim.cohort.question["cancer"].lower() not in patient_header(sim).lower()


def test_narrative_length_scale_changes_only_the_requested_words(patients):
    from synthetic_data.rich_records.prompts import requested_words

    sim, plans, truth = patients[0]
    plan = next(p for p in plans if len(p.narrative_sections) >= 2)
    state = PromptState(patient_header(sim), [])
    default = build_messages(state, plan, None, None)
    assert build_messages(state, plan, None, None, length_scale=1.0) == default  # scale 1: prompts unchanged
    scaled = build_messages(state, plan, None, None, length_scale=1.5)
    assert requested_words(81, 1.5) == 120 and requested_words(5, 1.5) == 10 and requested_words(81) == 81
    for s in plan.narrative_sections:
        assert f"<<<{s.key}>>> {s.title}: about {s.target_words} words." in default[1]["content"]
        assert (f"<<<{s.key}>>> {s.title}: about {requested_words(s.target_words, 1.5)} words."
                in scaled[1]["content"])
    targets = [s.target_words for s in plan.narrative_sections]
    build_messages(state, plan, None, None, length_scale=1.5)
    assert [s.target_words for s in plan.narrative_sections] == targets  # the contract's targets stay
    head = lambda text: text[:text.index("THIS NOTE")]
    assert head(scaled[1]["content"]) == head(default[1]["content"])  # the shared prefix is unchanged


def test_a_heading_that_repeats_the_section_title_is_dropped(patients):
    sim, plan, truth = find(patients, lambda sim, p: len(p.narrative_sections) >= 2)
    raw = fake(plan)
    keys = [s.key for s in plan.narrative_sections]
    titles = {s.key: s.title for s in plan.narrative_sections}
    clean = parse_sections(raw, keys, titles)[0]
    first = plan.narrative_sections[0]
    for heading in (f"{first.title}: ", f"**{first.title.upper()}:** ", f"{first.title}\n"):
        dup = raw.replace(f"<<<{first.key}>>>\n", f"<<<{first.key}>>>\n{heading}", 1)
        assert parse_sections(dup, keys, titles)[0] == clean, heading
        result = check_note(plan, dup, truth)
        assert result.sections[first.key] == clean[first.key]
    # A sentence that merely starts with the title's words is kept.
    kept = raw.replace(f"<<<{first.key}>>>\n", f"<<<{first.key}>>>\n{first.title} was reviewed. ", 1)
    assert parse_sections(kept, keys, titles)[0][first.key].startswith(f"{first.title} was reviewed.")
    assert parse_sections(raw, keys)[0] == clean  # nothing is dropped from a clean response


# ---------------------------------------------------------------- QC


def test_fake_writer_output_passes_every_check(patients):
    for _sim, plans, truth in patients[:4]:
        for plan in plans:
            result = check_note(plan, fake(plan), truth)
            assert result.passed, (plan.note_type, result.problems)
    assert set(result.checks) == set(CHECKS)


def test_qc_flags_an_unlisted_lab_value(patients):
    sim, plan, truth = find(patients, lambda sim, p: p.note_type == "oncology_progress")
    key = plan.narrative_sections[0].key
    raw = inject(fake(plan), key, "Her hemoglobin was 7.3 g/dL last week.")
    result = check_note(plan, raw, truth)
    assert not result.checks["unlisted_values"]
    raw = inject(fake(plan), key, "Platelets 41 this morning.")
    assert not check_note(plan, raw, truth).checks["unlisted_values"]


def test_qc_flags_vital_values_except_listed_home_readings(patients):
    sim, plan, truth = find(patients, lambda sim, p: p.note_type == "primary_care")
    raw = inject(fake(plan), plan.narrative_sections[0].key, "Blood pressure 152/94 in clinic.")
    assert not check_note(plan, raw, truth).checks["vital_values"]
    raw = inject(fake(plan), plan.narrative_sections[0].key, "Heart rate 104 bpm.")
    assert not check_note(plan, raw, truth).checks["vital_values"]
    found = [(t, p) for s, ps, t in patients for p in ps if p.home_reading_allowed]
    if found:
        truth, plan = found[0]
        assert check_note(plan, fake(plan), truth).passed


def test_qc_flags_cancer_mentions_before_the_diagnosis(patients, cohort):
    sim, plan, truth = find(patients, lambda sim, p: p.pre_diagnosis and p.narrative_sections)
    key = plan.narrative_sections[0].key
    for phrase in ("There is concern for malignancy.", f"Workup for {cohort.question['cancer']} is planned.",
                   "PD-L1 testing was discussed."):
        result = check_note(plan, inject(fake(plan), key, phrase), truth)
        assert not result.checks["pre_diagnosis_cancer"], phrase


def test_qc_flags_contradictions(patients):
    sim, plan, truth = find(patients, lambda sim, p: not p.pre_diagnosis and p.note_type == "oncology_progress")
    key = plan.narrative_sections[0].key
    present, absent, state = truth.features[0]
    opposite = absent if state else present
    result = check_note(plan, inject(fake(plan), key, opposite), truth)
    assert not result.checks["contradiction_findings"]
    if truth.conditions["diabetes"]:
        text = "She has no history of diabetes."
    else:
        text = "Her type 2 diabetes is well controlled on diet."
    assert not check_note(plan, inject(fake(plan), key, text), truth).checks["contradiction_conditions"]
    wrong = "Medicaid" if truth.insurance != "Medicaid" else "Medicare"
    text = f"Coverage is through {wrong}."
    assert not check_note(plan, inject(fake(plan), key, text), truth).checks["contradiction_insurance"]
    text = "Family history notable for a mother with type 2 diabetes mellitus." if not truth.conditions[
        "diabetes"] else "No new symptoms today."
    assert check_note(plan, inject(fake(plan), key, text), truth).checks["contradiction_conditions"]


def test_new_memory_loss_is_distinct_from_baseline_cognitive_impairment():
    cohort = build_cohorts(["glioma_q03"])[0]
    feature = next(f for f in cohort.features if f.name == "new_memory_loss")
    sim = simulate_patient(cohort, 0, SEED)
    sim.static.deficits["cognitive"] = 0
    sim.features[feature.column] = 1
    truth = truth_for(sim, cohort)
    assert truth.memory_loss_from_day == sim.consult_day and not truth.conditions["cognitive"]
    consult = next(p for p in Composer(sim, SEED).build() if p.note_type == "oncology_consult")
    raw = fake(consult)
    assert feature.present in raw
    assert check_note(consult, raw, truth).passed
    key = consult.narrative_sections[0].key
    repeated = inject(raw, key, "Current symptoms include headache and memory loss.")
    for day in (sim.consult_day, sim.consult_day + 1):
        assert check_note(replace(consult, day=day), repeated, truth).checks["contradiction_conditions"]
    earlier = replace(consult, day=sim.consult_day - 1)
    assert not check_note(earlier, repeated, truth).checks["contradiction_conditions"]
    for extra in ("dementia", "mild cognitive impairment", "chronic memory loss", "memory decline",
                  "long-standing memory loss", "memory loss at baseline"):
        text = inject(raw, key, f"Patient has new memory loss and {extra}.")
        assert not check_note(consult, text, truth).checks["contradiction_conditions"]
    assert not check_note(consult, inject(raw, key, feature.absent), truth).checks["contradiction_findings"]
    assert not check_note(consult, raw.replace(feature.present, ""), truth).checks["facts_present"]
    sim.features[feature.column] = 0
    absent = truth_for(sim, cohort)
    result = check_note(consult, raw, absent)
    assert absent.memory_loss_from_day is None
    assert not result.checks["contradiction_conditions"]
    assert not result.checks["contradiction_findings"]


def test_a_negation_governs_the_whole_list_it_heads(patients):
    cases = [
        (("He does not have diabetes, heart failure, COPD, chronic kidney disease, or a prior myocardial "
          "infarction."), ("heart failure", "COPD", "kidney disease", "myocardial infarction"), True),
        ("Denies chest pain, dyspnea, or heart failure symptoms.", ("heart failure",), True),
        ("He has no cognitive impairment, no urinary incontinence.", ("urinary incontinence",), True),
        (("He has no falls, no cognitive impairment, normal gait without an assistive device, and urinary "
          "incontinence."), ("urinary incontinence",), False),
        ("He has no diabetes, but heart failure is present.", ("heart failure",), False),
        ("He has no diabetes, he has hypertension, COPD.", ("COPD",), False),
        ("History is notable for hypertension, heart failure, and COPD.", ("heart failure", "COPD"), False),
        ("Past history: hypertension, heart failure.", ("heart failure",), False),
        ("No history of diabetes, hypertension, or COPD.", ("hypertension", "COPD"), True),
        ("Denies fever, chills, or weight loss.", ("chills", "weight loss"), True),
        # A negated lead clause does not govern a clause or an item after it.
        ("Patient is not married, lives alone.", ("lives alone",), False),
        ("In no acute distress, type 2 diabetes mellitus and COPD.", ("type 2 diabetes mellitus", "COPD"), False),
        ("No drug allergies, walks with a cane.", ("walks with a cane",), False),
        ("She does not smoke, COPD is mild.", ("COPD",), False),
        ("No falls, no cognitive impairment, lives alone.", ("lives alone",), False),
    ]
    for sentence, mentions, expected in cases:
        for m in mentions:
            assert negated(sentence, sentence.index(m)) is expected, (sentence, m)
    # In a note, a negated list of conditions documented as absent passes the contradiction check.
    plan, truth = next((p, truth) for _sim, plans, truth in patients for p in plans
                       if not p.pre_diagnosis and p.note_type == "oncology_progress"
                       and not truth.conditions["heart_failure"] and not truth.conditions["copd"])
    key = plan.narrative_sections[0].key
    text = "He does not have diabetes, heart failure, COPD, or chronic kidney disease."
    if not any(truth.conditions[c] for c in ("diabetes", "ckd")):
        assert check_note(plan, inject(fake(plan), key, text), truth).checks["contradiction_conditions"]
    text = "He has hypertension, heart failure, and COPD."
    assert not check_note(plan, inject(fake(plan), key, text), truth).checks["contradiction_conditions"]


def test_reports_and_social_work_notes_list_what_their_sections_cover(patients):
    assert imaging_regions("MRI brain with and without contrast")[0] == "brain parenchyma"
    assert imaging_regions("PET/CT skull base to mid-thigh")[0] == "head and neck"
    cap = imaging_regions("CT chest, abdomen, and pelvis with contrast")
    assert cap[0] == "lungs and airways" and "liver" in cap and "bladder" in cap
    assert cap[-1] == "bones and soft tissues"
    for _sim, plans, _truth in patients:
        for plan in plans:
            for s in plan.narrative_sections:
                if plan.subtype.startswith("imaging") and s.key == "findings":
                    assert "region by region" in s.guidance and "no measurements" in s.guidance
                if plan.note_type == "social_work" and s.key != "sw_plan":
                    assert "Add no medical diagnosis" in s.guidance
                if plan.subtype == "pathology" and s.key == "microscopic":
                    assert "no stain or biomarker result beyond the listed findings" in s.guidance


def test_qc_flags_an_oncologic_refill(patients):
    sim, plan, truth = find(patients, lambda sim, p: p.subtype == "refill")
    raw = inject(fake(plan), plan.narrative_sections[0].key, "She also asked about her capecitabine.")
    result = check_note(plan, raw, truth)
    assert not result.checks["oncologic_refill"]
    assert not result.checks["cancer_treatment"]


def test_qc_flags_dates_scores_voice_and_reason(patients):
    sim, plan, truth = find(patients, lambda sim, p: p.note_type == "oncology_progress")
    key = plan.narrative_sections[0].key
    assert not check_note(plan, inject(fake(plan), key, "Seen on March 3."), truth).checks["calendar_dates"]
    assert not check_note(plan, inject(fake(plan), key, "Her creatinine clearance is adequate."),
                          truth).checks["derived_scores"]
    sim, plan, truth = find(patients, lambda sim, p: p.subtype == "portal_message")
    raw = inject(fake(plan), "message", "Pt has SOB since yesterday.")
    assert not check_note(plan, raw, truth).checks["portal_voice"]
    sim, plan, truth = find(patients, lambda sim, p: p.subtype == "scheduling")
    raw = inject(fake(plan), "call", "Advised to go to the emergency department.")
    assert not check_note(plan, raw, truth).checks["phone_reason"]


def test_joined_gemma_markers_restore_only_missing_line_breaks():
    keys = ["findings", "impression"]
    text = "<<<findings>>>\nNo change.<<<impression>>>\nStable.<<<end>>>"
    sections, errors = parse_sections(text, keys)
    assert not errors and sections == {"findings": "No change.", "impression": "Stable."}
    assert parse_sections("<<<call>>>\nCall back?<<<end>>>", ["call"])[0] == {"call": "Call back?"}
    assert parse_sections(text.removesuffix(">"), keys)[0] == sections
    assert parse_sections('<<<call>>>\n"Stable."<<<end>>', ["call"])[0] == {"call": '"Stable."'}
    for bad in (
        text.removesuffix("<<<end>>>"),
        text.removesuffix(">>"),
        text + "\nMore words.",
        text.replace("Stable.", ""),
        text.replace(".<<<impression>>>", " <<<impression>>>"),
        text.replace("<<<impression>>>", "<<<other>>>"),
        text.replace("<<<impression>>>", "<<<findings>>>"),
        text.replace("<<<impression>>>\n", "<<<impression>>> "),
        text.replace("change.", "change.<<<extra>>>\nMore."),
    ):
        assert parse_sections(bad, keys)[0] is None
    assert parse_sections(text, keys[::-1])[0] is None


def test_qc_checks_content_after_restoring_line_breaks(patients):
    _, plan, truth = find(patients, lambda sim, p: p.note_type == "oncology_progress")
    key = plan.narrative_sections[0].key
    raw = inject(fake(plan), key, "Seen on March 3.")
    result = check_note(plan, raw.replace(".\n<<<", ".<<<"), truth)
    assert result.checks["structure"] and not result.checks["calendar_dates"]


def test_qc_flags_structure_failures(patients):
    sim, plan, truth = find(patients, lambda sim, p: len(p.narrative_sections) >= 2)
    raw = fake(plan)
    keys = [s.key for s in plan.narrative_sections]
    assert parse_sections(raw, keys)[0] is not None
    broken = [
        raw.replace("<<<end>>>", ""),                         # truncated
        raw.replace(f"<<<{keys[1]}>>>", "<<<other>>>"),      # unexpected and missing section
        "Here is the note:\n" + raw,                         # preamble
        raw.replace(f"<<<{keys[0]}>>>\n", f"<<<{keys[0]}>>>\n<<<{keys[0]}>>>\n"),
        "",
    ]
    for text in broken:
        result = check_note(plan, text, truth)
        assert not result.checks["structure"] and not result.passed
    fenced = "```\n" + raw + "\n```"
    assert check_note(plan, fenced, truth).checks["structure"]
    # Writers that drop a marker's last bracket (Nemotron 3.5) or start the text on the marker's line.
    two = raw.replace(">>>\n", ">>\n").replace("<<<end>>>", "<<<end>>")
    assert two.count(">>>") == 0 and parse_sections(two, keys)[0] == parse_sections(raw, keys)[0]
    assert check_note(plan, two, truth).checks["structure"]
    inline = raw.replace(f"<<<{keys[0]}>>>\n", f"<<<{keys[0]}>>> ", 1)
    assert parse_sections(inline, keys)[0] == parse_sections(raw, keys)[0]
    for text in (raw.replace(f"<<<{keys[0]}>>>", f"<<{keys[0]}>>>"),      # malformed opening
                 raw.replace(f"<<<{keys[1]}>>>\n", f"x <<<{keys[1]}>>>\n"),  # marker not at a line start
                 raw.replace("<<<end>>>", f"<<<end>>><<<{keys[0]}>>>")):   # marker glued after the end
        assert not check_note(plan, text, truth).checks["structure"]
    missing = raw.replace(plan.narrative_sections[0].facts[0].text, "") if plan.narrative_sections[0].facts else raw
    if missing != raw:
        assert not check_note(plan, missing, truth).passed


# ---------------------------------------------------------------- writer


def test_writer_family_guard():
    assert writer_family("openai/gpt-oss-120b") == "gpt-oss"
    assert writer_family("nvidia/NVIDIA-Nemotron-3.5-Super-120B") == "nemotron"
    assert writer_family("Qwen/Qwen3-235B-A22B-Instruct", "qwen3") == "qwen"
    for name in ("claude-opus-4", "anthropic/claude-3-haiku", "Inkling-7B", "databricks-claude-sonnet",
                 "meta-llama/Llama-3.1-70B", "gpt-4o"):
        with pytest.raises(WriterRefused):
            writer_family(name)
    with pytest.raises(WriterRefused):
        writer_family("writer", "Qwen/Qwen3-32B-claude-distill")
    with pytest.raises(WriterRefused):
        writer_family("Qwen/Qwen3-32B", "nvidia/nemotron-nano")
    with pytest.raises(WriterRefused):
        HTTPWriter(["http://127.0.0.1:9"], "claude-sonnet", WriterSettings())


class _Server:
    def __init__(self, models):
        self.models = models
        self.bodies = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({"data": outer.models})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                self._send({"choices": [{"message": {"content": "<<<a>>>\nhello\n<<<end>>>"}}]})

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_http_writer_checks_the_served_model_and_sends_settings():
    with _Server([{"id": "served-writer", "root": "anthropic/claude-x"}]) as server:
        with pytest.raises(WriterRefused):
            HTTPWriter([server.url], None, WriterSettings()).connect()
    with _Server([{"id": "Qwen/Qwen3-32B", "root": "Qwen/Qwen3-32B"}]) as server:
        writer = HTTPWriter([server.url, server.url], None, WriterSettings(
            temperature=0.6, top_p=0.9, max_tokens=900, request_extra={"top_k": 20}))
        identity = writer.connect()
        assert identity["family"] == "qwen" and identity["model"] == "Qwen/Qwen3-32B"
        assert writer.complete(WriterRequest([{"role": "user", "content": "x"}], 123, route=7)).startswith("<<<a>>>")
        body = server.bodies[-1]
        assert body["seed"] == 123 and body["temperature"] == 0.6 and body["top_p"] == 0.9
        assert body["max_tokens"] == 900 and body["top_k"] == 20
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
    with _Server([{"id": "openai/gpt-oss-120b"}]) as server:
        writer = HTTPWriter([server.url], "openai/gpt-oss-120b", WriterSettings())
        writer.connect()
        writer.complete(WriterRequest([], 1))
        assert server.bodies[-1]["reasoning_effort"] == "low"
    with _Server([{"id": "nvidia/NVIDIA-Nemotron-3.5-Super"}]) as server:
        writer = HTTPWriter([server.url], None, WriterSettings())
        writer.connect()
        writer.complete(WriterRequest([], 1))
        body = server.bodies[-1]
        assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["temperature"] == 1.0


def test_request_cache_is_keyed_by_identity_and_request(tmp_path, patients):
    from synthetic_data.rich_records.writer import CachedWriter

    sim, plan, truth = find(patients, lambda sim, p: p.note_type == "nursing")
    writer = CachedWriter(FakeWriter(), tmp_path)
    req = WriterRequest([{"role": "user", "content": "a"}], 5, plan=plan)
    first = writer.complete(req)
    assert writer.complete(req) == first and writer.hits == 1 and writer.misses == 1
    writer.complete(WriterRequest([{"role": "user", "content": "a"}], 6, plan=plan))
    assert writer.misses == 2
    assert len(list(tmp_path.rglob("*.json"))) == 2


def test_shard_misses_skip_absent_request_prefixes_and_preserve_fallback(tmp_path, monkeypatch):
    from synthetic_data.rich_records.writer import CachedWriter

    class Echo(FakeWriter):
        def complete(self, request):
            return str(request.seed)

    root = tmp_path / "cache"
    writer = CachedWriter(Echo(), root)
    reads = []
    read_file = writer._read_request_file

    def record(key):
        reads.append(key)
        return read_file(key)

    monkeypatch.setattr(writer, "_read_request_file", record)
    a, b, c, d = (WriterRequest([], seed) for seed in range(4))
    shard = writer.shard("first")
    assert shard.complete(a) == shard.complete(a) == "0"
    assert not reads
    # A direct write is visible even to an already open shard.
    assert writer.complete(b) == shard.complete(b) == "1"
    assert reads == [writer.key(b)] * 2
    shard.close()
    # Another process can populate the request layout between shards.
    CachedWriter(Echo(), root).complete(c)
    reads.clear()
    shard = writer.shard("second")
    assert writer.key(d)[:2] not in {writer.key(b)[:2], writer.key(c)[:2]}
    assert shard.complete(d) == "3"
    assert shard.complete(c) == "2"
    assert reads == [writer.key(c)]
    assert (writer.hits, writer.misses) == (3, 3)
    shard.close()


def test_shard_cache_keeps_one_appended_file_per_shard_and_resumes_from_it(tmp_path, patients):
    from synthetic_data.rich_records.writer import CachedWriter

    _sim, plan, _truth = find(patients, lambda sim, p: p.note_type == "nursing")

    class Refuse(FakeWriter):  # same cache identity as FakeWriter, but any request is an error
        def complete(self, request):
            raise AssertionError("a cached request was sent")

    a, b, c = (WriterRequest([{"role": "user", "content": text}], 5, plan=plan) for text in ("a", "b", "c"))
    writer = CachedWriter(FakeWriter(), tmp_path)
    shard = writer.shard("lung_q01/part-00003")
    first = [shard.complete(a), shard.complete(b)]
    assert shard.complete(a) == first[0]  # read back from the file: the shard is loaded on first use
    shard.close()
    path = tmp_path / "shards" / "lung_q01" / "part-00003.jsonl"
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]
    assert len(path.read_text().splitlines()) == 2 and writer.misses == 2

    with path.open("a") as handle:  # an interrupted run's last line
        handle.write('{"key": "cut off')
    resumed = CachedWriter(Refuse(), tmp_path).shard("lung_q01/part-00003")
    assert [resumed.complete(a), resumed.complete(b)] == first and resumed.parent.hits == 2
    with pytest.raises(AssertionError, match="was sent"):
        resumed.complete(c)

    CachedWriter(FakeWriter(), tmp_path).complete(c)  # the per-request layout is read as a fallback
    other = CachedWriter(Refuse(), tmp_path).shard("lung_q01/part-00004")
    assert other.complete(c) == FakeWriter().complete(c)
    other.close()
    assert not (tmp_path / "shards" / "lung_q01" / "part-00004.jsonl").exists()


# ---------------------------------------------------------------- study terms in code-built text


def test_scrub_terms_removes_list_items_then_sentences():
    from synthetic_data.rich_records.compose import BOILERPLATE, scrub_terms, terms_regex

    rx = terms_regex(["uncontrolled pain", "chest pain", "palpitations", "hospitalization"])
    warning = scrub_terms(BOILERPLATE["discharge_warning_signs"][2], rx)
    assert "uncontrolled pain" not in warning and "chest pain" not in warning
    assert warning.startswith("Call the clinic") and warning.endswith("or any other concern.")
    assert scrub_terms("Cardiovascular: Denies chest pain or edema.", rx) == "Cardiovascular: Denies edema."
    assert scrub_terms("Eyes: Denies vision changes.\nCardiovascular: Denies chest pain or palpitations.", rx) \
        == "Eyes: Denies vision changes."
    assert scrub_terms("Notified of the hospitalization. Follow-up arranged.", rx) == "Follow-up arranged."
    assert scrub_terms("Denies nausea, vomiting, or chest pain.", rx) == "Denies nausea or vomiting."
    assert scrub_terms("No study terms here.", rx) == "No study terms here."


def test_code_built_text_never_names_a_study_term_in_any_cohort():
    """Every training cohort: hospitalized patients' notes, every boilerplate variant, and full ROS and exams."""
    from synthetic_data.rich_records.compose import BOILERPLATE, terms_regex
    from synthetic_data.rich_records.corpus import GenerateConfig, render_patient
    from synthetic_data.rich_records.qc import code_problems

    hospitalized = 0
    for spec in build_cohorts():
        study = terms_regex([*spec.treatment_terms, *spec.outcome_terms]) or re.compile(r"(?!)")
        rendered = False
        for i in range(12):
            sim = simulate_patient(spec, i, SEED)
            composer = Composer(sim, SEED)
            plans = composer.build()
            truth = truth_for(sim, spec)
            assert all(code_problems(plan, truth) == [] for plan in plans), spec.id
            for day in (sim.consult_day, sim.visits[-1].day):
                for text in (composer.ros_text(day, True), composer.exam_text(day, True)):
                    assert not study.search(composer.clean(text)), spec.id
            if sim.stays and not rendered:
                assert any(p.note_type == "discharge_summary" for p in plans)
                result = render_patient(spec, i, GenerateConfig(output=Path("unused")), FakeWriter())
                assert result.kept, (spec.id, result.drop_reason)
                rendered = True
                hospitalized += 1
        for key, (_title, *variants) in BOILERPLATE.items():
            for text in variants:
                assert not study.search(composer.clean(text)), (spec.id, key)
    assert hospitalized >= 60


def test_a_study_term_in_code_built_text_stops_generation(monkeypatch):
    from synthetic_data.rich_records import compose
    from synthetic_data.rich_records.corpus import CodeBuiltError, GenerateConfig, render_patient

    spec = next(c for c in build_cohorts() if "uncontrolled pain" in c.outcome_terms)
    index = next(i for i in range(40) if simulate_patient(spec, i, SEED).stays)
    monkeypatch.setattr(compose.Composer, "clean", lambda self, text: text)
    monkeypatch.setitem(compose.BOILERPLATE, "discharge_warning_signs",
                        ("When to seek care", "Return for uncontrolled pain.", "Return for uncontrolled pain."))
    with pytest.raises(CodeBuiltError, match="uncontrolled pain"):
        render_patient(spec, index, GenerateConfig(output=Path("unused")), FakeWriter())


# ---------------------------------------------------------------- QC numbers and conditions


def test_value_mentions_read_labelled_values_and_stop_at_sentence_breaks():
    def found(text):
        return [(m.kind, m.component, m.value) for m in value_mentions(text)]

    assert found("ECOG: 1") == [("ecog", "ecog", 1.0)]
    assert found("Hemoglobin: 11.4") == [("lab", "hemoglobin", 11.4)]
    assert found("Creatinine: 1.4 mg/dL") == [("lab", "creatinine", 1.4)]
    assert found("Hemoglobin 11.4, platelets 200") == [("lab", "hemoglobin", 11.4), ("lab", "platelets", 200.0)]
    assert found("Hemoglobin is stable.\nHe walked 3 blocks.") == []
    assert found("Hemoglobin is stable; he walked 3 blocks.") == []


def test_a_history_section_that_cleaning_empties_is_left_out(cohort):
    """An allergy list whose only reaction is a study term is omitted, never imported or copied empty."""
    from synthetic_data.rich_records.qc import code_problems

    term = cohort.outcome_terms[0]
    sim = simulate_patient(cohort, 0, SEED)
    sim.static.allergies = [("penicillin", term)]
    plans = Composer(sim, SEED).build()
    truth = truth_for(sim, cohort)
    assert sum(p.note_type in ("oncology_consult", "oncology_progress") for p in plans) >= 2
    assert all(code_problems(plan, truth) == [] for plan in plans)
    assert not any(s.key == "allergies" for plan in plans for s in plan.sections)
    assert all(s.text.strip() for plan in plans for s in plan.sections if s.source != NARRATIVE)


def test_value_mentions_read_thousands_separators():
    assert [(m.component, m.value) for m in value_mentions("LDH 1,250 U/L today.")] == [("ldh", 1250.0)]
    assert [(m.component, m.value) for m in value_mentions("platelet count of 1,050")] == [("platelets", 1050.0)]
    assert [(m.component, m.value) for m in value_mentions("WBC 12.5")] == [("wbc", 12.5)]


def test_qc_checks_weight_loss_adl_help_and_outside_care(patients):
    sim, plan, truth = find(patients, lambda sim, p: p.note_type == "oncology_progress")
    assert {"adl_help", "outside_fragmented_care"} <= set(truth.conditions)
    key = plan.narrative_sections[0].key

    def flagged(text, **truth_changes):
        changed = truth_for(sim, sim.cohort)
        for name, value in truth_changes.items():
            setattr(changed, name, value)
        return not check_note(plan, inject(fake(plan), key, text), changed).checks["contradiction_conditions"]

    losing, stable = frozenset({plan.day}), frozenset()
    assert flagged("He denies weight loss.", weight_loss_days=losing)
    assert not flagged("He denies weight loss.", weight_loss_days=stable)
    assert flagged("Significant unintentional weight loss.", weight_loss_days=stable)
    adl = dict(truth.conditions, adl_help=1, outside_fragmented_care=0)
    assert flagged("She is independent in all activities of daily living.", conditions=adl)
    assert flagged("She receives fragmented care at two hospitals.", conditions=adl)
    assert not flagged("She has no outside hospital records.", conditions=adl)
    barrier = dict(truth.conditions, transport_barrier=1)
    assert not flagged("Her goals include securing reliable transportation to clinic.", conditions=barrier)
    assert not flagged("He has no reliable transportation.", conditions=barrier)
    for cue in ("does not have", "Lack of", "arranging", "establishing", "requires", "difficulty with"):
        assert not flagged(f"{cue} reliable transportation.", conditions=barrier)
    assert flagged("Denies transportation barriers.", conditions=barrier)
    assert flagged("He has reliable transportation to clinic.", conditions=barrier)
    assert flagged("She reports no transportation barriers.", conditions=barrier)
    assert flagged("After help securing reliable transportation, he now has reliable transportation.",
                   conditions=barrier)
    assert flagged("He has no reliable transportation.", conditions=dict(truth.conditions, transport_barrier=0))


# ---------------------------------------------------------------- timeline and clinical coherence


@pytest.fixture(scope="module")
def many():
    out = []
    for spec in build_cohorts()[::4]:
        for i in range(15):
            out.append(simulate_patient(spec, i, SEED))
    return out


def test_malignant_coding_starts_at_the_tissue_diagnosis_and_workup_precedes_it(many):
    for sim in many:
        pathology = [v.day for v in sim.visits if v.kind == "pathology"]
        assert pathology == [sim.diagnosis_day]
        icd = sim.cohort.question["icd10cm"]
        assert all((icd in e["icd10cm"]) == (e["day_from_index"] >= sim.diagnosis_day) for e in sim.encounters)
        workup = [v.day for v in sim.visits if v.kind == "imaging" and v.subtype == "workup"]
        staging = [v.day for v in sim.visits if v.kind == "imaging" and v.subtype == "staging"]
        assert all(d < sim.diagnosis_day for d in workup) and len(staging) == 1
        assert sim.diagnosis_day < staging[0] < sim.consult_day
    # Primary care orders the workup study (or refers for the biopsy), never the staging study.
    for spec in build_cohorts():
        sim = simulate_patient(spec, 0, SEED)
        order = next(p for p in Composer(sim, SEED).build() if p.subtype == "orders_workup")
        facts = " ".join(f.text for s in order.narrative_sections for f in s.facts)
        assert spec.profile.staging[0] not in facts or spec.profile.staging == spec.profile.workup
        assert (spec.profile.workup[0] if spec.profile.workup else spec.profile.biopsy[0]) in facts


def test_weight_loss_follows_the_weight_path(many):
    from synthetic_data.rich_records.documented import documented_row, notes_meta
    from synthetic_data.rich_records.record import build_record

    for sim in many[:60]:
        composer = Composer(sim, SEED)
        plans = composer.notes or composer.build()
        # The documented deficit is the one the last oncology clinic note states, not the unwritten index day's.
        last_onc = max(p.day for p in plans if p.note_type in ("oncology_consult", "oncology_progress"))
        assert sim.static.deficits["weight_loss"] == sim.weight_loss_on(last_onc)
        record = build_record(sim, [(p.day, p.title) for p in plans])
        row = documented_row(record, sim.static, notes_meta(plans), sim.features)
        assert row["weight_loss"] == sim.weight_loss_on(last_onc)
        for plan in plans:
            for s in plan.sections:
                if s.key == "functional" and plan.day >= sim.consult_day:
                    line = next(x for x in s.text.lower().splitlines() if "weight loss" in x).lstrip("- ")
                    assert (not line.startswith("no ")) == bool(sim.weight_loss_on(plan.day)), plan.day


def test_ancillary_events_avoid_acute_days_anchors_and_clinic_days(many):
    for sim in many:
        ed = {v.day for v in sim.visits if v.kind == "emergency"}
        stay = {d for s in sim.stays for d in range(s.admit, s.discharge + 1)}
        clinic = {v.day for v in sim.visits if v.kind in ("primary_care", "oncology_consult", "oncology_progress")}
        anchors = {v.day for v in sim.visits if v.kind in ("pathology", "imaging") and v.subtype != "interval"}
        blocked = ed | stay | clinic | anchors
        calls = [v.day for v in sim.visits if v.kind == "phone"]
        assert len(calls) == len(set(calls)) and not set(calls) & blocked
        for v in sim.visits:
            if v.kind == "lab_only" or (v.kind == "imaging" and v.subtype == "interval") or (
                    v.kind == "nursing" and v.subtype == "symptom_visit") or (
                    v.kind == "social_work" and v.subtype != "psychosocial_assessment"):
                assert v.day not in blocked, (v.kind, v.day)
        progress = [v.day for v in sim.visits if v.kind == "oncology_progress"]
        assert all(v.day < max(progress) for v in sim.visits if v.kind == "lab_only")


def test_inpatient_vitals_decay_and_creatinine_drifts(many):
    import numpy as np

    first, later, slopes = [], [], []
    for sim in many:
        for s in sim.stays:
            if s.complaint == "fever" and s.discharge - s.admit >= 3:
                first.append(sim.vitals[s.admit]["temperature_c"])
                later.append(sim.vitals[s.admit + 3]["temperature_c"])
        stay = {d for s in sim.stays for d in range(s.admit, s.discharge + 1)}
        cr = [(d, c["creatinine"]) for d, panels in sim.labs.items() if d not in stay
              for c in panels.values() if "creatinine" in c]
        if len(cr) >= 5:
            slopes.append(np.polyfit([d for d, _ in cr], [v for _, v in cr], 1)[0])
    assert first and np.mean(first) > np.mean(later) + 0.8
    assert np.median(slopes) > 0


def test_neck_exam_follows_palpable_nodes():
    spec = build_cohorts(["lung_q02"])[0]
    feature = next(f for f in spec.features if "supraclavicular" in f.present)
    for i in range(30):
        sim = simulate_patient(spec, i, SEED)
        exam = Composer(sim, SEED).exam_text(sim.consult_day, True)
        neck = next(line for line in exam.splitlines() if line.startswith("Neck:"))
        assert ("palpable lymphadenopathy" in neck) == bool(sim.features[feature.column])


def test_closed_negations_stop_at_the_comma():
    from synthetic_data.rich_records.qc import negated

    for prefix, condition in [("No drug allergies", "type 2 diabetes mellitus and COPD"),
                              ("No acute distress", "type 2 diabetes mellitus"), ("No tobacco use", "COPD"),
                              ("No prior surgeries", "heart failure")]:
        text = f"{prefix}, {condition}."
        assert not negated(text, text.index(condition))
    text = "No history of hypertension, type 2 diabetes mellitus, or COPD."
    assert negated(text, text.index("COPD"))


def test_mixed_http_writers_stay_patient_stable_and_cache_by_served_model(tmp_path):
    from synthetic_data.rich_records.writer import CachedWriter, MixedWriter

    nemotron = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
    gemma = "nvidia/Gemma-4-31B-IT-NVFP4"
    with _Server([{"id": nemotron}]) as n, _Server([{"id": gemma}]) as g:
        a = HTTPWriter([n.url], nemotron, WriterSettings())
        b = HTTPWriter([g.url], gemma, WriterSettings())
        mix = MixedWriter(a, b, 0.5, 67)
        assert set(mix.connect()["members"]) == {"nemotron", "gemma"}
        cache = CachedWriter(mix, tmp_path)
        patients = {mix.for_patient(i).family: i for i in range(40)}
        assert len(patients) == 2
        for i in patients.values():
            for seed in (1, 2):
                cache.complete(WriterRequest([], seed, route=i))
                cache.complete(WriterRequest([], seed, route=i))
        assert cache.hits == cache.misses == 4
        assert [v["model"] for v in n.bodies] == [nemotron] * 2
        assert [v["model"] for v in g.bodies] == [gemma] * 2
        assert not g.bodies[0]["chat_template_kwargs"]["enable_thinking"]
        for server, top_k in ((n, 0), (g, 64)):
            for payload in server.bodies:
                assert (payload["temperature"], payload["top_p"], payload["top_k"]) == (1.0, 0.95, top_k)
        # Check the production CLI path too. Generic CLI defaults must not override a writer profile.
        from synthetic_data.rich_records.cli import build_parser, make_writer

        args = build_parser().parse_args([
            "generate", "--seed", "67", "--output", str(tmp_path), "--base-url", n.url, "--model", nemotron,
            "--gemma-base-url", g.url, "--gemma-model", gemma,
        ])
        default = make_writer(args)
        assert default.effective_settings() == mix.effective_settings()
        args.temperature = 0.7
        changed = make_writer(args)
        for family, pid in patients.items():
            request = WriterRequest([], 42, route=pid)
            assert (default.key(request) == changed.key(request)) == (family == "nemotron")
        with pytest.raises(WriterRefused):
            MixedWriter(b, a, 0.5, 67).connect()
        with pytest.raises(WriterRefused):
            HTTPWriter([g.url], gemma, WriterSettings(request_extra={"model": "other"})).request_body([], 1)


def test_gemma4_sampling_uses_served_root_and_preserves_other_defaults():
    for root, temperature, top_k in (("google/gemma-4-31B-it", 1.0, 64), ("google/gemma-3-27b-it", 0.7, None)):
        with _Server([{"id": "chart-writer", "root": root}]) as server:
            writer = HTTPWriter([server.url], None, WriterSettings())
            writer.connect()
            body = writer.effective_settings()
            assert (body["temperature"], body["top_p"], body.get("top_k")) == (temperature, 0.95, top_k)


@pytest.mark.parametrize("tail", [b'{"key":"x"', b'{"key":"x","response":"\xe2\x80'])
def test_torn_shard_then_new_miss_is_durable(tmp_path, tail):
    from synthetic_data.rich_records.writer import CachedWriter, WriterError, WriterText

    class Echo(FakeWriter):
        def complete(self, request):
            return WriterText("café", 12) if request.seed else " "

    writer = CachedWriter(Echo(), tmp_path)
    shard = writer.shard("partial")
    shard.path.parent.mkdir(parents=True)
    prefix = b'{"key":"old","response":"ok"}\n'
    shard.path.write_bytes(prefix + tail)
    with pytest.raises(WriterError):
        shard.complete(WriterRequest([], 0))
    assert shard.path.read_bytes() == prefix + tail
    request = WriterRequest([], 1)
    shard.complete(request)
    shard.close()
    assert [json.loads(line)["response"] for line in shard.path.read_text().splitlines()] == ["ok", "café"]
    again = writer.shard("partial")
    result = again.complete(request)
    assert result == "café" and result.completion_tokens == 12 and writer.hits == 1
    again.close()


@pytest.mark.parametrize("message", [{"content": "  "}, {"content": None, "reasoning_content": "hidden"}])
def test_http_blank_never_cached(tmp_path, monkeypatch, message):
    import io
    from synthetic_data.rich_records.writer import CachedWriter, WriterError
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(
        json.dumps({"choices": [{"message": message}]}).encode()))
    writer = HTTPWriter(["http://example.test"], "Qwen/Qwen3-32B", WriterSettings(), retries=1)
    writer.model = writer.requested_model
    with pytest.raises(WriterError):
        CachedWriter(writer, tmp_path).shard("failed").complete(WriterRequest([], 0))
    assert not list(tmp_path.rglob("*.jsonl"))


def test_mixed_identity_replica_invariant(monkeypatch):
    from synthetic_data.rich_records.writer import MixedWriter
    monkeypatch.setattr(HTTPWriter, "_get", lambda self, url: {"data": [{"id": self.requested_model}]})

    def identity(n):
        members = [HTTPWriter(["http://example.test"] * n, model, WriterSettings())
                   for model in ("nvidia/Nemotron-3.5", "nvidia/Gemma-4-31B")]
        return MixedWriter(*members, 0.5, 123).connect()
    assert identity(1) == identity(4)


def test_http_replica_load_is_shared_with_spawned_renderers():
    import multiprocessing

    model = "nvidia/Gemma-4-31B-IT-NVFP4"
    started, resume = threading.Event(), threading.Event()
    with _Server([{"id": model}]) as a, _Server([{"id": model}]) as b:
        handler = a.httpd.RequestHandlerClass
        send = handler.do_POST

        def hold_first(self):
            started.set()
            resume.wait(timeout=30)
            send(self)

        handler.do_POST = hold_first
        writer = HTTPWriter([a.url, b.url], model, WriterSettings(), timeout=5, retries=1)
        writer.connect()
        proc = multiprocessing.get_context("spawn").Process(
            target=writer.complete, args=(WriterRequest([], 1, route=4),))
        proc.start()
        try:
            assert started.wait(timeout=25)
            # One outstanding call on A. Even a second call after B finishes
            # goes to B, despite all three patient IDs mapping to the same parity.
            for seed in (2, 3):
                writer.complete(WriterRequest([], seed, route=4 * seed))
            assert [body["seed"] for body in b.bodies] == [2, 3]
        finally:
            resume.set()
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        assert proc.exitcode == 0
        # A is eligible again. Equal loads rotate even for the same patient.
        for seed in (4, 5):
            writer.complete(WriterRequest([], seed, route=4))
        assert [body["seed"] for body in a.bodies] == [1, 4]
        assert [body["seed"] for body in b.bodies] == [2, 3, 5]


def test_replica_retry_releases_before_backoff_and_recovers(monkeypatch):
    import io
    from types import SimpleNamespace
    from synthetic_data.rich_records import writer as module

    writer = HTTPWriter(["http://a.test", "http://b.test"], "Qwen/Qwen3-32B", WriterSettings())
    writer.model = writer.requested_model
    calls = []
    now = 100

    def respond(req, **kwargs):
        calls.append((req.host, req.data))
        if len(calls) == 1:
            raise TimeoutError
        return io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')

    def backoff(seconds):
        assert list(writer._replicas._active) == [0, 0]

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now, sleep=backoff))
    monkeypatch.setattr("urllib.request.urlopen", respond)
    assert writer.complete(WriterRequest([], 1)) == "ok"
    assert calls[0][1] == calls[1][1]
    writer.complete(WriterRequest([], 2))
    now += 10
    writer.complete(WriterRequest([], 3))
    assert [host for host, _ in calls] == ["a.test", "b.test", "b.test", "a.test"]
    assert list(writer._replicas._active) == [0, 0]


def test_source_styles_are_balanced_for_small_pilots():
    from collections import Counter
    from synthetic_data.rich_records.corpus import source_profile
    assert sorted(Counter(source_profile(321, "lung_q01", i)[1] for i in range(30)).values()) == [10] * 3


def test_remote_history_does_not_change_one_year_features(cohort):
    from synthetic_data.rich_records.documented import documented_row, notes_meta
    from synthetic_data.rich_records.record import build_record
    import numpy as np

    sim = simulate_patient(cohort, 3, SEED)
    plans = Composer(sim, SEED).build()
    record = build_record(sim, [(plan.day, "") for plan in plans])
    # No recent discharge. An old inpatient stay and a dense remote workup
    # must not supply a discharge time or inflate the recent burst measures.
    record["encounters"] = [e for e in record["encounters"] if e["setting"] != "inpatient"]
    meta = notes_meta(plans)
    before = documented_row(record, sim.static, meta, sim.features)
    days = range(-600, -580)
    for name in ("labs", "notes", "vitals", "encounters"):
        record[name] = [dict(record[name][0], day_from_index=d) for d in days] + record[name]
    record["encounters"][0]["setting"] = "inpatient"
    meta = [dict(meta[0], day=d) for d in days for _ in range(10)] + meta
    after = documented_row(record, sim.static, meta, sim.features)
    for name in ("days_since_discharge", "pro_completion_rate", "lab_burst_14d", "note_burst_14d",
                 "cross_modal_burst_7d"):
        np.testing.assert_equal(before[name], after[name])


def test_emergency_budget_renews_by_year(cohort):
    from collections import Counter
    totals = []
    for index in range(50):
        sim = simulate_patient(cohort, index, SEED, history_days=1825)
        per_year = Counter((-v.day - 1) // 365 for v in sim.visits if v.kind == "emergency")
        assert max(per_year.values(), default=0) <= 9
        totals.append(sum(per_year.values()))
        for year in range(1, 5):
            calls = [v for v in sim.visits if v.kind == "phone" and v.subtype != "result_notification"
                     and (-v.day - 1) // 365 == year]
            assert len(calls) <= 2
    assert max(totals) > 9
