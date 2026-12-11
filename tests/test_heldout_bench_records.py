"""Event-driven records of ``heldout_bench`` (one note per note-bearing encounter)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from heldout_bench.contexts import CONTEXTS
from heldout_bench.prompts import note_messages, timeline_lines
from heldout_bench.qc import check_note, contradiction_checks, find_forbidden, forbidden_patterns
from heldout_bench.render import RenderSettings, problems_for, render_patient, request_seed
from heldout_bench.scaffold import NOTE_TYPES, NotePlan, NoteSpec, binary_facts, build_plan
from heldout_bench.streams import (
    LONGITUDINAL_FEATURES,
    PRESENCE_FEATURES,
    PRO_ONLY_FEATURES,
    latest_lab_days,
    sample_longitudinal,
    sample_notes_only,
)
from heldout_bench.transport import FakeChatClient, OpenAIChatClient, _payload, echo_note, request_key
from heldout_bench.world import COMORBIDITIES, LABS, note_cadence, sample_traits

STREAM_SUMMARIES = set(LONGITUDINAL_FEATURES) | set(PRESENCE_FEATURES) | set(PRO_ONLY_FEATURES)


@pytest.fixture(scope="module")
def worlds():
    return {
        "notes_only": sample_notes_only(CONTEXTS["dlbcl"], 300, np.random.default_rng(31)),
        "longitudinal": sample_longitudinal(CONTEXTS["dlbcl"], 300, np.random.default_rng(32)),
    }


@pytest.mark.parametrize("generator", ["notes_only", "longitudinal"])
def test_records_write_many_notes_from_one_encounter_timeline(worlds, generator):
    world = worlds[generator]
    counts = np.array([len(r.notes) for r in world.patients])
    # Calibrated for a median of about 13 notes with a heavy tail (admissions write a note a day).
    assert 10 <= np.median(counts) <= 18 and np.percentile(counts, 90) >= 25
    types = {n.note_type for r in world.patients for n in r.notes}
    assert types == set(NOTE_TYPES)
    for record in world.patients:
        days = [n.day for n in record.notes]
        assert days == sorted(days) and all(-365 <= d <= -1 for d in days)
        assert [n.note_type for n in record.notes].count("consult") == 1
        consult = next(n for n in record.notes if n.note_type == "consult")
        assert consult.day == record.first_oncology and not consult.pre_diagnosis
        final = [n for n in record.notes if n.weight]
        assert len(final) == 1 and final[0].day == record.final_visit and final[0].ecog
        assert all(n.ecog == (n.note_type in ("consult", "progress")) for n in record.notes)
        assert all(n.pre_diagnosis == (n.day < record.diagnosis_day) for n in record.notes)
        assert record.diagnosis_day <= record.first_oncology
        # Every admission writes an emergency note and an H&P on its first day, a progress note on every
        # later hospital day, and a discharge summary; no visit or other ED visit falls inside the stay.
        stay_days = set()
        for adm in (n for n in record.notes if n.note_type == "admission"):
            assert any(n.note_type == "ed" and n.day == adm.day and n.admitted for n in record.notes)
            discharge = next(n for n in record.notes if n.note_type == "discharge" and n.day > adm.day)
            hospital = range(adm.day + 1, discharge.day)
            assert [n.day for n in record.notes if n.note_type == "inpatient_progress"
                    and adm.day < n.day < discharge.day] == list(hospital)
            assert discharge.hospital_day == discharge.day - adm.day + 1
            assert not (adm.day <= record.first_oncology <= discharge.day)
            assert not (adm.day <= record.final_visit <= discharge.day)
            stay_days.update(range(adm.day + 1, discharge.day + 1))
        outpatient = {e["day_from_index"] for e in record.encounters if e["setting"] in ("outpatient", "emergency")}
        assert not outpatient & stay_days
        # Notes state labs exactly on lab days; the latest result of every core lab is on a note's day.
        lab_days = {e["day_from_index"] for e in record.labs}
        assert all(n.labs == (n.day in lab_days and n.note_type in (
            "primary_care", "consult", "progress", "ed", "admission", "inpatient_progress", "discharge"))
            for n in record.notes)
        latest_lab_days(record)
        # The cancer's ICD-10 code appears on encounters only from the diagnosis on.
        for e in record.encounters:
            assert (CONTEXTS["dlbcl"].icd10 in e["icd10cm"]) == (e["day_from_index"] >= record.diagnosis_day)


def test_emergency_complaints_agree_with_that_days_vitals_and_labs(worlds):
    by_reason: dict[str, list[dict]] = {}
    fever_course: dict[int, list[float]] = {}
    for world in worlds.values():
        for record in world.patients:
            for note in record.notes:
                if note.note_type == "ed":
                    vital, labs = record.vital_on(note.day), record.labs_on(note.day)
                    by_reason.setdefault(note.reason, []).append({**vital, **labs})
                    if note.reason == "fever":
                        assert vital["temperature_c"] >= 38.1
                    if note.reason == "neutropenia":
                        assert labs["neutrophils_abs"] < 1.0
                if note.note_type == "inpatient_progress" and note.reason == "fever":
                    fever_course.setdefault(min(note.hospital_day, 4), []).append(
                        record.vital_on(note.day)["temperature_c"])
    assert len(by_reason) >= 6

    def mean(reason: str, key: str) -> float:
        return float(np.mean([row[key] for row in by_reason[reason]]))

    others = [r for r in by_reason if r not in ("shortness of breath", "cough") and len(by_reason[r]) >= 30]
    assert len(others) >= 4
    assert mean("shortness of breath", "spo2_pct") <= 92 and mean("shortness of breath", "respirations_per_min") >= 21
    assert all(mean(r, "spo2_pct") >= 94.5 for r in others)
    # Complaint-driven changes resolve over the stay.
    assert np.mean(fever_course[2]) > np.mean(fever_course[4])


def test_primary_care_never_draws_ldh_and_ldh_has_a_physiological_floor(worlds):
    values = []
    for world in worlds.values():
        for record in world.patients:
            for event in record.labs:
                if event["day_from_index"] < record.first_oncology:
                    assert event["panel"] != "LDH"
            values += [value for _, value in record.lab_series("ldh")]
    values = np.array(values)
    assert values.min() >= 90 and np.mean(values <= 90) < 0.005 and np.mean(values < 110) < 0.05
    traits = sample_traits(CONTEXTS["dlbcl"], 4000, np.random.default_rng(5)).table["ldh"]
    assert traits.min() >= 100 and abs(float(traits.median()) - 205) < 15


def test_lab_and_nurse_visits_have_streams_but_no_note(worlds):
    world = worlds["longitudinal"]
    found = 0
    for record in world.patients:
        noted = {n.day for n in record.notes}
        for e in record.encounters:
            if e["cpt"] == ["99211"]:
                found += 1
                assert e["day_from_index"] not in {record.first_oncology, record.final_visit}
                assert not any(n.day == e["day_from_index"] and n.note_type in ("primary_care", "consult", "progress")
                               for n in record.notes)
                assert record.vital_on(e["day_from_index"]) is not None
        assert record.final_visit in noted
    assert found > 0


def test_notes_only_table_is_what_the_notes_state(worlds):
    world = worlds["notes_only"]
    table = world.table
    assert sorted(table.columns) == sorted(sample_traits(CONTEXTS["dlbcl"], 5, np.random.default_rng(0)).table.columns)
    assert not STREAM_SUMMARIES & (set(table.columns) - {"note_count_180", "note_burst_14d"})
    for i, record in enumerate(world.patients[:80]):
        plan = build_plan(world, i, f"p{i}", np.random.default_rng(i))
        stated: dict[str, list[tuple[int, float, str]]] = {}
        for note in plan.notes:
            for fact in note.facts:
                if fact.check is not None and fact.check["type"] == "numeric" and fact.fact_id.startswith(
                        ("lab:", "ecog:", "vitals:weight")):
                    stated.setdefault(fact.variable, []).append((note.day, fact.check["value"], fact.kind))
        for name in (*LABS, "ecog"):
            latest = max(day for day, _, _ in stated[name])
            causal = [value for day, value, kind in stated[name] if kind == "causal"]
            assert causal and set(causal) == {table[name].iat[i]}, (i, name)
            assert all(kind == "superseded" for day, _, kind in stated[name] if day < latest)
        # The weight is stated once (the final oncology note), so no weight trend is written.
        assert len(stated["weight_kg"]) == 1 and stated["weight_kg"][0][1] == table["weight_kg"].iat[i]
        assert (table["note_count_180"].iat[i], table["note_burst_14d"].iat[i]) == note_cadence(
            record.delivered_note_days())


def test_plans_place_static_facts_and_timelines_carry_no_values(worlds):
    world = worlds["longitudinal"]
    for i in range(60):
        plan = build_plan(world, i, f"p{i}", np.random.default_rng(i))
        assert NotePlan.from_json(json.loads(json.dumps(plan.to_json()))).to_json() == plan.to_json()
        by_type = {}
        for note in plan.notes:
            by_type.setdefault(note.note_type, []).append(note)
        consult = by_type["consult"][0]
        assert {f.variable for f in consult.facts} >= {"age", "male", "height_cm", "medication_count",
                                                       *(c.name for c in COMORBIDITIES)}
        ses_home = (by_type.get("social_work") or by_type.get("nursing") or [consult])[0]
        assert "insurance_tier" in {f.variable for f in ses_home.facts}
        for note in plan.notes:
            checked = {f.variable for f in note.facts if f.check is not None}
            if note.note_type not in ("consult", "progress"):
                assert "ecog" not in checked
            content = note_messages(plan, note)[1]["content"]
            timeline = timeline_lines(plan, note)
            assert len(timeline) <= 41
            assert all(int(re.match(r"- Day (-?\d+):", line).group(1)) <= note.day
                       for line in timeline if line.startswith("- Day"))
            # Timelines name earlier encounters; they never restate a value.
            assert not any(re.search(r"\d+\.\d|mg/dL|g/dL|k/uL|U/L|ECOG", line) for line in timeline)
            if note.encounter["pre_diagnosis"]:
                assert "before the patient's cancer was diagnosed" in content
                assert world.context.cancer not in content
            assert not find_forbidden(content, forbidden_patterns("dlbcl"))


def test_qc_flags_unlisted_weights_and_affirmed_absent_comorbidities():
    copd = next(c for c in COMORBIDITIES if c.name == "copd")
    consult = NoteSpec(index=0, day=-40, note_type="consult", facts=[binary_facts(copd, False, "comorbidity")])
    ed = NoteSpec(index=1, day=-20, note_type="ed")
    plan = NotePlan("p", "x", "y", [consult, ed])
    opposite = contradiction_checks(plan)
    assert check_note(ed, "Presents with cough in the setting of COPD exacerbation.", [], opposite).contradicted == ["copd"]
    assert check_note(ed, "Presents with cough. No history of COPD.", [], opposite).passed
    assert check_note(consult, "No COPD.", [], opposite).passed
    problems = problems_for(plan, 1, check_note(ed, "COPD flare.", [], opposite))
    assert problems and "does not have this condition" in problems[0]
    assert check_note(ed, "Wt 71.4 kg today.", [], opposite).unlisted == ["weight_kg"]
    assert check_note(ed, "Lost 4.1% of body weight; weight loss of 3%.", [], opposite).passed
    patterns = forbidden_patterns("dlbcl")
    assert not find_forbidden("The patient will receive a call back from the nurse.", patterns)
    assert find_forbidden("The patient will receive treatment next week.", patterns)


def test_render_restarts_a_note_whose_repairs_are_exhausted():
    world = sample_notes_only(CONTEXTS["mesothelioma"], 4, np.random.default_rng(3))
    plan = build_plan(world, 0, "p0", np.random.default_rng(0))
    settings = RenderSettings(max_repairs=1, max_restarts=2)
    target = next(n for n in plan.notes if any(f.fact_id.startswith("ecog") for f in n.facts))
    first_try = {request_seed(9, target.index, a) for a in range(settings.max_repairs + 1)}

    def respond(messages, seed):
        text = echo_note(messages, seed)
        if seed in first_try:  # the first attempt and its repair both omit ECOG
            text = "\n".join(line for line in text.splitlines() if "ECOG" not in line)
        return text

    rendered = render_patient(plan, FakeChatClient(respond), "mesothelioma", 9, settings)
    assert rendered.kept and rendered.restarts == 1 and rendered.repairs >= 1
    never = render_patient(plan, FakeChatClient(lambda m, s: "x"), "mesothelioma", 9, settings)
    assert not never.kept and never.restarts == 2


def test_openai_client_extra_fields_are_sent_and_keyed(tmp_path):
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 40}
    payload = _payload("m", [{"role": "user", "content": "x"}], 1, 0.8, 0.95, 100, extra)
    assert payload["top_k"] == 40 and payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert request_key(payload) != request_key(_payload("m", [{"role": "user", "content": "x"}], 1, 0.8, 0.95, 100))
    with pytest.raises(ValueError, match="replace"):
        OpenAIChatClient("http://localhost:1/v1", "m", extra_body={"temperature": 0.1})
    client = OpenAIChatClient("http://localhost:1/v1", "m", cache_dir=tmp_path, extra_body=extra)
    assert client.describe()["extra_body"] == extra


def test_cli_writer_flags(tmp_path):
    from heldout_bench import cli
    from heldout_bench.export import ExportError, arm_paths

    parser = cli.build_parser()
    base = ["generate", "--arm", "pilot", "--input-root", str(tmp_path), "--base-url", "http://localhost:1/v1",
            "--model", "m"]
    paths = arm_paths("pilot", tmp_path)
    with pytest.raises(ExportError, match="JSON"):
        cli._client(parser.parse_args([*base, "--request-extra", "{bad"]), paths)
    with pytest.raises(ExportError, match="object"):
        cli._client(parser.parse_args([*base, "--request-extra", "[1]"]), paths)
    args = parser.parse_args([*base, "--allow-fallback-writer", "--max-restarts", "4", "--temperature", "0.6"])
    assert args.allow_other_writer and args.max_restarts == 4 and args.temperature == 0.6
    assert parser.parse_args(base).max_restarts == RenderSettings.max_restarts
