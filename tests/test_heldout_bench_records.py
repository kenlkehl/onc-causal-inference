"""Event-driven records of ``heldout_bench`` (one note per note-bearing encounter)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from heldout_bench.contexts import CONTEXTS
from heldout_bench.modalities import (
    DAYS,
    LONGITUDINAL_FEATURES,
    PRESENCE_FEATURES,
    PRO_ONLY_FEATURES,
    latest_lab_days,
    notes_only_table,
    sample_longitudinal,
    sample_notes_only,
    _latent_paths,
)
from heldout_bench.prompts import TIMELINE_LIMIT, note_messages, prefix_lines, requested_words, timeline_lines
from heldout_bench.qc import (
    cancer_patterns,
    check_fact,
    check_note,
    contradiction_checks,
    find_forbidden,
    forbidden_patterns,
    parse_sections,
)
from heldout_bench.render import RenderSettings, format_header, problems_for, render_patient, request_seed
from heldout_bench.scaffold import (
    NOTE_TARGETS,
    NOTE_TYPES,
    NotePlan,
    NoteSpec,
    Section,
    binary_facts,
    build_plan,
    planned_words,
)
from heldout_bench.transport import FakeChatClient, OpenAIChatClient, _payload, echo_note, request_key
from heldout_bench.world import (
    COMORBIDITIES,
    LABS,
    note_cadence,
    sample_traits,
    weight_loss_onset_day,
    weight_loss_pct_on,
)

MODALITY_SUMMARIES = set(LONGITUDINAL_FEATURES) | set(PRESENCE_FEATURES) | set(PRO_ONLY_FEATURES)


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
    # record_realism_v1: a median of 30-45 notes with a heavy tail (admissions write a note a day).
    assert 30 <= np.median(counts) <= 45 and np.percentile(counts, 90) >= 55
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


def test_lab_and_nurse_visits_have_modalities_but_no_note(worlds):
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
    assert not MODALITY_SUMMARIES & (set(table.columns) - {"note_count_180", "note_burst_14d"})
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
        # The weight-loss deficit is the one the notes state last, consistent with the percentage.
        affirmed = any(f.variable == "weight_loss" and f.kind == "causal" for n in plan.notes for f in n.facts)
        assert bool(table["weight_loss"].iat[i]) == affirmed == (table["weight_loss_pct"].iat[i] > 5.0), i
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
            assert len(timeline) <= TIMELINE_LIMIT + 1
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

    def qc(note, text):
        return check_note(note, {"History of present illness": text}, [], opposite)

    assert qc(ed, "Presents with cough in the setting of COPD exacerbation.").contradicted == ["copd"]
    assert qc(ed, "Presents with cough. No history of COPD.").passed
    assert qc(consult, "No COPD.").passed
    problems = problems_for(plan, 1, qc(ed, "COPD flare."))
    assert problems and "does not have this condition" in problems[0]
    assert qc(ed, "Wt 71.4 kg today.").unlisted == ["weight_kg"]
    assert qc(ed, "Lost 4.1% of body weight; weight loss of 3%.").passed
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


@pytest.mark.parametrize("during_repair", [False, True])
def test_skip_reasoning_restarts_only_the_affected_note(tmp_path, during_repair):
    world = sample_notes_only(CONTEXTS["mesothelioma"], 4, np.random.default_rng(3))
    plan = build_plan(world, 0, "p0", np.random.default_rng(0))
    client = OpenAIChatClient("", "thinkingmachines/Inkling-2-Mini", skip_reasoning=True, cache_dir=tmp_path)
    settings = RenderSettings(max_repairs=1, max_restarts=1)
    target = plan.notes[1]
    seeds = [request_seed(9, target.index, i) for i in range(3)]
    sent = {}

    def request(method, path, body):
        payload = json.loads(body)
        seed = payload["seed"]
        sent[seed] = payload
        text = echo_note(payload["messages"], seed)
        if seed == seeds[int(during_repair)]:
            text = "<ThInK>discard-me</ThInK>" + text
        elif during_repair and seed == seeds[0]:
            text = "malformed"
        return {"model": client.model, "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    client._request = request
    result = render_patient(plan, client, "mesothelioma", 9, settings)
    assert result.kept and (result.reasoning_rejected, result.restarts) == (1, 1)
    assert result.repairs == int(during_repair)
    assert result.requests == len(plan.notes) + 1 + int(during_repair)
    assert result.completion_tokens == result.requests * 5 and result.prompt_tokens == result.requests * 10
    assert sent[seeds[2]] == {**sent[seeds[0]], "seed": seeds[2]}
    assert "discard-me" not in str(sent) + str(result.texts)
    assert client._cache.get(request_key(sent[seeds[int(during_repair)]])) is None
    assert all("discard-me" not in f.read_text() for f in tmp_path.rglob("*.json"))


def test_skip_reasoning_exhaustion_is_local_but_wrong_model_still_stops(tmp_path):
    from heldout_bench.render import render_corpus
    from heldout_bench.writer_guard import WriterRefused

    world = sample_notes_only(CONTEXTS["mesothelioma"], 4, np.random.default_rng(3))
    plan = build_plan(world, 0, "p0", np.random.default_rng(0))
    client = OpenAIChatClient("", "thinkingmachines/Inkling-2-Mini", skip_reasoning=True, cache_dir=tmp_path)
    settings = RenderSettings(workers=2, max_repairs=3, max_restarts=2)
    blocked = {request_seed(9, 0, attempt) for attempt in (0, 4, 8)}

    def request(method, path, body):
        payload = json.loads(body)
        seed = payload["seed"]
        text = "<|content_thinking|>discard-me" if seed in blocked else echo_note(payload["messages"], seed)
        return {"model": client.model, "choices": [{"message": {"content": text}, "finish_reason": "stop"}]}

    client._request = request
    failed, passed = render_corpus([plan, plan], client, "mesothelioma", [9, 10], settings)
    assert passed.kept and not failed.kept and failed.failed_note == 0
    assert failed.requests == failed.reasoning_rejected == 3 and failed.restarts == 2 and not failed.repairs
    assert failed.failure["structure"] == ["reasoning in writer response"]
    client._request = lambda *args: {"model": "gemma-4"}
    with pytest.raises(WriterRefused, match="answered with model"):
        render_patient(plan, client, "mesothelioma", 11, settings)


def test_longest_first_preserves_patient_seed_and_row_order(monkeypatch):
    from heldout_bench import render

    def plan(pid, kind, words):
        return NotePlan(pid, "cancer", "setting", [
            NoteSpec(i, i - 10, kind, sections=[Section("HPI", "narrative", n)])
            for i, n in enumerate(words)
        ])

    plans = [plan("short", "telephone", [20]), plan("a", "telephone", [70, 40]),
             plan("b", "telephone", [60, 50]), plan("long", "consult", [50])]
    plans[0].notes[0].sections.extend([Section("Labs", "imported", 500), Section("Hx", "copied", 500)])
    calls = []

    def record(patient, client, context, seed, settings):
        calls.append((patient.patient_id, seed))
        return patient.patient_id

    monkeypatch.setattr(render, "render_patient", record)
    settings = RenderSettings(workers=1, narrative_length_scale_type=(("consult", 3.0),))
    result = render.render_corpus(plans, None, "dlbcl", [8, 9, 10, 11], settings)
    assert calls == [("long", 11), ("a", 9), ("b", 10), ("short", 8)]
    assert result == ["short", "a", "b", "long"]
    assert render.render_corpus([], None, "dlbcl", [], settings) == []
    with pytest.raises(ValueError, match="seed"):
        render.render_corpus(plans, None, "dlbcl", [8], settings)


def test_block_progress_counts_finished_patients_without_waiting_for_longest(monkeypatch):
    from threading import Event

    from heldout_bench import render

    plans = [NotePlan(str(i), "cancer", "setting", [NoteSpec(0, -1, "telephone",
             sections=[Section("HPI", "narrative", 100 - i)])]) for i in range(3)]
    completed = []
    release = Event()

    def record(patient, client, context, seed, settings):
        if seed == 0:
            assert release.wait(5), "progress stalled behind the first patient"
        return patient.patient_id

    def progress(n, total):
        completed.append((n, total))
        if n == 2:
            release.set()

    monkeypatch.setattr(render, "render_patient", record)
    result = render.render_corpus(plans, None, "dlbcl", [0, 1, 2], RenderSettings(workers=2), progress)
    assert result == ["0", "1", "2"]
    assert completed == [(1, 3), (2, 3), (3, 3)]


def test_length_scale_changes_only_the_requested_words_of_its_note_types():
    world = sample_notes_only(CONTEXTS["mesothelioma"], 4, np.random.default_rng(3))
    plan = build_plan(world, 0, "p0", np.random.default_rng(0))
    note = next(n for n in plan.notes if n.narrative_sections())
    planned = [s.words for s in note.narrative_sections()]

    def stated(messages):
        return [int(w) for w in re.findall(r"About (\d+) words\.", messages[1]["content"])]

    assert stated(note_messages(plan, note)) == planned
    assert note_messages(plan, note, None, 1.0) == note_messages(plan, note)  # same requests, same cache keys
    assert stated(note_messages(plan, note, None, 1.5)) == [requested_words(w, 1.5) for w in planned]
    assert requested_words(40, 1.5) == 60 and requested_words(40, 0.75) == 30 and requested_words(1, 0.1) == 1
    scaled = note_messages(plan, note, None, 2.0)
    assert re.sub(r"About \d+ words", "", scaled[1]["content"]) == re.sub(
        r"About \d+ words", "", note_messages(plan, note)[1]["content"])

    settings = RenderSettings(narrative_length_scale=0.5, narrative_length_scale_type=((note.note_type, 2.0),))
    assert settings.length_scale(note.note_type) == 2.0 and settings.length_scale("no_such_type") == 0.5
    sent: list[list[dict[str, str]]] = []

    def respond(messages, seed):
        sent.append(messages)
        return echo_note(messages, seed)

    rendered = render_patient(plan, FakeChatClient(respond), "mesothelioma", 9, settings)
    assert rendered.kept
    by_type = {}
    for n, messages in zip(plan.notes, sent):  # echo_note passes QC, so one request per note
        by_type.setdefault(n.note_type, []).append(
            stated(messages) == [requested_words(s.words, settings.length_scale(n.note_type))
                                 for s in n.narrative_sections()])
    assert by_type and all(all(v) for v in by_type.values())


def test_openai_client_extra_fields_are_sent_and_keyed(tmp_path):
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 40}
    payload = _payload("m", [{"role": "user", "content": "x"}], 1, 0.8, 0.95, 100, extra)
    assert payload["top_k"] == 40 and payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert request_key(payload) != request_key(_payload("m", [{"role": "user", "content": "x"}], 1, 0.8, 0.95, 100))
    with pytest.raises(ValueError, match="replace"):
        OpenAIChatClient("http://localhost:1/v1", "m", extra_body={"temperature": 0.1})
    client = OpenAIChatClient("http://localhost:1/v1", "m", cache_dir=tmp_path, extra_body=extra)
    assert client.describe()["extra_body"] == extra
    assert "skip_reasoning" not in client.describe()


def test_openai_client_skip_reasoning_continues_an_empty_answer(tmp_path):
    sent = []

    def make(skip, cache):
        client = OpenAIChatClient("http://localhost:1/v1", "m", cache_dir=cache,
                                  extra_body={"reasoning_effort": "none"}, skip_reasoning=skip)

        def request(method, path, body=None):
            sent.append(json.loads(body))
            return {"model": "m", "choices": [{"message": {"content": "Note."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

        client._request = request
        return client

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    sampling = {"seed": 1, "temperature": 0.7, "top_p": 0.95, "max_tokens": 50}
    skip = make(True, tmp_path / "a")
    assert skip.complete(messages, **sampling).text == "Note."
    body = sent[-1]
    assert body["messages"] == [*messages, {"role": "assistant", "content": ""}]
    assert body["continue_final_message"] is True and body["add_generation_prompt"] is False
    assert body["reasoning_effort"] == "none" and skip.describe()["skip_reasoning"] is True
    assert messages[-1]["role"] == "user"  # the caller's list is not modified
    plain = make(False, tmp_path / "a")  # same cache: a plain request must not hit the skip entry
    assert not plain.complete(messages, **sampling).cached
    assert sent[-1]["messages"] == messages and "continue_final_message" not in sent[-1]
    assert skip.complete(messages, **sampling).cached
    with pytest.raises(ValueError, match="skip-reasoning"):
        OpenAIChatClient("http://localhost:1/v1", "m", extra_body={"continue_final_message": True},
                         skip_reasoning=True)


def test_cli_writer_flags(tmp_path):
    from heldout_bench import cli
    from heldout_bench.export import ExportError, arm_paths

    parser = cli.build_parser()
    base = ["generate", "--arm", "pilot", "--input-root", str(tmp_path), "--base-url", "http://localhost:1/v1",
            "--model", "m"]
    paths = arm_paths("pilot", tmp_path)
    inkling = parser.parse_args([*base[:-1], "thinkingmachines/Inkling-2-Mini"])
    assert (inkling.temperature, inkling.top_p) == (1.0, 1.0)
    assert (RenderSettings().temperature, RenderSettings().top_p) == (1.0, 1.0)
    with pytest.raises(ExportError, match="JSON"):
        cli._client(parser.parse_args([*base, "--request-extra", "{bad"]), paths)
    with pytest.raises(ExportError, match="object"):
        cli._client(parser.parse_args([*base, "--request-extra", "[1]"]), paths)
    args = parser.parse_args([*base, "--allow-fallback-writer", "--max-restarts", "4", "--temperature", "0.6"])
    assert args.allow_other_writer and args.max_restarts == 4 and args.temperature == 0.6
    assert parser.parse_args(base).max_restarts == RenderSettings.max_restarts
    assert not parser.parse_args(base).skip_reasoning and parser.parse_args([*base, "--skip-reasoning"]).skip_reasoning
    databricks = ["generate", "--arm", "pilot", "--input-root", str(tmp_path), "--writer", "databricks",
                  "--model", "endpoint", "--skip-reasoning"]
    with pytest.raises(ExportError, match="skip-reasoning"):
        cli._client(parser.parse_args(databricks), paths)
    assert cli._length_scales(parser.parse_args(base)) == (1.0, ())
    scaled = parser.parse_args([*base, "--narrative-length-scale", "1.1", "--narrative-length-scale-type",
                                "telephone=0.75", "--narrative-length-scale-type", "consult=2.2"])
    assert cli._length_scales(scaled) == (1.1, (("consult", 2.2), ("telephone", 0.75)))
    for bad, match in ((["--narrative-length-scale-type", "memo=2"], "TYPE=SCALE"),
                       (["--narrative-length-scale-type", "consult"], "TYPE=SCALE"),
                       (["--narrative-length-scale-type", "consult=0"], "positive"),
                       (["--narrative-length-scale-type", "consult=nan"], "positive"),
                       (["--narrative-length-scale", "-1"], "positive"),
                       (["--narrative-length-scale-type", "consult=2", "--narrative-length-scale-type", "consult=3"],
                        "twice")):
        with pytest.raises(ExportError, match=match):
            cli._length_scales(parser.parse_args([*base, *bad]))


# --------------------------------------------------------------------------
# record_realism_v1: composition, sections, and the checks that keep them consistent
# --------------------------------------------------------------------------


def test_planned_note_lengths_and_writer_shares_meet_the_realism_targets(worlds):
    world = worlds["longitudinal"]
    words: dict[str, list[int]] = {}
    narrative: dict[str, list[int]] = {}
    for i in range(len(world.patients)):
        for row in planned_words(build_plan(world, i, f"p{i}", np.random.default_rng(i))):
            words.setdefault(row["note_type"], []).append(row["words"])
            narrative.setdefault(row["note_type"], []).append(row["narrative"])
    assert set(words) == set(NOTE_TYPES)
    for note_type, values in words.items():
        median, lo, hi, share = NOTE_TARGETS[note_type]
        assert lo <= np.median(values) <= hi and abs(np.median(values) / median - 1) < 0.2, note_type
        assert abs(sum(narrative[note_type]) / sum(values) - share) <= 0.12, note_type


def test_every_narrative_fact_names_a_narrative_section_and_copies_point_back(worlds):
    world = worlds["longitudinal"]
    for i in range(80):
        plan = build_plan(world, i, f"p{i}", np.random.default_rng(i))
        for note in plan.notes:
            names = {s.name for s in note.narrative_sections()}
            assert names and len(names) == len(note.narrative_sections())
            assert all(f.section in names for f in note.facts if f.placement == "narrative"), note.note_type
            for section in note.sections:
                if section.source == "copied":
                    source = plan.notes[section.copy_from]
                    assert section.copy_from < note.index
                    origin = next(s for s in source.sections if s.name == (section.copy_section or section.name))
                    # Copy-forward never carries a dated value: the origin is a value-free history section,
                    # an imported block, or a diagnostic report's static findings.
                    assert (origin.source == "imported" or origin.value_free
                            or source.note_type in ("pathology", "imaging")), (note.note_type, section.name)
                    assert section.words == origin.words


def test_imported_sections_state_their_facts_and_never_contradict_the_record():
    patients_per_context = 25
    for key, context in CONTEXTS.items():
        world = sample_longitudinal(context, patients_per_context, np.random.default_rng(7))
        patterns = forbidden_patterns(key)
        cancer = cancer_patterns(key)
        # Binary disease findings and stage or grade statements (generic category words such as a primary
        # site's organ name are not checked: "Lungs: clear to auscultation" states no primary site).
        feature_patterns = []
        for spec in context.features:
            if spec.kind == "binary":
                feature_patterns += [rf"(?<![a-z]){re.escape(t.lower())}(?![a-z])" for t in spec.terms]
            elif spec.kind == "categorical" and ("stage" in spec.name or "grade" in spec.name):
                feature_patterns += [p for pats in spec.level_patterns.values() for p in pats]
        for i in range(patients_per_context):
            plan = build_plan(world, i, f"p{i}", np.random.default_rng(i))
            opposite = contradiction_checks(plan)
            for note in plan.notes:
                imported = "\n".join(s.text for s in note.sections if s.source == "imported")
                for fact in note.facts:
                    if fact.placement == "imported" and fact.check is not None:
                        # Presence only: a discharge summary's admission table states earlier values too.
                        check = {**fact.check, "strict": False}
                        assert check_fact(check, imported), (key, note.note_type, fact.fact_id)
                assert not find_forbidden(imported, patterns), (key, note.note_type)
                assert not find_forbidden(imported, feature_patterns), (key, note.note_type,
                                                                         find_forbidden(imported, feature_patterns))
                carried = {f.variable for f in note.facts}
                for variable, check in opposite.items():
                    if check["type"] != "inconsistent" and variable not in carried:
                        assert not check_fact(check, imported), (key, note.note_type, variable)
                if note.encounter["pre_diagnosis"]:
                    assert not find_forbidden(imported, cancer), (key, note.note_type)


def test_parse_sections_reports_structure_problems():
    expected = ["History of present illness", "Assessment"]
    ok = "[[History of present illness]]\nSeen today for a cough.\n\n[[assessment]]:\nStable overall today."
    sections, problems = parse_sections(ok, expected)
    assert not problems and sections == {"History of present illness": "Seen today for a cough.",
                                         "Assessment": "Stable overall today."}
    _, problems = parse_sections("Preamble.\n[[History of present illness]]\nSeen for a cough today.", expected)
    assert any("nothing before" in p for p in problems) and any("[[Assessment]]" in p for p in problems)
    _, problems = parse_sections(ok + "\n[[Plan]]\nFollow up in clinic soon.", expected)
    assert any("[[Plan]]" in p for p in problems)
    _, problems = parse_sections("[[History of present illness]]\n\n[[Assessment]]\nStable overall today.", expected)
    assert any("is empty" in p for p in problems)
    assert parse_sections("No headers at all.", expected)[1]


def test_section_checks_value_free_vitals_pre_diagnosis_and_undocumented():
    pmh = Section("Past medical history", "narrative", words=40, value_free=True)
    hpi = Section("History of present illness", "narrative", words=100)
    note = NoteSpec(index=0, day=-200, note_type="primary_care", sections=[hpi, pmh],
                    encounter={"pre_diagnosis": True})
    cancer = cancer_patterns("dlbcl")

    def qc(sections, **kwargs):
        return check_note(note, sections, [], {}, cancer=cancer, **kwargs)

    clean = {"History of present illness": "Cough for two weeks.", "Past medical history": "Hypertension."}
    assert qc(clean).passed
    assert qc({**clean, "Past medical history": "Hypertension. Hgb 11.2 last year."}).value_free == [
        "Past medical history"]
    assert qc({**clean, "History of present illness": "Cough. BP 142/88 today."}).unlisted == ["vital_signs"]
    assert qc({**clean, "History of present illness": "Cough; concern for lymphoma."}).pre_diagnosis
    assert qc({**clean, "History of present illness": "Cough. Former smoker."},
              undocumented=["pack_years"]).undocumented == ["pack_years"]
    phone = NoteSpec(index=1, day=-20, note_type="telephone",
                     sections=[Section("Telephone encounter", "narrative", words=60)])
    assert check_note(phone, {"Telephone encounter": "Reports temp 38.4 at home."}, [], {}).passed


def test_rendered_notes_assemble_sections_and_copy_text_verbatim(worlds):
    world = worlds["longitudinal"]
    index = next(i for i, r in enumerate(world.patients) if any(n.note_type == "admission" for n in r.notes))
    plan = build_plan(world, index, "p", np.random.default_rng(index))
    rendered = render_patient(plan, FakeChatClient(echo_note), "dlbcl", 5)
    assert rendered.kept and len(rendered.words) == len(plan.notes)

    def split(note, text):
        headers = [(s.name, format_header(s.name, plan.header_style)) for s in note.sections]
        rest = text.split("\n", 1)[1]
        out = {}
        for k, (name, header) in enumerate(headers):
            assert rest.startswith(header + "\n"), (note.note_type, name)
            rest = rest[len(header) + 1:]
            if k + 1 < len(headers):
                body, rest = rest.split("\n\n" + headers[k + 1][1] + "\n", 1)
                rest = headers[k + 1][1] + "\n" + rest
            else:
                body, rest = rest, ""
            out[name] = body
        return out

    parts = [split(note, text) for note, text in zip(plan.notes, rendered.texts)]
    copies = 0
    for note, sections in zip(plan.notes, parts):
        assert rendered.texts[note.index].startswith(note.header + "\n")
        for section in note.sections:
            if section.source == "imported":
                assert sections[section.name] == section.text.strip()
            elif section.source == "copied":
                copies += 1
                assert sections[section.name] == parts[section.copy_from][section.copy_section or section.name]
    assert copies > 0


def test_requests_share_a_prefix_across_a_patients_notes(worlds):
    world = worlds["longitudinal"]
    plan = build_plan(world, 0, "p0", np.random.default_rng(0))
    clinical = [n for n in plan.notes if n.note_type not in ("pathology", "imaging", "interval_imaging")]
    checked = 0
    for a, b in zip(clinical, clinical[1:]):
        if a.index == 0:  # the first note's timeline is the "- none" placeholder
            continue
        if b.index > TIMELINE_LIMIT:
            break
        prefix = "\n".join(prefix_lines(plan, a))
        assert note_messages(plan, b)[1]["content"].startswith(prefix)
        checked += 1
    assert checked > 5


def test_social_work_follows_ses_barriers_and_contact_columns_count_notes(worlds):
    world = worlds["longitudinal"]
    table = world.table
    social = np.array([sum(n.note_type == "social_work" for n in r.notes) for r in world.patients])
    ses = table["ses_barrier_score"].to_numpy()
    assert social[ses >= 2].mean() > social[ses == 0].mean()
    for i, record in enumerate(world.patients[:50]):
        phone = sum(n.note_type in ("telephone", "portal") and n.day >= -180 for n in record.notes)
        assert table["phone_contact_count_180"].iat[i] == phone
        derived = notes_only_table(table.iloc[[i]], [record])
        assert derived["phone_contact_count_180"].iat[0] == phone
        assert not set(MODALITY_SUMMARIES) - {"note_count_180", "note_burst_14d"} & set(derived.columns)


def _hodgkin_b_symptoms():
    from heldout_bench.scaffold import feature_fact

    spec = next(f for f in CONTEXTS["hodgkin"].features if f.name == "b_symptoms")
    return feature_fact(spec, 1)


def test_disease_findings_never_reach_notes_written_before_the_diagnosis():
    fact = _hodgkin_b_symptoms()
    pathology = NoteSpec(index=1, day=-60, note_type="pathology", facts=[fact])
    early = NoteSpec(index=0, day=-120, note_type="primary_care", encounter={"pre_diagnosis": True})
    ed = NoteSpec(index=2, day=-30, note_type="ed")
    progress = NoteSpec(index=3, day=-20, note_type="progress")
    plan = NotePlan("p", "hodgkin", "y", [early, pathology, ed, progress])
    checks = contradiction_checks(plan)
    assert checks["b_symptoms"]["scope"] == "post_diagnosis"

    def qc(note, text):
        return check_note(note, {"History of present illness": text}, [], checks)

    # A primary care note before the diagnosis may deny fevers; its repair request never names the finding.
    denial = "Denies fevers, night sweats, or B symptoms."
    result = qc(early, denial)
    assert result.passed and not any("B symptoms" in p for p in problems_for(plan, 0, result))
    # After the diagnosis, a non-oncology note's review of systems may deny today's fevers or sweats (episodic
    # terms) but not the finding itself; oncology clinic notes are checked for every term.
    assert qc(ed, "Denies fevers or night sweats today.").passed
    assert qc(ed, "No B symptoms.").contradicted == ["b_symptoms"]
    assert qc(progress, "Denies fevers.").contradicted == ["b_symptoms"]


def test_social_work_narrative_is_checked_against_ses_facts_it_imports():
    from heldout_bench.world import SES_BINARY

    item = next(i for i in SES_BINARY if i.name == "transport_barrier")
    fact = binary_facts(item, True, "ses")
    fact.placement = "imported"
    social = NoteSpec(index=0, day=-30, note_type="social_work", facts=[fact])
    plan = NotePlan("p", "x", "y", [social])
    result = check_note(social, {"Assessment": "No transportation barriers; drives himself."}, [],
                        contradiction_checks(plan))
    assert result.contradicted == ["transport_barrier"]


def test_forbidden_patterns_spare_supportive_care_and_catch_oncologic_plans():
    patterns = forbidden_patterns("dlbcl")
    for text in ("Good response to IV fluids.", "Plan to start antibiotics.", "Will receive IV antibiotics.",
                 "Continue bowel regimen.", "Plan to start physical therapy.", "Will receive treatment for pneumonia."):
        assert not find_forbidden(text, patterns), text
    for text in ("Plan to start chemotherapy.", "Partial response on imaging.", "Will receive treatment for her "
                 "lymphoma.", "Starting cycle 2 next week.", "Plan to begin systemic therapy.", "Overall survival"):
        assert find_forbidden(text, patterns), text


def test_stays_and_contacts_avoid_acute_days_and_diagnostic_anchors(worlds):
    contacts = ("telephone", "portal", "interval_imaging")
    seen_stays = 0
    for rec in worlds["longitudinal"].patients:
        notes = sorted(rec.notes, key=lambda n: n.day)
        acute = {n.day for n in notes if n.note_type in ("ed", "admission", "inpatient_progress", "discharge")}
        anchors = {rec.diagnosis_day, rec.first_oncology, rec.final_visit,
                   *(n.day for n in notes if n.note_type in ("pathology", "imaging"))}
        for admit in (n.day for n in notes if n.note_type == "admission"):
            discharge = min(n.day for n in notes if n.note_type == "discharge" and n.day > admit)
            assert not any(admit <= a <= discharge for a in anchors)
            seen_stays += 1
        sw_followups = [n for n in notes if n.note_type == "social_work" and n.reason != "psychosocial assessment"]
        assert not any(n.day in acute for n in notes if n.note_type in contacts)
        assert not any(n.day in acute for n in sw_followups)
    assert seen_stays > 20


def test_weight_loss_path_matches_the_simulated_weights():
    context = CONTEXTS["dlbcl"]
    table = sample_traits(context, 200, np.random.default_rng(4)).table
    weight = _latent_paths(table, context, np.random.default_rng(5))["weight"]
    for day in (-185, -181, -180, -150, -90, -30, -9, 0):
        k = int(np.searchsorted(DAYS, day))
        loss = 100.0 * (1.0 - weight[:, k] / weight[:, k - 180])
        expected = [weight_loss_pct_on(pct, day) for pct in table["weight_loss_pct"]]
        assert np.allclose(loss, expected, atol=0.05 + 1e-9), day
    for pct in table["weight_loss_pct"]:
        onset = weight_loss_onset_day(pct)
        assert (onset is not None) == (pct > 5.0) and weight_loss_pct_on(pct, 0) == pct
        if onset is not None:
            assert weight_loss_pct_on(pct, onset) > 5.0 >= weight_loss_pct_on(pct, onset - 1)


@pytest.mark.parametrize("generator", ["notes_only", "longitudinal"])
def test_weight_loss_is_stated_as_it_stands_on_each_notes_day(worlds, generator):
    """A note dated before the six-month loss passes 5% does not state the loss and is never required to."""

    world = worlds[generator]
    table = world.table
    found = 0
    for i, record in enumerate(world.patients):
        pct = record.weight_loss_pct
        onset = weight_loss_onset_day(pct)
        assert table["weight_loss_pct"].iat[i] == weight_loss_pct_on(pct, record.final_visit)
        assert bool(table["weight_loss"].iat[i]) == (weight_loss_pct_on(pct, record.final_visit) > 5.0)
        if i >= 120:
            continue
        plan = build_plan(world, i, f"p{i}", np.random.default_rng(i))
        assert plan.weight_loss_since == onset
        for note in plan.notes:
            for fact in note.facts:
                if fact.variable == "weight_loss":
                    assert (fact.kind == "causal") == (weight_loss_pct_on(pct, note.day) > 5.0)
                elif fact.variable == "weight_loss_pct":
                    assert fact.check["value"] == weight_loss_pct_on(pct, note.day)
                    assert note.day == record.final_visit
        final = [n.day for n in plan.notes if any(f.fact_id == "weight:weight_loss" for f in n.facts)]
        assert final == ([record.final_visit] if weight_loss_pct_on(pct, record.final_visit) > 5.0 else [])
        if onset is None:
            continue
        before = [n for n in plan.notes if n.day < onset]
        after = [n for n in plan.notes if n.day >= onset and n.note_type == "ed"
                 and "weight_loss" not in {f.variable for f in n.facts}]
        if not before or not after:
            continue
        found += 1
        # No earlier note states the loss (an intake before it states its absence) ...
        assert not any(f.variable in ("weight_loss", "weight_loss_pct") and f.kind == "causal"
                       for n in before for f in n.facts)
        checks = contradiction_checks(plan)
        assert checks["weight_loss"]["scope"] == "since_day" and checks["weight_loss"]["since_day"] == onset
        # ... and none is held to it: a denial there passes and draws no repair naming it; a later note may not
        # deny it, and its repair names the finding.
        for note in before:
            texts = {s.name: "Denies weight loss." for s in note.narrative_sections()}
            result = check_note(note, texts, [], checks)
            assert "weight_loss" not in result.contradicted
            assert not any("weight loss" in p for p in problems_for(plan, note.index, result))
        late = after[0]
        result = check_note(late, {s.name: "Denies weight loss." for s in late.narrative_sections()}, [], checks)
        assert result.contradicted == ["weight_loss"]
        assert any("has this finding: unintentional weight loss" in p
                   for p in problems_for(plan, late.index, result))
    assert found > 0

def test_observed_weight_loss_stops_at_final_visit(worlds):
    from copy import deepcopy

    from heldout_bench.modalities import notes_only_table, observed_features
    from heldout_bench.world import add_derived

    world = worlds["longitudinal"]
    rec = deepcopy(next(p for p in world.patients if p.final_visit <= -4))
    rec.weight_loss_pct = 5.1
    table = world.table.iloc[:1].copy()
    table["weight_loss"] = True
    table["weight_loss_pct"] = 5.1
    obs = observed_features(table, [rec])
    table[obs.columns] = obs
    add_derived(table)
    notes = notes_only_table(table, [rec])
    assert not table["weight_loss"].iat[0]
    for key in ("weight_loss_pct", "weight_loss", "frailty_count", "frailty_index"):
        assert table[key].iat[0] == notes[key].iat[0]


def test_render_accounting_counts_dropped_reasoning_replies():
    from heldout_bench.render import PatientQC, RenderedPatient, _account
    from heldout_bench.transport import Completion

    result = RenderedPatient("p", None, PatientQC([], True))
    for dropped in (False, True, True):
        _account(result, Completion("Note.", "stop", 3, 2, False, dropped))
    fake = FakeChatClient(lambda messages, seed: "Note.")
    _account(result, fake.complete([{"role": "user", "content": "u"}], seed=1, temperature=0.7, top_p=0.95,
                                   max_tokens=50))
    assert (result.requests, result.reasoning_dropped) == (4, 2)
