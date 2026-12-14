"""Independent source coverage, style, and agreement with benchmark features."""

import json
from itertools import product

import numpy as np
import pytest

from heldout_bench.contexts import CONTEXTS
from heldout_bench.documentation import Documentation, OMITTED, STYLES, apply_source
from heldout_bench.export import ExportError, _read_completed
from heldout_bench.modalities import (NoteEvent, PatientRecord, contact_features, latest_lab_days,
                                     notes_only_table, sample_longitudinal)
from heldout_bench.prompts import note_messages
from heldout_bench.scaffold import build_plan
from heldout_bench.world import DEFICITS, note_cadence


def test_profiles_cross_and_preserve_causal_facts():
    def sample(seed):
        return sample_longitudinal(CONTEXTS["hnscc"], 320, np.random.default_rng(17),
                                   documentation_rng=np.random.default_rng(seed))

    world = sample(19)
    assert world.patients == sample(19).patients
    other = sample(20)
    assert world.patients != other.patients
    for col in ("age", "male", "latent_burden", "ses_barrier_score", "ecog", "creatinine"):
        np.testing.assert_array_equal(world.table[col], other.table[col])
    profiles = [p.documentation for p in world.patients]
    assert {(v.history, v.style, v.feed) for v in profiles} == set(
        product(("recent", "year", "archive"), STYLES, OMITTED))
    notes = notes_only_table(world.table, world.patients)
    for i, p in enumerate(world.patients):
        doc = p.documentation
        assert min(p.delivered_note_days()) <= p.diagnosis_day
        assert set(latest_lab_days(p).values()) <= {n.day for n in p.notes if n.labs}
        assert not set(OMITTED[doc.feed]).intersection(n.note_type for n in p.notes)
        for n in p.notes:
            assert n.day < 0
            if n.day < -365:
                assert n.pre_diagnosis and n.note_type == "primary_care" and not (n.labs or n.vitals)
            if n.ref_day is not None:
                assert n.ref_day < n.day
                if n.detail == "imaging":
                    assert any(m.day == n.ref_day and m.note_type == "interval_imaging" for m in p.notes)
                else:
                    assert p.labs_on(n.ref_day)
        assert (min(p.delivered_note_days()) < -365) == (doc.history == "archive")
        for frame in [world.table, notes]:
            assert frame.note_count_180.iat[i] == note_cadence(p.delivered_note_days())[0]
            for col, value in contact_features(p).items():
                assert frame[col].iat[i] == value
        plan = build_plan(world, i, str(i), np.random.default_rng(i))
        consult = next(n for n in plan.notes if n.note_type == "consult")
        assert doc.convention.instruction in note_messages(plan, consult)[1]["content"]
        assert all("instruction" not in n.style for n in plan.notes if n.note_type == "portal")
        if doc.feed == "provider_only":
            assert {"insurance_tier", *(d.name for d in DEFICITS)} <= {f.variable for f in consult.facts}
        assert all(s.copy_from is None or s.copy_from < n.index for n in plan.notes for s in n.sections)


def test_history_boundary_keeps_whole_admission_and_omits_orphan_calls():
    events = [{"day_from_index": d} for d in (-200, -91, -90, -89, -30)]
    p = PatientRecord(diagnosis_day=-30, notes=[
        NoteEvent(-200, "primary_care"), NoteEvent(-91, "ed", admitted=True),
        NoteEvent(-91, "admission", hospital_day=1), NoteEvent(-90, "inpatient_progress", hospital_day=2),
        NoteEvent(-89, "discharge", hospital_day=3), NoteEvent(-30, "consult"),
        NoteEvent(-20, "telephone", reason="result", detail="labs", ref_day=-200)],
        labs=events.copy(), encounters=events.copy(), vitals=events.copy(), pros=events.copy())
    apply_source(p, Documentation("recent", 90, "integrated", "standard"), np.random.default_rng(1))
    assert p.delivered_note_days() == [-91, -91, -90, -89, -30]
    for stream in (p.labs, p.encounters, p.vitals, p.pros):
        assert stream == events[1:]


def test_refuse_to_resume_a_different_source_process(tmp_path):
    old = tmp_path / "corpus.json"
    old.write_text(json.dumps({"documentation_version": "old"}))
    with pytest.raises(ExportError, match="different documentation"):
        _read_completed(old)


def test_completed_corpus_checks_sampling_but_allows_worker_changes(tmp_path):
    from dataclasses import asdict, replace
    from heldout_bench.export import DOCUMENTATION_VERSION, arm_paths, generate_corpus
    from heldout_bench.render import RenderSettings

    paths = arm_paths("pilot", tmp_path)
    done = paths.corpus_input("longitudinal", "hnscc_01") / "corpus.json"
    done.parent.mkdir(parents=True)
    settings = RenderSettings(narrative_length_scale_type=(("consult", 3.0),))
    writer = {"model": "thinkingmachines/Inkling-2-Mini", "extra_body": {"reasoning_effort": "none"}}
    done.write_text(json.dumps({"documentation_version": DOCUMENTATION_VERSION,
                                "writer": writer, "render_settings": asdict(settings)}))

    def resume(current, **options):
        return generate_corpus("pilot", "longitudinal", 0, "hnscc", "hnscc_01", entropy=0,
                               client=None, writer={**writer, **options}, paths=paths, settings=current)

    assert resume(replace(settings, workers=2))["writer"] == writer
    for key, value in [("temperature", 0.8), ("top_p", 0.95), ("max_tokens", 123)]:
        with pytest.raises(ExportError, match=key):
            resume(replace(settings, **{key: value}))
    with pytest.raises(ExportError, match="different writer"):
        resume(settings, extra_body={"reasoning_effort": "low"})
