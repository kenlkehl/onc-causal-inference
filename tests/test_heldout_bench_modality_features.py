"""heldout_bench note cadence, identified-ITE simulation, and insurance tier.

* The note-cadence features (``note_count_180``, ``note_burst_14d``) and
  ``cross_modal_burst_7d`` stored in a corpus's covariate table equal the values
  recomputed from the exported patient rows, which include the pathology and
  imaging reports; QC keeps or drops whole patients, never single notes.
* The identified-ITE projection simulates notes-only patients with the same
  sampler as the corpus (dated visits and reports).
* ``insurance_tier`` depends on access and age, and QC flags a note that names
  another tier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from heldout_bench import registry
from heldout_bench.contexts import CONTEXTS
from heldout_bench.export import (
    ExportError,
    arm_paths,
    derive_partial_modality_corpora,
    generate_corpus,
    note_events,
)
from heldout_bench.mechanisms import build_draw
from heldout_bench.modalities import sample_notes_only
from heldout_bench.qc import check_note as qc_check_note
from heldout_bench.qc import contradiction_checks
from heldout_bench.render import problems_for, render_patient
from heldout_bench.scaffold import (
    NotePlan,
    NoteSpec,
    binary_facts,
    build_plan,
    insurance_fact,
)
from heldout_bench.transport import FakeChatClient, echo_note
from heldout_bench.world import INSURANCE_LEVELS, SES_BINARY, sample_traits

WRITER = {"model": "fake-echo", "served": ["fake-echo"], "family": "fake"}

def check_note(note, text, *args, **kwargs):
    """QC of one narrative section holding ``text``."""

    return qc_check_note(note, {"Note": text}, *args, **kwargs)



def _max_window(days: list[int], window: int) -> int:
    """Largest number of events whose days lie within ``window`` days of each other."""

    days = sorted(days)
    return max((sum(1 for e in days if d <= e <= d + window) for d in days), default=0)


def _days(events) -> list[int]:
    return [int(e["day_from_index"]) for e in events]


@pytest.fixture
def report_arm(monkeypatch):
    arms = dict(registry.ARMS)
    # hnscc writes both a pathology and an imaging report for every patient.
    arms["pilot"] = registry.ArmConfig("pilot", ("hnscc",), 1, 40, query_size=10, pool_size=24,
                                       context_sizes=(12, 24))
    monkeypatch.setattr(registry, "ARMS", arms)
    return arms


def test_note_cadence_features_match_the_exported_notes(report_arm, tmp_path):
    paths = arm_paths("pilot", tmp_path / "inputs")
    entropy = registry.entropy_for("pilot")
    index, context, corpus = registry.ARMS["pilot"].corpora()[0]
    client = FakeChatClient(echo_note, model="fake-echo", cache_dir=paths.request_cache)
    for generator in registry.RENDERED_GENERATORS:
        generate_corpus("pilot", generator, index, context, corpus, entropy=entropy, client=client,
                        writer=WRITER, paths=paths, n_simulated=2000)
    derive_partial_modality_corpora("pilot", index, context, corpus, entropy=entropy, paths=paths,
                                  n_simulated=2000)

    for generator in ("notes_only", "longitudinal", "longitudinal_no_pros"):
        rows = {r["patient_id"]: r for r in
                pq.read_table(paths.corpus_input(generator, corpus) / "patients.parquet").to_pylist()}
        world = pd.read_parquet(paths.corpus_oracle(generator, corpus) / "world.parquet").set_index("patient_id")
        assert set(rows) == set(world.index)
        for pid, row in rows.items():
            notes = row["notes"]
            note_days = _days(notes)
            headers = [n["text"].splitlines()[0] for n in notes]
            # The pathology and imaging reports (and any interval imaging) are delivered and counted.
            assert sum("Pathology report" in h for h in headers) == 1, pid
            assert sum("Imaging report" in h for h in headers) >= 1, pid
            stored = world.loc[pid]
            assert stored["note_count_180"] == sum(d >= -180 for d in note_days), (generator, pid)
            assert stored["note_burst_14d"] == _max_window(note_days, 14), (generator, pid)
            # The contact columns count the delivered telephone, portal, nursing, and social work notes.
            def count(*titles, since=-180):
                return sum(d >= since and any(t in h for t in titles) for d, h in zip(note_days, headers))
            assert stored["phone_contact_count_180"] == count("Telephone encounter", "Patient portal message")
            assert stored["portal_message_count_180"] == count("Patient portal message")
            assert stored["nursing_contact_count_180"] == count("Oncology nursing")
            assert stored["social_work_note_count_180"] == count("Oncology social work")
            if generator != "notes_only":
                xm = [*set(_days(row["labs"])), *set(_days(row["vitals"])), *set(_days(row["encounters"])),
                      *set(note_days)]
                assert stored["cross_modal_burst_7d"] == _max_window(xm, 7), (generator, pid)


def test_qc_keeps_or_drops_whole_patients():
    world = sample_notes_only(CONTEXTS["hnscc"], 3, np.random.default_rng(5))
    plan = build_plan(world, 0, "p0", np.random.default_rng(0))
    assert sorted(n.day for n in plan.notes) == world.patients[0].delivered_note_days()
    kept = render_patient(plan, FakeChatClient(echo_note), "hnscc", 1)
    assert kept.kept and len(kept.texts) == len(plan.notes)
    assert _days(note_events(plan, kept.texts)) == [n.day for n in plan.notes]

    # A writer that fails every request after the first note: the second note never passes, so the
    # whole patient is dropped rather than exported without it.
    calls = []

    def fail_after_first_note(messages, seed):
        calls.append(seed)
        return echo_note(messages, seed) if len(calls) == 1 else "Unremarkable."

    dropped = render_patient(plan, FakeChatClient(fail_after_first_note), "hnscc", 1)
    first_checked = next(n.index for n in plan.notes[1:] if any(f.check is not None for f in n.facts))
    assert not dropped.kept and dropped.texts is None and dropped.failed_note == first_checked
    with pytest.raises(ExportError, match="rendered notes"):
        note_events(plan, kept.texts[:-1])


def test_projection_simulates_notes_only_patients_like_the_corpus(monkeypatch):
    from heldout_bench import projection

    context = CONTEXTS["dlbcl"]
    corpus = sample_notes_only(context, 400, np.random.default_rng(1))
    draw = build_draw(corpus.table, context, dgp="d00", mechanism="V", regime="benefit", cell="secondary_latent",
                      generator="notes_only", rng=np.random.default_rng(2))
    simulate = projection.default_simulator(draw, "notes_only")
    simulated = simulate(300, np.random.default_rng(7))
    rng = np.random.default_rng(7)
    doc_rng = np.random.default_rng(rng.integers(2**63))
    expected = sample_notes_only(context, 300, rng, documentation_rng=doc_rng).table
    pd.testing.assert_frame_equal(simulated, expected)
    assert simulated["note_count_180"].notna().all() and simulated["note_burst_14d"].notna().all()
    # Every dlbcl patient has a pathology and an imaging report beyond the (at most 7) clinic notes.
    assert simulated["note_count_180"].min() >= 3

    calls = []
    real = projection.sample_notes_only

    def spy(ctx, n, rng, **kwargs):
        calls.append((n, kwargs))
        return real(ctx, n, rng, **kwargs)

    monkeypatch.setattr(projection, "sample_notes_only", spy)
    monkeypatch.setattr(projection, "NOTES_ONLY_CHUNK", 400)
    out = projection.identified_ite(draw, corpus.table, np.random.default_rng(0), generator="notes_only",
                                    n_simulated=1000)
    assert [n for n, _ in calls] == [400, 400, 200] and out.shape == (len(corpus.table),)
    stream = calls[0][1]["documentation_rng"]
    assert isinstance(stream, np.random.Generator)
    assert all(kwargs["documentation_rng"] is stream for _, kwargs in calls)


def test_insurance_tier_depends_on_access_and_age():
    table = sample_traits(CONTEXTS["sarcoma"], 40_000, np.random.default_rng(3)).table
    tier, age, access = table["insurance_tier"], table["age"], table["latent_access"]
    assert set(tier) == set(INSURANCE_LEVELS)
    old, young = age >= 70, age <= 50
    low, high = access < -0.5, access > 0.5
    # Medicare follows age; Medicaid/uninsured follows low access and, slightly, younger age.
    assert (tier[old] == "medicare").mean() > (tier[young] == "medicare").mean() + 0.4
    assert (tier[low] == "medicaid_uninsured").mean() > (tier[high] == "medicaid_uninsured").mean() + 0.2
    assert (tier[young] == "medicaid_uninsured").mean() > (tier[old] == "medicaid_uninsured").mean()
    # Medicaid/uninsured prevalence (part of the SES barrier count) stays near a quarter in young and
    # old contexts alike.
    for key in ("hodgkin", "aml_older"):
        other = sample_traits(CONTEXTS[key], 20_000, np.random.default_rng(4)).table
        assert 0.17 < (other["insurance_tier"] == "medicaid_uninsured").mean() < 0.32, key
    assert (table["ses_barrier_score"] >= (tier == "medicaid_uninsured")).all()


def test_qc_flags_notes_that_name_another_insurance_tier():
    fd = {s.name: s for s in SES_BINARY}["financial_distress"]
    first = NoteSpec(index=0, day=-30, note_type="nursing",
                     facts=[insurance_fact("medicare"), binary_facts(fd, False, "ses")])
    second = NoteSpec(index=1, day=-5, note_type="progress")
    plan = NotePlan("p0", "hnscc", "first line", [first, second])
    opposite = contradiction_checks(plan)
    assert set(opposite) == {"insurance_tier"}
    assert check_note(first, "Covered by Medicare insurance. No financial distress.", [], opposite).passed
    for text in ("Has commercial insurance through his employer.", "Insurance: Medicaid.",
                 "Patient is uninsured.", "Privately insured."):
        qc = check_note(second, text, [], opposite)
        assert qc.contradicted == ["insurance_tier"], text
        assert any("Medicare" in p for p in problems_for(plan, 1, qc))
    for text in ("Medicare covers the visit.", "Lungs clear. Follow up in two weeks."):
        assert check_note(second, text, [], opposite).passed, text

    uninsured = NotePlan("p1", "hnscc", "first line",
                         [NoteSpec(index=0, day=-30, note_type="consult", facts=[insurance_fact("medicaid_uninsured")]),
                          NoteSpec(index=1, day=-5, note_type="progress")])
    opposite = contradiction_checks(uninsured)
    assert check_note(uninsured.notes[1], "Now on Medicare.", [], opposite).contradicted == ["insurance_tier"]
    assert check_note(uninsured.notes[1], "Self-pay; Medicaid application pending.", [], opposite).passed

    # The echo writer still passes QC with the insurance contradiction check on every context.
    for key, context in CONTEXTS.items():
        world = sample_notes_only(context, 4, np.random.default_rng(9))
        for i in range(4):
            assert render_patient(build_plan(world, i, f"p{i}", np.random.default_rng(i)),
                                  FakeChatClient(echo_note), key, i).kept, key
