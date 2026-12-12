"""The record realism contract's documented-column table matches each generator's copy."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTRACT = REPO / "docs" / "design_notes" / "record_realism_targets_2026-12-11.md"
ROW = re.compile(r"^\| `([a-z0-9_]+)` \| ([a-z]+) \| (yes|no) \| ")


def contract_columns() -> dict[str, tuple[str, bool]]:
    """Name -> (type, heavy-tailed) from the contract's "Documented columns" tables."""

    text = CONTRACT.read_text()
    section = text[text.index("## Documented columns"):text.index("## Measurement")]
    out: dict[str, tuple[str, bool]] = {}
    for line in section.splitlines():
        match = ROW.match(line)
        if match:
            name, type_, heavy = match.groups()
            assert name not in out, name
            out[name] = (type_, heavy == "yes")
    return out


def test_contract_lists_the_generic_columns():
    columns = contract_columns()
    assert len(columns) == 70
    assert columns["phone_contact_count_180"] == ("count", True)
    assert columns["insurance_tier"] == ("ordinal", False)


def test_heldout_bench_copy_matches_the_contract():
    from heldout_bench.program_schema import COMMON_COLUMNS

    assert {c.name: (c.type, c.heavy_tailed) for c in COMMON_COLUMNS} == contract_columns()


def test_rich_records_copy_matches_the_contract():
    from synthetic_data.rich_records.contract import DOCUMENTED_COLUMNS

    copy = {c.name: (c.type, c.heavy_tailed) for c in DOCUMENTED_COLUMNS}
    assert len(copy) == len(DOCUMENTED_COLUMNS)
    assert copy == contract_columns()
    assert [c.name for c in DOCUMENTED_COLUMNS] == list(contract_columns())


# ---------------------------------------------------------------- encounter emission rules (both generators)

ENCOUNTER_SETTINGS = {"outpatient", "emergency", "inpatient"}


def _check_encounter_rules(encounters, *, clinic_days, lab_days, ed_days, discharge_days, other_note_days):
    """The contract's "Encounter modality" rules on one record (days of each kind of event)."""

    assert {e["setting"] for e in encounters} <= ENCOUNTER_SETTINGS
    outpatient = [e["day_from_index"] for e in encounters if e["setting"] == "outpatient"]
    assert len(outpatient) == len(set(outpatient)), "more than one outpatient encounter on a day"
    assert set(outpatient) >= set(clinic_days)
    # An outpatient day is a clinic visit or a lab draw, never only a report, nursing, social-work, or phone day.
    assert set(outpatient) <= set(clinic_days) | set(lab_days)
    assert not (set(outpatient) - set(clinic_days) - set(lab_days)) & set(other_note_days)
    assert sorted(e["day_from_index"] for e in encounters if e["setting"] == "emergency") == sorted(ed_days)
    assert sorted(e["day_from_index"] for e in encounters if e["setting"] == "inpatient") == sorted(discharge_days)


def test_heldout_bench_follows_the_encounter_rules():
    import numpy as np

    from heldout_bench.contexts import CONTEXTS
    from heldout_bench.modalities import sample_longitudinal

    stays = 0
    for name in ("dlbcl", "mesothelioma"):
        world = sample_longitudinal(CONTEXTS[name], 150, np.random.default_rng(7))
        for rec in world.patients:
            notes = rec.notes
            clinic = [n.day for n in notes if n.note_type in ("primary_care", "consult", "progress")]
            lab_days = {e["day_from_index"] for e in rec.labs} | {e["day_from_index"] for e in rec.vitals}
            discharge = [n.day for n in notes if n.note_type == "discharge"]
            assert len(discharge) == sum(n.note_type == "admission" for n in notes)
            stays += len(discharge)
            _check_encounter_rules(
                rec.encounters, clinic_days=clinic, lab_days=lab_days - {n.day for n in notes if n.note_type in (
                    "ed", "admission", "inpatient_progress", "discharge")},
                ed_days=[n.day for n in notes if n.note_type == "ed"], discharge_days=discharge,
                other_note_days=[n.day for n in notes if n.note_type in (
                    "pathology", "imaging", "interval_imaging", "social_work", "telephone", "portal")])
    assert stays > 20


def test_rich_records_follows_the_encounter_rules():
    from synthetic_data.rich_records.cohorts import build_cohorts
    from synthetic_data.rich_records.simulate import simulate_patient

    stays = 0
    for spec in build_cohorts()[::8]:
        for i in range(25):
            sim = simulate_patient(spec, i, 20261211)
            kinds = {}
            for v in sim.visits:
                kinds.setdefault(v.kind, []).append(v.day)
            clinic = kinds.get("primary_care", []) + kinds.get("oncology_consult", []) + kinds.get(
                "oncology_progress", [])
            assert len(kinds.get("discharge", [])) == len(sim.stays)
            stays += len(sim.stays)
            _check_encounter_rules(
                sim.encounters, clinic_days=clinic, lab_days=kinds.get("lab_only", []),
                ed_days=kinds.get("emergency", []), discharge_days=[s.discharge for s in sim.stays],
                other_note_days=kinds.get("imaging", []) + kinds.get("pathology", []) + kinds.get(
                    "social_work", []) + kinds.get("phone", []) + kinds.get("nursing", []))
    assert stays > 20


def test_both_generators_share_the_drop_rule():
    from heldout_bench.export import MAX_DROP_FRACTION as heldout_max
    from synthetic_data.rich_records.contract import MAX_DROP_FRACTION as rich_max

    text = CONTRACT.read_text()
    assert heldout_max == rich_max == 0.10
    assert "at most 10% of" in text
