import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oci.evaluation.documentation_shift import VIEWS, documentation_view
from oci.evaluation.heldout_data import CohortInputs, CohortSpec
from oci.longitudinal.rich_cache import _cohort_split
from synthetic_data.rich_records.cohorts import build_cohorts
from synthetic_data.rich_records.corpus import source_profile
from synthetic_data.rich_records.simulate import simulate_patient

ROOT = Path(__file__).resolve().parents[1]


def test_layout_and_extended_histories():
    sizes = json.loads((ROOT / "example_configs/stream_c_220k.json").read_text())
    cohorts = build_cohorts()
    assert set(sizes) == {c.id for c in cohorts}
    assert Counter(sizes.values()) == {500: 40, 1500: 20, 5000: 12, 10000: 6, 25000: 2}
    monitor = {c for c in sizes if _cohort_split(c, 0.1, None) == "monitor"}
    assert sum(sizes[c] for c in monitor) == 25000
    assert len({c.question["cancer"] for c in cohorts if sizes[c.id] >= 25000 and c.id not in monitor}) == 2
    profiles = [source_profile(20261211, "lung_q01", i) for i in range(1000)]
    assert {p[0] for p in profiles} == {365, 730, 1825}
    assert len({p[1] for p in profiles}) == 3
    sim = simulate_patient(cohorts[0], 0, 17, history_days=1825)
    assert sim.symptoms.shape[1] == len(sim.weights) == 1825
    assert -1825 <= min(v.day for v in sim.visits) < -365
    assert all(v.day < 0 for v in sim.visits)


def test_paired_view_rebuilds_clocks_and_text_without_changing_study():
    config = json.loads((ROOT / "benchmarks/documentation_shift_validation.json").read_text())
    assert tuple(m["kwargs"]["view"] for m in config["methods"]) == VIEWS
    assert len({m["kwargs"]["run_dir"] for m in config["methods"]}) == 1
    notes = [{"day_from_index": day, "text": f"ONCOLOGY PROGRESS NOTE\nECOG {score}\nVisit {day}"}
             for day, score in [(-160, 1), (-60, 2), (-5, 3)]]
    row = {"notes": notes, "clinical_text": "private original", "labs": [
        {"day_from_index": d, "delta_years": None} for d in (-140, -60, -10)]}
    patients = pd.DataFrame([{**row, "patient_id": pid} for pid in ("a", "b")])
    spec = CohortSpec("validation", "longitudinal", "demo", "a", 1, ("a",), ("b",))
    base = CohortInputs(spec, patients, np.array([1]), np.array([0]))
    assert documentation_view(base, "reference") is base
    for key in VIEWS[1:]:
        x = documentation_view(base, key)
        assert x.spec is spec and x.t_ctx is base.t_ctx and x.y_ctx is base.y_ctx
        assert x.patients.patient_id.tolist() == ["a", "b"]
        assert "private original" not in x.patients.iloc[0].clinical_text
    delayed = documentation_view(base, "delayed_export").patients.iloc[0]
    assert "Visit -5" not in delayed.clinical_text and len(delayed.notes) == 2
    packet = documentation_view(base, "referral_packet").patients.iloc[0]
    assert len(packet.labs) == 1 and packet.labs[0]["delta_years"] is None
    redacted = documentation_view(base, "incomplete_documentation").patients.iloc[0]
    assert "ECOG 3" not in redacted.clinical_text and "copied forward" not in redacted.clinical_text
    assert "ECOG 2" in redacted.notes[-1]["text"]
    assert redacted.labs[-1]["delta_years"] == pytest.approx(130 / 365.25)
    assert "ECOG 3" in base.patients.iloc[0].notes[-1]["text"]
    with pytest.raises(ValueError):
        documentation_view(base, "bad")


def test_packet_keeps_the_draw_and_redaction_keeps_the_paragraph():
    from oci.evaluation.documentation_shift import _incomplete, _clock
    labs = [{"day_from_index": -30, "panel": "CBC_DIFF"}]
    labs.extend({"day_from_index": -5, "panel": p} for p in ("CBC_DIFF", "CMP", "LDH"))
    spec = CohortSpec("validation", "longitudinal", "demo", "a", 1, ("a",), ("b",))
    frame = pd.DataFrame([{"patient_id": pid, "labs": labs} for pid in ("a", "b")])
    inputs = CohortInputs(spec, frame, np.array([1]), np.array([0]))
    packet = documentation_view(inputs, "referral_packet").patients.iloc[0]
    assert [e["panel"] for e in packet.labs] == ["CBC_DIFF", "CMP", "LDH"]
    assert [e["delta_years"] for e in packet.labs] == [None, 0.0, 0.0]
    for status in ("PS 1", "performance status: 2", "Karnofsky 80%", "ECOG is 1", "No falls"):
        note, = _incomplete([{"text": f"HPI: {status}. Pain improved. Financial concerns. Scan stable."}])
        assert note["text"] == "HPI: Pain improved. Scan stable."
    with pytest.raises(ValueError):
        _clock([{"day_from_index": 0}])


def test_shift_excludes_unprojected_scalar_inputs_and_role_hints():
    spec = CohortSpec("validation", "longitudinal", "demo", "a", 1, ("a",), ("b",))
    frame = pd.DataFrame({"patient_id": ["a", "b"], "ecog": [4, 3], "albumin": [3.1, 3.4]})
    inputs = CohortInputs(spec, frame, np.array([1]), np.array([0]),
                          tabular_cols=("ecog", "albumin"), role_hint_spec=object())
    assert documentation_view(inputs, "reference") is inputs
    for view in VIEWS[1:]:
        projected = documentation_view(inputs, view)
        assert not projected.tabular_cols and projected.role_hint_spec is None
        assert not set(inputs.tabular_cols).intersection(projected.patients)
    assert inputs.patients.ecog.tolist() == [4, 3]


def test_redaction_carries_only_last_prior_score_and_removes_empty_heading():
    from oci.evaluation.documentation_shift import _incomplete
    notes = [{"text": "HPI: ECOG 1. ECOG 2.\nAssessment: Transportation unavailable.\nScan stable."},
             {"text": "ONCOLOGY PROGRESS NOTE\nECOG 4\nPain better."}]
    first, second = _incomplete(notes)
    assert first["text"] == "Scan stable."
    assert second["text"].endswith("Pain better.\nECOG 2")


def test_documentation_shift_method_applies_view_in_features_with_metadata(monkeypatch):
    from oci.evaluation.documentation_shift import DocumentationShiftMethod
    from oci.evaluation.sealed_fm_methods import MultimodalTabularPFNMethod

    notes = [{"day_from_index": day, "text": f"ONCOLOGY PROGRESS NOTE\nECOG {score}\nVisit {day}"}
             for day, score in [(-160, 1), (-60, 2), (-5, 3)]]
    row = {"notes": notes, "clinical_text": "private original", "labs": [
        {"day_from_index": d, "delta_years": None} for d in (-140, -60, -10)]}
    patients = pd.DataFrame([{**row, "patient_id": pid} for pid in ("a", "b")])
    spec = CohortSpec("validation", "longitudinal", "demo", "a", 1, ("a",), ("b",))
    base = CohortInputs(spec, patients, np.array([1]), np.array([0]))

    seen = []

    def fake_parent_fwm(self, inputs):
        seen.append(inputs.patients.iloc[0].clinical_text)
        return ("ok", None, None, None, None, None, [], [])

    monkeypatch.setattr(MultimodalTabularPFNMethod, "features_with_metadata", fake_parent_fwm)
    method = DocumentationShiftMethod.__new__(DocumentationShiftMethod)
    method.view = "delayed_export"
    out = method.features_with_metadata(base)
    assert out[0] == "ok"
    assert method.features(base) == ("ok", None, None, None)
    assert len(seen) == 2
    assert "Visit -5" not in seen[0] and "Visit -60" in seen[0]
