"""Tests for general LLM response normalization, JSON extraction, and event timeline parsing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from synthetic_data import generator as g
from synthetic_data import saved_dgp
from synthetic_data.config import SyntheticDataConfig
from synthetic_data.llm_client import (
    LLMClient,
    parse_json_response,
    strip_reasoning_blocks,
    unwrap_plain_text_document,
)

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "synthetic_data/example_synthetic_datasets/five_confounders_five_effect_modifiers_nsclc_with_structured/metadata.json"
)


def test_parse_event_timeline_handles_json_string_arrays_and_variants():
    # Exact Nemotron 3.5 failure format: JSON object with list of "<tag> text" strings
    nemotron_json = json.dumps(
        {
            "events": [
                "<demographics> The patient is a 70-year-old male named Robert Chen.",
                "<diagnosis> At age 67, diagnosed with IgG kappa multiple myeloma.",
                "<pathology_report> At age 67, bone marrow biopsy showed 43% plasma cells.",
                "<imaging_report> At age 67, PET-CT showed lytic lesions.",
                "<clinical_note> At age 70, relapse evaluation. Cancer present, progressing.",
            ]
        },
        indent=2,
    )
    events = g._parse_event_timeline(nemotron_json)
    assert [e["event_type"] for e in events] == [
        "demographics",
        "diagnosis",
        "pathology_report",
        "imaging_report",
        "clinical_note",
    ]
    assert "Robert Chen" in events[0]["event_text"]
    assert "progressing" in events[-1]["event_text"]

    # Top-level JSON list of tagged strings wrapped in <think> + code fence
    fenced_list = (
        "<think>Let me assemble the timeline with {braces} inside thinking.</think>\n"
        "```json\n"
        + json.dumps(["<Clinical_Note> Visit 1.</Clinical_Note>", "<ngs_report> KRAS G12D."])
        + "\n```"
    )
    events2 = g._parse_event_timeline(fenced_list)
    assert events2 == [
        {"event_type": "clinical_note", "event_text": "Visit 1."},
        {"event_type": "ngs_report", "event_text": "KRAS G12D."},
    ]

    # Single-key JSON dicts + classic event_type/event_text dicts
    dict_list = json.dumps(
        {
            "timeline": [
                {"<demographics>": "72yo female"},
                {"event_type": "IMAGING_REPORT", "summary": "CT chest stable."},
            ]
        }
    )
    events3 = g._parse_event_timeline(dict_list)
    assert events3 == [
        {"event_type": "demographics", "event_text": "72yo female"},
        {"event_type": "imaging_report", "event_text": "CT chest stable."},
    ]

    # Markdown bulleted & numbered tagged lines inside a text fence
    bulleted = (
        "```text\n"
        "- <demographics> 65yo patient.\n"
        "2. <clinical_note> Follow-up stable.\n"
        "* <imaging_report> CT negative for progression.</imaging_report>\n"
        "```"
    )
    events4 = g._parse_event_timeline(bulleted)
    assert [e["event_type"] for e in events4] == [
        "demographics",
        "clinical_note",
        "imaging_report",
    ]
    assert events4[-1]["event_text"] == "CT negative for progression."


def test_parse_json_response_handles_reasoning_fences_and_nested_objects():
    raw = (
        "<think>Considering {partial} options before answering.</think>\n"
        "Here is the structured output:\n"
        '{"outer": {"nested": [1, 2, 3]}, "ok": true}\n'
        "Hope this helps!"
    )
    parsed = parse_json_response(raw, expect_type=dict)
    assert parsed == {"outer": {"nested": [1, 2, 3]}, "ok": True}
    assert LLMClient._parse_json(raw) == parsed

    assert strip_reasoning_blocks("<think>secret</think>Actual answer") == "Actual answer"


def test_unwrap_plain_text_document_unwraps_wrappers_and_preserves_structured_dumps():
    # Markdown fence around prose -> unwrapped
    assert (
        unwrap_plain_text_document("```markdown\nChief Complaint: Follow-up visit.\n```")
        == "Chief Complaint: Follow-up visit."
    )
    # Single-document JSON wrapper -> unwrapped
    wrapped = json.dumps({"clinical_note": "Chief Complaint: Fatigue and back pain."})
    assert unwrap_plain_text_document(wrapped) == "Chief Complaint: Fatigue and back pain."

    # Multi-field structured JSON dump MUST remain wrapped so _clinical_document rejects it
    structured_dump = json.dumps({"age": 70, "stage": "III", "ecog": 2})
    assert unwrap_plain_text_document(structured_dump) == structured_dump
    with pytest.raises(ValueError, match="structured/code wrapper"):
        saved_dgp._clinical_document(unwrap_plain_text_document(structured_dump))


def test_saved_dgp_succeeds_without_retries_on_json_wrapped_timeline_and_notes(tmp_path, monkeypatch):
    class WrappedFakeClient:
        calls = 0

        def __init__(self, config):
            self.config = config

        def generate(self, **kwargs):
            WrappedFakeClient.calls += 1
            if kwargs["temperature"] == 0.7:
                return json.dumps(
                    {
                        "events": [
                            "<demographics> 68-year-old patient.",
                            "<clinical_note> Evaluation for vinorelbine.",
                            "<imaging_report> CT shows a right upper lobe mass.",
                        ]
                    }
                )
            return json.dumps(
                {"note": "Clinical Progress Note: Patient evaluated for vinorelbine; CT shows lung mass."}
            )

        def close(self):
            pass

    config = SyntheticDataConfig.from_dict(json.loads(SOURCE.read_text())["config"])
    config.dataset_size = 2
    config.output_dir = str(tmp_path / "wrapped_run")
    monkeypatch.setattr(saved_dgp, "LLMClient", WrappedFakeClient)
    monkeypatch.setattr(saved_dgp.time, "sleep", lambda _: None)

    df, _ = g.generate_synthetic_dataset(config, 2, False, str(SOURCE))
    assert len(df) == 2
    # 2 patients x (1 timeline + 2 narrative notes) = 6 calls (ZERO retries!)
    assert WrappedFakeClient.calls == 6
    assert all("Clinical Progress Note" in txt for txt in df["clinical_text"])
    assert all(not txt.lstrip().startswith("{") for txt in df["clinical_text"])
