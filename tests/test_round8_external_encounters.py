"""Synthetic Parquet fixtures only. Never open a cohort manifest or run scoring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory, PatientNote
from scripts.swarm import eval_external_oci_cohorts as ext


def _split_file(
    tmp_path: Path, source: ext.SourceKind = "llm_eval", **columns: Any
) -> ext.ExternalCohortSpec:
    # The seed yields context [2, 0] and query [1, 3] across two row groups.
    # Deliberately invalid labels on the query rows must be irrelevant.
    path = tmp_path / "toy.parquet"
    data = {
        "notes": [[], [], [], []],
        "labs": [[], [], [], []],
        "vitals": [[], [], [], []],
        "pros": [[], [], [], []],
        "treatment_indicator": [1.0, 0.125, 0.0, None],
        "outcome_indicator": [0.0, 2.25, 1.0, np.nan],
        "clinical_text": ["", "toy", "", "example"],
        "llm_extracted_measure": [1.0, 0.5, 0.0, 0.25],
        "true_unused": [1, 2, 3, 4],
        **columns,
    }
    pq.write_table(pa.table(data), path, row_group_size=2)
    return ext.ExternalCohortSpec(
        "toy",
        source,
        "toy",
        "binary",
        "multimodal" if source == "example_multimodal" else "longitudinal_text_only",
        2,
        2,
        path,
        "",
        {"split_seed": 0},
    )


@pytest.mark.parametrize("source", ["llm_eval", "llm_complex", "example_multimodal"])
def test_encounters_and_context_only_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    visits = [
        {
            "day_from_index": 0,
            "setting": "clinic",
            "icd10cm": ["A00.1", "A00.1"],
            "cpt": [],
        },
        {"day_from_index": -7, "available_day_from_index": -3, "cpt": ["00123"]},
        {"day_from_index": -7, "icd10cm": [], "cpt": None},
    ]
    spec = _split_file(
        tmp_path, source, encounters=[None, [], visits, [{"day_from_index": -1}]]
    )

    seen = []
    read_schema, read_table = pq.read_schema, pq.read_table
    dataset = ext.ds.dataset(spec.path, format="parquet")

    def schema(path):
        seen.append("schema")
        return read_schema(path)

    def read(path, *, columns):
        seen.append("baseline")
        assert "encounters" in columns
        assert not {
            "true_unused",
            "treatment_indicator",
            "outcome_indicator",
        }.intersection(columns)
        return read_table(path, columns=columns)

    def take(indices, *, columns):
        seen.append("labels")
        assert list(indices) == [2, 0]
        assert columns == ["treatment_indicator", "outcome_indicator"]
        return dataset.take(indices, columns=columns)

    monkeypatch.setattr(pq, "read_schema", schema)
    monkeypatch.setattr(pq, "read_table", read)
    monkeypatch.setattr(
        ext, "ds", SimpleNamespace(dataset=lambda *a, **k: SimpleNamespace(take=take))
    )
    study = ext.load_factual_study(spec)
    assert seen == ["schema", "baseline", "labels"]
    assert study.A_ctx.tolist() == [0, 1]
    assert study.Y_ctx.tolist() == [1, 0]
    assert study.histories_ctx[0].encounters == (
        PatientEncounter(0, "clinic", ("A00.1", "A00.1"), ()),
        PatientEncounter(-7, cpt=("00123",), available_day=-3),
        PatientEncounter(-7, icd10cm=()),
    )
    assert study.histories_ctx[1].encounters is None
    assert study.histories_q[0].encounters == ()
    assert study.histories_q[1].encounters == (PatientEncounter(-1),)


def test_query_encounters_do_not_fill_context(tmp_path: Path) -> None:
    visits = [{"day_from_index": -1, "cpt": ["00042"]}]
    spec = _split_file(tmp_path, encounters=[None, visits, None, []])
    study = ext.load_factual_study(spec)
    assert all(h.encounters is None for h in study.histories_ctx)
    assert study.histories_q[0].encounters == (PatientEncounter(-1, cpt=("00042",)),)
    assert study.histories_q[1].encounters == ()


def test_absent_and_all_null_feeds_keep_legacy_inputs(tmp_path: Path) -> None:
    events = {
        "notes": [{"day_from_index": -1, "note_type": "followup", "text": "example"}],
        "labs": [
            {
                "day_from_index": -4,
                "panel": "toy",
                "results": [{"component": "Na", "unit": "u", "value": 4.2}],
            }
        ],
        "vitals": [{"day_from_index": -2, "pulse_bpm": 75}],
        "pros": [
            {
                "day_from_index": -3,
                "recall_days": 7,
                "instrument": "toy",
                "responses": [{"symptom": "S", "attribute": "Frequency", "score": 2}],
            }
        ],
    }
    history = {name: [items] * 4 for name, items in events.items()}
    legacy = ext.load_factual_study(_split_file(tmp_path, **history))
    absent = ext.load_factual_study(
        _split_file(tmp_path, **history, encounters=[None] * 4)
    )
    empty = ext.load_factual_study(
        _split_file(tmp_path, **history, encounters=[[]] * 4)
    )
    assert legacy.histories_ctx[0] == PatientHistory(
        notes=(PatientNote(-1, "followup", "example"),),
        labs={"na": ((-4, 4.2),)},
        vitals={"pulse_bpm": ((-2, 75),)},
        pros={"s_frequency": ((-3, 2),)},
    )
    assert not absent.has_encounter_feed and empty.has_encounter_feed
    assert absent.input_digest() == legacy.input_digest() != empty.input_digest()


@pytest.mark.parametrize("ids", [["001", "002", "003"], [1, 2, 3]])
def test_episode_filters_labels_and_restores_id_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ids: list
) -> None:
    a, b, q = ids
    episode = {"n_ctx": 2, "context_ids": [a, b]}
    manifest = {"query_ids": [q], "draws": [{"dgp": "toy", "cohorts": [episode]}]}
    (tmp_path / "episodes.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "labels").mkdir()
    path = tmp_path / "labels" / "toy.parquet"
    patients = pa.table(
        {
            "patient_id": [q, b, a],
            "encounters": [[], None, [{"day_from_index": -1, "cpt": ["00007"]}]],
            "oracle_ignored": [42, 73, 0],
        }
    )
    pq.write_table(patients, tmp_path / "patients.parquet")
    labels = pa.table(
        {"patient_id": [b, q, a], "treatment": [0.0, 1.5, 1.0], "outcome": [1, 9, 0]}
    )
    pq.write_table(labels, path)
    spec = ext.ExternalCohortSpec(
        "toy",
        "heldout_val",
        "toy",
        "binary",
        "longitudinal_text_only",
        2,
        1,
        tmp_path,
        "",
        {"dgp": "toy"},
    )
    read_table = pq.read_table

    def read(file, *, columns, filters):
        assert "oracle_ignored" not in columns
        if file == path:
            assert filters == [("patient_id", "in", [a, b])]
        return read_table(file, columns=columns, filters=filters)

    monkeypatch.setattr(pq, "read_table", read)
    study = ext.load_factual_study(spec)
    assert study.A_ctx.tolist() == [1, 0] and study.Y_ctx.tolist() == [0, 1]
    assert study.histories_ctx[0].encounters == (PatientEncounter(-1, cpt=("00007",)),)
    assert (
        study.histories_ctx[1].encounters is None
        and study.histories_q[0].encounters == ()
    )
    pq.write_table(
        labels.set_column(1, "treatment", [pa.array([0.0, 1.5, 1.25])]), path
    )
    with pytest.raises(ValueError, match="A_ctx"):
        ext.load_factual_study(spec)
    pq.write_table(pa.concat_tables([labels, labels.slice(0, 1)]), path)
    with pytest.raises(ValueError, match="duplicate patient_id"):
        ext.load_factual_study(spec)


@pytest.mark.parametrize("source", ["llm_eval", "llm_complex", "example_multimodal"])
@pytest.mark.parametrize("bad", [1.25, 0.2, np.nan, 257.0])
def test_context_treatment_checked_before_cast(
    tmp_path: Path, source: str, bad: float
) -> None:
    spec = _split_file(tmp_path, source, treatment_indicator=[bad, None, 0.0, None])
    with pytest.raises(ValueError, match="A_ctx"):
        ext.load_factual_study(spec)


@pytest.mark.parametrize("feed", ["notes", "labs", "vitals", "pros", "encounters"])
@pytest.mark.parametrize(
    "event",
    [
        {"delta_years": None},  # no service day
        {"day_from_index": None},
        {"day_from_index": False},
        {"day_from_index": "-1"},
        {"day_from_index": np.nan},
        {"day_from_index": -np.inf},
        {"day_from_index": -(2**53 + 1)},
        {"day_from_index": 0.01},
        {"day_from_index": -2, "available_day_from_index": -3},
        {"day_from_index": -2, "available_day_from_index": False},
        {"day_from_index": -2, "available_day_from_index": np.nan},
        {"day_from_index": -2, "available_day_from_index": 0.01},
        {"day_from_index": -2, "delta_years": 0.0},
    ],
)
def test_invalid_timing_even_for_empty_query_events(
    tmp_path: Path, feed: str, event: dict
) -> None:
    spec = _split_file(tmp_path, **{feed: [[], [event], [], []]})
    with pytest.raises(ValueError, match="day_from_index|delta_years"):
        ext.load_factual_study(spec)


@pytest.mark.parametrize("gap", [-1.0, True, 1.0, np.nan, "0"])
def test_reject_stale_or_invalid_gap(tmp_path: Path, gap: Any) -> None:
    visits = [{"day_from_index": -10}, {"day_from_index": 0, "delta_years": gap}]
    spec = _split_file(tmp_path, encounters=[visits, [], [], []])
    with pytest.raises(ValueError, match="delta_years"):
        ext.load_factual_study(spec)


def test_gap_column_requires_chronology_even_when_partially_null(
    tmp_path: Path,
) -> None:
    visits = [
        {"day_from_index": -1},
        {"day_from_index": -2},
        {"day_from_index": 0, "delta_years": 2.0 / 365.25},
    ]
    spec = _split_file(tmp_path, encounters=[visits, [], [], []])
    with pytest.raises(ValueError, match="delta_years"):
        ext.load_factual_study(spec)


def test_valid_gap_references_previous_visible_visit(tmp_path: Path) -> None:
    visits = [
        {"day_from_index": -10, "delta_years": None},
        {"day_from_index": -1, "delta_years": 9.0 / 365.25},
        {"day_from_index": -1, "delta_years": 0.0, "available_day_from_index": 0},
    ]
    spec = _split_file(tmp_path, encounters=[visits, [], [], []])
    assert ext.load_factual_study(spec).histories_ctx[1].encounters == (
        PatientEncounter(-10),
        PatientEncounter(-1),
        PatientEncounter(-1, available_day=0),
    )


@pytest.mark.parametrize(
    "visits",
    [
        [None],
        [{"day_from_index": -1, "setting": " "}],
        [{"day_from_index": -1, "setting": False}],
        [{"day_from_index": -1, "icd10cm": "A00"}],
        [{"day_from_index": -1, "cpt": [123]}],
        [{"day_from_index": -1, "icd10cm": ["A00", None]}],
        [{"day_from_index": -1, "cpt": [" 123"]}],
    ],
)
def test_invalid_encounters_are_never_coerced(tmp_path: Path, visits: list) -> None:
    spec = _split_file(tmp_path, encounters=[visits, [], [], []])
    with pytest.raises(ValueError):
        ext.load_factual_study(spec)


@pytest.mark.parametrize(
    ("feed", "extra"),
    [
        ("encounters", {"oracle_risk": 2}),
        ("encounters", {"billing_day_from_index": 5}),
        ("encounters", {"cpt": [{"code": "123", "true_target": 1}]}),
        ("notes", {"text": {"latent_risk": 3}}),
        (
            "labs",
            {
                "results": [
                    {"component": "x", "value": 1.0, "available_day_from_index": 2}
                ]
            },
        ),
        ("vitals", {"pulse_bpm": {"value": 65, "day_from_index": 1}}),
        ("pros", {"responses": [{"symptom": "y", "score": 1, "true_response": 2}]}),
    ],
)
def test_nested_extras_fail_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, feed: str, extra: dict
) -> None:
    spec = _split_file(
        tmp_path, **{feed: [[{"day_from_index": -1, **extra}], [], [], []]}
    )
    monkeypatch.setattr(
        pq, "read_table", lambda *a, **k: pytest.fail("decoded unsafe input")
    )
    with pytest.raises((RuntimeError, ValueError)):
        ext.load_factual_study(spec)


@pytest.mark.parametrize(
    "suffix",
    [
        "true_effect",
        "oracle_label",
        "patient_id",
        "treatment_indicator",
        "outcome_indicator",
    ],
)
def test_extracted_columns_cannot_smuggle_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    spec = _split_file(
        tmp_path, "example_multimodal", **{f"llm_extracted_{suffix}": [0, 0, 1, 1]}
    )
    monkeypatch.setattr(
        pq, "read_table", lambda *a, **k: pytest.fail("decoded unsafe input")
    )
    with pytest.raises(RuntimeError, match="Blinding violation"):
        ext.load_factual_study(spec)


@pytest.mark.parametrize("mode", ["off", "presence", "bag", "sequence"])
def test_documented_v35_entry_point(mode):
    spec = (
        "oci.swarm_pipeline.unified_v3:UnifiedCausalPipelineV35"
        f"?encounter_mode={mode}&_name=v35_{mode}"
    )
    model = ext._load_estimator_from_spec(spec)
    assert model.encounter_mode == mode and model.name == f"v35_{mode}"
    assert not model._implicit_encounter_mode
