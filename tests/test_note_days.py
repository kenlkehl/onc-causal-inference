"""Note days for the note encoders and the note timeline and cadence columns: one rule, failing
closed on notes without a usable day and on notes after the index day."""

from __future__ import annotations

import math
import random
from datetime import datetime

import numpy as np
import pytest
import torch

from oci.longitudinal.note_numbers import (
    UNDATED_NOTE_DAY_POLICIES,
    compute_note_days,
    note_clauses_with_notes,
    note_relative_days,
)


def _legacy_compute_note_days(notes):
    """The function before the undated policy (30-day fill for undated notes), copied verbatim."""

    def parse(date_val):
        if not date_val:
            return None
        s = str(date_val).strip()[:10]
        try:
            return float(datetime.strptime(s, "%Y-%m-%d").toordinal())  # noqa: DTZ007 (verbatim copy)
        except Exception:  # noqa: BLE001 (verbatim copy)
            return None

    valid_notes = [n for n in (notes or ()) if (n.get("text") if isinstance(n, dict) else n)]
    n_notes = len(valid_notes)
    if n_notes == 0:
        return []
    explicit = []
    for n in valid_notes:
        if isinstance(n, dict) and n.get("day_from_index") is not None:
            try:
                v = float(n["day_from_index"])
                explicit.append(v if math.isfinite(v) else None)
            except Exception:  # noqa: BLE001 (verbatim copy)
                explicit.append(None)
        else:
            explicit.append(None)
    if all(v is not None for v in explicit):
        days = [min(0.0, float(v)) for v in explicit]
    else:
        ords = [parse(n.get("date")) if isinstance(n, dict) else None for n in valid_notes]
        finite_ords = [o for o in ords if o is not None]
        if finite_ords:
            max_ord = max(finite_ords)
            days = []
            for idx, o in enumerate(ords):
                if o is not None:
                    days.append(min(0.0, float(o - max_ord)))
                else:
                    days.append(float(-30.0 * (n_notes - 1 - idx)))
        else:
            days = [float(-30.0 * (n_notes - 1 - idx)) for idx in range(n_notes)]
    out = [min(0.0, days[0])]
    for d in days[1:]:
        out.append(min(0.0, max(out[-1], d)))
    return out


def _has_post_index_note(notes):
    for n in notes:
        if isinstance(n, dict) and n.get("text") and n.get("day_from_index") is not None:
            try:
                v = float(n["day_from_index"])
            except (TypeError, ValueError):
                continue
            if math.isfinite(v) and v > 0:
                return True
    return False


def test_day_from_index_and_dates_are_used_as_before():
    rel = [{"text": "a", "day_from_index": -40}, {"text": "b", "day_from_index": -3.5}, {"text": ""}]
    assert compute_note_days(rel) == [-40.0, -3.5]
    dated = [{"text": "a", "date": "2025-01-01"}, {"text": "b", "date": "2025-01-31T09:00"}]
    assert compute_note_days(dated) == [-30.0, 0.0]
    # Every note dated, some also with day_from_index: the dates decide, as before.
    both = [{"text": "a", "date": "2025-01-01", "day_from_index": -5}, {"text": "b", "date": "2025-01-11"}]
    assert compute_note_days(both) == [-10.0, 0.0]
    assert compute_note_days([]) == [] and compute_note_days([{"text": ""}]) == []


@pytest.mark.parametrize(
    "notes, message",
    [
        ([{"text": "a"}, {"text": "b"}], r"2 of 2 non-empty notes \(positions \[0, 1\]\)"),
        (["a", "b"], r"2 of 2 non-empty notes"),
        ([{"text": "a", "date": "2025-01-01"}, {"text": "b", "date": "not a date"}],
         r"1 of 2 non-empty notes \(positions \[1\]\)"),
        ([{"text": "a", "day_from_index": float("nan")}, {"text": "b", "day_from_index": -1}],
         r"positions \[0\]"),
        ([{"text": "a", "day_from_index": -9}, {"text": "b", "date": "2025-01-01"}], r"mix day_from_index"),
    ],
)
def test_notes_without_a_usable_day_are_refused(notes, message):
    with pytest.raises(ValueError, match=message):
        compute_note_days(notes)
    with pytest.raises(ValueError, match=message):
        note_clauses_with_notes(notes)


def test_error_names_positions_but_never_note_text():
    secret = "Patient Jane Roe reports chest pain"
    with pytest.raises(ValueError) as err:
        compute_note_days([{"text": secret, "date": "2025-01-01"}, {"text": secret + " again"}])
    assert "Jane" not in str(err.value) and "chest" not in str(err.value)


def test_synthetic_spacing_reproduces_the_earlier_fill():
    assert compute_note_days([{"text": "a"}, {"text": "b"}, {"text": "c"}], undated="synthetic_spacing") == [
        -60.0, -30.0, 0.0]
    clauses, days = note_clauses_with_notes(
        [{"text": "Hemoglobin 9.8 g/dL today."}, {"text": "ECOG performance status 1."}],
        undated_note_days="synthetic_spacing",
    )
    assert days == [-30.0, 0.0] and clauses


def test_synthetic_spacing_matches_the_legacy_function_on_random_records():
    rng = random.Random(20261211)
    for _ in range(2000):
        notes = []
        for _ in range(rng.randint(0, 8)):
            kind = rng.random()
            note = {"text": rng.choice(["", "note text"])} if rng.random() < 0.9 else rng.choice(["", "plain"])
            if isinstance(note, dict):
                if kind < 0.35:
                    note["day_from_index"] = rng.choice([rng.uniform(-400, 5), None, float("inf"), "x"])
                if 0.25 < kind < 0.8:
                    note["date"] = rng.choice([f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                                               "", None, "13/45/2025"])
            notes.append(note)
        if _has_post_index_note(notes):  # refused under either policy (the earlier code clamped them)
            for policy in UNDATED_NOTE_DAY_POLICIES:
                with pytest.raises(ValueError, match="after the index day"):
                    compute_note_days(notes, undated=policy)
            continue
        assert compute_note_days(notes, undated="synthetic_spacing") == _legacy_compute_note_days(notes)
        try:
            strict = compute_note_days(notes)
        except ValueError:
            continue
        assert strict == _legacy_compute_note_days(notes)  # fail-closed never changes a usable record


def test_unknown_policy_is_refused():
    assert UNDATED_NOTE_DAY_POLICIES == ("error", "synthetic_spacing")
    with pytest.raises(ValueError, match="undated must be one of"):
        compute_note_days([{"text": "a", "day_from_index": 0}], undated="ignore")


# ---------------------------------------------------------------------------
# Notes after the index day


@pytest.mark.parametrize("policy", UNDATED_NOTE_DAY_POLICIES)
def test_notes_after_the_index_day_are_refused(policy):
    secret = "Patient Jane Roe reports chest pain"
    late = [{"text": secret, "day_from_index": -9}, {"text": "b", "day_from_index": 3},
            {"text": "c", "day_from_index": 0.5}]
    for fn in (lambda n: compute_note_days(n, undated=policy), lambda n: note_relative_days(n, undated=policy),
               lambda n: note_clauses_with_notes(n, undated_note_days=policy)):
        with pytest.raises(ValueError, match=r"2 of 3 non-empty notes \(positions \[1, 2\]\) have day_from_index > 0") as err:
            fn(late)
        assert "Jane" not in str(err.value) and "chest" not in str(err.value)
    # Even where ISO dates decide the days, a note that places itself after the index is refused.
    dated = [{"text": "a", "date": "2025-01-01", "day_from_index": 4}, {"text": "b", "date": "2025-01-11"}]
    with pytest.raises(ValueError, match="after the index day"):
        compute_note_days(dated, undated=policy)
    # The index day itself, and an empty note's day, are accepted.
    assert compute_note_days([{"text": "a", "day_from_index": -2}, {"text": "b", "day_from_index": 0},
                              {"text": "", "day_from_index": 7}], undated=policy) == [-2.0, 0.0]


# ---------------------------------------------------------------------------
# One day rule for the note encoders and the note timeline and cadence columns


def _legacy_note_relative_days(notes):
    """``mmai_v23._note_relative_days`` before it used the shared rule, copied verbatim."""
    rel_days, iso_days = [], []
    for n in notes:
        raw_rel = n.get("day_from_index")
        if raw_rel is not None:
            try:
                d = float(raw_rel)
                if math.isfinite(d):
                    rel_days.append(d)
                    continue
            except (TypeError, ValueError):
                pass
        s = str(n.get("date") or "").strip()[:10]
        try:
            iso_days.append(float(datetime.strptime(s, "%Y-%m-%d").toordinal()))  # noqa: DTZ007 (verbatim copy)
        except Exception:  # noqa: BLE001 (verbatim copy)
            pass
    if rel_days:
        return sorted(rel_days)
    if iso_days:
        max_d = max(iso_days)
        return sorted(d - max_d for d in iso_days)
    return []


def test_note_relative_days_keep_the_legacy_days_of_usable_records():
    rng = random.Random(20261212)
    for _ in range(2000):
        n = rng.randint(1, 9)
        if rng.random() < 0.5:
            notes = [{"text": "t", "day_from_index": rng.choice([rng.randint(-400, 0), rng.uniform(-400, 0)])}
                     for _ in range(n)]
        else:
            notes = [{"text": "t", "date": f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"} for _ in range(n)]
        rng.shuffle(notes)
        assert note_relative_days(notes) == _legacy_note_relative_days(notes)
        chronological = sorted(notes, key=lambda x: (x.get("day_from_index", 0), x.get("date", "")))
        assert note_relative_days(chronological) == sorted(compute_note_days(chronological))


def test_note_relative_days_fail_closed_where_the_legacy_helper_dropped_notes():
    undated = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    partly = [{"text": "a", "day_from_index": -9}, {"text": "b"}]
    mixed = [{"text": "a", "day_from_index": -9}, {"text": "b", "date": "2025-01-01"}]
    assert _legacy_note_relative_days(undated) == [] and _legacy_note_relative_days(mixed) == [-9.0]
    for notes, message in ((undated, "3 of 3"), (partly, r"positions \[1\]"), (mixed, "mix day_from_index")):
        with pytest.raises(ValueError, match=message):
            note_relative_days(notes)
    assert note_relative_days(undated, undated="synthetic_spacing") == [-60.0, -30.0, 0.0]
    dated_and_undated = [{"text": "a", "date": "2025-01-01"}, {"text": "b"}, {"text": "c", "date": "2025-01-21"}]
    assert note_relative_days(dated_and_undated, undated="synthetic_spacing") == [-30.0, -20.0, 0.0]
    assert compute_note_days(dated_and_undated, undated="synthetic_spacing") == [-20.0, -20.0, 0.0]
    assert note_relative_days([]) == [] and note_relative_days([{"text": ""}]) == []
    with pytest.raises(ValueError, match="undated must be one of"):
        note_relative_days([], undated="ignore")


def test_timeline_and_cadence_columns_use_the_note_day_rule():
    from oci.longitudinal.mmai_v23 import (
        extract_note_timeline_and_cadence_features,
        extract_note_timeline_features,
    )
    from oci.longitudinal.note_types import extract_rich_note_timeline, extract_rich_note_timeline_and_cadence

    undated = [{"text": "clinic visit one", "event_type": "clinical_note"},
               {"text": "ct scan stable", "event_type": "imaging_report"},
               {"text": "clinic visit two", "event_type": "clinical_note"}]
    filled = [dict(n, day_from_index=d) for n, d in zip(undated, (-60.0, -30.0, 0.0))]
    readers = (
        lambda n, **kw: extract_note_timeline_features(n, use_day_from_index=True, **kw),
        lambda n, **kw: extract_note_timeline_and_cadence_features(n, numeric_mention_count=2, **kw),
        lambda n, **kw: extract_rich_note_timeline(n, **kw),
        lambda n, **kw: extract_rich_note_timeline_and_cadence(n, numeric_mention_count=2, **kw),
    )
    for read in readers:
        with pytest.raises(ValueError, match="neither a finite day_from_index nor an ISO date"):
            read(undated)
        np.testing.assert_array_equal(read(undated, undated_note_days="synthetic_spacing"), read(filled))
        with pytest.raises(ValueError, match="after the index day"):
            read([dict(filled[0]), dict(filled[1], day_from_index=2.0)])
    # The archived ISO-only timeline (use_day_from_index=False) is unchanged: undated notes give
    # its no-day columns, and day_from_index is not read.
    np.testing.assert_array_equal(extract_note_timeline_features(undated), extract_note_timeline_features(filled))


def test_precompute_threads_the_undated_policy_to_every_note_day_reader(tmp_path):
    from oci.longitudinal.multimodal_pfn import precompute_cohort_raw_features
    from tests.test_multimodal_pfn import _make_tiny_bert

    texts = ("patient presents with fatigue", "stable disease no evidence of progression", "ecog prior therapy")
    rows = [{"notes": [{"text": t} for t in texts]}, {"notes": [{"text": texts[0]}]}]
    filled = [{"notes": [{"text": t, "day_from_index": -30.0 * (len(r["notes"]) - 1 - k)}
                         for k, t in enumerate(n["text"] for n in r["notes"])]} for r in rows]
    meta = {"need_nadir_peak": False, "need_icd": False, "need_lex": False, "need_sent": False,
            "need_latest_sent": False, "need_note_meta": True, "need_note_cadence": True}
    for kwargs in ({"note_day_from_index": True}, {"note_type_vocab": "contract_2026-12-11"}):
        with pytest.raises(ValueError, match="neither a finite day_from_index"):
            precompute_cohort_raw_features(rows, "cpu", **meta, **kwargs)
        synthetic = precompute_cohort_raw_features(rows, "cpu", **meta, **kwargs, undated_note_days="synthetic_spacing")
        dated = precompute_cohort_raw_features(filled, "cpu", **meta, **kwargs)
        assert torch.equal(synthetic.x_note_meta, dated.x_note_meta)

    backbone, tok, _ = _make_tiny_bert(tmp_path)
    enc = {"backbone": backbone, "tokenizer": tok, "need_nadir_peak": False, "need_icd": False, "need_lex": False,
           "need_latest_sent": False, "need_note_stream": True, "balanced_sentences": True, "sent_max_length": 32}
    with pytest.raises(ValueError, match="neither a finite day_from_index"):
        precompute_cohort_raw_features(rows, "cpu", **enc)
    synthetic = precompute_cohort_raw_features(rows, "cpu", **enc, undated_note_days="synthetic_spacing")
    dated = precompute_cohort_raw_features(filled, "cpu", **enc)
    assert synthetic.note_stream.note_days == dated.note_stream.note_days == [[-60.0, -30.0, 0.0], [0.0]]


def test_prepare_v23_cache_threads_the_undated_policy(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from oci.longitudinal.mmai_v23 import prepare_v23_cache
    from tests.test_mmai_v23 import _build_mock_v23_corpus, _make_tiny_bert

    bert_dir = _make_tiny_bert(tmp_path)
    notes_pq, meta_pq, ext_root, manifest_path, _ = _build_mock_v23_corpus(
        tmp_path, n_train_seen=2, n_train_unseen=6, n_val=4, n_test=4)
    table = pq.read_table(notes_pq)
    dates = table.column("date").to_pylist()
    pids = table.column("patient_id").to_pylist()
    dates[pids.index("PAT_UNSEEN_000") + 2] = ""  # one undated note (sorted first by the cache builder)
    pq.write_table(table.set_column(table.schema.get_field_index("date"), "date", pa.array(dates)), notes_pq)
    common = {"notes_parquet": notes_pq, "meta_parquet": meta_pq, "extraction_source": ext_root,
              "backbone_path": bert_dir, "tinyoncbert_manifest": manifest_path, "max_sentences_per_patient": 24,
              "sent_batch_size": 32, "sent_max_length": 32, "flush_patients": 4, "device": "cpu",
              "num_io_threads": 1}
    with pytest.raises(ValueError, match=r"1 of 5 non-empty notes \(positions \[0\]\)"):
        prepare_v23_cache(output_dir=tmp_path / "strict", **common)
    with pytest.raises(ValueError, match="undated_note_days must be one of"):
        prepare_v23_cache(output_dir=tmp_path / "bad", undated_note_days="ignore", **common)
    manifest = prepare_v23_cache(output_dir=tmp_path / "filled", undated_note_days="synthetic_spacing", **common)
    assert manifest["undated_note_days"] == "synthetic_spacing"
    assert manifest["splits"]["train_unseen"]["num_patients"] == 6
