"""Note-timeline day source, Stream-A note thinning, final-checkpoint defaults, Stream-B seeds,
and pretreatment-only presence features."""

from __future__ import annotations

import importlib.util
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from oci.longitudinal.events import (
    acute_encounter_presence_stats,
    cross_modal_presence_vector,
    day_presence_stats,
    modality_presence_stats,
    note_cadence_stats,
    patient_presence_vector,
)
from oci.longitudinal.mmai_v23 import (
    NOTE_TIMELINE_PARTS_DIM,
    TIMELINE_META_DIM,
    MMAIv23EpisodeStore,
    extract_note_timeline_and_cadence_features,
    extract_note_timeline_features,
    prepare_v23_cache,
)
from oci.longitudinal.multimodal_pfn import (
    EXPLICIT_FEATURE_PRESETS,
    ExplicitFeatureConfig,
    MultimodalPFNConfig,
    precompute_cohort_raw_features,
    train_multimodal_pfn,
)
from oci.longitudinal.multimodal_pfn_presets import get_preset
from oci.longitudinal.note_numbers import (
    extract_sentence_number_mentions,
    note_clauses_with_notes,
)
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.training import load_tabular_run, save_tabular_checkpoint
from synthetic_data.longitudinal import sample_informative_presence_episode
from tests.test_mmai_v23 import _build_mock_v23_corpus
from tests.test_mmai_v23 import _make_tiny_bert as _make_tiny_v23_bert
from tests.test_multimodal_pfn import _make_tiny_bert, _tiny_v4_config

# ---------------------------------------------------------------------------
# Note-timeline day source (legacy ISO dates by default, day_from_index for 2026-12-09)


def _day_only_notes():
    return [
        {"text": "clinic visit one", "event_type": "clinical_note", "day_from_index": -200.0},
        {"text": "ct scan stable", "event_type": "imaging_report", "day_from_index": -120.0},
        {"text": "clinic visit two words", "event_type": "clinical_note", "day_from_index": -40.0},
        {"text": "biopsy", "event_type": "pathology_report", "day_from_index": -3.0},
    ]


def test_note_timeline_reads_day_from_index_only_when_enabled():
    notes = _day_only_notes()
    legacy = extract_note_timeline_features(notes)
    relative = extract_note_timeline_features(notes, use_day_from_index=True)
    # Legacy (ISO dates only): undated notes leave span and recent counts at zero
    assert legacy[9] == legacy[10] == legacy[11] == 0.0
    assert relative[9] == pytest.approx(np.log1p(197.0))
    assert relative[10] == pytest.approx(np.log1p(2.0))
    assert relative[11] == pytest.approx(np.log1p(3.0))
    keep = [i for i in range(TIMELINE_META_DIM) if i not in (9, 10, 11)]
    np.testing.assert_array_equal(legacy[keep], relative[keep])

    # ISO-dated notes give the same features either way (shift-invariant day differences)
    dated = [
        {"text": "a b", "event_type": "clinical_note", "date": "2025-01-10"},
        {"text": "c", "event_type": "imaging_report", "date": "2025-03-01"},
        {"text": "d e f", "event_type": "clinical_note", "date": "2025-05-20"},
    ]
    np.testing.assert_array_equal(
        extract_note_timeline_features(dated), extract_note_timeline_features(dated, use_day_from_index=True)
    )
    # The 26-d block keeps its 101dd19 behaviour by default and honours the flag
    np.testing.assert_array_equal(extract_note_timeline_and_cadence_features(notes)[:16], relative)
    np.testing.assert_array_equal(
        extract_note_timeline_and_cadence_features(notes, use_day_from_index=False)[:16], legacy
    )


def test_only_the_2026_12_09_feature_presets_read_day_from_index():
    flagged = {name for name, cfg in EXPLICIT_FEATURE_PRESETS.items() if cfg.note_timeline_day_from_index}
    assert flagged == {"multimodal_presence", "multimodal_presence_2026-12-09",
                       "multimodal_presence_chunks64_2026-12-10",
                       "multimodal_presence_chunks64_rich_2026-12-11"}
    assert ExplicitFeatureConfig().note_timeline_day_from_index is False
    assert get_preset("MultimodalTabularPFN_2026-12-09")["train"]["feature_preset"] in flagged
    archived = get_preset("MultimodalTabularPFN_2026-12-03")["train"]["feature_preset"]
    assert archived not in flagged
    # Checkpoints saved before the field existed load with the legacy default
    raw = asdict(EXPLICIT_FEATURE_PRESETS[archived])
    raw.pop("note_timeline_day_from_index")
    assert ExplicitFeatureConfig(**raw).note_timeline_day_from_index is False


def test_archived_feature_preset_computes_legacy_note_meta():
    rows = [{"patient_id": "p0", "notes": _day_only_notes()}, {"patient_id": "p1", "notes": []}]
    for preset, use_rel in (("sent_256_num_128_tfidf_192", False), ("multimodal_presence_2026-12-09", True)):
        cfg = EXPLICIT_FEATURE_PRESETS[preset]
        pre = precompute_cohort_raw_features(
            rows,
            "cpu",
            need_nadir_peak=False,
            need_icd=False,
            need_lex=False,
            need_sent=False,
            need_latest_sent=False,
            need_note_meta=True,
            need_note_cadence=cfg.include_presence_features,
            note_day_from_index=cfg.note_timeline_day_from_index,
        )
        expected = extract_note_timeline_features(rows[0]["notes"], use_day_from_index=use_rel)
        np.testing.assert_array_equal(pre.x_note_meta[0, :16].numpy(), expected)
        assert not pre.x_note_meta[1].any()


# ---------------------------------------------------------------------------
# Stream-A note thinning rebuilds every note-derived channel from the retained notes


@pytest.fixture(scope="module")
def v23_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("v23_thinning")
    bert_dir = _make_tiny_v23_bert(root)
    notes_pq, meta_pq, ext_root, manifest_path, _ = _build_mock_v23_corpus(root)
    cache_dir = root / "cache"
    prepare_v23_cache(
        output_dir=cache_dir,
        notes_parquet=notes_pq,
        meta_parquet=meta_pq,
        extraction_source=ext_root,
        backbone_path=bert_dir,
        tinyoncbert_manifest=manifest_path,
        include_seen_train=False,
        max_sentences_per_patient=320,
        sent_batch_size=32,
        sent_max_length=64,
        flush_patients=16,
        device="cpu",
        num_io_threads=2,
    )
    notes_by_pid: dict[str, list[dict]] = {}
    for rec in pq.read_table(notes_pq).to_pylist():
        notes_by_pid.setdefault(rec["patient_id"], []).append(
            {
                "text": str(rec["synthetic_note"] or ""),
                "event_type": str(rec["event_type"] or ""),
                "date": str(rec["date"] or ""),
                "event_number": int(rec["event_number"] or 0),
            }
        )
    for notes in notes_by_pid.values():
        notes.sort(key=lambda x: (x.get("date") or "", int(x.get("event_number") or 0)))
    return cache_dir, notes_by_pid


def _valid_notes(notes):
    return [n for n in notes if n.get("text")]


def test_cache_records_per_note_provenance(v23_cache):
    cache_dir, notes_by_pid = v23_cache
    store = MMAIv23EpisodeStore(cache_dir, split="train_unseen")
    assert store.has_note_provenance_cache
    assert store.note_timeline_parts.shape == (int(store.note_offsets[-1]), NOTE_TIMELINE_PARTS_DIM)
    for p_idx, pid in enumerate(store.patient_ids[:6]):
        valid = _valid_notes(notes_by_pid[pid])
        clauses, _ = note_clauses_with_notes(valid, max_sentences=320, min_chars=12, numeric_min_chars=5)
        s0, s1 = int(store.sent_offsets[p_idx]), int(store.sent_offsets[p_idx + 1])
        assert np.asarray(store.sent_note_local[s0:s1]).tolist() == [ni for _, ni, _ in clauses]


def test_thinned_channels_match_a_record_holding_only_the_retained_notes(v23_cache):
    cache_dir, notes_by_pid = v23_cache
    store = MMAIv23EpisodeStore(cache_dir, split="train_unseen")
    sel = np.arange(8, dtype=np.int64)
    rng = np.random.default_rng(5)
    lengths = [int(store.note_offsets[p + 1] - store.note_offsets[p]) for p in sel]
    kept = [sorted(rng.choice(n, size=int(rng.integers(1, n + 1)), replace=False).tolist()) for n in lengths]
    kept[0] = list(range(lengths[0]))  # one patient keeps every note
    kept[1] = []  # one patient loses every note

    timeline = store._thinned_timeline_rows(sel, kept)
    sent_embs, sent_off = store._thinned_sentence_arrays(sel, kept)
    _, num_vals, num_pos, num_off = store._thinned_mention_arrays(sel, kept)
    for i, p_idx in enumerate(sel):
        valid = _valid_notes(notes_by_pid[store.patient_ids[p_idx]])
        kept_notes = [valid[j] for j in kept[i]]
        # Timeline: identical to the features of a record holding only the retained notes
        np.testing.assert_array_equal(timeline[i], extract_note_timeline_features(kept_notes))
        # Sentences: the retained notes' cached sentences, in the builder's order for those notes
        clauses_all, _ = note_clauses_with_notes(valid, max_sentences=320, min_chars=12, numeric_min_chars=5)
        clauses_kept, _ = note_clauses_with_notes(
            kept_notes, max_sentences=320, min_chars=12, numeric_min_chars=5
        )
        s0 = int(store.sent_offsets[p_idx])
        full_embs = np.asarray(store.sent_embs[s0 : s0 + len(clauses_all)])
        mine = sent_embs[int(sent_off[i]) : int(sent_off[i + 1])]
        expected_rows = []
        used = set()
        for cl, ni, _ in clauses_kept:
            orig_ni = kept[i][ni]
            match = next(
                k for k, (c2, n2, _) in enumerate(clauses_all) if c2 == cl and n2 == orig_ni and k not in used
            )
            used.add(match)
            expected_rows.append(full_embs[match])
        assert len(mine) == len(expected_rows)
        if expected_rows:
            np.testing.assert_array_equal(mine, np.stack(expected_rows))
        # Numeric mentions: values and recomputed note positions of the retained notes
        exp_vals, exp_pos, exp_idx = [], [], []
        for cl, ni, pos in clauses_kept:
            _, vals = extract_sentence_number_mentions(cl, mask_token="[MASK]")
            for v in vals:
                exp_vals.append(v)
                exp_pos.append(pos)
                exp_idx.append(ni)
        order = np.argsort(np.asarray(exp_idx, dtype=np.int64), kind="stable")
        got_vals = num_vals[int(num_off[i]) : int(num_off[i + 1])]
        got_pos = num_pos[int(num_off[i]) : int(num_off[i + 1])]
        np.testing.assert_array_equal(got_vals, np.asarray(exp_vals, dtype=np.float32)[order])
        np.testing.assert_array_equal(got_pos, np.asarray(exp_pos, dtype=np.float16)[order])

    # Keeping every note reproduces the cached arrays exactly
    all_kept = [list(range(n)) for n in lengths]
    e_all, off_all = store._thinned_sentence_arrays(sel, all_kept)
    np.testing.assert_array_equal(e_all, np.asarray(store.sent_embs[: int(store.sent_offsets[8])]))
    np.testing.assert_array_equal(off_all, store.sent_offsets[:9])
    _, v_all, p_all, m_off = store._thinned_mention_arrays(sel, all_kept)
    np.testing.assert_array_equal(v_all, np.asarray(store.num_vals[: int(store.num_offsets[8])]))
    np.testing.assert_array_equal(p_all, np.asarray(store.num_pos[: int(store.num_offsets[8])]))
    np.testing.assert_array_equal(m_off, store.num_offsets[:9])
    np.testing.assert_array_equal(store._thinned_timeline_rows(sel, all_kept), store.timeline_meta[sel])


def test_thinned_episodes_rebuild_note_channels_and_omit_lexical_columns(v23_cache):
    cache_dir, _ = v23_cache
    store = MMAIv23EpisodeStore(cache_dir, split="train_unseen")
    kwargs = {"n_ctx": 24, "n_q": 6, "device": "cpu", "sent_km_k": 4, "num_km_k": 4, "lex_tfidf_dim": 6,
              "include_note_stream": True, "include_note_cadence": True, "notes_only_prob": 1.0}
    thinned = unthinned = None
    for seed in range(200, 300, 2):
        ep = store.sample_episode(seed=seed, note_presence_prob=1.0, **kwargs)
        if ep["meta"]["thin_mode"] != "none" and thinned is None:
            thinned = ep
        if ep["meta"]["thin_mode"] == "none" and unthinned is None:
            unthinned = ep
        if thinned is not None and unthinned is not None:
            break
    assert thinned is not None and unthinned is not None
    assert thinned["meta"]["thin_omitted"] == ["lexical"]
    assert unthinned["meta"]["thin_omitted"] == []
    # Notes-only episodes: SentKM + NumKM + (TF-IDF unless thinned) + 26 timeline/cadence columns
    assert thinned["X_ctx"].shape[1] == unthinned["X_ctx"].shape[1] - 6
    # The timeline note count agrees with the thinned note stream
    n_notes = np.asarray(thinned["note_stream_ctx"].note_lengths, dtype=np.float32)
    tl_col0 = thinned["X_ctx"][:, 8].numpy()
    np.testing.assert_allclose(tl_col0, np.log1p(n_notes), rtol=0, atol=1e-6)
    # A zero thinning probability leaves episodes unchanged
    a = store.sample_episode(seed=202, note_presence_prob=0.0, **kwargs)
    b = store.sample_episode(seed=202, note_presence_prob=0.0, **kwargs)
    assert torch.equal(torch.nan_to_num(a["X_ctx"], nan=-7.0), torch.nan_to_num(b["X_ctx"], nan=-7.0))
    assert a["meta"]["thin_mode"] == "none"


def test_thinning_refuses_missing_cadence_and_caches_without_provenance(v23_cache, tmp_path):
    cache_dir, _ = v23_cache
    store = MMAIv23EpisodeStore(cache_dir, split="train_unseen")
    with pytest.raises(ValueError, match="include_note_cadence"):
        store.sample_episode(seed=4, n_ctx=24, n_q=6, device="cpu", sent_km_k=4,
                             include_note_cadence=False, note_presence_prob=0.35)
    old_cache = tmp_path / "format2_cache"
    shutil.copytree(cache_dir, old_cache)
    for name in ("sent_note_local.int16.npy", "note_timeline_parts.int32.npy"):
        (old_cache / "train_unseen" / name).unlink()
    old_store = MMAIv23EpisodeStore(old_cache, split="train_unseen")
    assert not old_store.has_note_provenance_cache
    with pytest.raises(ValueError, match="provenance"):
        old_store.sample_episode(seed=4, n_ctx=24, n_q=6, device="cpu", sent_km_k=4,
                                 include_note_cadence=True, note_presence_prob=0.35)
    ep = old_store.sample_episode(seed=4, n_ctx=24, n_q=6, device="cpu", sent_km_k=4,
                                  include_note_cadence=True, note_presence_prob=0.0)
    assert ep["meta"]["thin_mode"] == "none"


def _tiny_multimodal_run(tmp_path, **overrides):
    _, _, b_dir = _make_tiny_bert(tmp_path)
    tab_dir = tmp_path / "tab_final"
    if not (tab_dir / "checkpoint.pt").is_file():
        save_tabular_checkpoint(
            tab_dir / "checkpoint.pt",
            SparseTabularCausalPFN(_tiny_v4_config()),
            None,
            50,
            {"mock": True},
            PriorConfig(design_split="train", min_features=12, max_features=18),
        )
    kwargs = {
        "run_dir": tmp_path / "mm_run",
        "tabular_init_dir": tab_dir,
        "tabular_init_checkpoint": "final",
        "backbone_path": b_dir,
        "design_bank_path": None,
        "model_cfg": MultimodalPFNConfig(learned_temporal_dim=4, event_width=32, event_layers=1, event_heads=4),
        "feature_cfg": ExplicitFeatureConfig(sent_km_k=4, lex_svd_dim=0, sent_batch_size=16, sent_max_length=32),
        "steps": 1,
        "grad_accum_steps": 1,
        "multimodal_prob": 0.0,
        "min_context_size": 18,
        "context_size": 20,
        "query_size": 6,
        "tabular_min_context": 18,
        "tabular_max_context": 20,
        "tabular_query_size": 6,
        "tabular_min_features": 12,
        "tabular_max_features": 16,
        "save_every": 1,
        "eval_every": 100,
        "eval_studies": 0,
        "tabular_eval_studies": 0,
        "num_workers": 0,
        "device": "cpu",
        "precision": "fp32",
    }
    kwargs.update(overrides)
    return train_multimodal_pfn(**kwargs)


def test_stage3_refuses_thinning_without_cadence_and_checks_thinning_on_resume(tmp_path):
    with pytest.raises(ValueError, match="v23_include_note_cadence"):
        _tiny_multimodal_run(tmp_path, v23_note_presence_prob=0.35, v23_include_note_cadence=False)
    res = _tiny_multimodal_run(tmp_path)
    assert res["step"] == 1
    with pytest.raises(ValueError, match="v23_note_presence_prob"):
        _tiny_multimodal_run(
            tmp_path,
            steps=2,
            v23_cache_dir=tmp_path / "unused_cache",
            v23_include_note_cadence=True,
            v23_note_presence_prob=0.35,
        )


# ---------------------------------------------------------------------------
# Evaluation loads the final checkpoint.pt unless best is requested


def test_load_tabular_run_defaults_to_the_final_checkpoint(tmp_path):
    prior = PriorConfig(design_split="train", min_features=12, max_features=18)
    save_tabular_checkpoint(tmp_path / "checkpoint.pt", SparseTabularCausalPFN(_tiny_v4_config()), None, 90, {}, prior)
    save_tabular_checkpoint(tmp_path / "best_checkpoint.pt", SparseTabularCausalPFN(_tiny_v4_config()), None, 40, {}, prior)
    assert load_tabular_run(tmp_path, "cpu")[1]["step"] == 90
    assert load_tabular_run(tmp_path, "cpu", prefer_best=True)[1]["step"] == 40


@pytest.mark.parametrize("command", ["evaluate", "predict"])
def test_tabular_cli_evaluates_the_final_checkpoint_by_default(tmp_path, monkeypatch, command):
    from oci.tabular_pfn import cli

    calls = []

    class _Stop(Exception):
        pass

    def fake_load(run_dir, device, prefer_best=False):
        calls.append(prefer_best)
        raise _Stop

    monkeypatch.setattr(cli, "load_tabular_run", fake_load)
    extra = ["--context", str(tmp_path / "c.csv"), "--output", str(tmp_path / "o.csv")] if command == "predict" else []
    for flag in ([], ["--checkpoint", "best"]):
        with pytest.raises(_Stop):
            cli.main([command, "--run-dir", str(tmp_path), *extra, *flag])
    assert calls == [False, True]


def test_eval_multimodal_suite_loads_final_tabular_checkpoints(monkeypatch):
    pytest.importorskip("transformers")
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_multimodal_suite.py"
    spec = importlib.util.spec_from_file_location("eval_multimodal_suite_ckpt", script)
    suite = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(suite)
    monkeypatch.setattr("sys.argv", ["eval_multimodal_suite.py"])
    assert suite.parse_args().tabular_checkpoint == "final"
    monkeypatch.setattr("sys.argv", ["eval_multimodal_suite.py", "--tabular-checkpoint", "best"])
    assert suite.parse_args().tabular_checkpoint == "best"


# ---------------------------------------------------------------------------
# Stream-B seeds and pretreatment-only presence features


def test_stream_b_monitoring_episodes_use_odd_patient_seeds():
    seed, step, micro = 42, 7, 3
    _, train_prov = sample_informative_presence_episode(None, seed, step, 12, micro_step=micro)
    assert train_prov["patient_seed"] == 2 * (seed * 100_003 + step * 97 + micro + 1)
    assert train_prov["patient_seed"] % 2 == 0 and train_prov["held_out"] is False
    eval_seeds = set()
    for s in range(1, 6):
        rows, prov = sample_informative_presence_episode(None, 2 * s + 1, s, 12, held_out=True)
        assert prov["patient_seed"] % 2 == 1 and prov["held_out"] is True
        eval_seeds.add(prov["patient_seed"])
        for row in rows:  # Stream-B histories are pretreatment-only
            assert len(patient_presence_vector(row)) == 64
    assert len(eval_seeds) == 5


def test_presence_features_refuse_post_index_events():
    with pytest.raises(ValueError, match="day_from_index <= 0"):
        day_presence_stats([-10.0, 2.0])
    with pytest.raises(ValueError, match="day_from_index <= 0"):
        modality_presence_stats([{"day_from_index": -3}, {"day_from_index": 1}])
    with pytest.raises(ValueError, match="day_from_index <= 0"):
        acute_encounter_presence_stats([{"day_from_index": 4, "setting": "inpatient"}])
    with pytest.raises(ValueError, match="day_from_index <= 0"):
        note_cadence_stats([-5.0, 0.5])
    with pytest.raises(ValueError, match="day_from_index <= 0"):
        cross_modal_presence_vector({"notes": [{"day_from_index": 3, "text": "x"}]})
    with pytest.raises(ValueError, match="day_from_index <= 0"):
        patient_presence_vector({"labs": [{"day_from_index": 0.0}, {"day_from_index": 9.0}]})
    # Index-day and pretreatment events are accepted
    vec = patient_presence_vector({"labs": [{"day_from_index": -9.0}, {"day_from_index": 0.0}]})
    assert vec[0] == 1.0
