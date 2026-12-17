"""Long-record Stage 3: the contract note-type vocabulary, the rich feature preset (every
64-token chunk, learned within-note pooling, unit retention), the Stream-C rich-records cache
and episodes, the library's ``stream_c`` record programs, and the Stream-A note-day shift."""

from __future__ import annotations

import ast
import json
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import causal_programs as cp
from oci.longitudinal import multimodal_pfn as mm
from oci.longitudinal import note_types as nt
from oci.longitudinal import rich_cache as rc
from oci.longitudinal.events import patient_presence_vector, patient_summary_vector
from oci.longitudinal.model import SentenceBatch, _project_sentence_maxsim
from oci.longitudinal.note_numbers import (
    NoteNumericStreamData,
    _project_mentions_to_matrix,
    check_chunk_retention,
    chunk_retention_summary,
)
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.program_prior import (
    LibraryError,
    library_record_programs,
    load_library,
    sample_library_program,
    sample_library_study,
)

REPO = Path(__file__).resolve().parents[1]
COHORTS = ["bile_duct_q01", "bile_duct_q02"]
RICH = "multimodal_presence_chunks64_rich_2026-12-11"


def _make_tiny_bert(root: Path) -> Path:
    from transformers import BertConfig, BertModel, BertTokenizer

    out = root / "tiny_rich_bert"
    out.mkdir(parents=True, exist_ok=True)
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list("abcdefghijklmnopqrstuvwxyz0123456789.,:;/-()%") + [
        "patient", "the", "and", "of", "with", "for", "pain", "ct", "mass", "liver", "telephone", "note", "plan",
        "##s", "##ed", "##ing", "##a", "##e", "##i", "##o", "##n", "##t", "##r", "##l", "##y",
    ]
    (out / "vocab.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")
    tok = BertTokenizer(vocab_file=str(out / "vocab.txt"), do_lower_case=True)
    cfg = BertConfig(vocab_size=len(tokens), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=160, hidden_dropout_prob=0.0,
                     attention_probs_dropout_prob=0.0)
    torch.manual_seed(17)
    BertModel(cfg).eval().save_pretrained(out)
    tok.save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    from synthetic_data.rich_records.corpus import GenerateConfig, generate
    from synthetic_data.rich_records.writer import FakeWriter

    root = tmp_path_factory.mktemp("rich_stream_c")
    out = root / "corpus"
    generate(GenerateConfig(output=out, question_ids=COHORTS, patients_per_cohort=6, shard_size=6, workers=1,
                            seed=7), FakeWriter(), log=lambda _m: None)
    return root, out


@pytest.fixture(scope="module")
def tiny_bert(corpus):
    return _make_tiny_bert(corpus[0])


@pytest.fixture(scope="module")
def cache(corpus, tiny_bert):
    root, out = corpus
    cache_dir = root / "cache"
    rc.prepare_rich_cache(out, cache_dir, backbone_path=tiny_bert, device="cpu", monitor_cohorts=[COHORTS[1]],
                          batch_patients=4, log=lambda _m: None)
    return cache_dir


def _records(corpus_dir: Path, qid: str) -> list[dict]:
    return [r for p in sorted((corpus_dir / "cohorts" / qid / "records").glob("part-*.parquet"))
            for r in pq.read_table(p).to_pylist()]


# ---------------------------------------------------------------------------
# Note-type vocabulary


def test_rich_titles_match_the_composer_and_the_notes_index(corpus):
    source = (REPO / "synthetic_data" / "rich_records" / "compose.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    literal, prefixes = set(), set()
    for node in ast.walk(tree):
        # self.assemble(v, note_type, subtype, TITLE, ...) and title = "..." assignments
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "assemble" and len(node.args) >= 4:
            arg = node.args[3]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                literal.add(arg.value)
            elif isinstance(arg, ast.JoinedStr):
                prefixes.add(arg.values[0].value)
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            names = [target] if isinstance(target, ast.Name) else list(getattr(target, "elts", []))
            values = [node.value] if isinstance(target, ast.Name) else list(getattr(node.value, "elts", []))
            for name, value in zip(names, values):
                if isinstance(name, ast.Name) and name.id == "title" and isinstance(value, ast.Constant):
                    literal.add(value.value)
    assert literal == set(nt.RICH_NOTE_TITLES)
    assert {p.strip() for p in prefixes} == {p for p, _ in nt.RICH_NOTE_TITLE_PREFIXES}
    # Every generated note's title maps to a canonical type its contract note type allows
    _, out = corpus
    checked = 0
    for qid in COHORTS:
        index = [r for p in sorted((out / "cohorts" / qid / "notes_index").glob("*.parquet"))
                 for r in pq.read_table(p).to_pylist() if r["patient_kept"]]
        by_note = {(r["patient_id"], r["note_index"]): r["note_type"] for r in index}
        for rec in _records(out, qid):
            for j, note in enumerate(rec["notes"]):
                canon = nt.NOTE_TYPES[nt.note_type_index(note)]
                assert canon in nt.CONTRACT_TO_CANONICAL[by_note[(rec["patient_id"], j)]]
                checked += 1
    assert checked > 100


def test_note_type_index_falls_back_to_canonical_types_and_titles():
    # An event type that is a canonical type name, then the title when neither table knows it
    assert nt.note_type_index({"event_type": "telephone", "text": "x"}) == nt.NOTE_TYPE_TO_ID["telephone"]
    assert nt.note_type_index({"event_type": "unlisted", "text": "RADIOLOGY REPORT: CT\nFindings"}) == \
        nt.NOTE_TYPE_TO_ID["imaging"]


def test_day_markers_are_stripped_before_number_extraction():
    from oci.longitudinal.note_numbers import extract_sentence_number_mentions

    text = "[Day -12] Oncology Progress Note\nPatient seen."
    assert nt.strip_day_marker(text) == "Oncology Progress Note\nPatient seen."
    assert nt.strip_day_marker("Oncology Progress Note [Day -3]") == "Oncology Progress Note [Day -3]"
    assert nt.strip_day_marker(None) is None
    # Numeric extraction also excludes markers in presets that retain raw headers.
    assert extract_sentence_number_mentions(text)[1] == ()
    assert extract_sentence_number_mentions(nt.strip_day_marker(text))[1] == ()
    rows = [{"patient_id": 1, "notes": [{"text": text, "day_from_index": -12.0}, {"text": "plain", "day_from_index": -1.0}]},
            {"patient_id": 2, "notes": []}]
    out = nt.strip_note_day_markers(rows)
    assert out[0]["notes"][0]["text"] == "Oncology Progress Note\nPatient seen."
    assert out[0]["notes"][1] is rows[0]["notes"][1] and out[1] is rows[1]
    assert rows[0]["notes"][0]["text"] == text  # inputs are not modified
    # Empty-text notes count in no rich timeline
    with_empty = [{"text": "", "day_from_index": -5.0}, {"text": "Telephone encounter\nx", "day_from_index": -2.0}]
    np.testing.assert_array_equal(nt.extract_rich_note_timeline(with_empty),
                                  nt.extract_rich_note_timeline(with_empty[1:]))


def test_note_type_index_reads_heldout_titles_v23_event_types_and_keywords():
    assert nt.note_type_index({"text": "[Day -12] Telephone encounter\nCaller: patient"}) == nt.NOTE_TYPE_TO_ID["telephone"]
    assert nt.note_type_index("[Day -3] Hospital discharge summary\n...") == nt.NOTE_TYPE_TO_ID["discharge_summary"]
    assert nt.note_type_index({"text": "RADIOLOGY REPORT: CT CHEST\nFindings"}) == nt.NOTE_TYPE_TO_ID["imaging"]
    assert nt.note_type_index({"event_type": "ngs_report", "text": "x"}) == nt.NOTE_TYPE_TO_ID["molecular"]
    assert nt.note_type_index({"event_type": "other", "text": "x"}) == nt.UNKNOWN_NOTE_TYPE
    assert [nt.v23_type_to_canonical(i) for i in (0, 1, 2, 3, -1)] == [
        nt.NOTE_TYPE_TO_ID[k] for k in ("clinical_other", "imaging", "pathology", "molecular")] + [-1]


def test_rich_timeline_uses_only_day_differences():
    types, words, days = [5, 6, 12, 5], [40, 12, 300, 55], [-200.0, -90.0, -30.0, -3.0]
    a = nt.rich_timeline_features_from_parts(types, words, days)
    b = nt.rich_timeline_features_from_parts(types, words, [d - 41.0 for d in days])
    assert a.shape == (nt.RICH_TIMELINE_DIM,) and np.array_equal(a, b)
    assert a[0] == pytest.approx(np.log1p(4)) and a[2] == pytest.approx(np.log1p(3))
    assert a[nt.RICH_TIMELINE_GENERIC_DIM + 5] == pytest.approx(np.log1p(2))
    assert len(nt.rich_timeline_feature_names()) == nt.RICH_TIMELINE_DIM
    assert not nt.rich_timeline_features_from_parts([], [], []).any()


# ---------------------------------------------------------------------------
# Feature preset, model configuration, and legacy invariance


def test_rich_preset_settings_and_legacy_defaults():
    cfg = mm.EXPLICIT_FEATURE_PRESETS[RICH]
    base = mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence_chunks64_2026-12-10"]
    diff = {k: v for k, v in vars(cfg).items() if getattr(base, k) != v}
    assert diff == {"max_sentences": 2048, "note_type_vocab": nt.NOTE_TYPE_VOCAB, "note_chunk_stream": True,
                    "min_chunk_retention": 0.95}
    legacy = mm.ExplicitFeatureConfig()
    assert (legacy.note_type_vocab, legacy.note_chunk_stream, legacy.min_chunk_retention) == ("", False, 0.0)
    assert mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence"] == cfg
    for name, preset in mm.EXPLICIT_FEATURE_PRESETS.items():
        if name not in (RICH, "multimodal_presence"):
            assert mm.feature_cfg_encode_kwargs(preset) == {}
    assert mm.feature_cfg_encode_kwargs(cfg) == {"note_type_vocab": nt.NOTE_TYPE_VOCAB, "note_chunk_stream": True,
                                                 "need_unit_counts": True, "strip_day_markers": True}
    with pytest.raises(ValueError):
        replace(base, note_type_vocab="bogus")
    with pytest.raises(ValueError):
        replace(base, note_type_vocab=nt.NOTE_TYPE_VOCAB, note_timeline_day_from_index=False)
    with pytest.raises(ValueError):
        replace(base, note_chunk_tokens=0, note_chunk_stream=True)
    with pytest.raises(ValueError):
        replace(base, min_chunk_retention=1.5)
    with pytest.raises(ValueError):
        mm.MultimodalPFNConfig(note_chunk_pooling=True)  # needs the note stream


def test_config_records_omit_new_fields_at_their_defaults():
    rec = mm.config_record(mm.MultimodalPFNConfig())
    assert "note_chunk_pooling" not in rec and "note_type_embedding" not in rec
    on = mm.config_record(mm.MultimodalPFNConfig(enable_note_numeric_stream=True, note_chunk_pooling=True))
    assert on["note_chunk_pooling"] is True and "note_type_embedding" not in on
    legacy = mm.config_record(mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence_chunks64_2026-12-10"])
    assert not {"note_type_vocab", "note_chunk_stream", "min_chunk_retention"} & set(legacy)
    rich = mm.config_record(mm.EXPLICIT_FEATURE_PRESETS[RICH])
    assert rich["note_chunk_stream"] is True and rich["min_chunk_retention"] == 0.95


def _encoder(**kw):
    cfg = mm.MultimodalPFNConfig(learned_temporal_dim=8, event_width=32, event_layers=1, event_heads=2,
                                 enable_note_numeric_stream=True, note_hidden_dim=16, **kw)
    torch.manual_seed(3)
    return mm.StructuredTemporalEncoder(cfg)


def test_new_encoder_modules_leave_legacy_initialization_unchanged_and_pool_as_the_mean():
    legacy = _encoder()
    rich = _encoder(note_chunk_pooling=True, note_type_embedding=True)
    rich_state = rich.state_dict()
    for k, v in legacy.state_dict().items():
        assert torch.equal(v, rich_state[k]), k
    extra = sorted(set(rich_state) - set(legacy.state_dict()))
    assert extra == ["note_chunk_pool.bias", "note_chunk_pool.weight", "note_type_embed.weight"]
    assert all(not rich_state[k].any() for k in extra)
    # Zero-initialized pooling is the normalized mean of each note's chunks; chunkless notes keep theirs
    g = torch.Generator().manual_seed(5)
    chunks = torch.randn(9, 16, generator=g).to(torch.float16)
    idx = torch.tensor([0, 0, 0, 2, 2, 3, 3, 3, 3])
    fallback = torch.randn(4, 16, generator=g)
    ns = NoteNumericStreamData(
        note_embs=fallback, note_times=torch.zeros(4, 3), note_days=[[0.0] * 4], note_lengths=[4],
        mention_ctx=torch.empty(0, 16), mention_vals=torch.empty(0), mention_note_idx=torch.empty(0, dtype=torch.long),
        chunk_embs=chunks, chunk_note_idx=idx,
    )
    pooled = rich._pool_note_chunks(ns, 4, fallback)
    for note in (0, 2, 3):
        mean = chunks[idx == note].float().mean(0)
        torch.testing.assert_close(pooled[note], mean / mean.norm(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(pooled[1], fallback[1])


def test_warm_starts_from_encoders_without_the_new_modules_keep_them_zero():
    legacy, rich = _encoder(), _encoder(note_chunk_pooling=True, note_type_embedding=True)
    with torch.no_grad():
        for p in legacy.parameters():
            p.add_(0.5)
    mm._load_init_state(rich, legacy.state_dict(), "temporal encoder", "src",
                        allow_missing_prefixes=mm._ZERO_INIT_TEMPORAL_PREFIXES)
    state = rich.state_dict()
    assert all(torch.equal(v, state[k]) for k, v in legacy.state_dict().items())
    assert not state["note_chunk_pool.weight"].any() and not state["note_type_embed.weight"].any()
    with pytest.raises(ValueError, match="missing key"):
        mm._load_init_state(_encoder(note_chunk_pooling=True), legacy.state_dict(), "temporal encoder", "src")


def test_note_stream_fields_follow_slicing_selection_and_concatenation():
    from oci.evaluation.sealed_fm_methods import concat_note_streams

    def stream(n_notes, n_chunks, seed):
        g = torch.Generator().manual_seed(seed)
        days = [[float(-10 * (n_notes - j)) for j in range(n_notes)]]
        return NoteNumericStreamData(
            note_embs=torch.randn(n_notes, 4, generator=g), note_times=torch.zeros(n_notes, 3), note_days=days,
            note_lengths=[n_notes], mention_ctx=torch.randn(2, 4, generator=g), mention_vals=torch.ones(2),
            mention_note_idx=torch.tensor([0, n_notes - 1]),
            chunk_embs=torch.randn(n_chunks, 4, generator=g).half(),
            chunk_note_idx=torch.sort(torch.randint(0, n_notes, (n_chunks,), generator=g)).values,
            note_type_ids=torch.arange(n_notes) % 3,
        )

    a, b = stream(3, 5, 1), stream(2, 4, 2)
    both = concat_note_streams([a, b])
    assert torch.equal(both.chunk_note_idx, torch.cat([a.chunk_note_idx, b.chunk_note_idx + 3]))
    assert torch.equal(both.note_type_ids, torch.cat([a.note_type_ids, b.note_type_ids]))
    back = both.slice_patients(1, 2)
    assert torch.equal(back.chunk_embs, b.chunk_embs) and torch.equal(back.chunk_note_idx, b.chunk_note_idx)
    assert torch.equal(back.note_type_ids, b.note_type_ids)
    kept = both.select_notes([1, 4], [1, 1], [[both.note_days[0][1]], [both.note_days[1][1]]], "cpu")
    assert torch.equal(kept.note_type_ids, both.note_type_ids[[1, 4]])
    want = torch.cat([both.chunk_embs[both.chunk_note_idx == 1], both.chunk_embs[both.chunk_note_idx == 4]])
    assert torch.equal(kept.chunk_embs, want)
    none = both.select_notes([], [0, 0], [[], []], "cpu")
    assert none.chunk_embs.shape == (0, 4) and none.note_type_ids.numel() == 0
    with pytest.raises(ValueError):
        concat_note_streams([a, replace(b, chunk_embs=None, chunk_note_idx=None)])


def test_blocked_maxsim_and_gathered_numkm_match_the_one_pass_computation():
    g = torch.Generator().manual_seed(11)
    uniq = torch.nn.functional.normalize(torch.randn(40, 8, generator=g), dim=-1)
    flat = torch.randint(0, 40, (300,), generator=g)
    pids = torch.sort(torch.randint(0, 7, (300,), generator=g)).values
    sb = SentenceBatch(unique_embs=uniq, flat_idx=flat, patient_ids=pids, num_patients=8)
    cents = torch.nn.functional.normalize(torch.randn(5, 8, generator=g), dim=-1)
    one = _project_sentence_maxsim(sb, cents)
    for block in (1, 7, 64, 1000):
        # The same maxima up to the rounding of differently shaped products
        torch.testing.assert_close(_project_sentence_maxsim(sb, cents, block=block), one, rtol=0, atol=1e-6)
    vals, pos = torch.rand(300, generator=g), torch.rand(300, generator=g)
    dense = _project_mentions_to_matrix(uniq[flat], vals, pids, pos, 8, cents, tau=0.3)
    gathered = _project_mentions_to_matrix(uniq, vals, pids, pos, 8, cents, tau=0.3, chunk_mentions=17,
                                           emb_index=flat)
    torch.testing.assert_close(gathered, dense, equal_nan=True)


def test_chunk_retention_is_the_long_record_end_and_fails_closed():
    counts = np.array([[100, 100]] * 9 + [[200, 400]])
    s = chunk_retention_summary(counts)
    assert s["patients_truncated"] == 1 and s["min"] == 0.5 and s["median"] == 1.0
    # p10: the retention that 90% of patients reach (an order statistic, not an interpolation)
    assert s["p10"] == 1.0
    check_chunk_retention(np.array([[10, 10]] * 10), 0.95)
    # 9 of 10 patients keep everything: 90% meet the floor, so the check passes
    check_chunk_retention(np.array([[10, 10]] * 9 + [[4, 10]]), 0.95)
    with pytest.raises(ValueError, match="retention"):
        check_chunk_retention(np.array([[10, 10]] * 8 + [[4, 10]] * 2), 0.95)
    assert chunk_retention_summary(np.array([[10, 10]] * 8 + [[4, 10]] * 2))["p10"] == 0.4
    with pytest.raises(ValueError, match="retention"):
        check_chunk_retention(np.array([[50, 100]] * 3 + [[10, 10]] * 7), 0.95)


def test_cache_build_fails_closed_below_the_retention_floor(corpus, tiny_bert, tmp_path, monkeypatch):
    _, out = corpus
    tight = replace(mm.EXPLICIT_FEATURE_PRESETS[RICH], max_sentences=8)
    monkeypatch.setitem(mm.EXPLICIT_FEATURE_PRESETS, "tight_test_preset", tight)
    with pytest.raises(ValueError, match="retention"):
        rc.prepare_rich_cache(out, tmp_path / "c", backbone_path=tiny_bert, device="cpu", feature_preset="tight_test_preset",
                              monitor_cohorts=[COHORTS[1]], limit_cohorts=1, log=lambda _m: None)
    assert not (tmp_path / "c" / "manifest.json").exists()
    assert (tmp_path / "c" / "retention_failed.json").is_file()
    with pytest.raises(FileNotFoundError):
        rc.load_rich_manifest(tmp_path / "c")


def test_live_featurizer_fails_closed_when_retention_is_unknown_or_low():
    cfg = mm.EXPLICIT_FEATURE_PRESETS[RICH]
    pre = mm.PrecomputedCohortFeatures(**{f: None for f in mm.PrecomputedCohortFeatures.__dataclass_fields__})
    with pytest.raises(ValueError, match="unit counts"):
        mm.assemble_explicit_features_from_precomputed(pre, 0, 3, 3, 4, cfg)
    pre.unit_counts = torch.tensor([[2048, 4096]] * 4)
    with pytest.raises(ValueError, match="retention"):
        mm.assemble_explicit_features_from_precomputed(pre, 0, 3, 3, 4, cfg)


# ---------------------------------------------------------------------------
# Stream-C cache


def test_vectorized_event_times_and_ranges_match_the_per_patient_helpers():
    from oci.longitudinal.note_numbers import days_to_event_times

    rng = np.random.default_rng(0)
    lengths = np.array([0, 3, 1, 0, 5])
    days = [sorted(rng.integers(-400, 3, size=n).astype(float).tolist()) for n in lengths]
    want = np.asarray([t for d in days for t in days_to_event_times(d)], dtype=np.float32).reshape(-1, 3)
    got = rc._event_times(np.asarray([x for d in days for x in d]), lengths)
    assert np.array_equal(got, want)
    idx, lens = rc._ragged(np.array([5, 0, 9]), np.array([7, 0, 12]))
    assert idx.tolist() == [5, 6, 9, 10, 11] and lens.tolist() == [2, 0, 3]


def test_cache_layout_documented_columns_and_retention(cache, corpus):
    manifest = rc.load_rich_manifest(cache)
    assert manifest["format"] == rc.RICH_CACHE_FORMAT and manifest["feature_preset"] == RICH
    assert manifest["documented_columns"] == rc.documented_column_names()
    assert len(manifest["documented_columns"]) == 70 + rc.DISEASE_SLOTS
    assert set(manifest["splits"]) == {"train", "monitor"}
    assert manifest["backbone_sha256"] == rc.backbone_sha256(manifest["backbone_path"])
    store = rc.RichRecordsEpisodeStore(cache, "train")
    assert store.num_patients == 6 and store.patient_ids[0].startswith(COHORTS[0] + ":")
    assert (store.unit_counts[:, 0] == store.unit_counts[:, 1]).all()
    assert manifest["splits"]["train"]["retention"]["p10"] == 1.0
    # The documented table is the corpus's, disease features in their slots
    _, out = corpus
    doc = pq.read_table(next((out / "cohorts" / COHORTS[0] / "documented").glob("*.parquet"))).to_pandas()
    doc = doc.set_index("patient_id")
    pid = int(store.patient_ids[2].split(":")[1])
    names = manifest["documented_columns"]
    for j, name in enumerate(names[:70]):
        np.testing.assert_equal(store.documented[2, j], np.float64(doc.loc[pid, name]))
    feature = manifest["cohorts"][0]["disease_features"][0]
    np.testing.assert_equal(store.documented[2, 70], np.float64(doc.loc[pid, feature]))
    # A run with other note units or a stricter cap is refused
    with pytest.raises(ValueError, match="note_chunk_tokens"):
        rc.check_rich_cache_compatible(manifest, mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence_2026-12-09"])
    with pytest.raises(ValueError, match="max_sentences"):
        rc.check_rich_cache_compatible(manifest, replace(mm.EXPLICIT_FEATURE_PRESETS[RICH], max_sentences=4096))
    rc.check_rich_cache_compatible(manifest, mm.EXPLICIT_FEATURE_PRESETS[RICH], manifest["backbone_path"])
    gaps = rc.rich_cache_last_note_gaps(cache)
    assert len(gaps) == 6 and (gaps >= 0).all()


def test_cache_cli_names_the_monitor_cohorts_and_reports(corpus, tiny_bert, tmp_path, capsys):
    _, out = corpus
    cache_dir = tmp_path / "cli_cache"
    rc.main(["prepare", "--corpus", str(out), "--output-dir", str(cache_dir), "--backbone-path", str(tiny_bert),
             "--device", "cpu", "--monitor-cohorts", COHORTS[0], "--batch-patients", "4"])
    manifest = rc.load_rich_manifest(cache_dir)
    monitor = rc.RichRecordsEpisodeStore(cache_dir, "monitor")
    assert {pid.split(":")[0] for pid in monitor.patient_ids} == {COHORTS[0]}
    assert manifest["splits"]["train"]["patients"] == 6
    capsys.readouterr()
    rc.main(["report", "--cache-dir", str(cache_dir)])
    report = json.loads(capsys.readouterr().out)
    assert report["feature_preset"] == RICH and set(report["splits"]) == {"train", "monitor"}
    with pytest.raises(FileExistsError, match="not empty"):
        rc.main(["prepare", "--corpus", str(out), "--output-dir", str(cache_dir), "--backbone-path",
                 str(tiny_bert), "--device", "cpu"])


def _write_thinned_corpus(src: Path, dst: Path, kept: dict[tuple[str, int], list[int]]) -> None:
    """A copy of the corpus whose patients hold only the retained notes (oracle not copied)."""
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("oracle", "cache"))
    for qid in COHORTS:
        rec_dir = dst / "cohorts" / qid / "records"
        for part in sorted(rec_dir.glob("part-*.parquet")):
            table = pq.read_table(part)
            rows = table.to_pylist()
            for row in rows:
                keep = kept.get((qid, row["patient_id"]))
                if keep is not None:
                    row["notes"] = [row["notes"][j] for j in keep]
            pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), part)


def test_thinned_episode_channels_equal_a_record_holding_only_the_retained_notes(cache, corpus, tiny_bert, tmp_path):
    _, out = corpus
    store_a = rc.RichRecordsEpisodeStore(cache, "train")
    rng = np.random.default_rng(3)
    sel = np.arange(store_a.num_patients)
    kept_lists = []
    kept_map = {}
    for p_idx in sel:
        n = int(store_a.note_lengths[p_idx])
        keep = sorted(rng.choice(n, size=max(1, n // 2), replace=False).tolist())
        kept_lists.append(keep)
        qid, pid = store_a.patient_ids[p_idx].split(":")
        kept_map[(qid, int(pid))] = keep
    thin = tmp_path / "thinned"
    _write_thinned_corpus(out, thin, kept_map)
    cache_b = tmp_path / "cache_b"
    rc.prepare_rich_cache(thin, cache_b, backbone_path=tiny_bert, device="cpu", monitor_cohorts=[COHORTS[1]],
                          batch_patients=4, log=lambda _m: None)
    store_b = rc.RichRecordsEpisodeStore(cache_b, "train")
    assert store_b.patient_ids == store_a.patient_ids

    # Note stream: embeddings, days, times, chunks, types, and mentions of the retained notes
    ns_a = store_a.note_stream(sel, kept_lists, "cpu")
    ns_b = store_b.note_stream(sel, None, "cpu")
    assert ns_a.note_lengths == ns_b.note_lengths and ns_a.note_days == ns_b.note_days
    torch.testing.assert_close(ns_a.note_embs, ns_b.note_embs, rtol=0, atol=2e-3)
    assert torch.equal(ns_a.note_times, ns_b.note_times)
    assert torch.equal(ns_a.chunk_note_idx, ns_b.chunk_note_idx)
    torch.testing.assert_close(ns_a.chunk_embs.float(), ns_b.chunk_embs.float(), rtol=0, atol=2e-3)
    assert torch.equal(ns_a.note_type_ids, ns_b.note_type_ids)
    assert torch.equal(ns_a.mention_note_idx, ns_b.mention_note_idx)
    assert torch.equal(ns_a.mention_vals, ns_b.mention_vals)
    torch.testing.assert_close(ns_a.mention_ctx, ns_b.mention_ctx, rtol=0, atol=2e-3)
    # One shared read gives the same channels, and refuses other patients or other retained notes
    shared = store_a.channel_arrays(sel, kept_lists)
    ns_s = store_a.note_stream(sel, kept_lists, "cpu", arrays=shared)
    for f in ("note_embs", "note_times", "mention_ctx", "mention_vals", "mention_note_idx", "chunk_embs",
              "chunk_note_idx", "note_type_ids"):
        assert torch.equal(getattr(ns_s, f), getattr(ns_a, f))
    with pytest.raises(ValueError, match="other patients"):
        store_a.sentence_arrays(sel, None, arrays=shared)
    # SentKM and NumKM inputs
    ea, oa = store_a.sentence_arrays(sel, kept_lists)
    eb, ob = store_b.sentence_arrays(sel, None)
    assert np.array_equal(oa, ob)
    np.testing.assert_allclose(ea.astype(np.float32), eb.astype(np.float32), rtol=0, atol=2e-3)
    ma, mb = store_a.mention_arrays(sel, kept_lists), store_b.mention_arrays(sel, None)
    for k in (1, 2, 3):
        assert np.array_equal(ma[k], mb[k])
    np.testing.assert_allclose(ma[0].astype(np.float32), mb[0].astype(np.float32), rtol=0, atol=2e-3)
    # TF-IDF inputs: the retained notes' 1-2gram counts (over the thinned split's vocabulary)
    pa_, ta_, ca_ = store_a.term_counts(sel, kept_lists)
    pb_, tb_, cb_ = store_b.term_counts(sel, None)
    got_a = {(int(p), store_a.lexical_vocab[t]): int(c) for p, t, c in zip(pa_, ta_, ca_)}
    got_b = {(int(p), store_b.lexical_vocab[t]): int(c) for p, t, c in zip(pb_, tb_, cb_)}
    vocab_b = set(store_b.lexical_vocab)
    assert {k: v for k, v in got_a.items() if k[1] in vocab_b} == got_b
    # Timeline and cadence, structured summary, and presence
    meta_b = store_b.note_meta_rows(sel, None)
    assert np.array_equal(store_a.note_meta_rows(sel, kept_lists), meta_b)
    assert np.array_equal(store_b.note_meta_rows(sel, None), meta_b)  # memoized rows
    legacy_meta = store_b.note_meta_rows(sel, None, note_type_vocab="")
    assert legacy_meta.shape == (len(sel), 16 + 10)
    xs_a, xp_a = store_a.structured_rows(sel, kept_lists)
    xs_b, xp_b = store_b.structured_rows(sel, None)
    np.testing.assert_allclose(xs_a, xs_b, rtol=0, atol=1e-6)
    np.testing.assert_allclose(xp_a, xp_b, rtol=0, atol=1e-6)
    # ...which are the live featurizer's vectors of the thinned records
    rows_b = _records(thin, COHORTS[0])
    np.testing.assert_allclose(xs_b[0], np.asarray(patient_summary_vector(rows_b[0]), dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(xp_b[0], np.asarray(patient_presence_vector(rows_b[0]), dtype=np.float32), atol=1e-6)


def test_the_oracle_directory_is_never_read(cache, corpus, tiny_bert, tmp_path):
    _, out = corpus
    blind = tmp_path / "no_oracle"
    shutil.copytree(out, blind, ignore=shutil.ignore_patterns("oracle", "cache"))
    assert not (blind / "oracle").exists() and (out / "oracle").is_dir()
    cache_b = tmp_path / "cache_blind"
    rc.prepare_rich_cache(blind, cache_b, backbone_path=tiny_bert, device="cpu", monitor_cohorts=[COHORTS[1]],
                          batch_patients=4, log=lambda _m: None)
    for split in ("train", "monitor"):
        for f in sorted((cache / split).iterdir()):
            assert f.read_bytes() == (cache_b / split / f.name).read_bytes(), f.name
    # No latent-truth column may enter
    with pytest.raises(ValueError, match="latent-truth"):
        rc._check_columns(["age", "true_ite"], "x")


# ---------------------------------------------------------------------------
# Library record programs and Stream-C episodes


def _record_program(tag="fixture_record", effect="ses_barrier_score"):
    return {"schema": "causal_program_v1", "kind": "record", "cell": "primary",
            "requires": ["ecog", {"name": "ldh", "heavy_tailed": True}, effect],
            "treatment": {"op": "col", "name": "ecog"}, "outcome": {"op": "col", "name": "ldh"},
            "effect": {"op": "col", "name": effect}, "link": "logit",
            "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": "harm", "effect_size": 0.3},
            "meta": {"tag": tag}}


def _library(path: Path, stream_c=None) -> Path:
    raw = {"schema": "prior_library_v1", "round": 1, "name": "fixture",
           "grammar": json.loads(cp.DEFAULT_GRAMMAR_PATH.read_text()), "small_p": {"p_le_5": 0.1, "p_le_10": 0.2}}
    if stream_c is not None:
        raw["stream_c"] = stream_c
    path.write_text(json.dumps(raw))
    return path


def test_library_stream_c_section_is_checked_and_leaves_tabular_draws_unchanged(tmp_path):
    entry = {"name": "rec1", "weight": 2.0, "program": _record_program()}
    lib = load_library(_library(tmp_path / "a.json", {"record_program_prob": 0.3, "record_programs": [entry]}),
                       use_cache=False)
    plain = load_library(_library(tmp_path / "b.json"), use_cache=False)
    assert plain.stream_c == {"record_program_prob": 0.0, "record_programs": []}
    recs = library_record_programs(lib)
    assert lib.stream_c["record_program_prob"] == 0.3 and [r["name"] for r in recs] == ["rec1"]
    assert recs[0]["program_sha256"] == cp.program_sha256(_record_program())
    prior = PriorConfig()
    for seed in (0, 1, 2):
        a = sample_library_study(seed, 60, library=lib, prior=prior)
        b = sample_library_study(seed, 60, library=plain, prior=prior)
        assert np.array_equal(np.nan_to_num(a["X"], nan=-9.0), np.nan_to_num(b["X"], nan=-9.0))
        assert a["meta"]["program_sha256"] == b["meta"]["program_sha256"] if "program_sha256" in a["meta"] else True
        assert sample_library_program(lib, np.random.default_rng(seed)) == \
            sample_library_program(plain, np.random.default_rng(seed))
    bad = [
        {"record_program_prob": 0.2, "record_programs": []},
        {"record_program_prob": 0.2},
        {"record_program_prob": 0.2, "record_programs": [{**entry, "program": {**_record_program(), "kind": "tabular"}}]},
        {"record_program_prob": 0.2, "record_programs": [{**entry, "program": {**_record_program(), "meta": {}}}]},
        {"record_program_prob": 0.2, "record_programs": [entry, {**entry, "name": "rec2"}]},
        {"record_program_prob": 0.2, "record_programs": [entry, {**entry}]},
        {"record_program_prob": 0.2, "record_programs": [{**entry, "weight": 0}]},
        {"record_program_prob": 1.5, "record_programs": [entry]},
    ]
    for i, section in enumerate(bad):
        with pytest.raises(LibraryError):
            load_library(_library(tmp_path / f"bad{i}.json", section), use_cache=False)
    # A record program is never a named (tabular) macro
    raw = json.loads((tmp_path / "b.json").read_text())
    raw["grammar"]["macros"].append({"name": "burned", "weight": 0.1, "program": _record_program()})
    (tmp_path / "named.json").write_text(json.dumps(raw))
    with pytest.raises(LibraryError, match="stream_c.record_programs"):
        load_library(tmp_path / "named.json", use_cache=False)


def _stream_c_kwargs(lib, **kw):
    out = {"tabular_sampler": partial(sample_library_program, lib), "record_programs": library_record_programs(lib),
           "record_program_prob": lib.stream_c["record_program_prob"], "sent_km_k": 4, "num_km_k": 4,
           "lex_tfidf_dim": 6, "lex_tfidf_cand_vocab": 50}
    out.update(kw)
    return out


@pytest.mark.parametrize("outcome", ["binary", "continuous", "rmst"])
def test_unified_record_endpoints_reuse_the_documented_population(cache, outcome):
    from oci.tabular_pfn.program_prior import record_sampler

    lib = load_library("benchmarks/prior_rounds/library/unified_v1.json")
    store = rc.RichRecordsEpisodeStore(cache, "train")
    kwargs = {"tabular_sampler": record_sampler(lib), "sent_km_k": 4, "role_hint_prob": 1.,
              "continuous_outcome_prob": float(outcome == "continuous"),
              "survival_outcome_prob": float(outcome == "rmst"), "survival_estimand": "rmst"}
    ep = store.sample_episode(10, 5, 1, "cpu", obs_mode_override="documented", **kwargs)
    hidden = store.sample_episode(10, 5, 1, "cpu", obs_mode_override="notes_only", **kwargs)
    assert ep["meta"]["program_kind"] == "unified"
    assert ep["meta"]["outcome_type"] == outcome
    assert set(ep["meta"]["program_columns"]) <= set(store.documented_columns)
    assert ("event_ctx" in ep) == (outcome == "rmst")
    for key in ("t_ctx", "true_y0_q", "true_y1_q"):
        torch.testing.assert_close(ep[key], hidden[key])


def test_stream_c_episodes_take_library_mechanisms_over_documented_columns(cache, tmp_path):
    entry = {"name": "rec1", "weight": 1.0, "program": _record_program()}
    lib = load_library(_library(tmp_path / "lib.json", {"record_program_prob": 1.0, "record_programs": [entry]}),
                       use_cache=False)
    store = rc.RichRecordsEpisodeStore(cache, "train")
    rec_ep = store.sample_episode(10, 5, 1, "cpu", **_stream_c_kwargs(lib), obs_mode_override="longitudinal")
    assert rec_ep["meta"]["program_kind"] == "record" and rec_ep["meta"]["program_label"] == "rec1"
    assert rec_ep["meta"]["program_sha256"] == cp.program_sha256(_record_program())
    assert rec_ep["meta"]["program_columns"] == ["ecog", "ldh", "ses_barrier_score"]
    n_ctx, n_q = rec_ep["meta"]["n_ctx"], rec_ep["meta"]["n_q"]
    assert rec_ep["X_ctx"].shape[0] == n_ctx and rec_ep["X_q"].shape[0] == n_q
    # longitudinal: 220 structured + 64 presence + SentKM 4 + NumKM 4 + TF-IDF 6 + 48 rich timeline/cadence
    assert rec_ep["X_ctx"].shape[1] == 220 + 64 + 4 + 4 + 6 + nt.RICH_TIMELINE_DIM + 10
    assert torch.isfinite(rec_ep["true_y0_q"]).all() and set(rec_ep["t_ctx"].unique().tolist()) <= {0.0, 1.0}
    ns = rec_ep["note_stream_ctx"]
    assert ns.num_patients == n_ctx and ns.chunk_embs is not None and ns.note_type_ids is not None
    # The same seed and settings give the same episode; no record programs -> bound tabular programs
    again = store.sample_episode(10, 5, 1, "cpu", **_stream_c_kwargs(lib), obs_mode_override="longitudinal")
    assert torch.equal(torch.nan_to_num(again["X_ctx"], nan=-7.0), torch.nan_to_num(rec_ep["X_ctx"], nan=-7.0))
    tab_ep = store.sample_episode(10, 5, 1, "cpu", **_stream_c_kwargs(lib, record_program_prob=0.0),
                                  obs_mode_override="documented")
    assert tab_ep["meta"]["program_kind"] == "tabular_bound"
    assert set(tab_ep["meta"]["program_columns"]) <= set(store.documented_columns)
    assert tab_ep["meta"]["revealed_columns"] and set(tab_ep["meta"]["revealed_columns"]) <= set(store.documented_columns)
    # Thinned episodes rebuild the note stream from the retained notes and hide note-derived columns
    kept = [[0] for _ in range(6)]
    thin = store.sample_episode(12, 5, 1, "cpu", **_stream_c_kwargs(lib, record_program_prob=0.0),
                                kept_override=kept, sel_override=np.arange(6), obs_mode_override="documented")
    assert thin["note_stream_ctx"].note_lengths == [1] * thin["meta"]["n_ctx"]
    assert not set(thin["meta"]["revealed_columns"]) & rc.note_derived_documented_columns()
    nonote = store.sample_episode(12, 5, 1, "cpu", **_stream_c_kwargs(lib), obs_mode_override="notes_only",
                                  include_note_stream=False)
    assert nonote["note_stream_ctx"] is None and nonote["X_ctx"].shape[1] == 4 + 4 + 6 + nt.RICH_TIMELINE_DIM + 10
    # Without a library nothing assigns treatment
    assert store.sample_episode(10, 5, 1, "cpu", sent_km_k=4) is None



def test_host_note_streams_hold_the_device_stream_values(cache, tmp_path):
    entry = {"name": "rec1", "weight": 1.0, "program": _record_program()}
    lib = load_library(_library(tmp_path / "lib.json", {"record_program_prob": 1.0, "record_programs": [entry]}),
                       use_cache=False)
    store = rc.RichRecordsEpisodeStore(cache, "train")
    for mode in ("notes_only", "longitudinal"):
        dev = store.sample_episode(10, 5, 1, "cpu", **_stream_c_kwargs(lib), obs_mode_override=mode)
        host = store.sample_episode(10, 5, 1, "cpu", **_stream_c_kwargs(lib), obs_mode_override=mode,
                                    host_note_stream=True)
        assert torch.equal(torch.nan_to_num(dev["X_ctx"], nan=-7.0), torch.nan_to_num(host["X_ctx"], nan=-7.0))
        assert torch.equal(dev["t_ctx"], host["t_ctx"]) and torch.equal(dev["true_y1_q"], host["true_y1_q"])
        for part in ("note_stream_ctx", "note_stream_q"):
            a, b = dev[part], host[part]
            assert b.mention_ctx.dtype == torch.float16 and a.mention_ctx.dtype == torch.float32
            assert torch.equal(a.mention_ctx, b.mention_ctx.float())
            for name in ("note_embs", "note_times", "mention_vals", "mention_note_idx", "chunk_embs",
                         "chunk_note_idx", "note_type_ids"):
                assert torch.equal(getattr(a, name), getattr(b, name)), name
            assert a.note_days == b.note_days and a.note_lengths == b.note_lengths

def test_record_programs_reading_undocumented_columns_never_bind(cache, tmp_path):
    prog = _record_program(effect="hnscc_p16")
    store = rc.RichRecordsEpisodeStore(cache, "train")
    ep = store.sample_episode(10, 5, 1, "cpu", record_programs=[{"name": "x", "weight": 1.0, "program": prog}],
                              record_program_prob=1.0, sent_km_k=4)
    assert ep is None


def test_episode_mechanism_draws_the_patients_and_mechanism_of_sample_episode(cache, tmp_path):
    """The library profiler's Stream C layer reads ``episode_mechanism``; it must be the episode
    training samples, whatever the note thinning and observation mode do afterwards."""

    entry = {"name": "rec1", "weight": 1.0, "program": _record_program()}
    unreadable = {"name": "rec2", "weight": 1.0, "program": _record_program(effect="hnscc_p16")}
    lib = load_library(_library(tmp_path / "lib.json", {"record_program_prob": 0.5,
                                                        "record_programs": [entry, unreadable]}), use_cache=False)
    store = rc.RichRecordsEpisodeStore(cache, "train")
    kw = _stream_c_kwargs(lib)
    library_kw = {k: kw[k] for k in ("tabular_sampler", "record_programs", "record_program_prob")}
    seen = set()
    for seed in range(0, 48, 2):
        n_ctx = 2 + seed % 4
        for presence in (0.0, 0.9):
            ep = store.sample_episode(seed, n_ctx, 1, "cpu", **kw, note_presence_prob=presence,
                                      within_cohort_prob=0.5, include_note_stream=False)
            trace = {}
            mech = store.episode_mechanism(seed, n_ctx, 1, **library_kw, within_cohort_prob=0.5,
                                           note_presence_prob=presence, trace=trace)
            dgp = mech["dgp"]
            assert (ep is None) == (dgp is None)
            if ep is None:
                assert trace["reason"] in {"attempts_exhausted", "no_columns"}
                seen.add("skipped")
                continue
            assert np.array_equal(ep["sel"], mech["sel"]) and ep["meta"]["cohort_scope"] == mech["scope"]
            assert ep["meta"]["thin_mode"] == mech["thin_mode"]
            thinned = mech["thin_mode"] != "none"
            assert np.array_equal(mech["col_idx"], store.episode_columns(ep["sel"], thinned=thinned))
            assert mech["one_cohort"] == (len(np.unique(store.cohort_index[ep["sel"]])) == 1)
            if thinned:
                seen.add("thinned")
                assert not set(dgp["program_columns"]) & rc.note_derived_documented_columns()
            for key in ("program_kind", "program_label", "program_sha256", "bound_program_sha256", "program_tag",
                        "program_columns", "library_attempts", "is_null_hte"):
                assert ep["meta"][key] == dgp[key], key
            n = ep["meta"]["n_ctx"]
            assert torch.equal(ep["t_ctx"], torch.from_numpy(dgp["t"][:n]))
            assert torch.equal(ep["y_ctx"], torch.from_numpy(dgp["y"][:n]))
            assert torch.equal(ep["true_y0_q"], torch.from_numpy(dgp["p0"].astype(np.float32)[n:]))
            assert torch.equal(ep["true_y1_q"], torch.from_numpy(dgp["p1"].astype(np.float32)[n:]))
            assert torch.equal(ep["true_prop_q"], torch.from_numpy(dgp["true_prop"][n:].astype(np.float32)))
            assert trace["attempts"] == dgp["library_attempts"]
            assert trace["use_record"] == (dgp["program_kind"] == "record")
            # A record program whose columns are not all bindable is never drawn
            assert dgp["program_label"] != "rec2"
            seen.add(dgp["program_kind"])
            if trace["failures"].get("record_unreadable"):
                assert trace["record_fallback"] and dgp["program_kind"] == "tabular_bound"
    assert {"record", "tabular_bound", "thinned"} <= seen


def _fake_store(cohort_sizes, cancers):
    """A store holding only what patient selection reads."""
    store = object.__new__(rc.RichRecordsEpisodeStore)
    store.cohort_index = np.repeat(np.arange(len(cohort_sizes)), cohort_sizes)
    store.num_patients = int(sum(cohort_sizes))
    store.cohorts = [{"cohort": f"q{c}", "cancer": cancers[c]} for c in range(len(cohort_sizes))]
    store.cohort_to_indices = {c: np.flatnonzero(store.cohort_index == c) for c in range(len(cohort_sizes))}
    store.cancer_to_indices = {k: np.flatnonzero(np.isin(store.cohort_index, [c for c in range(len(cohort_sizes))
                                                                              if cancers[c] == k]))
                               for k in sorted(set(cancers))}
    return store


def test_oversized_requests_use_the_split_instead_of_the_largest_cohort():
    store = _fake_store([500] + [496] * 10, list("abcdefghijk"))
    for seed in range(60):
        sel, scope = store.select_patients(np.random.default_rng(seed), 800, 64, within_cohort_prob=1)
        assert scope == "split" and len(np.unique(sel)) == 864
    sel, scope = store.select_patients(np.random.default_rng(8), 20000, 64, within_cohort_prob=1)
    assert scope == "split" and len(sel) == store.num_patients


def test_pool_proposals_do_not_concentrate_on_the_largest_cohort():
    store = _fake_store([500, 600, 5200], ["a", "b", "c"])
    rng = np.random.default_rng(9)
    counts = np.zeros(3, dtype=int)
    for _ in range(3000):
        n = round(np.exp(rng.uniform(np.log(120), np.log(20000))))
        sel, scope = store.select_patients(rng, n, 64, 1)
        assert len(sel) == min(n + 64, store.num_patients)
        if scope.startswith("cohort:"):
            counts[store.cohort_index[sel[0]]] += 1
    assert counts.max() < 5 * counts.min()


def test_cohort_episodes_draw_from_cohorts_that_hold_the_request():
    """Only pools that can serve the full request supply single-cohort episodes."""
    store = _fake_store([250, 600, 1200, 5200], ["a", "b", "c", "d"])
    for n_ctx, allowed in ((100, {0, 1, 2, 3}), (800, {2, 3}), (3000, {3}), (6000, set())):
        used = set()
        for seed in range(400):
            sel, scope = store.select_patients(np.random.default_rng(seed), n_ctx, 128, within_cohort_prob=1.0)
            if scope.startswith("cohort:"):
                c = int(np.unique(store.cohort_index[sel])[0])
                used.add(c)
                assert len(sel) == min(n_ctx + 128, 5200)
        assert used == allowed, (n_ctx, used)


def test_record_programs_read_only_bindable_columns_and_fall_back_to_tabular(cache, tmp_path):
    store = rc.RichRecordsEpisodeStore(cache, "train")
    lib = load_library(_library(tmp_path / "lib.json"), use_cache=False)
    sampler = partial(sample_library_program, lib)
    disease = [{"name": "d0", "weight": 1.0, "program": _record_program(effect="disease_0")}]
    sel = np.arange(store.num_patients)
    # A multi-cohort episode reads no disease slot: the record path falls back to a tabular program
    contract_only = store.episode_columns(sel)[:store.n_contract]
    trace = {}
    dgp = store._program_outcomes(sel, contract_only, np.random.default_rng(0), sampler, disease, 1.0, trace=trace)
    assert dgp["program_kind"] == "tabular_bound" and trace["record_fallback"] and not trace["use_record"]
    assert trace["failures"]["record_unreadable"] == 1
    trace = {}
    assert store._program_outcomes(sel, contract_only, np.random.default_rng(0), None, disease, 1.0,
                                   trace=trace) is None
    assert trace["reason"] == "no_sampler" and trace["failures"]["record_unreadable"] == 1
    # An all-missing (or constant) slot is not bindable, so no record program reads it
    j = store.documented_columns.index("disease_0")
    full = store.episode_columns(sel)
    store.documented = np.array(store.documented, copy=True)
    store.documented[:, j] = 1.0
    for seed in range(5):
        dgp = store._program_outcomes(sel, full, np.random.default_rng(seed), sampler, disease, 1.0)
        assert dgp["program_kind"] == "tabular_bound"
    store.documented[:, j] = np.nan
    trace = {}
    dgp = store._program_outcomes(sel, full, np.random.default_rng(0), sampler, disease, 1.0, trace=trace)
    assert dgp["program_kind"] == "tabular_bound" and trace["record_fallback"]


def test_note_thinning_follows_its_probability_and_hides_note_derived_columns(cache):
    store = rc.RichRecordsEpisodeStore(cache, "train")
    lib_rng_free = {"within_cohort_prob": 0.0}
    for p in (0.0, 0.35, 1.0):
        modes = [store.episode_mechanism(2 * s, 4, 1, note_presence_prob=p, **lib_rng_free)["thin_mode"]
                 for s in range(400)]
        thinned = np.mean([m != "none" for m in modes])
        assert abs(thinned - p) < 0.07
        if p > 0:
            mcar = np.mean([m == "mcar" for m in modes]) / thinned
            assert abs(mcar - 0.375) < 0.12
    sel = np.arange(store.num_patients)
    names = [store.documented_columns[j] for j in store.episode_columns(sel, thinned=True)]
    assert not set(names) & rc.note_derived_documented_columns()
    assert set(store.documented_columns) - set(names) == rc.note_derived_documented_columns()


def test_longitudinal_episodes_carry_the_structured_events_of_their_records(cache, corpus, tmp_path):
    from oci.longitudinal.events import cross_modal_presence_vector

    _, out = corpus
    lib = load_library(_library(tmp_path / "lib.json"), use_cache=False)
    store = rc.RichRecordsEpisodeStore(cache, "train")
    by_pid = {f"{COHORTS[0]}:{r['patient_id']}": r for r in _records(out, COHORTS[0])}
    sel = np.arange(store.num_patients)
    ep = store.sample_episode(4, 5, 1, "cpu", **_stream_c_kwargs(lib, record_program_prob=0.0), sel_override=sel,
                              obs_mode_override="longitudinal")
    rows = ep["rows_ctx"] + ep["rows_q"]
    assert len(ep["rows_ctx"]) == ep["meta"]["n_ctx"] and len(rows) == len(sel)
    for p_idx, row in zip(sel, rows):
        rec = by_pid[store.patient_ids[p_idx]]
        for key in rc.STRUCTURED_KEYS:
            assert row[key] == json.loads(json.dumps(list(rec.get(key) or ()))), key
        assert [n["day_from_index"] for n in row["notes"]] == [float(n["day_from_index"]) for n in rec["notes"]
                                                               if n.get("text")]
        assert cross_modal_presence_vector(row) == pytest.approx(cross_modal_presence_vector(rec))
        assert not any(str(k).startswith(rc.FORBIDDEN_PREFIXES) for k in row)
    # Thinned rows hold the retained notes' days; other modes and the opt-out carry no rows
    kept = [[0] for _ in sel]
    thin = store.sample_episode(4, 5, 1, "cpu", **_stream_c_kwargs(lib, record_program_prob=0.0), sel_override=sel,
                                kept_override=kept, obs_mode_override="longitudinal")
    assert all(len(r["notes"]) == 1 for r in thin["rows_ctx"] + thin["rows_q"])
    for mode in ("notes_only", "documented"):
        other = store.sample_episode(4, 5, 1, "cpu", **_stream_c_kwargs(lib, record_program_prob=0.0),
                                     sel_override=sel, obs_mode_override=mode)
        assert other["rows_ctx"] is None and other["rows_q"] is None
    off = store.sample_episode(4, 5, 1, "cpu", **_stream_c_kwargs(lib, record_program_prob=0.0), sel_override=sel,
                               obs_mode_override="longitudinal", include_structured_rows=False)
    assert off["rows_ctx"] is None
    assert torch.equal(torch.nan_to_num(off["X_ctx"], nan=-7.0), torch.nan_to_num(ep["X_ctx"], nan=-7.0))


def test_keyed_sentkm_and_numkm_fit_each_distinct_context_text_once_as_the_live_featurizer():
    from oci.longitudinal.mmai_v23 import project_cached_sent_km
    from oci.longitudinal.model import _fit_sentence_concepts
    from oci.longitudinal.multimodal_pfn import slice_sentence_batch
    from oci.longitudinal.note_numbers import (
        NumberMentionBatch,
        fit_and_project_num_km,
        project_cached_num_km,
        slice_number_mention_batch,
    )

    g = torch.Generator().manual_seed(5)
    n_pat, n_ctx, dim = 12, 9, 16
    uniq = torch.nn.functional.normalize(torch.randn(60, dim, generator=g), dim=-1)
    # Every patient repeats one boilerplate text and one copied paragraph many times
    flat, pids = [], []
    for p in range(n_pat):
        own = torch.randint(2, 60, (int(torch.randint(3, 9, (1,), generator=g)),), generator=g).tolist()
        items = own + [0] * 30 + [1] * 12
        flat += items
        pids += [p] * len(items)
    flat_t, pids_t = torch.tensor(flat), torch.tensor(pids)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(pids, minlength=n_pat))]).astype(np.int64)
    sent_mm = uniq[flat_t].numpy()
    keys = flat_t.numpy().astype(np.uint64)
    ctx_idx, q_idx = np.arange(n_ctx), np.arange(n_ctx, n_pat)
    sb = SentenceBatch(unique_embs=uniq, flat_idx=flat_t, patient_ids=pids_t, num_patients=n_pat)
    ctx_sb, q_sb = slice_sentence_batch(sb, 0, n_ctx), slice_sentence_batch(sb, n_ctx, n_pat)
    for max_pool in (4096, 16):
        cents, _, _ = _fit_sentence_concepts(ctx_sb, 6, max_pool=max_pool)
        want_c, want_q = _project_sentence_maxsim(ctx_sb, cents), _project_sentence_maxsim(q_sb, cents)
        got_c, got_q = project_cached_sent_km(sent_mm, offsets, ctx_idx, q_idx, 6, torch.device("cpu"),
                                              max_pool=max_pool, chunk_patients=4, unit_keys=keys)
        torch.testing.assert_close(got_c, want_c, rtol=0, atol=1e-5)
        torch.testing.assert_close(got_q, want_q, rtol=0, atol=1e-5)
    # Mentions: a lab line copied into every note is one weighted anchor
    vals = torch.rand(len(flat), generator=g) * 10
    pos = torch.rand(len(flat), generator=g)
    nb = NumberMentionBatch(unique_embs=uniq, flat_emb_idx=flat_t, values=vals, patient_ids=pids_t, note_pos=pos,
                            note_idx=torch.zeros(len(flat), dtype=torch.long), num_patients=n_pat)
    want_c, want_q = fit_and_project_num_km(slice_number_mention_batch(nb, 0, n_ctx),
                                            slice_number_mention_batch(nb, n_ctx, n_pat), 5, tau=0.5)
    got_c, got_q = project_cached_num_km(sent_mm, vals.numpy(), pos.numpy(), offsets, ctx_idx, q_idx, 5,
                                         torch.device("cpu"), tau=0.5, chunk_patients=4, mention_keys=keys)
    torch.testing.assert_close(got_c, want_c, rtol=0, atol=1e-4, equal_nan=True)
    torch.testing.assert_close(got_q, want_q, rtol=0, atol=1e-4, equal_nan=True)
    # Without keys (the mmai_v23 stores) the legacy fits are unchanged
    legacy_c, _ = project_cached_num_km(sent_mm, vals.numpy(), pos.numpy(), offsets, ctx_idx, q_idx, 5,
                                        torch.device("cpu"), tau=0.5, chunk_patients=4)
    assert legacy_c.shape == got_c.shape


# ---------------------------------------------------------------------------
# Stream A: chunk stream, rich timeline, and the note-day shift


@pytest.fixture(scope="module")
def v23_cache(tmp_path_factory):
    from oci.longitudinal.mmai_v23 import prepare_v23_cache
    from tests.test_mmai_v23 import _build_mock_v23_corpus
    from tests.test_mmai_v23 import _make_tiny_bert as _make_tiny_v23_bert

    root = tmp_path_factory.mktemp("v23_rich")
    bert_dir = _make_tiny_v23_bert(root)
    notes_pq, meta_pq, ext_root, manifest_path, _ = _build_mock_v23_corpus(root)
    cache_dir = root / "cache"
    prepare_v23_cache(output_dir=cache_dir, notes_parquet=notes_pq, meta_parquet=meta_pq, extraction_source=ext_root,
                      backbone_path=bert_dir, tinyoncbert_manifest=manifest_path, include_seen_train=False,
                      max_sentences_per_patient=320, sent_batch_size=32, sent_max_length=64, flush_patients=16,
                      device="cpu", num_io_threads=2)
    return cache_dir


def test_stream_a_rich_options_and_note_day_shift(v23_cache):
    from oci.longitudinal.mmai_v23 import MMAIv23EpisodeStore

    store = MMAIv23EpisodeStore(v23_cache, split="train_unseen")
    kw = {"n_ctx": 20, "n_q": 5, "device": "cpu", "sent_km_k": 4, "num_km_k": 4, "include_note_stream": True,
          "include_note_cadence": True, "notes_only_prob": 1.0}
    legacy = store.sample_episode(seed=40, **kw)
    rich = store.sample_episode(seed=40, include_chunk_stream=True, note_type_vocab=nt.NOTE_TYPE_VOCAB, **kw)
    assert legacy["note_stream_ctx"].chunk_embs is None and legacy["note_stream_ctx"].note_type_ids is None
    ns = rich["note_stream_ctx"]
    assert ns.chunk_embs is not None and len(ns.chunk_embs) == len(ns.chunk_note_idx)
    assert bool((ns.chunk_note_idx[1:] >= ns.chunk_note_idx[:-1]).all())
    assert len(ns.note_type_ids) == len(ns.note_embs) and set(ns.note_type_ids.tolist()) <= set(range(-1, 15))
    # Rich timeline replaces the 16 legacy columns; the other draws are the same
    assert rich["X_ctx"].shape[1] == legacy["X_ctx"].shape[1] - 16 + nt.RICH_TIMELINE_DIM
    assert torch.equal(rich["t_ctx"], legacy["t_ctx"]) and torch.equal(rich["true_y1_q"], legacy["true_y1_q"])
    # The day shift moves every patient's notes back by one gap and leaves the other draws unchanged
    gaps = np.array([3.0, 30.0, 90.0])
    shifted = store.sample_episode(seed=40, note_day_shift_gaps=gaps, **kw)
    assert torch.equal(shifted["t_ctx"], legacy["t_ctx"]) and torch.equal(shifted["y_ctx"], legacy["y_ctx"])
    for d_new, d_old in zip(shifted["note_stream_ctx"].note_days, legacy["note_stream_ctx"].note_days):
        if d_old:
            delta = {round(a - b, 4) for a, b in zip(d_old, d_new)}
            assert len(delta) == 1 and delta.pop() in set(gaps)
            assert max(d_new) < 0
    # SentKM, NumKM, and the timeline are unchanged; note times and cadence follow the shift
    n_sk = 4 + 4
    assert torch.equal(torch.nan_to_num(shifted["X_ctx"][:, :n_sk + 16], nan=-7.0),
                       torch.nan_to_num(legacy["X_ctx"][:, :n_sk + 16], nan=-7.0))
    assert not torch.equal(shifted["note_stream_ctx"].note_times, legacy["note_stream_ctx"].note_times)
    with pytest.raises(ValueError):
        store.sample_episode(seed=40, note_day_shift_gaps=np.array([-1.0]), **kw)
    with pytest.raises(ValueError):
        store.sample_episode(seed=40, note_type_vocab="bogus", **kw)



def test_stream_a_host_note_streams_hold_the_device_stream_values(v23_cache):
    from oci.longitudinal.mmai_v23 import MMAIv23EpisodeStore

    store = MMAIv23EpisodeStore(v23_cache, split="train_unseen")
    kw = {"n_ctx": 20, "n_q": 5, "device": "cpu", "sent_km_k": 4, "num_km_k": 4, "include_note_stream": True,
          "include_note_cadence": True, "notes_only_prob": 1.0, "note_presence_prob": 1.0,
          "include_chunk_stream": True, "note_type_vocab": nt.NOTE_TYPE_VOCAB}
    for seed in (40, 41, 42):
        dev = store.sample_episode(seed=seed, **kw)
        host = store.sample_episode(seed=seed, host_note_stream=True, **kw)
        assert torch.equal(torch.nan_to_num(dev["X_ctx"], nan=-7.0), torch.nan_to_num(host["X_ctx"], nan=-7.0))
        for part in ("note_stream_ctx", "note_stream_q"):
            a, b = dev[part], host[part]
            if len(b.mention_ctx):
                assert b.mention_ctx.dtype == torch.float16
            for name in ("note_embs", "note_times", "mention_ctx", "mention_vals", "chunk_embs", "note_type_ids"):
                assert torch.equal(getattr(a, name), getattr(b, name)), name
            assert torch.equal(a.mention_note_idx.cpu(), b.mention_note_idx.cpu())
            assert a.note_days == b.note_days and a.note_lengths == b.note_lengths

# ---------------------------------------------------------------------------
# Training integration


def test_trainer_refuses_stream_c_without_a_library_or_cache(tmp_path):
    with pytest.raises(ValueError, match="rich_cache_dir"):
        mm.train_multimodal_pfn(run_dir=tmp_path / "r", tabular_init_dir=tmp_path, backbone_path=tmp_path,
                                rich_prob=0.25)
    with pytest.raises(ValueError, match="v23_note_day_shift"):
        mm.train_multimodal_pfn(run_dir=tmp_path / "r", tabular_init_dir=tmp_path, backbone_path=tmp_path,
                                v23_note_day_shift=True)


def test_resume_defaults_cover_every_added_train_argument():
    args, _ = mm.parse_train_args(["train", "--run-dir", "/tmp/x", "--preset", "MultimodalTabularPFN_2026-12-09"])
    added = {k for k in vars(args) if k.startswith("rich_")} | {"note_chunk_pooling", "note_type_embedding",
                                                                 "v23_note_day_shift", "host_note_stream",
                                                                 "encoder_grad_patients", "simulated_max_context",
                                                                 "eval_large_context_size", "eval_large_studies"}
    for key in added:
        assert key in mm._ADDED_TRAIN_ARG_DEFAULTS, key
        assert mm._ADDED_TRAIN_ARG_DEFAULTS[key] == getattr(args, key), key
    # The round-1 recipe reads the rich cache; its path is resolved like the other preset paths
    r1, _ = mm.parse_train_args(["train", "--run-dir", "/tmp/x", "--preset", "MultimodalTabularPFN_programs_round01"])
    assert Path(r1.rich_cache_dir).is_absolute() and r1.feature_preset == RICH
    assert r1.note_chunk_pooling and r1.note_type_embedding and r1.v23_note_day_shift


def test_tier_registry_has_disjoint_rich_records_seeds():
    from oci.evaluation.tiers import TierRegistry

    reg = TierRegistry.load()
    reg.assert_disjoint()
    assert mm._rich_selection_seed() == reg.base_seed("rich_records", "selection")
    sel = reg.seed_range("rich_records", "selection")
    final = reg.seed_range("rich_records", "validation_final")
    assert sel[1] < final[0]
    # Training seeds are even, monitor seeds odd; the Stage-3 training stream is registered
    assert all(s % 2 == 1 for s in reg.episode_seeds("rich_records", "selection", 4))
    from oci.evaluation.tiers import TierViolation, TrainingStream

    low, high, parity = TrainingStream("rich_records", seed=42, steps=5_000).seed_range()
    assert parity == 0 and low == 2 * (42 * 100_000 + 1)
    reg.assert_disjoint([TrainingStream("rich_records", seed=42, steps=5_000),
                         TrainingStream("mmai_v23", seed=42, steps=5_000)])
    with pytest.raises(TierViolation, match="256"):
        reg.episode_seeds("rich_records", "selection", 257)


def test_trainer_refuses_stream_probabilities_above_one(tmp_path):
    with pytest.raises(ValueError, match="at most 1"):
        mm.train_multimodal_pfn(run_dir=tmp_path / "r", tabular_init_dir=tmp_path, backbone_path=tmp_path,
                                rich_cache_dir=tmp_path, rich_prob=0.6, multimodal_prob=0.5)


def test_stage3_trains_on_stream_c_and_checks_it_on_resume(cache, tmp_path):
    from oci.tabular_pfn.model import SparseTabularCausalPFN
    from oci.tabular_pfn.training import save_tabular_checkpoint
    from tests.test_multimodal_pfn import _tiny_v4_config

    manifest = rc.load_rich_manifest(cache)
    tab_dir = tmp_path / "tab"
    save_tabular_checkpoint(tab_dir / "checkpoint.pt", SparseTabularCausalPFN(_tiny_v4_config()), None, 5,
                            {"mock": True}, PriorConfig(design_split="train", min_features=12, max_features=18))
    entry = {"name": "rec1", "weight": 1.0, "program": _record_program()}
    lib = _library(tmp_path / "lib.json", {"record_program_prob": 0.5, "record_programs": [entry]})
    feat = replace(mm.EXPLICIT_FEATURE_PRESETS[RICH], sent_km_k=4, num_km_k=4, lex_tfidf_dim=6, sent_batch_size=16)
    kwargs = {
        "run_dir": tmp_path / "run", "tabular_init_dir": tab_dir, "backbone_path": manifest["backbone_path"],
        "design_bank_path": None, "prior_library": lib,
        "model_cfg": mm.MultimodalPFNConfig(learned_temporal_dim=4, event_width=32, event_layers=1, event_heads=4,
                                            enable_note_numeric_stream=True, note_chunk_pooling=True,
                                            note_type_embedding=True),
        "feature_cfg": feat, "steps": 2, "grad_accum_steps": 2, "multimodal_prob": 0.0, "rich_cache_dir": cache,
        "rich_prob": 1.0, "rich_min_context": 4, "rich_max_context": 4, "rich_query_size": 1, "rich_eval_studies": 0,
        "save_every": 1, "eval_every": 100, "eval_studies": 0, "tabular_eval_studies": 0, "num_workers": 1,
        "device": "cpu", "precision": "fp32",
    }
    assert mm.train_multimodal_pfn(**kwargs)["step"] == 2
    records = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in records if r["event"] == "train"]
    assert len(train) == 2 and all(r["rich_loss"] is not None or r["rich_skipped"] == 2 for r in train)
    assert any(r["rich_loss"] is not None for r in train) and all(r["mm_loss"] is None for r in train)
    model, saved = mm.load_multimodal_pfn_run(tmp_path / "run", device="cpu", backbone_override=manifest["backbone_path"])
    assert saved["settings"]["rich_prob"] == 1.0
    assert saved["settings"]["rich_cache_manifest_sha256"] == rc._sha256_bytes((cache / "manifest.json").read_bytes())
    assert model.model_cfg.note_chunk_pooling and model.feature_cfg.note_chunk_stream
    # The monitor runs on the held-out cache split
    store = rc.RichRecordsEpisodeStore(cache, "monitor")
    ev = rc.evaluate_on_rich(model, store, studies=2, context_size=4, query_size=1, seed=991001,
                             episode_kwargs=_stream_c_kwargs(load_library(lib, use_cache=False)))
    assert ev["studies"] + ev["skipped"] == 2
    # Longitudinal episodes reach the temporal encoder with their structured rows, others without
    calls = []
    enc = model.temporal_encoder
    orig_forward = enc.forward
    enc.forward = lambda rows, note_stream=None: (calls.append(rows is not None), orig_forward(rows, note_stream))[1]
    try:
        for mode, want in (("longitudinal", True), ("notes_only", False)):
            calls.clear()
            ev = rc.evaluate_on_rich(model, store, studies=2, context_size=4, query_size=1, seed=991001,
                                     episode_kwargs=_stream_c_kwargs(load_library(lib, use_cache=False),
                                                                     obs_mode_override=mode))
            assert ev["studies"] > 0 and calls and all(c == want for c in calls)
    finally:
        del enc.forward
    # A resume with another Stream-C mixture is refused
    with pytest.raises(ValueError, match="resume settings differ"):
        mm.train_multimodal_pfn(**{**kwargs, "steps": 3, "rich_prob": 0.5})
    # Longitudinal-only Stream C trains through the structured rows, and the Stream-C monitor
    # runs on its own when the other monitors have no studies
    run2 = tmp_path / "run_long"
    assert mm.train_multimodal_pfn(**{**kwargs, "run_dir": run2, "steps": 1, "rich_notes_only_prob": 0.0,
                                      "rich_longitudinal_prob": 1.0, "rich_eval_studies": 2,
                                      "eval_every": 1})["step"] == 1
    recs = [json.loads(line) for line in (run2 / "metrics.jsonl").read_text().splitlines()]
    evals = [r for r in recs if r["event"] == "eval"]
    assert evals and all(r["eval_cate_rmse"] is None and r["rich_studies"] is not None for r in evals)
    assert any(r["rich_loss"] is not None for r in recs if r["event"] == "train")
    # Large contexts: host note streams, partial encoder gradients, and the large-context monitor
    # (on the Stream-C eval split, here alone)
    run3 = tmp_path / "run_large"
    assert mm.train_multimodal_pfn(**{**kwargs, "run_dir": run3, "steps": 1, "host_note_stream": True,
                                      "encoder_grad_patients": 1, "eval_large_context_size": 5,
                                      "eval_large_studies": 2, "eval_every": 1})["step"] == 1
    recs = [json.loads(line) for line in (run3 / "metrics.jsonl").read_text().splitlines()]
    evals = [r for r in recs if r["event"] == "eval"]
    assert evals and all(r["eval_large_source"] == "rich" and r["eval_large_context_size"] == 5 for r in evals)
    assert all(r["eval_large_studies"] is not None and "rich_studies" not in r for r in evals)
    assert all(r["eval_large_mean_n_ctx"] == 5 and r["eval_large_seed"] != 991001 for r in evals)
    assert any(r["rich_loss"] is not None for r in recs if r["event"] == "train")
    _, saved3 = mm.load_multimodal_pfn_run(run3, device="cpu", backbone_override=manifest["backbone_path"])
    assert saved3["settings"]["host_note_stream"] is True and saved3["settings"]["encoder_grad_patients"] == 1
    assert "host_note_stream" not in saved["settings"]


def test_anchor_pool_gathers_only_selected_rows_even_with_tied_counts():
    from oci.longitudinal.note_numbers import _keyed_anchor_pool

    data = np.arange(200, dtype=np.float16).reshape(100, 2)

    class Table:
        def __getitem__(self, rows):
            assert len(rows) == 8
            return data[rows]

    keys = np.arange(100) % 40
    weights = torch.log1p(torch.bincount(torch.from_numpy(keys)).float())
    top = weights.topk(4).indices
    rest = torch.tensor([i for i in range(40) if i not in top])
    reference = torch.cat((top, rest[torch.linspace(0, len(rest) - 1, 4).long()]))
    pool, w = _keyed_anchor_pool(Table(), np.array([0, 100]), [0], keys, 8, "cpu")
    assert torch.equal(pool, torch.from_numpy(data).float()[reference])
    assert torch.equal(w, weights[reference])


def test_censoring_after_heavy_capture_uses_only_visible_counts(cache, tmp_path, monkeypatch):
    from oci.longitudinal import record_capture
    from oci.tabular_pfn import prior

    entry = {"name": "rec", "weight": 1.0, "program": _record_program()}
    lib = load_library(_library(tmp_path / "lib.json", {"record_program_prob": 1.0, "record_programs": [entry]}),
                       use_cache=False)
    store = rc.RichRecordsEpisodeStore(cache, "train")
    kw = _stream_c_kwargs(lib, obs_mode_override="longitudinal", survival_outcome_prob=1.0, survival_estimand="rmst")
    scores = []
    convert = prior.convert_study_outcome

    def check(*args, **kwargs):
        scores.append(kwargs["censor_score"])
        return convert(*args, **kwargs)

    monkeypatch.setattr(prior, "convert_study_outcome", check)
    counts = [0, 1, 2, 3, 4, 0]

    def partial(store, sel, kept, rng):
        n = len(sel)
        assert all(k <= store.note_lengths[p] for k, p in zip(counts, sel, strict=True))
        feeds = {name: np.ones(n) for name in rc.STRUCTURED_KEYS}
        return record_capture.Capture("limited_feeds", np.full(n, 365), [list(range(k)) for k in counts], feeds)

    monkeypatch.setattr(record_capture, "draw_capture", partial)
    ep = store.sample_episode(3, 5, 1, "cpu", capture_prob=1, **kw)
    assert ep["meta"]["outcome_type"] == "rmst"
    v = np.log1p(counts)
    np.testing.assert_allclose(scores[-1], (v - v[:5].mean()) / v[:5].std())
    assert np.tanh(scores[-1][:5]).std() > .5

    counts[:] = [0] * 6
    ep = store.sample_episode(3, 5, 1, "cpu", capture_prob=1, **kw)
    v = np.log1p([sum(len(row[k]) for k in rc.STRUCTURED_KEYS) for row in ep["rows_ctx"] + ep["rows_q"]])
    assert v[:5].std() > 0
    np.testing.assert_allclose(scores[-1], (v - v[:5].mean()) / v[:5].std())


def test_capture_is_downstream_and_rebuilds_every_channel(cache, tmp_path):
    from oci.longitudinal.record_capture import PROFILES

    entry = {"name": "rec", "weight": 1.0, "program": _record_program()}
    lib = load_library(_library(tmp_path / "lib.json", {"record_program_prob": 1.0, "record_programs": [entry]}),
                       use_cache=False)
    store = rc.RichRecordsEpisodeStore(cache, "train")
    kw = _stream_c_kwargs(lib, obs_mode_override="longitudinal")
    seen = set()
    for seed in range(80):
        partial_ep = store.sample_episode(seed, 5, 1, "cpu", capture_prob=1, **kw)
        seen.add(partial_ep["meta"]["capture"])
        full = store.sample_episode(seed, 5, 1, "cpu", **kw)
        assert full["meta"]["capture"] == "reference"
        assert full["meta"]["bound_program_sha256"] == partial_ep["meta"]["bound_program_sha256"]
        for k in ("sel", "t_ctx", "y_ctx", "true_y0_q", "true_y1_q", "true_prop_q"):
            np.testing.assert_array_equal(partial_ep[k], full[k])
        assert partial_ep["meta"]["notes_retained"] < 1
        rows = partial_ep["rows_ctx"] + partial_ep["rows_q"]
        x = torch.cat([partial_ep["X_ctx"], partial_ep["X_q"]]).numpy()
        original = full["rows_ctx"] + full["rows_q"]
        for i, row in enumerate(rows):
            np.testing.assert_allclose(x[i, :220], patient_summary_vector(row), rtol=1e-6)
            np.testing.assert_allclose(x[i, 220:284], patient_presence_vector(row), rtol=1e-6)
            assert row["notes"] == [original[i]["notes"][j] for j in partial_ep["kept"][i]]
            for key in rc.STRUCTURED_KEYS:
                for j, event in enumerate(row[key]):
                    gap = None if not j else (event["day_from_index"] - row[key][j - 1]["day_from_index"]) / 365.25
                    assert event["delta_years"] == gap
        # For a fixed note subset every text feature should agree with the unaugmented featurizer.
        other = store.sample_episode(seed, 5, 1, "cpu", kept_override=partial_ep["kept"], **kw)
        for field in ("X_ctx", "X_q"):
            torch.testing.assert_close(partial_ep[field][:, 284:], other[field][:, 284:], equal_nan=True)
        if seen == set(PROFILES):
            break
    assert seen == set(PROFILES)
    documented = store.sample_episode(3, 5, 1, "cpu", capture_prob=1,
                                      **_stream_c_kwargs(lib, obs_mode_override="documented"))
    assert documented["meta"]["capture"] == "reference"


def test_split_balances_unequal_cohorts_and_preserves_large_single_studies():
    store = _fake_store([500] * 10 + [25000] * 2, [str(i) for i in range(12)])
    rng = np.random.default_rng(98)
    sel, scope = store.select_patients(rng, 4800, 120, 0)
    assert scope == "split" and len(np.unique(sel)) == 4920
    np.testing.assert_array_equal(np.bincount(store.cohort_index[sel]), np.full(12, 410))
    assert len(set(store.cohort_index[sel[-120:]])) > 1
    for _ in range(15):
        sel, scope = store.select_patients(rng, 20000, 128, 1)
        assert scope != "split" and len(np.unique(sel)) == 20128


@pytest.mark.parametrize("fused", [False, True])
def test_capture_and_thinning_disjoint_and_head_frozen(cache, tmp_path, fused):
    store = rc.RichRecordsEpisodeStore(cache, "train")
    entry = {"name": "rec", "weight": 1.0, "program": _record_program()}
    lib = load_library(_library(tmp_path / "lib.json", {"record_program_prob": 1.0, "record_programs": [entry]}),
                       use_cache=False)
    opts = dict(note_presence_prob=0.35, capture_prob=0.65, notes_only_prob=0.,
                longitudinal_prob=float(not fused), longitudinal_documented_prob=float(fused))
    seen = set()
    for seed in range(12):
        ep = store.sample_episode(seed, 5, 1, "cpu", **_stream_c_kwargs(lib), **opts)
        meta = ep["meta"]
        captured = meta["capture"] != "reference"
        assert captured == store.episode_mechanism(seed, 5, 1, **opts)["captured"]
        assert captured == (meta["thin_mode"] == "none")
        assert mm._detach_rich_head(meta, False) == captured
        seen.add(captured)
    assert seen == {True, False}
    with pytest.raises(ValueError, match="summing"):
        store.episode_mechanism(3, 5, 1, note_presence_prob=0.4, capture_prob=0.7)


def test_visible_documented_counts_and_measurements():
    from oci.longitudinal.captured_documented import captured_documented_row

    def lab(day, platelets, ldh, anc):
        return {"day_from_index": day, "results": [
            {"component": name, "value": value}
            for name, value in (("platelets", platelets), ("ldh", ldh), ("neutrophils_abs", anc))
        ]}

    def form(day, fatigue, pain):
        return {"day_from_index": day, "responses": [
            {"symptom": "fatigue", "attribute": "severity", "score": fatigue},
            {"symptom": "fatigue", "attribute": "interference", "score": 0},
            {"symptom": "general_pain", "attribute": "severity", "score": pain},
        ]}

    row = {
        "notes": [{"day_from_index": d} for d in [-366, -181, -180, -20, -15, -10, -9]],
        "encounters": [
            {"day_from_index": -370, "setting": "inpatient"},
            {"day_from_index": -91, "setting": "emergency"},
            {"day_from_index": -90, "setting": "emergency", "icd10cm": ["E11.9", "Z59.82"]},
            {"day_from_index": -20, "setting": "inpatient"},
            {"day_from_index": -10, "setting": "outpatient"},
        ],
        "labs": [lab(-181, 20, 100, 9), lab(-61, 45, 150, 2), lab(-10, 95, 300, 4)],
        "vitals": [{"day_from_index": d, "weight_kg": w} for d, w in ((-181, 55), (-100, 70), (-10, 63))],
        "pros": [form(-370, 4, 4), form(-70, 1, 2), form(-10, 3, 0)],
    }
    kinds = ["portal", "social_work", "portal", "nursing", "telephone", "social_work", "nursing"]
    types = [nt.NOTE_TYPES.index(t) for t in kinds]
    got = captured_documented_row(row, types)
    expected = {
        "note_count_180": 5, "note_burst_14d": 4, "phone_contact_count_180": 2, "portal_message_count_180": 1,
        "nursing_contact_count_180": 2, "social_work_note_count_180": 1, "ed_visits_90": 1, "days_since_discharge": 20,
        "diabetes": 1, "transport_barrier": 1, "weight_kg": 63, "weight_change_180": -10, "platelets": 95, "platelet_band": 1,
        "platelet_nadir_180": 45, "anc": 4, "anc_cv_180": 1 / 3, "ldh": 300, "log_ldh_ratio": np.log(1.2),
        "ldh_jump_60": np.log(2), "lab_burst_14d": 1, "lab_cadence_ratio": 1.5 / 0.7, "cross_modal_burst_7d": 6,
        "pro_count_180": 2, "pro_fatigue": 3, "pro_fatigue_slope": 1, "pro_pain_mean": 1, "pro_recency_days": 10,
        "has_pro_modality": 1, "pro_dropoff_60d": 0.5, "pro_completion_rate": 0.4, "pro_burst_14d": 1,
    }
    for name, value in expected.items():
        assert got[name] == pytest.approx(value), name
    for name in ("ecog", "age", "triage_call_count_90", "days_since_triage_call", "ckd", "pro_dyspnea_mean",
                 "crcl", "calvert_term", "creatinine", "disease_0"):
        assert np.isnan(got.get(name, np.nan)), name
    # Unclassified notes affect totals but cannot establish type-specific counts.
    types[-1] = -1
    unknown = captured_documented_row(row, types)
    assert unknown["note_count_180"] == 5 and "nursing_contact_count_180" not in unknown
    empty = captured_documented_row({key: [] for key in row}, [])
    assert empty["note_count_180"] == empty["pro_count_180"] == empty["has_pro_modality"] == 0
    assert empty["cross_modal_burst_7d"] == 0
    for name in ("platelets", "weight_kg", "platelet_nadir_180", "pro_fatigue",
                 "days_since_discharge", "diabetes"):
        assert name not in empty
    assert empty["pro_completion_rate"] == 0
    assert empty["lab_cadence_ratio"] == 1.0
    sparse = ("ldh_jump_60", "anc_cv_180", "pro_fatigue_slope", "weight_change_180")
    assert all(empty[name] == 0.0 for name in sparse)
    disabled = captured_documented_row(row, types, unavailable_feeds=("pros", "vitals", "labs"))
    assert not set((*sparse, "lab_cadence_ratio", "pro_completion_rate", "lab_burst_14d", "pro_count_180",
                    "pro_recency_days", "pro_burst_14d", "has_pro_modality", "cross_modal_burst_7d")).intersection(disabled)
    no_denominator = captured_documented_row(row, types, unavailable_feeds=("encounters",))
    assert no_denominator["pro_count_180"] > 0 and "pro_completion_rate" not in no_denominator
    assert "ed_visits_90" not in no_denominator
    no_ambulatory = captured_documented_row(row, types, unavailable_feeds=("outpatient",))
    assert "pro_completion_rate" not in no_ambulatory and "ed_visits_90" in no_ambulatory
    old = captured_documented_row(dict(row, labs=[lab(-205, 220, 400, 3)]), types)
    assert old["platelet_nadir_180"] == 220

    # Event ordering, treatment-day events and follow-up cannot change baseline.
    scrambled = {k: list(reversed(v)) for k, v in row.items()}
    scrambled["notes"] = row["notes"]
    scrambled["encounters"].append({"day_from_index": 0, "setting": "emergency", "icd10cm": ["N18.9"]})
    scrambled["labs"].append(lab(0, 1, 20, 0))
    scrambled["vitals"].append({"day_from_index": 1, "weight_kg": 10})
    scrambled["pros"].append(form(1, 0, 9))
    projected = captured_documented_row(scrambled, types)
    assert sorted(projected) == sorted(unknown)
    np.testing.assert_allclose([projected[k] for k in unknown], list(unknown.values()), equal_nan=True)


def test_hint_support_precedes_random_missingness():
    table = np.array([[0., np.nan, 1., 1.], [0., np.nan, np.nan, 2.], [0., np.nan, 1., 3.],
                      [1., 3., 1., 4.]], dtype=np.float32)
    # A true presence pattern is informative. Only query patients show the
    # first two features, one constant and one absent in context.
    for seed in range(40):
        masked, supported = rc._mask_documented(table, 3, np.random.default_rng(seed))
        np.testing.assert_equal(masked[:, :2], table[:, :2])
        assert set(supported).issubset({2, 3})
        if np.array_equal(masked, table, equal_nan=True):
            np.testing.assert_array_equal(supported, [2, 3])
        assert np.isfinite(masked[:3, supported]).any(axis=0).all()


def test_visible_documented_contract_matches_reference_when_reconstructable(cache):
    store = rc.RichRecordsEpisodeStore(cache, "train")
    sel = np.arange(6)
    kept = [list(range(store.note_lengths[i])) for i in sel]
    rows = store.structured_event_rows(sel, kept)
    table = store._captured_table(sel, kept, rows, store.documented_columns)
    valid = np.isfinite(table)
    assert valid.sum() > 100
    for key in ("ldh_jump_60", "anc_cv_180", "platelet_nadir_180", "weight_change_180",
                "pro_fatigue_slope", "lab_cadence_ratio", "pro_completion_rate"):
        j = store.documented_columns.index(key)
        np.testing.assert_array_equal(valid[:, j], np.isfinite(store.documented[sel, j]), err_msg=key)
    np.testing.assert_allclose(table[valid], store.documented[sel][valid], rtol=1e-6, atol=1e-6)
    for key in ("age", "male", "height_cm", "ecog", "insurance_tier", "medication_count", "disease_0"):
        assert not valid[:, store.documented_columns.index(key)].any()


def test_captured_denominator_distinguishes_loss_from_zero_visits(cache):
    from oci.longitudinal.record_capture import Capture

    store = rc.RichRecordsEpisodeStore(cache, "train")
    sel = np.arange(5)
    rows = [dict(notes=[], labs=[], vitals=[], encounters=[], pros=[{
        "day_from_index": -6, "responses": [{"symptom": "fatigue", "attribute": "severity", "score": 2}],
    }]) for _ in sel]
    rows[1]["encounters"] = [{"day_from_index": -8, "setting": "emergency"}]
    rows[2]["encounters"] = [{"day_from_index": -8, "setting": "outpatient"}]
    feeds = {name: np.ones(len(sel)) for name in rc.STRUCTURED_KEYS}
    feeds["encounters"][1:3] = .5
    feeds["pros"][3] = 0
    feeds["encounters"][4] = 0
    kept = [[] for _ in sel]
    capture = Capture("limited_feeds", np.full(len(sel), 365), kept, feeds)
    table = store._captured_table(sel, kept, rows,
                                  ["pro_completion_rate", "ed_visits_90", "pro_count_180", "pro_recency_days"],
                                  capture=capture)
    np.testing.assert_allclose(table, [
        [.25, 0, 1, 6],           # full coverage and genuinely zero encounters
        [np.nan, 1, 1, 6],       # one ED visit does not establish outpatient availability
        [.20, 0, 1, 6],          # one documented outpatient visit
        [np.nan, 0, np.nan, np.nan],
        [np.nan, np.nan, 1, 6],
    ], equal_nan=True)


def test_fused_capture_rebuilds_table_and_masks_role_hints(cache, tmp_path, monkeypatch):
    from oci.longitudinal import record_capture

    entry = {"name": "rec", "weight": 1.0, "program": _record_program()}
    lib = load_library(_library(tmp_path / "lib.json", {"record_program_prob": 1.0, "record_programs": [entry]}),
                       use_cache=False)
    store = rc.RichRecordsEpisodeStore(cache, "train")
    kw = _stream_c_kwargs(lib, obs_mode_override="longitudinal_documented", role_hint_prob=1.0,
                          survival_outcome_prob=1.0, survival_estimand="rmst")

    def partial(store, sel, kept, rng):
        # A single retained note per patient. Labs and PROs survive in the query only.
        n = len(sel)
        feeds = {name: np.ones(n) for name in rc.STRUCTURED_KEYS}
        for name in ("labs", "pros"):
            feeds[name][:-1] = 0
        notes = [[int(store.note_lengths[p]) - 1] for p in sel]
        return record_capture.Capture("limited_feeds", np.full(n, 365), notes, feeds)

    monkeypatch.setattr(record_capture, "draw_capture", partial)
    covered = set()
    for seed in range(24):
        ref = store.sample_episode(seed, 5, 1, "cpu", **kw)
        ep = store.sample_episode(seed, 5, 1, "cpu", capture_prob=1, **kw)
        assert ep["meta"]["outcome_type"] == "rmst"
        assert ep["meta"]["revealed_columns"] == ref["meta"]["revealed_columns"]
        for k in ("sel", "t_ctx", "true_y0_q", "true_y1_q", "true_prop_q"):
            np.testing.assert_array_equal(ep[k], ref[k])
        cols = ep["meta"]["revealed_columns"]
        raw = store.documented[np.ix_(ref["sel"], [store.documented_columns.index(k) for k in cols])]
        reference = torch.cat((ref["X_ctx"], ref["X_q"]))[:, :len(cols)].numpy()
        valid = np.isfinite(reference)
        np.testing.assert_array_equal(reference[valid], raw[valid].astype(np.float32))
        x = torch.cat((ep["X_ctx"], ep["X_q"]))[:, :len(cols)]
        mask = torch.cat((ep["M_ctx"], ep["M_q"]))[:, :len(cols)]
        assert torch.equal(mask.bool(), ~torch.isfinite(x))
        if ep.get("role_hints") is not None:
            assert not ep["role_hints"][:len(cols)][mask[:-1].bool().all(0)].any()
        from oci.longitudinal.captured_documented import _POSITIVE_CODES
        for j, name in enumerate(cols):
            if name in _POSITIVE_CODES.values():
                for i, row in enumerate(ep["rows_ctx"] + ep["rows_q"]):
                    if mask[i, j]:
                        continue
                    coded = any(_POSITIVE_CODES.get(code) == name for e in row["encounters"]
                                for code in e.get("icd10cm", ()))
                    assert x[i, j] == int(coded)
                    covered.add("icd")
            if name in {"age", "ecog", "ses_barrier_score", "disease_0"}:
                assert mask[:, j].all()
            if name in {"ldh", "albumin", "platelets", "pro_fatigue", "pro_count_180",
                        "has_pro_modality", "pro_recency_days", "pro_completion_rate", "lab_burst_14d"}:
                assert mask[:-1, j].all()
                if name == "ldh" and not mask[-1, j]:
                    covered.add("query_only")
            if name in {"note_count_180", "pro_count_180", "has_pro_modality", "ed_visits_90"}:
                for i, row in enumerate(ep["rows_ctx"] + ep["rows_q"]):
                    if mask[i, j]:
                        continue
                    expected = {
                        "note_count_180": sum(n["day_from_index"] >= -180 for n in row["notes"]),
                        "pro_count_180": len({p["day_from_index"] for p in row["pros"] if p["day_from_index"] >= -180}),
                        "has_pro_modality": int(bool(row["pros"])),
                        "ed_visits_90": sum(e["setting"] == "emergency" and e["day_from_index"] >= -90
                                           for e in row["encounters"]),
                    }
                    assert x[i, j] == expected[name]
                    covered.add(name)
        if seed == 0:
            no_rows = store.sample_episode(seed, 5, 1, "cpu", capture_prob=1, include_structured_rows=False, **kw)
            assert no_rows["rows_ctx"] is None and no_rows["rows_q"] is None
            for name in ("X_ctx", "X_q", "M_ctx", "M_q"):
                torch.testing.assert_close(ep[name], no_rows[name], equal_nan=True)
    assert {"note_count_180", "pro_count_180", "has_pro_modality", "ed_visits_90", "query_only", "icd"} <= covered


def test_capture_synchronizes_draws_and_acute_care():
    from oci.longitudinal.record_capture import Capture

    def events(*days):
        return [{"day_from_index": d} for d in days]
    row = dict(labs=events(-10, -9, -9, -8, -7, -5), vitals=events(-9, -8, -7, -5), pros=[],
               encounters=[dict(day_from_index=d, setting=s)
                           for d, s in [(-9, "emergency"), (-7, "inpatient"), (-5, "outpatient")]])
    feeds = {key: np.ones(1) for key in row}
    Capture("ambulatory", np.array([60]), [], feeds, [{-8}]).structured([row], np.random.default_rng(0))
    assert [e["day_from_index"] for e in row["labs"]] == [-10, -5]
    for key in ("vitals", "encounters"):
        assert [e["day_from_index"] for e in row[key]] == [-5]
    for seed in range(10):
        row["labs"] = events(-10, -10, -10)
        Capture("referral", np.array([60]), [], dict(feeds, labs=[0.5])).structured([row], np.random.default_rng(seed))
        assert len(row["labs"]) in (0, 3)


def test_rich_prefetch_projects_in_order_on_caller():
    import threading
    caller = threading.get_ident()
    for enabled in (True, False):
        def prepare(key):
            assert (threading.get_ident() != caller) == enabled
            if key == 1:
                return None
            return lambda: (key, threading.get_ident())

        with mm._rich_prefetch(iter(range(3)), prepare, enabled=enabled) as fetch:
            assert [fetch(i) for i in range(3)] == [(0, caller), None, (2, caller)]


def test_reusable_stream_c_vocabulary_preserves_patient_frequency_and_split(corpus, tmp_path):
    from oci.longitudinal.rich_cache_vocab import load_vocabulary, prepare

    _, src = corpus
    path = tmp_path / "vocabulary.json"
    prepare(src, path, monitor_cohorts=[COHORTS[1]], max_terms=125)
    expected = path.read_bytes()
    prepare(src, path, monitor_cohorts=[COHORTS[1]], max_terms=125)
    assert path.read_bytes() == expected
    for split, names in [("train", [q for q in COHORTS if q != COHORTS[1]]), ("monitor", [COHORTS[1]])]:
        assert load_vocabulary(path, split, src, names, 125) == rc._split_lexical_vocab(src, names, 125)
    with pytest.raises(ValueError, match="different corpus"):
        load_vocabulary(path, "train", src, [COHORTS[1]], 125)
    with pytest.raises(ValueError, match="vocabulary cap"):
        load_vocabulary(path, "monitor", src, [COHORTS[1]], 126)
    data = json.loads(path.read_text())
    data["splits"]["train"]["vocabulary"][0] += "edited"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Damaged vocabulary"):
        load_vocabulary(path, "train", src, [q for q in COHORTS if q != COHORTS[1]], 125)


def test_cohort_checkpoint_restart_matches_clean_build(corpus, tiny_bert, tmp_path):
    from oci.longitudinal.rich_cache_vocab import prepare

    _, src = corpus
    vocab = tmp_path / "vocab.json"
    prepare(src, vocab, monitor_cohorts=[], max_terms=250)
    args = dict(backbone_path=tiny_bert, device="cpu", monitor_cohorts=[], batch_patients=4, lexical_vocab=250)
    clean = tmp_path / "clean"
    direct = rc.prepare_rich_cache(src, clean, **args)
    dst = tmp_path / "resume"

    def interrupt(msg):
        if COHORTS[0] in msg:
            raise InterruptedError("after cohort")

    args.update(vocabulary_file=vocab, resume=True)
    with pytest.raises(InterruptedError):
        rc.prepare_rich_cache(src, dst, **args, log=interrupt)
    assert not (dst / "manifest.json").exists()
    with pytest.raises(ValueError, match="Cannot resume"):
        rc.prepare_rich_cache(src, dst, **dict(args, monitor_fraction=0.02))
    # A failed second cohort might have appended arbitrary bytes.
    for part in (dst / "train").glob("*.part"):
        with part.open("ab") as f:
            f.write(b"discard me")
    messages = []
    resumed = rc.prepare_rich_cache(src, dst, **args, log=messages.append)
    assert any("restored 1/2" in line for line in messages)
    assert resumed["splits"] == direct["splits"] and resumed["cohorts"] == direct["cohorts"]
    for path in (clean / "train").iterdir():
        other = dst / "train" / path.name
        if path.suffix == ".npy":
            np.testing.assert_array_equal(np.load(path), np.load(other), strict=True)
        else:
            assert path.read_bytes() == other.read_bytes()
    with pytest.raises(FileExistsError):
        rc.prepare_rich_cache(src, dst, **args)


def test_streaming_cache_detects_short_prefix(tmp_path):
    from oci.longitudinal.rich_cache_io import ArrayWriter
    path = tmp_path / "nums.npy"
    writer = ArrayWriter(path, np.float16, 3)
    writer.append(np.ones((4, 3)))
    writer.finalize()
    with pytest.raises(ValueError, match="Truncated cache"):
        ArrayWriter(path, np.float16, 3, restored_rows=5)


def test_cache_recipe_and_completed_split_integrity(corpus, tiny_bert, tmp_path):
    _, src = corpus
    out = tmp_path / "cache"
    kwargs = dict(backbone_path=tiny_bert, device="cpu", resume=True, batch_patients=4,
                  monitor_cohorts=[COHORTS[1]], lexical_vocab=125)
    result = rc.prepare_rich_cache(src, out, **kwargs)
    record = out / "_build.json"
    recipe = json.loads(record.read_text())
    assert result["encoding"] == recipe["encoding"] == {"device_type": "cpu", "precision": "float32"}
    (out / "manifest.json").unlink()
    record.write_text(json.dumps(dict(recipe, encoding={"device_type": "cuda", "precision": "bfloat16"})))
    with pytest.raises(ValueError, match="precision"):
        rc.prepare_rich_cache(src, out, **kwargs)
    record.write_text(json.dumps(recipe))
    path = out / "monitor" / "x_struct.fp32.npy"
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="Damaged completed split monitor"):
        rc.prepare_rich_cache(src, out, **kwargs)
    path.unlink()
    with pytest.raises(ValueError, match="missing or changed"):
        rc.prepare_rich_cache(src, out, **kwargs)
    path.write_bytes(data)
    restored = rc.prepare_rich_cache(src, out, **kwargs)
    assert restored["splits"] == result["splits"] and restored["cohorts"] == result["cohorts"]


def test_backbone_digest_includes_slow_tokenizers(tmp_path):
    from oci.evaluation.sealed_fm_methods import backbone_sha256

    before = rc.backbone_sha256(tmp_path)
    for name in ("vocab.txt", "tokenizer.model", "merges.txt", "special_tokens_map.json"):
        (tmp_path / name).write_bytes(b"token data")
        current = rc.backbone_sha256(tmp_path)
        assert current != before
        assert current == backbone_sha256(tmp_path)
        before = current


def test_cache_and_vocab_lock_aliases_and_empty_monitor(tmp_path, monkeypatch):
    from oci.longitudinal.rich_cache_io import exclusive_build, monitor_ids
    from oci.longitudinal.rich_cache_vocab import prepare

    path = tmp_path / "cache"
    path.mkdir()
    monkeypatch.chdir(path)
    assert monitor_ids("") is monitor_ids(" , ") is None
    assert monitor_ids("a, b,") == ["a", "b"]

    @exclusive_build
    def check(corpus, output):
        for resume in (False, True):
            with pytest.raises(BlockingIOError):
                rc.prepare_rich_cache(corpus_dir=corpus, output_dir=".", backbone_path=tmp_path, resume=resume)
        with pytest.raises(BlockingIOError):
            prepare(corpus=corpus, output=output)

    check(tmp_path, path)


def test_cache_prunes_journal_gap_and_restores_numpy_rows(tmp_path):
    from oci.longitudinal.rich_cache_io import CohortJournal

    members = [{"cohort": name} for name in ("a", "b", "c")]
    orig = np.arange(12, dtype=np.float32).reshape(3, 4)
    with CohortJournal(tmp_path, members) as first:
        for member in members:
            first.checkpoint({}, member, {"x_struct": orig}, {"x_struct": 0}, orig)
    first._path(1).unlink()
    with CohortJournal(tmp_path, members) as restored:
        assert restored.done == 1 and not restored._path(2).exists()
        values = []
        restored.restore([], {"x_struct": values}, [])
        assert all(isinstance(v, np.ndarray) and v.dtype == np.float32 for v in values)
        np.testing.assert_array_equal(np.stack(values), orig)
        restored.checkpoint({}, members[1], {"x_struct": orig}, {"x_struct": 0}, orig)
    assert CohortJournal(tmp_path, members).done == 2


def test_fresh_build_closes_array_handles_on_failure(corpus, tiny_bert, tmp_path, monkeypatch):
    _, src = corpus
    handles = []

    def fail(*args, **kwargs):
        raise RuntimeError("simulated encoder failure")

    cls = rc._ArrayWriter

    def track(*args, **kwargs):
        stream = cls(*args, **kwargs)
        handles.append(stream._fh)
        return stream

    monkeypatch.setattr(rc, "_ArrayWriter", track)
    monkeypatch.setattr(rc, "encode_cohort_notes_and_numbers", fail)
    with pytest.raises(RuntimeError, match="simulated encoder failure"):
        rc.prepare_rich_cache(src, tmp_path / "fresh", backbone_path=tiny_bert, device="cpu", lexical_vocab=25)
    assert handles and all(f.closed for f in handles)


def test_resume_after_empty_partial_file(tmp_path):
    from oci.longitudinal.rich_cache_io import ArrayWriter
    target = tmp_path / "num.npy"
    (tmp_path / "_num.npy.part").touch()
    writer = ArrayWriter(target, np.int16, restored_rows=0)
    writer.append(np.arange(11))
    writer.finalize()
    np.testing.assert_array_equal(np.load(target), np.arange(11))


def test_staging_requires_exact_observed_shards(corpus, tiny_bert, tmp_path):
    _, src = corpus
    staged = tmp_path / "local"
    staged.mkdir()
    (staged / "manifest.json").write_text("{}")
    opts = dict(staged_corpus=staged, backbone_path=tiny_bert, device="cpu", resume=True)
    target = tmp_path / "cache"
    with pytest.raises(ValueError, match="different manifest"):
        rc.prepare_rich_cache(src, target, **opts)
    shutil.copyfile(src / "manifest.json", staged / "manifest.json")
    for qid in COHORTS:
        for kind in ("records", "documented"):
            rel = Path("cohorts") / qid / kind
            shutil.copytree(src / rel, staged / rel)
    broken = next((staged / "cohorts" / COHORTS[0] / "documented").glob("part-*.parquet"))
    broken.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Wrong digest"):
        rc.prepare_rich_cache(src, target, **opts)
    assert not (target / "manifest.json").exists()
    shutil.copyfile(src / broken.relative_to(staged), broken)
    res = rc.prepare_rich_cache(src, target, **opts)
    assert res["corpus_dir"] == str(src)
    assert res["splits"]
