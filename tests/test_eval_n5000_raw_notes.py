"""Tests for the note representation, note dates, and fold coverage of scripts/eval_n5000_raw_notes.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_n5000_raw_notes.py"
LEGACY = "multimodal_presence_2026-12-09"
CHUNKS64 = "multimodal_presence_chunks64_2026-12-10"


@pytest.fixture(scope="module")
def script():
    pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location("eval_n5000_raw_notes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # the script's dataclasses resolve their module by name
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _preset(name):
    from oci.longitudinal.multimodal_pfn import EXPLICIT_FEATURE_PRESETS

    return EXPLICIT_FEATURE_PRESETS[name]


# --------------------------------------------------------------------------------------------
# Finding 7: note representation in the feature identity and the encoder call
# --------------------------------------------------------------------------------------------
def test_feature_sig_carries_the_note_unit_and_separates_encodings(script):
    legacy, chunked = script._feature_sig(_preset(LEGACY)), script._feature_sig(_preset(CHUNKS64))
    assert legacy != chunked
    assert legacy.encoding.note_chunk_tokens == 0 and chunked.encoding.note_chunk_tokens == 64
    assert legacy._replace(encoding=chunked.encoding) == chunked  # only the note unit differs
    # The legacy tag is unchanged; the chunked one names its unit.
    assert script._sig_tag(legacy) == "s256+n128(t0.70)+tfidf192(r0.60)+meta26(rel)"
    assert script._sig_tag(chunked) == "s256+n128(t0.70)+tfidf192(r0.60)+meta26(rel)+chunk64"

    entries = [
        {"sig": legacy, "has_note_stream": True, "model": "legacy-model"},
        {"sig": chunked, "has_note_stream": False, "model": "chunk-model"},
        {"sig": script._feature_sig(_preset("struct_only")), "has_note_stream": False, "model": "x"},
    ]
    plans = script.plan_encodings(entries)
    assert set(plans) == {legacy.encoding, chunked.encoding}  # struct_only needs no pass
    assert plans[legacy.encoding]["need_note_stream"] and plans[legacy.encoding]["model"] == "legacy-model"
    assert not plans[chunked.encoding]["need_note_stream"] and plans[chunked.encoding]["need_num"]


def test_unique_sig_tags_never_collide(script):
    a = script._feature_sig(_preset("sent_256_num_128_tfidf_192"))
    b = a._replace(lex_tfidf_cand_vocab=999)  # untagged field
    tags = script._unique_sig_tags([a, b])
    assert len(set(tags.values())) == 2


@pytest.mark.parametrize("preset", [LEGACY, CHUNKS64])
def test_encode_raw_notes_passes_the_configured_note_unit(script, monkeypatch, preset):
    calls = []

    def fake_encode(rows, backbone, tokenizer, device, **kwargs):
        calls.append(kwargs)
        return None, None, None, None

    monkeypatch.setattr(script, "encode_cohort_notes_and_numbers", fake_encode)
    key = script._encoding_key(_preset(preset))
    enc = script.encode_raw_notes(
        [{"notes": [{"text": "a"}]}], None, None, "cpu", key,
        need_sent=True, need_num=True, need_note_stream=False, batch_size=8,
    )
    (kwargs,) = calls
    assert kwargs["note_chunk_tokens"] == (64 if preset == CHUNKS64 else 0)
    assert kwargs["max_length"] == 96 and kwargs["max_sentences"] == 320
    assert kwargs["balanced_sentences"] is True
    assert kwargs["undated_note_days"] == "error"  # dated rows unless the caller passes the undated policy
    assert enc.key == key and enc.summary()["note_chunk_tokens"] == key.note_chunk_tokens


def test_undated_note_day_policy_follows_the_note_date_source(script):
    # The undated default keeps the encoder's 30-day fill (results flagged note_timing=undated);
    # the dated sources give every note a day_from_index, so a missing one fails closed.
    assert script.undated_note_day_policy("none") == "synthetic_spacing"
    assert script.note_timing_flag("none", reads_note_days=True) == "undated"
    for source in ("dated_notes_manifest", "synthetic_30_day_spacing"):
        assert script.undated_note_day_policy(source) == "error"
        rows = script.build_note_rows(["a<new_note>b"], source) if source != "dated_notes_manifest" else None
        if rows is not None:
            assert all("day_from_index" in n for r in rows for n in r["notes"])


_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ";", ":", ",", "-", "/", "(", ")",
          "patient", "age", "years", "hgb", "g", "dl", "ecog", "ps", "egfr", "kras", "tp53", "positive",
          "negative", "no", "evidence", "of", "metastatic", "disease", "and", "wild", "type", "plan",
          "labs", "performance", "status", "is", "a", "with"] + [str(d) for d in range(10)]


def _tiny_bert(tmp_path):
    import torch
    from transformers import BertConfig, BertModel, BertTokenizer

    (tmp_path / "vocab.txt").write_text("\n".join(_VOCAB) + "\n", encoding="utf-8")
    tok = BertTokenizer.from_pretrained(str(tmp_path), do_lower_case=True)
    torch.manual_seed(7)
    cfg = BertConfig(vocab_size=len(_VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=128,
                     hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    return tok, BertModel(cfg).eval()


def test_long_chart_is_read_whole_only_by_the_64_token_preset(script, tmp_path):
    tok, model = _tiny_bert(tmp_path)
    # One clause of ~150 tokens whose last numbers sit past the legacy 96-token cut.
    filler = " ".join(["patient with no evidence of metastatic disease and plan labs"] * 12)
    long_clause = f"labs hgb 9 g / dl and {filler} and ecog ps 2 and age 7 years"
    texts = [f"{long_clause}<new_note>plan labs hgb 8 g / dl", "patient age 6 years"]
    rows = script.build_note_rows(texts, "none")
    encs = {}
    for preset in (LEGACY, CHUNKS64):
        key = script._encoding_key(_preset(preset))
        encs[preset] = script.encode_raw_notes(
            rows, model, tok, "cpu", key, need_sent=True, need_num=True, need_note_stream=True, batch_size=4,
            undated_note_days=script.undated_note_day_policy("none"),
        )
    legacy, chunked = encs[LEGACY], encs[CHUNKS64]
    with pytest.raises(ValueError, match="cannot compute note days"):  # undated rows need the flagged policy
        script.encode_raw_notes(rows, model, tok, "cpu", script._encoding_key(_preset(CHUNKS64)),
                                need_sent=True, need_num=True, need_note_stream=True, batch_size=4)
    assert chunked.n_nums == 5  # 9, 2, 7, 8, 6: every number of the chart
    assert legacy.n_nums < chunked.n_nums  # the legacy pass cuts the long clause at 96 tokens
    assert legacy.n_sents != chunked.n_sents
    assert chunked.n_notes == legacy.n_notes == 3
    # The fold projection reads each encoding's own mentions.
    nb = script.gather_number_mentions(chunked, np.array([0]), "cpu")
    assert sorted(nb.values.tolist()) == pytest.approx([2.0, 7.0, 8.0, 9.0])


# --------------------------------------------------------------------------------------------
# Finding 7: note dates
# --------------------------------------------------------------------------------------------
def test_undated_notes_get_no_days_and_timing_methods_are_flagged(script):
    texts = ["first note<new_note>second note<new_note> <new_note>third note"]
    (row,) = script.build_note_rows(texts, "none")
    assert [n["text"] for n in row["notes"]] == ["first note", "second note", "third note"]
    assert all("day_from_index" not in n for n in row["notes"])
    feats = script.note_meta_blocks(row["notes"], "none")[(True, True)]
    assert np.all(feats[9:12] == 0) and np.all(feats[16:] == 0)  # no fabricated span or cadence

    (synthetic,) = script.build_note_rows(texts, "synthetic_30_day_spacing")
    assert [n["day_from_index"] for n in synthetic["notes"]] == [-60.0, -30.0, 0.0]

    presence, plain = script._feature_sig(_preset(LEGACY)), script._feature_sig(_preset("sent_256"))
    assert presence.reads_note_days and not plain.reads_note_days
    assert script.note_timing_flag("none", reads_note_days=True) == "undated"
    assert script.note_timing_flag("none", reads_note_days=False) == "not_used"
    assert script.note_timing_flag("synthetic_30_day_spacing", reads_note_days=True) == "synthetic_30_day_spacing"
    assert script.note_timing_flag("dated_notes_manifest", reads_note_days=True) == "verified_dates"
    with pytest.raises(ValueError, match="unknown"):
        script.build_note_rows(texts, "guessed")


def _dated_notes_run(tmp_path, *, note_header="relative_days"):
    from oci.inference.pretreatment_notes import notes_config_from_mapping, prepare_analysis_cohort

    cohort = pd.DataFrame({
        "patient_id": ["p1", "p2", "p3"],
        "index_date": ["2025-03-01", "2025-03-01", "2025-03-01"],
        "true_ite": [0.1, 0.2, 0.3],
    })
    notes = pd.DataFrame({
        "patient_id": ["p1", "p1", "p1", "p1", "p2"],
        "note_date": ["2025-02-27", "2024-12-01", "2025-02-20", "2025-04-01", "2025-02-28"],
        "note_text": ["Third visit.", "First visit.\n\nPlan labs.", "Second visit.", "After index.", "Only note."],
        "note_type": ["Progress Note", "Consult", "Telephone", "Progress Note", "Consult"],
    })
    cohort_path, notes_path = tmp_path / "cohort.parquet", tmp_path / "notes.parquet"
    cohort.to_parquet(cohort_path, index=False)
    notes.to_parquet(notes_path, index=False)
    cfg = notes_config_from_mapping(
        {"path": str(notes_path), "columns": {"note_type": "note_type"}, "index_date_column": "index_date",
         "note_header": note_header},
        config_dir=tmp_path, default_unit_id_column="patient_id",
    )
    run = tmp_path / "run"
    prepare_analysis_cohort(cohort_path=cohort_path, notes=cfg, output_dir=run,
                            unit_id_column="patient_id", text_column="clinical_text", materialize=True)
    return run


def test_dated_notes_give_verified_irregular_days(script, tmp_path):
    from oci.longitudinal.mmai_v23 import extract_note_timeline_and_cadence_features

    run = _dated_notes_run(tmp_path)
    analysis, id_col, text_col = script.verified_dated_notes_cohort(run)
    frame = pd.read_parquet(analysis, columns=[id_col, text_col])
    rows = script.build_note_rows(frame[text_col].tolist(), "dated_notes_manifest")
    p1, p2, p3 = (r["notes"] for r in rows)
    assert [n["day_from_index"] for n in p1] == [-90.0, -9.0, -2.0]  # irregular, the after-index note dropped
    assert [n["text"] for n in p1] == ["First visit.\n\nPlan labs.", "Second visit.", "Third visit."]
    assert p2 == [{"text": "Only note.", "day_from_index": -1.0}] and p3 == []

    dated = extract_note_timeline_and_cadence_features(p1, use_day_from_index=True)
    direct_notes = [
        {"text": n["text"], "day_from_index": d} for n, d in zip(p1, (-90.0, -9.0, -2.0), strict=True)
    ]
    direct = extract_note_timeline_and_cadence_features(direct_notes, use_day_from_index=True)
    np.testing.assert_array_equal(dated, direct)
    synthetic = extract_note_timeline_and_cadence_features(
        script.split_undated_notes("a<new_note>b<new_note>c", synthetic_days=True), use_day_from_index=True
    )
    assert not np.array_equal(dated[16:], synthetic[16:])


def test_dated_notes_fail_closed(script, tmp_path):
    run = _dated_notes_run(tmp_path)
    analysis, _, text_col = script.verified_dated_notes_cohort(run)
    text = pd.read_parquet(analysis)[text_col].iloc[0]
    with pytest.raises(ValueError, match="does not start"):
        script.split_dated_notes("preamble\n" + text)
    with pytest.raises(ValueError, match="declares"):
        script.split_dated_notes(text.split("\n\n[Note 3 of 3")[0])
    with pytest.raises(ValueError, match="date order"):
        script.split_dated_notes(
            "[Note 1 of 2 · 2 days before index date]\na\n\n[Note 2 of 2 · 5 days before index date]\nb"
        )
    # A derived file that no longer matches its manifest is refused.
    pd.read_parquet(analysis).iloc[:2].to_parquet(analysis, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        script.verified_dated_notes_cohort(run)


def test_dated_notes_without_headers_are_refused(script, tmp_path):
    run = _dated_notes_run(tmp_path, note_header="none")
    with pytest.raises(ValueError, match="relative-day headers"):
        script.verified_dated_notes_cohort(run)
    with pytest.raises(FileNotFoundError):
        script.verified_dated_notes_cohort(tmp_path / "missing")


# --------------------------------------------------------------------------------------------
# Finding 8: fold coverage of out-of-fold predictions
# --------------------------------------------------------------------------------------------
N_FOLDS, N_PATIENTS = 5, 40


def _folds():
    return np.arange(N_PATIENTS) % N_FOLDS


def _write_stage2_variant(stage2_dir, csv_rel, folds, skip=()):
    rng = np.random.default_rng(0)
    for f in range(N_FOLDS):
        if f in skip:
            continue
        path = stage2_dir / f"outer_{f:03d}" / csv_rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "_oci_row_id": np.arange(N_PATIENTS)[::-1],  # any row order
            "ecog": rng.integers(0, 3, N_PATIENTS),
            "nlr": rng.normal(size=N_PATIENTS),
            "true_ite": rng.normal(size=N_PATIENTS),
        }).to_csv(path, index=False)


def test_stage2_preflight_rejects_a_missing_middle_fold(script, tmp_path):
    wide, filtered = (rel for _, rel in script.STAGE2_VARIANTS)
    _write_stage2_variant(tmp_path, wide, _folds(), skip={2})
    _write_stage2_variant(tmp_path, filtered, _folds())
    with pytest.raises(RuntimeError, match=r"missing outer folds \[2\]"):
        script.preflight_stage2_variants(tmp_path, list(range(N_FOLDS)))


def test_stage2_preflight_skips_an_absent_variant_and_keeps_a_complete_one(script, tmp_path):
    _, filtered = (rel for _, rel in script.STAGE2_VARIANTS)
    _write_stage2_variant(tmp_path, filtered, _folds())
    complete, absent = script.preflight_stage2_variants(tmp_path, list(range(N_FOLDS)))
    assert absent == ["stage2_wide"]
    assert list(complete) == ["stage2_filtered"] and sorted(complete["stage2_filtered"]) == list(range(N_FOLDS))


def test_fold_predictions_reject_missing_and_duplicate_coverage(script):
    folds = _folds()
    fields = dict.fromkeys(script.PREDICTION_FIELDS)

    def assign(acc, f):
        n = int(np.count_nonzero(folds == f))
        acc.assign(folds == f, **{k: np.full(n, 0.1 * f) for k in fields})

    missing = script.FoldPredictions(N_PATIENTS)
    for f in (0, 1, 3, 4):  # middle fold missing
        assign(missing, f)
    with pytest.raises(RuntimeError, match="8 patients have no out-of-fold prediction"):
        missing.freeze("m")

    duplicated = script.FoldPredictions(N_PATIENTS)
    for f in (0, 1, 2, 3, 4, 2):
        assign(duplicated, f)
    with pytest.raises(RuntimeError, match="8 have more than one"):
        duplicated.freeze("d")

    nonfinite = script.FoldPredictions(N_PATIENTS)
    for f in range(N_FOLDS):
        assign(nonfinite, f)
    nonfinite.values["prop"][3] = np.nan
    with pytest.raises(RuntimeError, match="non-finite prop"):
        nonfinite.freeze("n")

    complete = script.FoldPredictions(N_PATIENTS)
    for f in range(N_FOLDS):
        assign(complete, f)
    frozen = complete.freeze("c")
    np.testing.assert_allclose(frozen["cate"], 0.1 * folds)
    assert all(np.isfinite(frozen[k]).all() for k in script.PREDICTION_FIELDS)


def test_stage2_fold_features_reject_duplicate_row_ids(script, tmp_path):
    path = tmp_path / "f.csv"
    pd.DataFrame({"_oci_row_id": [0, 1, 1, 3], "x": [1, 2, 3, 4]}).to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="duplicate"):
        script.load_stage2_fold_features(path, 4)
    pd.DataFrame({"_oci_row_id": [0, 1, 2], "x": [1, 2, 3]}).to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="exactly once"):
        script.load_stage2_fold_features(path, 4)


class _MeanHead:
    """Tabular-head stand-in: predicts the context outcome rate in both arms plus a query shift."""

    cfg = SimpleNamespace(small_p_fixes=False)

    def __init__(self):
        self.calls = 0

    def __call__(self, X_tr, t, y, X_va, M_ctx=None, M_q=None):
        import torch

        self.calls += 1
        n_q = X_va.shape[0]
        base = float(y.float().mean())
        mr = torch.stack([torch.full((n_q,), base), torch.full((n_q,), base + 0.1)], dim=1)
        return mr, torch.zeros(n_q), None, None

    def risk_stats(self, ol, sc):
        return ol, None


def test_predict_stage2_variant_complete_five_fold_run(script, tmp_path, capsys):
    import torch

    _, filtered = (rel for _, rel in script.STAGE2_VARIANTS)
    folds = _folds()
    _write_stage2_variant(tmp_path, filtered, folds)
    complete, _ = script.preflight_stage2_variants(tmp_path, list(range(N_FOLDS)))
    head = _MeanHead()
    y = (np.arange(N_PATIENTS) % 3 == 0).astype(np.float32)
    t = (np.arange(N_PATIENTS) % 2).astype(np.float32)
    preds, var_res = script.predict_stage2_variant(
        "stage2_filtered", [("head", head)], complete["stage2_filtered"], folds, t, y, torch.device("cpu")
    )
    assert head.calls == N_FOLDS and var_res["mean_p"] == 2  # ecog and nlr; the oracle column is dropped
    out = preds["head"]
    np.testing.assert_allclose(out["cate"], 0.1, atol=1e-6)
    np.testing.assert_allclose(out["prop"], 0.5)
    for f in range(N_FOLDS):
        np.testing.assert_allclose(out["mu0"][folds == f], y[folds != f].mean(), atol=1e-6)
    assert "stage2_filtered" in capsys.readouterr().out

    with pytest.raises(RuntimeError, match="do not match outer folds"):
        partial = {f: p for f, p in complete["stage2_filtered"].items() if f != 2}
        script.predict_stage2_variant("stage2_filtered", [("head", head)], partial, folds, t, y, torch.device("cpu"))


# --------------------------------------------------------------------------------------------
# End to end: main() on a tiny cohort with a stand-in model
# --------------------------------------------------------------------------------------------
def _write_cohort(root, folds):
    rng = np.random.default_rng(3)
    clauses = ["patient age 7 years", "labs hgb 9 g / dl", "ecog ps 2", "egfr positive", "kras wild type",
               "no evidence of metastatic disease", "plan labs", "tp53 negative"]
    texts = []
    for i in range(N_PATIENTS):
        notes = [". ".join(rng.choice(clauses, size=3, replace=False)) for _ in range(1 + i % 3)]
        texts.append("<new_note>".join(notes))
    (root / "data").mkdir(parents=True)
    pd.DataFrame({
        "patient_id": [f"p{i}" for i in range(N_PATIENTS)],
        "clinical_text": texts,
        "true_ite": rng.normal(size=N_PATIENTS),
        "true_treatment_prob": np.full(N_PATIENTS, 0.5),
        "true_y0": rng.uniform(size=N_PATIENTS),
        "true_y1": rng.uniform(size=N_PATIENTS),
    }).to_parquet(root / "data" / "dataset.parquet", index=False)
    stage2 = root / "stage2"
    stage2.mkdir()
    pd.DataFrame({
        "_oci_row_id": np.arange(N_PATIENTS),
        "patient_id": [f"p{i}" for i in range(N_PATIENTS)],
        "outer_fold": folds,
        "treatment": np.arange(N_PATIENTS) % 2,
        "outcome": (np.arange(N_PATIENTS) % 3 == 0).astype(int),
        "estimated_cate": np.zeros(N_PATIENTS),
        "propensity": np.full(N_PATIENTS, 0.5),
        "mu0": np.full(N_PATIENTS, 0.3),
        "mu1": np.full(N_PATIENTS, 0.4),
    }).to_csv(stage2 / "cross_fitted_predictions.csv", index=False)
    return stage2


def _run_main(script, monkeypatch, tmp_path, *, skip_fold=None):
    from dataclasses import dataclass

    from oci.longitudinal.multimodal_pfn import ExplicitFeatureConfig

    @dataclass
    class _ModelCfg:
        learned_temporal_dim: int = 0

    tok, backbone = _tiny_bert(tmp_path)
    folds = _folds()
    stage2 = _write_cohort(tmp_path, folds)
    _, filtered = (rel for _, rel in script.STAGE2_VARIANTS)
    _write_stage2_variant(stage2, filtered, folds, skip=() if skip_fold is None else {skip_fold})
    model = SimpleNamespace(
        feature_cfg=ExplicitFeatureConfig(
            sent_km_k=4, use_balanced_sentences=True, note_chunk_tokens=64, include_presence_features=True,
            always_include_note_meta=True, note_timeline_day_from_index=True,
        ),
        model_cfg=_ModelCfg(), temporal_encoder=None, tabular_head=_MeanHead(), backbone=backbone, tokenizer=tok,
    )
    monkeypatch.setattr(script, "load_multimodal_pfn_run", lambda *a, **k: (model, {"step": 3}))
    out = tmp_path / "out" / "eval.json"
    monkeypatch.setattr(sys, "argv", [
        "eval_n5000_raw_notes.py", "--run-dir", str(tmp_path / "mm_run"), "--cohort-dir", str(tmp_path),
        "--stage2-dir", str(stage2), "--no-tabular-baseline", "--device", "cpu", "--output", str(out),
    ])
    script.main()
    return out


def test_main_end_to_end_flags_undated_timing_and_skips_an_absent_variant(script, monkeypatch, tmp_path):
    import json

    out = _run_main(script, monkeypatch, tmp_path)
    payload = json.loads(out.read_text())
    assert payload["note_dates"]["source"] == "none" and payload["note_dates"]["notes_with_day_from_index"] == 0
    (encoding,) = payload["raw_notes_only"]["note_encodings"]
    assert encoding["note_chunk_tokens"] == 64 and encoding["sentences"] > 0
    (method,) = payload["raw_notes_only"]["methods"].values()
    assert method["note_timing"] == "undated" and method["note_chunk_tokens"] == 64
    assert method["feature_sig"].endswith("+chunk64") and method["n_explicit_cols"] == 4 + 26
    assert method["n"] == N_PATIENTS
    assert payload["stage2_extracted_features"]["stage2_wide"] == {"skipped": "no fold files"}
    filtered = payload["stage2_extracted_features"]["stage2_filtered"]["methods"]
    assert filtered["mm_run (s3) [tab-head]"]["n"] == N_PATIENTS


def test_main_refuses_a_missing_middle_stage2_fold_before_predicting(script, monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match=r"missing outer folds \[2\]"):
        _run_main(script, monkeypatch, tmp_path, skip_fold=2)
    assert not (tmp_path / "out").exists()  # nothing frozen, nothing scored


def test_undated_notes_keep_the_no_day_note_columns(script):
    """The undated default gives the day-reading timeline and cadence columns no days (as before
    the shared note-day rule, which refuses undated notes); the synthetic and dated sources read
    the notes' days."""
    from oci.longitudinal.events import NOTE_CADENCE_SIZE
    from oci.longitudinal.mmai_v23 import (
        _note_event_type_index,
        _timeline_features_from_parts,
        extract_note_timeline_and_cadence_features,
    )

    text = "First visit.<new_note>Second visit with labs.<new_note>Third."
    undated = script.split_undated_notes(text)
    blocks = script.note_meta_blocks(undated, "none")
    no_days = _timeline_features_from_parts([_note_event_type_index(n) for n in undated],
                                            [len(n["text"].split()) for n in undated], [])
    for rel in (False, True):
        np.testing.assert_array_equal(blocks[(False, rel)], no_days)
        np.testing.assert_array_equal(blocks[(True, rel)], np.r_[no_days, np.zeros(NOTE_CADENCE_SIZE, np.float32)])
    with pytest.raises(ValueError, match="neither a finite day_from_index"):
        extract_note_timeline_and_cadence_features(undated, use_day_from_index=True)
    synthetic = script.split_undated_notes(text, synthetic_days=True)
    blocks = script.note_meta_blocks(synthetic, "synthetic_30_day_spacing")
    np.testing.assert_array_equal(blocks[(True, True)],
                                  extract_note_timeline_and_cadence_features(synthetic, use_day_from_index=True))
    assert blocks[(True, True)][16:].any()
