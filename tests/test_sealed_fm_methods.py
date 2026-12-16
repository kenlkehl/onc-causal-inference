"""Foundation-model adapters for the sealed evaluator (``oci/evaluation/sealed_fm_methods.py``).

The per-patient encoding cache must give the same cohort features as encoding
the cohort at once. A tiny random BERT on CPU in fp32 makes the comparison
exact up to rounding.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

transformers = pytest.importorskip("transformers")

from oci.evaluation import sealed_fm_methods as fm
from oci.evaluation.heldout_data import CohortInputs, CohortSpec

WORDS = ["patient", "reports", "fatigue", "no", "fever", "creatinine", "is", "mg", "dl", "hemoglobin", "g", "weight", "kg", "lives", "alone", "with", "family", "denies", "pain", "ecog", "performance", "status", "of", "mild", "anemia", "noted", "stable", "disease", "review", "today", "follow", "up", "visit", "pathology", "report", "marrow", "biopsy", "shows", "lymphoma", "history", "clinic", "note", "day"]


@pytest.fixture(scope="module")
def encoder(tmp_path_factory):
    path = tmp_path_factory.mktemp("bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *sorted(set(WORDS)),
             *[str(d) for d in range(10)], ".", ",", "-", "[", "]", "/", ":", "##0", "##5"]
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    torch.manual_seed(0)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=64, max_position_embeddings=128)
    return transformers.BertModel(config).eval(), tokenizer


def _rows(seed: int, n: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    shared = ["Patient reports fatigue.", "No fever.", "Lives with family."]
    rows = []
    for i in range(n):
        notes = []
        for k, day in enumerate(sorted(rng.choice(np.arange(-300, -1), size=int(rng.integers(1, 4)), replace=False))):
            body = [shared[int(rng.integers(0, 3))],
                    f"Creatinine is {rng.uniform(0.6, 2.4):.1f} mg/dl.",
                    f"Hemoglobin {rng.uniform(8, 15):.1f} g/dl.",
                    "ECOG performance status of 1." if rng.random() < 0.5 else "Denies pain."]
            notes.append({"day_from_index": int(day), "delta_years": None if k == 0 else 0.1,
                          "text": f"[Day {int(day)}] Clinic note\n" + " ".join(body)})
        rows.append({"patient_id": f"p{seed}_{i:03d}", "notes": notes, "labs": [], "encounters": [],
                     "vitals": [], "pros": []})
    return rows


def _inputs(rows: list[dict], n_ctx: int, *, corpus: str = "c01", generator: str = "notes_only") -> CohortInputs:
    spec = CohortSpec(arm="validation", generator=generator, corpus=corpus, dgp="d00", n_ctx=n_ctx,
                      context_ids=tuple(r["patient_id"] for r in rows[:n_ctx]),
                      query_ids=tuple(r["patient_id"] for r in rows[n_ctx:]))
    frame = pd.DataFrame([{**r, "clinical_text": "<new_note>".join(x["text"] for x in r["notes"])} for r in rows])
    rng = np.random.default_rng(1)
    t = np.r_[0.0, 1.0, rng.integers(0, 2, n_ctx - 2)].astype(float)
    return CohortInputs(spec=spec, patients=frame, t_ctx=t, y_ctx=rng.integers(0, 2, n_ctx).astype(float))


def _cfg(**overrides):
    from oci.longitudinal.multimodal_pfn import EXPLICIT_FEATURE_PRESETS

    return replace(EXPLICIT_FEATURE_PRESETS[fm.DEFAULT_FEATURE_PRESET], sent_km_k=8, num_km_k=4, lex_tfidf_dim=12,
                   sent_batch_size=7, **overrides)


@pytest.mark.parametrize("include_struct", [False, True])
def test_merged_patient_encodings_match_cohort_encoding(encoder, include_struct):
    from oci.longitudinal.multimodal_pfn import (
        assemble_explicit_features_from_precomputed,
        extract_explicit_features_and_stream,
    )

    bert, tok = encoder
    cfg = _cfg()
    rows = _rows(3, 30)
    inputs = _inputs(rows, 20, generator="notes_only" if not include_struct else "longitudinal")
    cache = fm.PatientEncodingCache(bert, tok, "cpu", cfg, need_note_stream=True)
    plain = fm.cohort_rows(inputs)
    pre = cache.cohort(inputs, plain)
    Xc, Xq, names = assemble_explicit_features_from_precomputed(pre, 0, 20, 20, 30, cfg, include_struct=include_struct)
    Xc2, Xq2, names2, ns2 = extract_explicit_features_and_stream(
        plain[:20], plain[20:], bert, tok, "cpu", cfg, need_note_stream=True, include_struct=include_struct)
    assert names == names2
    for a, b in ((Xc, Xc2), (Xq, Xq2)):
        assert torch.equal(torch.isnan(a), torch.isnan(b))
        assert torch.allclose(torch.nan_to_num(a), torch.nan_to_num(b), atol=1e-5, rtol=1e-4)
    ns = pre.note_stream
    assert ns.note_lengths == ns2.note_lengths and ns.note_days == ns2.note_days
    assert torch.allclose(ns.note_embs, ns2.note_embs, atol=1e-5)
    assert torch.equal(ns.mention_note_idx, ns2.mention_note_idx)
    assert torch.allclose(ns.mention_vals, ns2.mention_vals) and torch.allclose(ns.mention_ctx, ns2.mention_ctx, atol=1e-5)


def test_cache_encodes_each_patient_once_per_corpus_and_is_order_free(encoder, monkeypatch):
    from oci.longitudinal.multimodal_pfn import assemble_explicit_features_from_precomputed

    bert, tok = encoder
    cfg = _cfg()
    rows = _rows(4, 30)
    cache = fm.PatientEncodingCache(bert, tok, "cpu", cfg, need_note_stream=False)
    calls = []
    original = cache.encode_patient
    monkeypatch.setattr(cache, "encode_patient", lambda row: (calls.append(row["patient_id"]), original(row))[1])

    small = _inputs(rows[:10] + rows[20:], 10)
    full = _inputs(rows, 20)
    X_after = assemble_explicit_features_from_precomputed(
        (cache.cohort(small, fm.cohort_rows(small)), cache.cohort(full, fm.cohort_rows(full)))[1],
        0, 20, 20, 30, cfg, include_struct=False)[0]
    assert len(calls) == 30 and len(set(calls)) == 30
    fresh = fm.PatientEncodingCache(bert, tok, "cpu", cfg, need_note_stream=False)
    X_fresh = assemble_explicit_features_from_precomputed(
        fresh.cohort(full, fm.cohort_rows(full)), 0, 20, 20, 30, cfg, include_struct=False)[0]
    assert torch.equal(torch.isnan(X_after), torch.isnan(X_fresh))
    assert torch.equal(torch.nan_to_num(X_after), torch.nan_to_num(X_fresh))
    other = _inputs(rows, 20, corpus="c02")
    cache.cohort(other, fm.cohort_rows(other))
    assert len(calls) == 60  # a new corpus clears the cache


def test_merge_keeps_patients_without_notes_or_numbers(encoder):
    bert, tok = encoder
    cfg = _cfg()
    rows = _rows(5, 12)
    rows[3]["notes"] = []
    rows[7]["notes"] = [{"day_from_index": -5, "delta_years": None, "text": "No fever."}]  # no number at all
    inputs = _inputs(rows, 8)
    pre = fm.PatientEncodingCache(bert, tok, "cpu", cfg, need_note_stream=True).cohort(inputs, fm.cohort_rows(inputs))
    assert pre.sb_all.num_patients == 12 and pre.nb.num_patients == 12
    assert not bool((pre.sb_all.patient_ids == 3).any()) and not bool((pre.nb.patient_ids == 7).any())
    assert pre.note_stream.note_lengths[3] == 0 and len(pre.note_ngrams) == 12
    assert list(pre.sb_all.unique_texts) == sorted(pre.sb_all.unique_texts)


def test_rows_are_plain_python_and_generator_selects_mode():
    frame = pd.DataFrame([{"patient_id": "a", "clinical_text": "x",
                           "notes": np.array([{"day_from_index": -1, "delta_years": None, "text": "hi"}]),
                           "labs": np.array([], dtype=object), "encounters": None, "vitals": [], "pros": []}])
    spec = CohortSpec(arm="validation", generator="longitudinal", corpus="c", dgp="d", n_ctx=1,
                      context_ids=("a",), query_ids=())
    inputs = CohortInputs(spec=spec, patients=frame, t_ctx=np.array([0.0]), y_ctx=np.array([1.0]))
    (row,) = fm.cohort_rows(inputs)
    assert isinstance(row["notes"], list) and isinstance(row["notes"][0], dict)
    assert row["encounters"] == [] and row["labs"] == [] and "clinical_text" not in row
    assert not fm.is_notes_only(inputs)


class _StubHead:
    def __init__(self, log):
        self.log = log

    def __call__(self, Xc, t, y, Xq):
        self.log.append(("head", Xc.shape[1]))
        return _stub_outputs(Xq)


def _stub_outputs(Xq):
    n = len(Xq)
    logits = torch.stack([Xq[:, 0], Xq[:, 0] + Xq[:, -1]], dim=1)  # "means" read back by risk_stats
    return logits, torch.zeros(n), None, None


class _StubMultimodalPFN:
    def __init__(self):
        self.log = []
        self.centers = torch.zeros(1)
        self.tabular_head = _StubHead(self.log)

    def _condition_and_query_hybrid(self, Xc, Zc, t, y, Xq, Zq):
        self.log.append(("hybrid", Xc.shape[1], Zc.shape[1], Xq.shape[1], Zq.shape[1]))
        return _stub_outputs(torch.cat([Xq, Zq], dim=1))

    def risk_stats(self, logits, scale):
        return logits, torch.ones_like(logits)


def test_multimodal_pfn_predictor_splits_explicit_and_learned_columns():
    method = object.__new__(fm.MultimodalTabularPFNMethod)
    method.model = _StubMultimodalPFN()
    method._bootstrap = None  # This test bypasses the constructor and uses the point predictor.
    rng = np.random.default_rng(0)
    Xc, Xq = rng.normal(size=(30, 7)), rng.normal(size=(5, 7))
    out = method._predictor(4)(Xc, np.r_[np.zeros(15), np.ones(15)], np.zeros(30), Xq)
    assert method.model.log == [("hybrid", 4, 3, 4, 3)]
    assert np.allclose(out["mu1"] - out["mu0"], Xq[:, -1], atol=1e-6) and np.allclose(out["mu0_sd"], 1)
    method._predictor(None)(Xc, np.r_[np.zeros(15), np.ones(15)], np.zeros(30), Xq)
    assert method.model.log[-1] == ("head", 7)


# ---------------------------------------------------------------------------
# Long records: the rounds' explicit features keep every 64-token chunk and fail closed


def _long_record_rows(chunks_per_patient: list[int], seed: int = 11) -> list[dict]:
    """heldout_bench-shaped records (``[Day N] Title`` notes over about 30 notes) whose notes
    hold ``chunks_per_patient`` distinct 64-token chunks in total (one 50-word clause each)."""
    from oci.longitudinal.note_types import HELDOUT_NOTE_TITLES

    rng = np.random.default_rng(seed)
    titles = sorted(HELDOUT_NOTE_TITLES)
    rows = []
    for i, total in enumerate(chunks_per_patient):
        n_notes = 30
        days = np.sort(rng.choice(np.arange(-365, 0), size=n_notes, replace=False))
        per_note = np.full(n_notes, total // n_notes)
        per_note[: total % n_notes] += 1
        notes = []
        for k, (day, n_clauses) in enumerate(zip(days, per_note)):
            clauses = [" ".join(rng.choice(WORDS, size=50)) + "." for _ in range(int(n_clauses))]
            notes.append({"day_from_index": int(day), "delta_years": None if k == 0 else 0.01,
                          "text": f"[Day {int(day)}] {titles[k % len(titles)]}\n" + "\n".join(clauses)})
        rows.append({"patient_id": f"long{seed}_{i:02d}", "notes": notes, "labs": [], "encounters": [],
                     "vitals": [], "pros": []})
    return rows


@pytest.fixture(scope="module")
def encoder_dir(encoder, tmp_path_factory):
    bert, tok = encoder
    path = tmp_path_factory.mktemp("bert_dir")
    bert.save_pretrained(path)
    tok.save_pretrained(path)
    return path


def _small_dims(cfg):
    return replace(cfg, sent_km_k=8, num_km_k=4, lex_tfidf_dim=12)


def _round_featurizer(encoder_dir, **overrides):
    from oci.rounds.methods import ROUND_FEATURE_PRESET

    featurizer = fm.ExplicitMultimodalFeaturizer(backbone=str(encoder_dir), feature_preset=ROUND_FEATURE_PRESET,
                                                 device="cpu", deterministic=False)
    featurizer.cfg = replace(_small_dims(featurizer.cfg), **overrides)
    featurizer.encodings.cfg = featurizer.cfg
    return featurizer


def test_round_features_keep_long_heldout_records_and_report_retention(encoder_dir):
    """Records whose 90th-percentile patient holds about 1,000 64-token chunks keep every chunk
    under the rounds' explicit features, on longitudinal and notes_only exports."""
    from oci.longitudinal.multimodal_pfn import EXPLICIT_FEATURE_PRESETS
    from oci.longitudinal.note_numbers import RETENTION_PATIENT_SHARE
    from oci.rounds.methods import ROUND_FEATURE_PRESET

    cfg = EXPLICIT_FEATURE_PRESETS[ROUND_FEATURE_PRESET]
    assert (cfg.note_chunk_tokens, cfg.max_sentences, cfg.min_chunk_retention) == (64, 2048, 0.95)
    assert cfg.note_type_vocab == "contract_2026-12-11"
    lengths = [150, 200, 250, 300, 350, 400, 450, 500, 1000, 1050]
    rows = _long_record_rows(lengths)
    featurizer = _round_featurizer(encoder_dir)
    for generator in ("longitudinal", "notes_only"):
        inputs = _inputs(rows, 7, generator=generator)
        X_ctx, X_q = featurizer.features(inputs)
        assert X_ctx.shape[0] == 7 and X_q.shape[0] == 3 and X_ctx.shape[1] == X_q.shape[1]
        report = featurizer.cohort_report(inputs.spec.cohort_id)
        assert featurizer.cohort_report(inputs.spec.cohort_id) is None  # returned once
        retention = report["unit_retention"]
        assert report["max_sentences"] == 2048 and report["min_chunk_retention"] == 0.95
        assert retention["patients"] == len(lengths) and retention["patients_truncated"] == 0
        assert retention["p10"] == 1.0 and retention["min"] == 1.0
        assert retention["units_p90"] >= 0.9 * np.quantile(lengths, RETENTION_PATIENT_SHARE)


def test_round_features_fail_closed_when_the_cap_drops_chunks(encoder_dir):
    rows = _long_record_rows([150, 200, 250, 300, 350, 400, 450, 500, 1000, 1050], seed=12)
    from oci.longitudinal.note_numbers import ChunkRetentionError

    capped = _round_featurizer(encoder_dir, max_sentences=900)  # the two longest keep < 95%
    for generator in ("longitudinal", "notes_only"):
        inputs = _inputs(rows, 7, generator=generator)
        with pytest.raises(ChunkRetentionError, match="min_chunk_retention=0.95") as failure:
            capped.features(inputs)
        assert failure.value.counts_message() == (
            "note-unit retention check failed: 2 of 10 patients below 95% retention; cap 900")
        retention = capped.cohort_report(inputs.spec.cohort_id)["unit_retention"]
        assert retention["patients_truncated"] == 2 and retention["p10"] < 0.95


def test_multimodal_adapter_featurizes_with_the_checkpoints_feature_config(encoder, encoder_dir, tmp_path,
                                                                             monkeypatch):
    from types import SimpleNamespace

    from oci.longitudinal import multimodal_pfn as mm
    from oci.tabular_pfn.model import TabularModelConfig

    bert, tok = encoder
    trained_cfg = _small_dims(mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence_chunks64_rich_2026-12-11"])
    model = SimpleNamespace(backbone=bert, tokenizer=tok, feature_cfg=trained_cfg, temporal_encoder=None,
                            tabular_head=SimpleNamespace(cfg=TabularModelConfig()), backbone_path=str(encoder_dir))
    saved = {"step": 3, "explicit_feature_cfg": mm.config_record(trained_cfg)}
    monkeypatch.setattr(mm, "load_multimodal_pfn_run", lambda run, device, **kw: (model, saved))
    (tmp_path / "checkpoint.pt").write_bytes(b"stub")
    method = fm.multimodal_tabular_pfn(name="mm", run_dir=str(tmp_path), device="cpu", deterministic=False)
    assert method.encodings.cfg is trained_cfg
    assert method.identity()["feature_config"]["min_chunk_retention"] == 0.95

    rows = _long_record_rows([120, 150, 180, 210, 240, 270, 300, 330, 360, 390], seed=13)
    inputs = _inputs(rows, 7, generator="longitudinal")
    X_ctx, X_q, Z_ctx, Z_q = method.features(inputs)
    assert Z_ctx is None and X_ctx.shape[0] == 7
    assert method.cohort_report(inputs.spec.cohort_id)["unit_retention"]["p10"] == 1.0
    model.feature_cfg = replace(trained_cfg, max_sentences=200)
    method.encodings = fm.PatientEncodingCache(bert, tok, "cpu", model.feature_cfg, need_note_stream=False)
    with pytest.raises(ValueError, match="retention"):
        method.features(inputs)


class _StubReader:
    def __init__(self, specs):
        self.specs = specs

    def cohorts(self):
        return list(self.specs)

    def inputs(self, spec):
        return spec


class _ReportingMethod:
    """A method whose featurizer keeps per-cohort retention reports (as the explicit features do)."""

    def __init__(self, name, retention):
        self.name = name
        self.featurizer = SimpleFeaturizer(retention)

    def identity(self):
        return {"kind": "stub", "name": self.name}

    def predict(self, spec):
        from oci.evaluation.cate_metrics import CohortPrediction

        return [CohortPrediction(cohort_id=spec.cohort_id, method=self.name, cate=np.zeros(len(spec.query_ids)))]


class SimpleFeaturizer:
    def __init__(self, retention):
        self.retention = retention

    def cohort_report(self, cohort_id):
        p10 = self.retention[cohort_id]
        return {"max_sentences": 2048, "min_chunk_retention": 0.95,
                "unit_retention": {"patients": 10, "kept_units": 900, "total_units": 1000, "p10": p10,
                                   "median": 1.0, "min": p10 - 0.01, "mean": 0.99,
                                   "patients_truncated": int(p10 < 1.0), "units_p50": 300.0, "units_p90": 1000.0}}


@pytest.mark.parametrize("sealed_tier", [False, True])
def test_sealed_predict_writes_per_cohort_and_aggregate_feature_reports(tmp_path, sealed_tier):
    import io
    import json

    from oci.evaluation import sealed

    specs = [CohortSpec(arm="validation", generator="notes_only", corpus=f"c{i}", dgp="d00", n_ctx=2,
                        context_ids=("a", "b"), query_ids=("q",)) for i in range(3)]
    retention = {specs[0].cohort_id: 1.0, specs[1].cohort_id: 0.97, specs[2].cohort_id: 0.99}
    method = _ReportingMethod("stub_method", retention)
    stream = io.StringIO()
    log = sealed.SealedLog(sealed=sealed_tier, stream=stream)
    store = tmp_path / "store"
    records = sealed.predict_methods(_StubReader(specs), [method], store, log)
    assert records["stub_method"]["predictions"] == 3
    method_dir = store / "stub_method"
    for spec in specs:
        report = json.loads(sealed._cohort_report_file(method_dir, spec).read_text())
        assert report["unit_retention"]["p10"] == retention[spec.cohort_id]
    aggregate = json.loads((method_dir / "feature_report.json").read_text())
    ur = aggregate["unit_retention"]
    assert aggregate["schema_version"] == sealed.FEATURE_REPORT_SCHEMA and aggregate["cohorts"] == 3
    assert (ur["cohorts_truncated"], ur["patients_truncated"]) == (2, 2)
    assert ur["p10_min"] == 0.97 and ur["p10_median"] == 0.99 and ur["p10_max"] == 1.0
    assert ur["patient_min"] == pytest.approx(0.96) and aggregate["min_chunk_retention"] == [0.95]
    line = next(x for x in stream.getvalue().splitlines() if x.startswith("note-unit retention"))
    assert "patients_truncated=2" in line
    if sealed_tier:
        sealed.assert_float_free(line)
    else:
        assert "p10_min=0.9700" in line
    # The reports sit outside the frozen digest: the frozen run still verifies.
    sealed.FrozenRun.load(store, ["stub_method"], specs)


def test_methods_without_reports_write_none(tmp_path):
    from oci.evaluation import sealed

    specs = [CohortSpec(arm="validation", generator="notes_only", corpus="c0", dgp="d00", n_ctx=2,
                        context_ids=("a", "b"), query_ids=("q",))]
    method = _ReportingMethod("plain", {})
    method.featurizer = object()  # no cohort_report
    sealed.predict_methods(_StubReader(specs), [method], tmp_path, sealed.SealedLog(sealed=True, stream=io_sink()))
    assert not (tmp_path / "plain" / "feature_report.json").exists()
    assert not sealed._cohort_report_file(tmp_path / "plain", specs[0]).exists()


def io_sink():
    import io

    return io.StringIO()


def test_retention_failure_counts_survive_pickling_and_are_float_free():
    import pickle

    from oci.evaluation.sealed import assert_float_free
    from oci.longitudinal.note_numbers import ChunkRetentionError, check_chunk_retention

    counts = torch.tensor([[900, 1000], [900, 1050], [10, 10]])
    assert check_chunk_retention(counts, 0.0, cap=900)["patients"] == 3
    with pytest.raises(ChunkRetentionError, match="at the 10th percentile of patients") as failure:
        check_chunk_retention(counts, 0.95, cap=900)
    copy = pickle.loads(pickle.dumps(failure.value))  # as a worker process returns it
    assert str(copy) == str(failure.value)
    expected = "note-unit retention check failed: 2 of 3 patients below 95% retention; cap 900"
    assert copy.counts_message() == failure.value.counts_message() == expected
    assert_float_free(expected)


class _RetentionFailingMethod(_ReportingMethod):
    def __init__(self, name, error=None):
        super().__init__(name, {})
        self.error = error

    def predict(self, spec):
        from oci.longitudinal.note_numbers import check_chunk_retention

        if self.error is not None:
            raise self.error
        check_chunk_retention(torch.tensor([[900, 1000], [900, 1050], [10, 10]]), 0.95, cap=900)


@pytest.mark.parametrize("sealed_tier", [False, True])
def test_sealed_tiers_report_retention_failures_as_counts_only(tmp_path, sealed_tier):
    import traceback

    from oci.evaluation import sealed
    from oci.longitudinal.note_numbers import ChunkRetentionError

    specs = [CohortSpec(arm="validation", generator="longitudinal", corpus="c0", dgp="d00", n_ctx=2,
                        context_ids=("a", "b"), query_ids=("q",))]
    log = sealed.SealedLog(sealed=sealed_tier, stream=io_sink())
    method = _RetentionFailingMethod("stub_method")
    if not sealed_tier:
        with pytest.raises(ChunkRetentionError, match="at the 10th percentile of patients"):
            sealed.predict_methods(_StubReader(specs), [method], tmp_path / "open", log)
    else:
        with pytest.raises(sealed.SealedRunError) as failure:
            sealed.predict_methods(_StubReader(specs), [method], tmp_path / "sealed", log)
        assert str(failure.value) == (
            "stub_method: note-unit retention check failed: 2 of 3 patients below 95% retention; cap 900")
        assert failure.value.__cause__ is None and failure.value.__suppress_context__
        shown = "".join(traceback.format_exception(failure.value))
        assert "percentile" not in shown and "median" not in shown
        sealed.assert_float_free(str(failure.value))
    # Other errors keep their own message on either tier.
    other = _RetentionFailingMethod("other_method", error=RuntimeError("unrelated failure"))
    with pytest.raises(RuntimeError, match="unrelated failure"):
        sealed.predict_methods(_StubReader(specs), [other], tmp_path / "other", log)


def test_latest_note_tables_are_compact_and_scored_in_blocks(encoder, monkeypatch):
    from oci.longitudinal import multimodal_pfn as mm

    cfg = _cfg(include_latest_sent_km=True, note_chunk_stream=True, note_chunk_tokens=64)
    rows = _rows(7, 25)
    cache = fm.PatientEncodingCache(*encoder, "cpu", cfg, need_note_stream=True)
    pre = cache.cohort(_inputs(rows, 20), rows)
    assert len(pre.sb_latest.unique_embs) == len(pre.sb_latest.flat_idx.unique())
    assert len(pre.sb_latest.unique_embs) < len(pre.sb_all.unique_embs)
    assert len(pre.sb_latest.unique_texts) == len(pre.sb_latest.unique_embs)
    calls = []
    score = mm._project_sentence_maxsim

    def check(sb, centers, *, block=0):
        calls.append(block)
        projected = score(sb, centers, block=block)
        torch.testing.assert_close(projected, score(sb, centers))
        return projected

    monkeypatch.setattr(mm, "_project_sentence_maxsim", check)
    mm.assemble_explicit_features_from_precomputed(pre, 0, 20, 20, 25, cfg)
    assert calls == [mm.MAXSIM_BLOCK] * 4


def test_documentation_shift_uses_distinct_patient_encodings(encoder, encoder_dir, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from oci.evaluation.documentation_shift import VIEWS, DocumentationShiftMethod
    from oci.longitudinal import multimodal_pfn as mm
    from oci.tabular_pfn.model import TabularModelConfig

    bert, tok = encoder
    cfg = _small_dims(mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence_chunks64_rich_2026-12-11"])
    model = SimpleNamespace(backbone=bert, tokenizer=tok, feature_cfg=cfg, temporal_encoder=None,
                            tabular_head=SimpleNamespace(cfg=TabularModelConfig()), backbone_path=str(encoder_dir))
    monkeypatch.setattr(mm, "load_multimodal_pfn_run", lambda *a, **kw: (model, {"step": 3}))
    (tmp_path / "checkpoint.pt").write_bytes(b"test checkpoint")
    rows = _rows(3, 10)
    for i, row in enumerate(rows):
        row["notes"] = [{"text": f"Oncology clinic progress note\nECOG {i % 4}\nStable disease.",
                         "day_from_index": -3}]
    inputs = _inputs(rows, 7, generator="notes_only")
    counts = {}
    for view in VIEWS:
        method = DocumentationShiftMethod(name=view, view=view, run_dir=str(tmp_path), device="cpu",
                                          deterministic=False, inference_batch_size=4)
        assert method.identity()["documentation_view"] == view
        x, q, _, _ = method.features(inputs)
        assert len(x) == 7 and len(q) == 3
        counts[view] = method.cohort_report(inputs.spec.cohort_id)["unit_retention"]["total_units"]
    assert counts["delayed_export"] == 0 < counts["reference"]
