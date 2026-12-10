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
    rng = np.random.default_rng(0)
    Xc, Xq = rng.normal(size=(30, 7)), rng.normal(size=(5, 7))
    out = method._predictor(4)(Xc, np.r_[np.zeros(15), np.ones(15)], np.zeros(30), Xq)
    assert method.model.log == [("hybrid", 4, 3, 4, 3)]
    assert np.allclose(out["mu1"] - out["mu0"], Xq[:, -1], atol=1e-6) and np.allclose(out["mu0_sd"], 1)
    method._predictor(None)(Xc, np.r_[np.zeros(15), np.ones(15)], np.zeros(30), Xq)
    assert method.model.log[-1] == ("head", 7)
