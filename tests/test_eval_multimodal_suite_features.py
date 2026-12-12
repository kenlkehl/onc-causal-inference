"""Explicit multimodal features in scripts/eval_multimodal_suite.py match the reference adapters.

The suite encodes each cohort once per group of compatible presets and models, so
its features must equal what ``oci.longitudinal.multimodal_pfn`` and the sealed
adapter (``oci.evaluation.sealed_fm_methods.PatientEncodingCache``) build for the
same dated records, legacy and presence presets alike. A tiny random BERT on CPU
in fp32 makes the comparison exact up to rounding.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

transformers = pytest.importorskip("transformers")

from oci.evaluation import sealed_fm_methods as fm  # noqa: E402
from oci.longitudinal.multimodal_pfn import (  # noqa: E402
    EXPLICIT_FEATURE_PRESETS,
    assemble_explicit_features_from_precomputed,
    extract_explicit_features_and_stream,
    precompute_cohort_raw_features,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_multimodal_suite.py"
WORDS = ["patient", "reports", "fatigue", "no", "fever", "creatinine", "is", "mg", "dl", "hemoglobin", "g",
         "lives", "with", "family", "denies", "pain", "ecog", "performance", "status", "of", "stable", "disease",
         "clinic", "note", "day", "ct", "scan", "shows", "telephone", "call", "nausea", "improved"]
PRESENCE = "multimodal_presence_2026-12-09"
PRESENCE64 = "multimodal_presence_chunks64_2026-12-10"


@pytest.fixture(scope="module")
def suite():
    spec = importlib.util.spec_from_file_location("eval_multimodal_suite_features", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    """Patients with irregularly dated notes (relative day and ISO date) of several types."""

    rng = np.random.default_rng(seed)
    shared = ["Patient reports fatigue.", "No fever.", "Lives with family.", "Nausea improved."]
    kinds = ["clinical_note", "imaging_report", "telephone_note"]
    rows = []
    for i in range(n):
        notes = []
        n_notes = int(rng.integers(0, 6)) if i % 7 else 0  # some patients have no notes
        days = sorted(rng.choice(np.arange(-400, 0), size=n_notes, replace=False))
        for k, day in enumerate(days):
            body = [shared[int(rng.integers(0, 4))], f"Creatinine is {rng.uniform(0.6, 2.4):.1f} mg/dl.",
                    f"Hemoglobin {rng.uniform(8, 15):.1f} g/dl." if rng.random() < 0.7 else "Denies pain.",
                    "CT scan shows stable disease." if rng.random() < 0.4 else "ECOG performance status of 1."]
            date = (np.datetime64("2025-06-01") + np.timedelta64(int(day), "D")).astype(str)
            notes.append({"day_from_index": int(day), "date": str(date), "delta_years": None if k == 0 else 0.1,
                          "event_type": kinds[int(rng.integers(0, 3))],
                          "text": f"[Day {int(day)}] Clinic note\n" + " ".join(body)})
        rows.append({"patient_id": f"p{seed}_{i:03d}", "notes": notes, "labs": [], "encounters": [],
                     "vitals": [], "pros": []})
    return rows


def _small(preset: str, **overrides):
    return replace(EXPLICIT_FEATURE_PRESETS[preset], sent_batch_size=7, **overrides)


def _test_configs() -> dict:
    return {
        "explicit_full": _small("explicit_full", icd_svd_dim=4, sent_km_k=8, lex_svd_dim=8),
        "sent_256": _small("sent_256", sent_km_k=8),
        "struct_only": EXPLICIT_FEATURE_PRESETS["struct_only"],
        PRESENCE: _small(PRESENCE, sent_km_k=8, num_km_k=4, lex_tfidf_dim=12),
        PRESENCE64: _small(PRESENCE64, sent_km_k=8, num_km_k=4, lex_tfidf_dim=12),
    }


def _assert_same(a, b):
    a, b = torch.as_tensor(a).float(), torch.as_tensor(b).float()
    assert a.shape == b.shape
    assert torch.equal(torch.isnan(a), torch.isnan(b))
    assert torch.allclose(torch.nan_to_num(a), torch.nan_to_num(b), atol=1e-5, rtol=1e-4)


def _adapter_features(bert, tok, cfg, ctx_rows, q_rows):
    cache = fm.PatientEncodingCache(bert, tok, "cpu", cfg, need_note_stream=False)
    pre = fm.merge_precomputed([cache.encode_patient(r) for r in [*ctx_rows, *q_rows]])
    n, total = len(ctx_rows), len(ctx_rows) + len(q_rows)
    return assemble_explicit_features_from_precomputed(pre, 0, n, n, total, cfg, include_struct=True)


def test_presets_needing_different_encodings_are_partitioned(suite):
    names = ["sent_256", "struct_only", "sent_256_lex_128", "explicit_temp128", "explicit_full", PRESENCE,
             PRESENCE64, "sent_256_num_128"]
    groups = suite.partition_feature_needs(
        {name: suite.explicit_feature_needs(EXPLICIT_FEATURE_PRESETS[name]) for name in names}
    )
    assert [keys for _, keys in groups] == [
        ["sent_256", "struct_only", "sent_256_lex_128", "explicit_temp128", "explicit_full"],
        [PRESENCE, "sent_256_num_128"],
        [PRESENCE64],
    ]
    legacy, presence, chunks = (needs for needs, _ in groups)
    assert not legacy["need_note_meta"] and not legacy["balanced_sentences"]
    assert presence["need_note_meta"] and presence["need_note_cadence"] and presence["note_day_from_index"]
    assert presence["need_presence"] and presence["balanced_sentences"] and presence["note_chunk_tokens"] == 0
    assert chunks["note_chunk_tokens"] == 64

    # A cadence block whose numeric-mention counts come from no number batch cannot share
    # an encoding that builds one; incompatible note timeline variants do not share either.
    no_num = replace(EXPLICIT_FEATURE_PRESETS[PRESENCE], num_km_k=0)
    timeline_only = replace(EXPLICIT_FEATURE_PRESETS[PRESENCE], include_presence_features=False)
    groups = suite.partition_feature_needs({
        "no_num": suite.explicit_feature_needs(no_num),
        "num": suite.explicit_feature_needs(EXPLICIT_FEATURE_PRESETS["sent_256_num_128"]),
        "struct_only": suite.explicit_feature_needs(EXPLICIT_FEATURE_PRESETS["struct_only"]),
    })
    assert [keys for _, keys in groups] == [["no_num", "struct_only"], ["num"]]
    assert not groups[0][0]["need_num"] and not groups[0][0]["need_note_stream"]
    groups = suite.partition_feature_needs({
        "cadence": suite.explicit_feature_needs(EXPLICIT_FEATURE_PRESETS[PRESENCE]),
        "timeline_only": suite.explicit_feature_needs(timeline_only),
        "num": suite.explicit_feature_needs(EXPLICIT_FEATURE_PRESETS["sent_256_num_128"]),
    })
    assert [keys for _, keys in groups] == [["cadence", "num"], ["timeline_only"]]
    assert groups[1][0]["need_note_meta"] and not groups[1][0]["need_note_cadence"]
    # a model reading the note stream builds the number batch too
    stream = suite.explicit_feature_needs(EXPLICIT_FEATURE_PRESETS["sent_256"], need_note_stream=True)
    groups = suite.partition_feature_needs({"no_num": suite.explicit_feature_needs(no_num), "stream": stream})
    assert [keys for _, keys in groups] == [["no_num"], ["stream"]]


@pytest.mark.parametrize("n_ctx", [20, 14])
def test_suite_features_match_reference_adapters_for_legacy_and_presence_presets(suite, encoder, n_ctx):
    bert, tok = encoder
    rows = _rows(11, 26)
    q_start = 20
    cfgs = _test_configs()
    groups = suite.partition_feature_needs({k: suite.explicit_feature_needs(c) for k, c in cfgs.items()})
    assert len(groups) == 3  # legacy presets, presence, presence with 64-token chunks
    pres = suite.precompute_feature_groups(rows, "cpu", bert, tok, groups)
    ctx_rows, q_rows = rows[:n_ctx], rows[q_start:]
    for key, cfg in cfgs.items():
        Xc, Xq, names = suite.assemble_suite_features(pres[key], 0, n_ctx, q_start, len(rows), cfg)
        Xc_ref, Xq_ref, names_ref, _ = extract_explicit_features_and_stream(
            ctx_rows, q_rows, bert, tok, "cpu", cfg, include_struct=True
        )
        assert names == names_ref, key
        _assert_same(Xc, Xc_ref)
        _assert_same(Xq, Xq_ref)
        Xc_ad, Xq_ad, names_ad = _adapter_features(bert, tok, cfg, ctx_rows, q_rows)
        assert names == names_ad, key
        _assert_same(Xc, Xc_ad)
        _assert_same(Xq, Xq_ad)

        meta = [i for i, name in enumerate(names) if name.startswith("note_meta_")]
        if cfg.always_include_note_meta:
            assert len(meta) == 26
            # the day-based timeline and cadence columns carry the records' dates
            assert bool(torch.as_tensor(Xc)[:, meta].abs().sum(dim=0).gt(0).sum() >= 20)
        else:
            assert meta == []


def test_suite_assembly_refuses_encodings_without_required_note_metadata(suite):
    rows = _rows(12, 10)
    cfg = EXPLICIT_FEATURE_PRESETS["struct_only"]
    presence_cfg = replace(EXPLICIT_FEATURE_PRESETS[PRESENCE], sent_km_k=0, num_km_k=0, lex_tfidf_dim=0)
    common = dict(need_nadir_peak=False, need_icd=False, need_lex=False, need_sent=False, need_latest_sent=False,
                  need_presence=True)
    without_meta = precompute_cohort_raw_features(rows, "cpu", **common)
    with pytest.raises(ValueError, match="26 note timeline/cadence columns, but the cohort encoding has none"):
        suite.assemble_suite_features(without_meta, 0, 6, 6, 10, presence_cfg)
    timeline_only = precompute_cohort_raw_features(rows, "cpu", need_note_meta=True, need_note_cadence=False,
                                                   note_day_from_index=True, **common)
    with pytest.raises(ValueError, match="encoding has 16"):
        suite.assemble_suite_features(timeline_only, 0, 6, 6, 10, presence_cfg)
    # presets without the note timeline are unaffected
    Xc, _, names = suite.assemble_suite_features(without_meta, 0, 6, 6, 10, cfg)
    assert Xc.shape[1] == len(names) and not any(n.startswith("note_meta_") for n in names)
    # a group reading no text units encodes no text (no backbone needed)
    [(needs, _)] = suite.partition_feature_needs({"presence": suite.explicit_feature_needs(presence_cfg)})
    assert not needs["balanced_sentences"] and needs["need_note_meta"] and needs["need_note_cadence"]
    pre = precompute_cohort_raw_features(rows, "cpu", **needs)
    Xc, _, names = suite.assemble_suite_features(pre, 0, 6, 6, 10, presence_cfg)
    assert sum(n.startswith("note_meta_") for n in names) == 26


class _WidthRecorder:
    """A stand-in tabular PFN that records the explicit feature widths it is given."""

    def __init__(self):
        self.widths: list[tuple[int, int]] = []

    def __call__(self, X_ctx, t_ctx, y_ctx, X_q, M_ctx=None, M_q=None):
        self.widths.append((int(X_ctx.shape[1]), int(X_q.shape[1])))
        n = int(X_q.shape[0])
        return torch.zeros(n, 2), torch.zeros(n), None, None

    def risk_stats(self, outcome_logits, scale):
        return torch.full((outcome_logits.shape[0], 2), 0.5), None


def test_cohort_suite_passes_note_timeline_features_to_the_model(suite, encoder, tmp_path, monkeypatch):
    bert, tok = encoder
    cfgs = _test_configs()
    for name in ("sent_256", PRESENCE):
        monkeypatch.setitem(suite.EXPLICIT_FEATURE_PRESETS, name, cfgs[name])
    rows = _rows(13, 30)
    rng = np.random.default_rng(0)
    table_rows = [{**r, "treatment_indicator": int(i % 2), "outcome_indicator": int(rng.integers(0, 2)),
                   "true_y0": 0.3, "true_y1": 0.5, "true_treatment_prob": 0.5} for i, r in enumerate(rows)]
    path = tmp_path / "cohort" / "dataset.parquet"
    path.parent.mkdir()
    pq.write_table(pa.Table.from_pylist(table_rows), path)
    model = _WidthRecorder()
    suite.run_multimodal_cohort_suite(
        "test", [("g", "cohort", path)], model, "PFN", bert, tok, None, "", [], ["sent_256", PRESENCE], (24,), "cpu",
    )
    stored = suite.strip_model_rows(pq.read_table(path).to_pylist(), labels=True)
    expected = []
    for name in ("sent_256", PRESENCE):
        Xc_ref, Xq_ref, names, _ = extract_explicit_features_and_stream(
            stored[:24], stored[24:], bert, tok, "cpu", cfgs[name], include_struct=True
        )
        expected.append((Xc_ref.shape[1], Xq_ref.shape[1]))
        assert (sum(n.startswith("note_meta_") for n in names) == 26) == (name == PRESENCE)
    assert model.widths == expected
