from __future__ import annotations

import ast
from pathlib import Path

import pytest

from oci.models.lossless_tokenization import SemanticTruncationError


class _CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]

    def decode(self, token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        del skip_special_tokens, clean_up_tokenization_spaces
        return "".join(chr(int(token_id)) for token_id in token_ids)

    def num_special_tokens_to_add(self, pair=False):
        del pair
        return 0


def test_concept_embedding_cache_rejects_token_chunk_overflow(tmp_path):
    from oci.models.concept_embedding_cache import ConceptEmbeddingCache

    cache = ConceptEmbeddingCache(
        cache_dir=str(tmp_path),
        sentence_model_name="unused-model",
        dataset_path=str(tmp_path / "dataset.parquet"),
        chunk_size_words=100,
        chunk_overlap_words=0,
        max_chunks=1,
    )
    with pytest.raises(SemanticTruncationError, match="token-bounded chunk plan"):
        cache._chunk_texts(
            ["abcdefghi"],
            tokenizer=_CharacterTokenizer(),
            max_seq_length=5,
        )


#: Tokenizer calls that may cut text, by file and enclosing function, with the reason each is
#: kept. Every other production tokenizer call must be lossless.
LEGACY_TRUNCATION_SITES = {
    # Clause units of the archived feature presets and checkpoints (note_chunk_tokens=0);
    # presets with note_chunk_tokens > 0 use oci/longitudinal/note_chunks.py instead.
    ("oci/longitudinal/note_numbers.py", "encode_masked_number_templates"): "legacy clause units",
    ("oci/longitudinal/note_numbers.py", "encode_cohort_notes_and_numbers"): "legacy clause units",
    ("oci/longitudinal/mmai_v23.py", "_encode_sentence_list"): "legacy clause-unit caches",
    ("oci/longitudinal/multimodal_pfn.py", "encode_cohort_sentences"): "legacy unbalanced clauses",
    # The archived longitudinal encoder (python -m oci.longitudinal.cli) and its checkpoints.
    ("oci/longitudinal/model.py", "PatientEncoder.sentence_features"): "archived encoder",
    # Training-time example lengths of the TinyOncBERT distillation (a trained artifact).
    ("oci/longitudinal/tinyoncbert.py", "precompute_teacher_embeddings"): "distillation",
    ("oci/longitudinal/tinyoncbert.py", "_make_sentence_collator.collate"): "distillation",
    ("oci/longitudinal/tinyoncbert.py", "_make_window_collator.collate"): "distillation",
}


def _truncating_calls(repository: Path) -> list[tuple[str, str, int]]:
    class Visitor(ast.NodeVisitor):
        def __init__(self, rel: str):
            self.rel, self.stack, self.found = rel, [], []

        def _scope(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

        def visit_Call(self, node):
            for keyword in node.keywords:
                if (
                    keyword.arg == "truncation"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                ):
                    self.found.append((self.rel, ".".join(self.stack), node.lineno))
            self.generic_visit(node)

    found: list[tuple[str, str, int]] = []
    for path in sorted(tuple((repository / "oci").rglob("*.py")) + tuple((repository / "scripts").rglob("*.py"))):
        visitor = Visitor(str(path.relative_to(repository)))
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        found.extend(visitor.found)
    return found


def test_production_sources_truncate_only_at_the_listed_legacy_sites():
    calls = _truncating_calls(Path(__file__).resolve().parents[1])
    offenders = [f"{rel}:{line} ({scope})" for rel, scope, line in calls if (rel, scope) not in LEGACY_TRUNCATION_SITES]
    assert offenders == []
    assert {(rel, scope) for rel, scope, _ in calls} == set(LEGACY_TRUNCATION_SITES)  # no stale entries


# --------------------------------------------------------------------------------------------
# Clause-aware note chunks (oci/longitudinal/note_chunks.py)
# --------------------------------------------------------------------------------------------
_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ";", ":", ",", "-", "/", "(", ")",
          "patient", "age", "years", "hgb", "g", "dl", "ecog", "ps", "egfr", "kras", "tp53", "positive",
          "negative", "no", "evidence", "of", "metastatic", "disease", "and", "wild", "type", "plan",
          "labs", "performance", "status", "is", "a", "with", "##9"] + [str(d) for d in range(10)]


def _tokenizer(tmp_path):
    from transformers import BertTokenizer

    (tmp_path / "vocab.txt").write_text("\n".join(_VOCAB) + "\n", encoding="utf-8")
    tok = BertTokenizer.from_pretrained(str(tmp_path), do_lower_case=True)
    assert tok.convert_ids_to_tokens(tok("plan labs", add_special_tokens=False)["input_ids"]) == ["plan", "labs"]
    return tok


def _backbone(max_positions=64):
    import torch
    from transformers import BertConfig, BertModel

    torch.manual_seed(7)
    cfg = BertConfig(vocab_size=len(_VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=max_positions,
                     hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    return BertModel(cfg).eval()


_NOTE = (
    "Patient age 71 years.\n"
    "Labs: hgb 9.8 g/dL; ECOG PS 2. EGFR positive, KRAS wild type, TP53 negative, and plan is a "
    "patient with no evidence of metastatic disease.\n"
    "2. Performance status: ECOG 1 - plan labs"
)


def _alnum_covered(text, chunks):
    pos, covered = 0, [False] * len(text)
    for chunk in chunks:
        start = text.index(chunk, pos)
        covered[start : start + len(chunk)] = [True] * len(chunk)
        pos = start + len(chunk)
    return all(covered[k] for k, ch in enumerate(text) if ch.isalnum())


@pytest.mark.parametrize("budget", [8, 12, 24, 64])
def test_note_chunks_fit_the_budget_and_keep_every_letter_and_digit(tmp_path, budget):
    from oci.longitudinal.note_chunks import make_note_chunker

    tok = _tokenizer(tmp_path)
    (chunks,) = make_note_chunker(tok, budget)([_NOTE])
    lengths = [len(ids) for ids in tok(chunks)["input_ids"]]  # special tokens included
    assert chunks and max(lengths) <= budget
    assert _alnum_covered(_NOTE, chunks)
    assert all(chunk == chunk.strip() for chunk in chunks)
    if budget == 64:
        assert chunks == [_NOTE]  # the whole note fits: one chunk, separators and all
    if budget == 12:
        assert len(chunks) > len(_NOTE.split("\n"))  # the long clause is split between words


def test_a_word_longer_than_the_budget_stays_whole(tmp_path):
    from oci.longitudinal.note_chunks import make_note_chunker

    tok = _tokenizer(tmp_path)
    long_word = "9" * 40  # 40 wordpieces ("9", then "##9") with this vocabulary
    (chunks,) = make_note_chunker(tok, 8)([f"plan labs. {long_word}"])
    assert long_word in chunks and _alnum_covered(f"plan labs. {long_word}", chunks)
    with pytest.raises(ValueError, match="no room"):
        make_note_chunker(tok, 2)


def test_chunk_number_mentions_parse_each_clause_and_skip_bullets(tmp_path):
    from oci.longitudinal.note_numbers import (
        chunk_number_mentions,
        extract_sentence_number_mentions,
    )

    chunk = "Labs: hgb 9.8 g/dL; ECOG PS 2.\n2. Performance status: ECOG 1"
    masked, values = chunk_number_mentions(chunk)
    assert values == (9.8, 2.0, 1.0)  # the list bullet "2." is not a value
    assert masked.count("[MASK]") == 3 and "\n" not in masked
    assert chunk_number_mentions("plan labs") == ("plan labs", ())
    # one clause: the same result as the clause parser
    assert chunk_number_mentions("hgb 9.8 g/dL") == extract_sentence_number_mentions("hgb 9.8 g/dL")


def test_lossless_encoders_window_long_texts_and_match_short_ones(tmp_path):
    import torch

    from oci.longitudinal.note_chunks import (
        encode_mask_anchors_lossless,
        encode_pooled_lossless,
    )
    from oci.longitudinal.note_numbers import encode_masked_number_templates

    tok, model = _tokenizer(tmp_path), _backbone()
    short = "hgb [MASK] g / dl"
    embs = encode_pooled_lossless([short], model, tok, "cpu", max_length=64)
    enc = tok([short], return_tensors="pt")
    hidden = model(**enc).last_hidden_state
    w = enc["attention_mask"].unsqueeze(-1).float()
    ref = torch.nn.functional.normalize((hidden * w).sum(1) / w.sum(1), dim=-1)
    assert torch.allclose(embs, ref, atol=1e-5)

    long = " ".join(["hgb [MASK] g / dl"] * 12)  # 60 tokens: 4 windows of 16
    pooled = encode_pooled_lossless([long, short], model, tok, "cpu", max_length=16)
    assert pooled.shape == (2, 16) and torch.allclose(pooled.norm(dim=-1), torch.ones(2), atol=1e-5)
    anchors, slots = encode_mask_anchors_lossless([long, short], [12, 1], model, tok, "cpu", max_length=16)
    assert [len(s) for s in slots] == [12, 1] and anchors.shape[0] == 13
    _, legacy_slots = encode_masked_number_templates([long], [12], model, tok, "cpu", max_length=16)
    assert len(legacy_slots[0]) < 12  # the legacy pass cuts the template; the lossless pass reads it all
    short_anchor, _ = encode_mask_anchors_lossless([short], [1], model, tok, "cpu", max_length=64)
    legacy_anchor, _ = encode_masked_number_templates([short], [1], model, tok, "cpu", max_length=64)
    assert torch.allclose(short_anchor, legacy_anchor, atol=1e-5)


def test_cohort_encoder_chunk_mode_units_and_numbers(tmp_path):
    from oci.longitudinal.note_numbers import (
        encode_cohort_notes_and_numbers,
        note_clauses_with_notes,
    )

    tok, model = _tokenizer(tmp_path), _backbone()
    rows = [{"notes": [{"text": _NOTE, "date": "2025-01-01"}, {"text": "Patient age 71 years.", "date": "2025-02-01"}]},
            {"notes": []}]
    sb, _, nb, ns = encode_cohort_notes_and_numbers(
        rows, model, tok, "cpu", need_note_stream=True, balanced_sentences=True, max_length=32,
        note_chunk_tokens=24,
    )
    units = [sb.unique_texts[i] for i in sb.flat_idx.tolist()]
    assert units and all(len(ids) <= 24 for ids in tok(units)["input_ids"])
    clauses, _ = note_clauses_with_notes(rows[0]["notes"])
    assert len(units) < len(clauses)  # several clauses per chunk
    assert sorted(nb.values.tolist()) == pytest.approx(sorted([71.0, 9.8, 2.0, 1.0, 71.0]))
    assert ns.note_lengths == [2, 0] and sb.patient_ids.tolist().count(1) == 0


def test_feature_config_and_round_presets_use_lossless_chunks():
    from dataclasses import replace

    from oci.longitudinal.multimodal_pfn import (
        EXPLICIT_FEATURE_PRESETS,
        ExplicitFeatureConfig,
    )
    from oci.longitudinal.multimodal_pfn_presets import get_preset
    from oci.rounds.methods import ROUND_FEATURE_PRESET

    chunked = {name for name, cfg in EXPLICIT_FEATURE_PRESETS.items() if cfg.note_chunk_tokens}
    chunks64 = "multimodal_presence_chunks64_2026-12-10"
    rich = "multimodal_presence_chunks64_rich_2026-12-11"
    assert chunked == {"multimodal_presence", chunks64, rich}
    # The rounds' explicit features are the long-record preset that round 1's Stage 3 trains on.
    assert ROUND_FEATURE_PRESET == rich
    base = EXPLICIT_FEATURE_PRESETS["multimodal_presence_2026-12-09"]
    assert base.note_chunk_tokens == 0
    assert replace(base, note_chunk_tokens=64) == EXPLICIT_FEATURE_PRESETS[chunks64]
    assert EXPLICIT_FEATURE_PRESETS[rich].note_chunk_tokens == 64
    archived = get_preset("MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10")["train"]
    assert archived["feature_preset"] == chunks64
    r1 = get_preset("MultimodalTabularPFN_programs_round01")["train"]
    assert r1["feature_preset"] == rich == ROUND_FEATURE_PRESET
    for train in (archived, r1):
        assert train["v23_cache_dir"] == "artifacts/mmai_v23_multimodal_cache_chunks64"
    with pytest.raises(ValueError, match="use_balanced_sentences"):
        ExplicitFeatureConfig(note_chunk_tokens=64)
    with pytest.raises(ValueError, match="sent_max_length"):
        ExplicitFeatureConfig(use_balanced_sentences=True, note_chunk_tokens=128)


def test_v23_cache_note_units_must_match_the_feature_preset(tmp_path):
    from types import SimpleNamespace

    from oci.longitudinal.mmai_v23 import check_v23_cache_note_units

    check_v23_cache_note_units(SimpleNamespace(note_chunk_tokens=64, cache_dir=tmp_path), 64)
    with pytest.raises(ValueError, match="built with clause units"):
        check_v23_cache_note_units(SimpleNamespace(note_chunk_tokens=0, cache_dir=tmp_path), 64)
    with pytest.raises(ValueError, match="note_chunk_tokens=64"):
        check_v23_cache_note_units(SimpleNamespace(note_chunk_tokens=64, cache_dir=tmp_path), 0)
