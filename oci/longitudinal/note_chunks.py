"""Clause-aware token-budget note chunks and lossless sentence-encoder passes.

A **note chunk** packs consecutive clauses of one note into a unit of at most
``note_chunk_tokens`` tokens of the sentence encoder's tokenizer, special tokens included.
Clauses are the pieces between the separators of ``events._SENTENCE_SPLIT_RE`` (line
breaks, ``"; "``, a period before whitespace that does not follow a digit, and ``" - "``).
A chunk is the note's own text from its first clause's first character to its last
clause's last character, so the separators, headers, and short pieces between its clauses
stay in it, and every letter and digit of the note lands in exactly one chunk. A clause
longer than the budget is split between words; a single word longer than the budget is
kept whole (the encoders below still read all of it).

The encoders never truncate. A text longer than ``max_length`` tokens is encoded in
consecutive windows of ``max_length`` tokens (special tokens included): its pooled
embedding is the token-weighted mean over every window, and its ``[MASK]`` anchors are
gathered from every window in order.

``ExplicitFeatureConfig.note_chunk_tokens`` (``0``: the legacy clause units) selects
chunks for ``note_numbers.encode_cohort_notes_and_numbers`` and the ``mmai_v23`` cache.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Sequence

import torch
from torch.nn import functional as F

from .events import _SENTENCE_SPLIT_RE

#: Characters trimmed from both ends of a clause (as the clause extractors trim them).
CLAUSE_STRIP_CHARS = " \t\r\n*-•:|#`"
_WORD_RE = re.compile(r"\S+")

TokenCounter = Callable[[Sequence[str]], list[int]]
NoteChunker = Callable[[Sequence[str]], list[list[str]]]


def token_ids(tokenizer, texts: Sequence[str]) -> list[list[int]]:
    """Token ids of each text without special tokens, through the Rust backend when present."""
    if not texts:
        return []
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        return [list(enc.ids) for enc in backend.encode_batch(list(texts), add_special_tokens=False)]
    enc = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)
    return [list(ids) for ids in enc["input_ids"]]


def make_token_counter(tokenizer) -> TokenCounter:
    """Token counts of each text without special tokens (one batched tokenizer call).

    Uses the Rust ``tokenizers`` backend directly when the tokenizer has one (the same
    normalization and model, without the per-item conversion of ``tokenizer(...)``).
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    fast = getattr(backend, "encode_batch_fast", None) or getattr(backend, "encode_batch", None)

    def count(texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        if fast is not None:
            return [len(enc.ids) for enc in fast(list(texts), add_special_tokens=False)]
        enc = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)
        return [len(ids) for ids in enc["input_ids"]]

    return count


def special_token_layout(tokenizer) -> tuple[list[int], list[int]]:
    """The special token ids the tokenizer puts before and after one sequence's text
    (``[CLS]`` and ``[SEP]`` for BERT), read from how it encodes a probe text."""
    probe = "a"
    full = list(tokenizer(probe, add_special_tokens=True, truncation=False)["input_ids"])
    text = list(tokenizer(probe, add_special_tokens=False, truncation=False)["input_ids"])
    for i in range(len(full) - len(text) + 1):
        if full[i : i + len(text)] == text:
            return full[:i], full[i + len(text) :]
    raise ValueError("cannot locate the text tokens inside the tokenizer's special-token template")


def special_token_count(tokenizer) -> int:
    """Special tokens the tokenizer adds to one sequence (2 for BERT: ``[CLS]``, ``[SEP]``)."""
    prefix, suffix = special_token_layout(tokenizer)
    return len(prefix) + len(suffix)


def clause_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of a note's clauses: separators and the trim characters excluded,
    pieces without a letter or digit dropped (they hold no text a chunk could lose)."""
    out: list[tuple[int, int]] = []
    pos = 0
    bounds = [(m.start(), m.end()) for m in _SENTENCE_SPLIT_RE.finditer(text)]
    for start, end in [*bounds, (len(text), len(text))]:
        piece = text[pos:start]
        lead = len(piece) - len(piece.lstrip(CLAUSE_STRIP_CHARS))
        keep = len(piece.rstrip(CLAUSE_STRIP_CHARS))
        s, e = pos + lead, pos + keep
        if e > s and any(ch.isalnum() for ch in text[s:e]):
            out.append((s, e))
        pos = end
    return out


def _pack(atoms: list[tuple[int, int, int]], gaps: list[int], budget: int) -> list[tuple[int, int]]:
    """Greedy packing of consecutive ``(start, end, tokens)`` atoms; ``gaps[k]`` is the token
    count of the text between atom ``k`` and atom ``k + 1``."""
    chunks: list[tuple[int, int]] = []
    cur_s = cur_e = cur_n = -1
    for k, (s, e, n) in enumerate(atoms):
        if cur_n >= 0 and cur_n + gaps[k - 1] + n <= budget:
            cur_e, cur_n = e, cur_n + gaps[k - 1] + n
            continue
        if cur_n >= 0:
            chunks.append((cur_s, cur_e))
        cur_s, cur_e, cur_n = s, e, n
    if cur_n >= 0:
        chunks.append((cur_s, cur_e))
    return chunks


def make_note_chunker(tokenizer, note_chunk_tokens: int) -> NoteChunker:
    """A function from note texts to each note's chunk texts (see the module docstring).

    Packing adds the token counts of clauses and of the separators between them (exact for
    WordPiece tokenizers, which split at whitespace and punctuation); a final pass re-counts
    every chunk and falls back to its clauses or word groups for any chunk over the budget.
    """
    budget = int(note_chunk_tokens) - special_token_count(tokenizer)
    if budget < 1:
        raise ValueError(f"note_chunk_tokens={note_chunk_tokens} leaves no room for text")
    count = make_token_counter(tokenizer)

    def chunk_notes(texts: Sequence[str]) -> list[list[str]]:
        # A fixed number of batched tokenizer calls for the whole list of notes.
        texts = [str(t or "") for t in texts]
        spans = [clause_spans(t) for t in texts]
        lens = iter(count([t[s:e] for t, sp in zip(texts, spans) for s, e in sp]))
        # 1. Atoms: clauses within the budget; longer clauses become word groups.
        rows: list[list[tuple[int, int, int] | None]] = []
        long_clauses: list[tuple[int, int, list[tuple[int, int]]]] = []
        for i, (text, sp) in enumerate(zip(texts, spans)):
            row: list[tuple[int, int, int] | None] = []
            for s, e in sp:
                n = next(lens)
                if n <= budget:
                    row.append((s, e, n))
                else:
                    words = [(s + m.start(), s + m.end()) for m in _WORD_RE.finditer(text[s:e])]
                    long_clauses.append((i, len(row), words))
                    row.append(None)
            rows.append(row)
        if long_clauses:
            w_lens = iter(count([texts[i][a:b] for i, _, words in long_clauses for a, b in words]))
            w_gaps = iter(count([texts[i][words[k][1] : words[k + 1][0]]
                                 for i, _, words in long_clauses for k in range(len(words) - 1)]))
            groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for i, j, words in long_clauses:
                word_atoms = [(a, b, next(w_lens)) for a, b in words]
                gaps_k = [next(w_gaps) for _ in range(len(words) - 1)]
                groups[(i, j)] = _pack(word_atoms, gaps_k, budget)
            flat_groups = [(i, a, b) for (i, _), grp in groups.items() for a, b in grp]
            g_lens = iter(count([texts[i][a:b] for i, a, b in flat_groups]))
            counted = {(i, a, b): next(g_lens) for i, a, b in flat_groups}
            for (i, j), grp in sorted(groups.items(), reverse=True):  # right to left keeps indices valid
                rows[i][j : j + 1] = [(a, b, counted[(i, a, b)]) for a, b in grp]
        atoms = [[atom for atom in row if atom is not None] for row in rows]
        # 2. Pack each note's atoms.
        gaps = iter(count([texts[i][row[k][1] : row[k + 1][0]] for i, row in enumerate(atoms)
                           for k in range(len(row) - 1)]))
        packed = [_pack(row, [next(gaps) for _ in range(len(row) - 1)], budget) for row in atoms]
        # 3. Verify: a tokenizer whose counts are not additive may overfill a chunk.
        sizes = iter(count([texts[i][s:e] for i, chunks in enumerate(packed) for s, e in chunks]))
        out: list[list[str]] = []
        for i, chunks in enumerate(packed):
            checked: list[str] = []
            for s, e in chunks:
                if next(sizes) <= budget:
                    checked.append(texts[i][s:e])
                else:
                    checked.extend(texts[i][a:b] for a, b, _ in atoms[i] if a >= s and b <= e)
            out.append(checked)
        return out

    return chunk_notes


# ------------------------------------------------------------------------------------------
# Lossless encoder passes
# ------------------------------------------------------------------------------------------
def _window_rows(texts: Sequence[str], tokenizer, eff_len: int) -> list[tuple[int, int, list[int]]]:
    """``(text_index, window_index, input_ids)`` for every window of every text."""
    prefix, suffix = special_token_layout(tokenizer)
    width = eff_len - len(prefix) - len(suffix)
    if width < 1:
        raise ValueError(f"max_length={eff_len} leaves no room for text")
    rows: list[tuple[int, int, list[int]]] = []
    for i, seq in enumerate(token_ids(tokenizer, texts)):
        windows = [list(seq[k : k + width]) for k in range(0, len(seq), width)] or [[]]
        for w_i, window in enumerate(windows):
            rows.append((i, w_i, prefix + window + suffix))
    return rows


def _batched_forward(rows, tokenizer, backbone, dev, batch_size: int):
    """Yield ``(row_indices, input_ids, attention_mask, hidden)`` over length-sorted batches."""
    accepts_use_cache = "use_cache" in inspect.signature(backbone.forward).parameters
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    order = sorted(range(len(rows)), key=lambda r: (len(rows[r][2]), r))
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        width = max(len(rows[r][2]) for r in batch)
        input_ids = torch.full((len(batch), width), int(pad_id), dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        for j, r in enumerate(batch):
            seq = rows[r][2]
            input_ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention[j, : len(seq)] = 1
        input_ids, attention = input_ids.to(dev), attention.to(dev)
        kwargs = {"input_ids": input_ids, "attention_mask": attention}
        if accepts_use_cache:
            kwargs["use_cache"] = False
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hidden = backbone(**kwargs).last_hidden_state
        yield batch, input_ids, attention, hidden.float()


def _eff_len(backbone, max_length: int) -> int:
    return min(int(max_length), int(getattr(backbone.config, "max_position_embeddings", max_length)))


@torch.no_grad()
def encode_pooled_lossless(
    texts: Sequence[str],
    backbone,
    tokenizer,
    device: str | torch.device,
    *,
    max_length: int,
    batch_size: int = 256,
) -> torch.Tensor:
    """L2-normalized pooled embeddings ``(len(texts), hidden)`` of every token of each text.

    Bidirectional encoders pool the attention-masked mean over all windows' tokens (special
    tokens included, as the clause encoders pool); causal encoders average the windows'
    last-token states. A text that fits one window gets exactly the clause encoders' pooling.
    """
    from .model import _BIDIRECTIONAL_MODELS

    dev = torch.device(device)
    hidden_size = int(backbone.config.hidden_size)
    if not texts:
        return torch.empty((0, hidden_size), device=dev, dtype=torch.float32)
    is_bidir = getattr(backbone.config, "model_type", "") in _BIDIRECTIONAL_MODELS
    rows = _window_rows(texts, tokenizer, _eff_len(backbone, max_length))
    sums = torch.zeros((len(texts), hidden_size), device=dev, dtype=torch.float32)
    counts = torch.zeros((len(texts),), device=dev, dtype=torch.float32)
    for batch, _, attention, hidden in _batched_forward(rows, tokenizer, backbone, dev, batch_size):
        text_idx = torch.tensor([rows[r][0] for r in batch], device=dev, dtype=torch.long)
        if is_bidir:
            w = attention.unsqueeze(-1).float()
            sums.index_add_(0, text_idx, (hidden * w).sum(dim=1))
            counts.index_add_(0, text_idx, w.sum(dim=(1, 2)))
        else:
            last = attention.sum(dim=1).clamp_min(1) - 1
            sums.index_add_(0, text_idx, hidden[torch.arange(len(batch), device=dev), last])
            counts.index_add_(0, text_idx, torch.ones(len(batch), device=dev))
    return F.normalize(sums / counts.clamp_min(1.0).unsqueeze(-1), p=2, dim=-1)


@torch.no_grad()
def encode_mask_anchors_lossless(
    masked_templates: Sequence[str],
    expected_counts: Sequence[int],
    backbone,
    tokenizer,
    device: str | torch.device,
    *,
    max_length: int,
    batch_size: int = 512,
) -> tuple[torch.Tensor, list[list[int]]]:
    """``note_numbers.encode_masked_number_templates`` without truncation.

    Returns ``(anchor_embs, slot_indices)``: L2-normalized hidden states at each template's
    ``[MASK]`` tokens, read from every window in order, and per template the rows of
    ``anchor_embs`` for its first ``expected_counts[t]`` masks.
    """
    dev = torch.device(device)
    hidden_size = int(backbone.config.hidden_size)
    slot_indices: list[list[int]] = [[] for _ in masked_templates]
    if not masked_templates:
        return torch.empty((0, hidden_size), device=dev, dtype=torch.float32), slot_indices
    mask_id = getattr(tokenizer, "mask_token_id", None)
    if mask_id is None:
        mask_id = getattr(tokenizer, "unk_token_id", None)
    if mask_id is None:
        raise RuntimeError("Tokenizer must define mask_token_id (or unk_token_id) for NumKM")
    rows = _window_rows(masked_templates, tokenizer, _eff_len(backbone, max_length))
    found: list[tuple[int, int, int, torch.Tensor]] = []  # (template, window, column, state)
    for batch, input_ids, _, hidden in _batched_forward(rows, tokenizer, backbone, dev, batch_size):
        pos = torch.nonzero(input_ids == int(mask_id), as_tuple=False)
        if len(pos) == 0:
            continue
        states = F.normalize(hidden[pos[:, 0], pos[:, 1]], p=2, dim=-1)
        for (r_i, c_i), state in zip(pos.tolist(), states):
            t_idx, w_idx, _ = rows[batch[r_i]]
            found.append((t_idx, w_idx, c_i, state))
    found.sort(key=lambda item: item[:3])
    kept: list[torch.Tensor] = []
    for t_idx, _, _, state in found:
        if len(slot_indices[t_idx]) < int(expected_counts[t_idx]):
            slot_indices[t_idx].append(len(kept))
            kept.append(state)
    if not kept:
        return torch.empty((0, hidden_size), device=dev, dtype=torch.float32), slot_indices
    return torch.stack(kept, dim=0), slot_indices


__all__ = [
    "CLAUSE_STRIP_CHARS",
    "clause_spans",
    "encode_mask_anchors_lossless",
    "encode_pooled_lossless",
    "make_note_chunker",
    "make_token_counter",
    "special_token_count",
    "special_token_layout",
    "token_ids",
]
