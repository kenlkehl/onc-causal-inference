"""Extract short, recurrent text units for studying variation in wording.

A candidate must be common among context patients. Scoring a new note
never changes the candidate list. No admission codes or target concepts.
"""

import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from .tokens import BINS, tokenize


def clauses(notes):
    result = set()
    for note in notes:
        d = note["day_from_index"]
        if not np.isfinite(d) or d > 0:
            raise ValueError("expected pretreatment notes")
        text = note["text"].lower()
        for part in re.split(r"[\n;?!:]|\.(?=\s|$)", text):
            if 6 <= len(part) <= 180:
                t = " ".join(part.split())
                if 1 <= t.count(" ") < 22:
                    result.add(t)
    return result


def relevance(keys, quality):
    lookup = np.zeros(BINS, np.float32)
    lookup[keys] = quality

    def score(value):
        (w, _, _, _), _ = tokenize([{"text": value, "day_from_index": 0.0}])
        q = lookup[w]
        return float(q.max(initial=0.0) + 0.3 * q.sum() / max(1.0, np.sqrt(len(q))))

    return score


def compile_clauses(
    records, n, keys, quality, *, size=2048, minimum=8, other=30, allow_empty=False
):
    """Context frequencies fix the vocabulary and priorities for new text.

    Return context vocabulary, plus the union of independently selected
    extra query strings for efficient batching of a frozen language model.
    Query counts are never used. Avoiding repeated encodes changes no score.
    """
    if not 0 < n < len(records) or not size > 0 or minimum < 1:
        raise ValueError("invalid context size")
    score = relevance(keys, quality)
    count = Counter()
    for terms in records[:n]:
        count.update(terms)
    vocab = [v for v, f in count.items() if minimum <= f < n * 0.97]
    rank = {v: score(v) for v in vocab}

    def priority(v):
        return rank[v] * (count[v] / n * (1.0 - count[v] / n)) ** 0.24

    context = sorted((v for v in vocab if rank[v] > 0.0), key=lambda v: (-priority(v), v))[:size]
    if not context:
        if allow_empty:
            return [], csr_matrix((len(records), 0), dtype=np.float32), 0, np.empty(0)
        raise ValueError("no recurring terms")
    candidates = {v: i for i, v in enumerate(context)}
    known = set(context)
    ids = []
    offset = [0]
    for j, terms in enumerate(records):
        words = known.intersection(terms)
        if j >= n and other:
            extra = terms - known
            for v in extra:
                if v not in rank:
                    rank[v] = score(v)
            words.update(
                sorted((v for v in extra if rank[v] > 0.0), key=lambda v: (-rank[v], v))[:other]
            )
        ids.extend(candidates.setdefault(v, len(candidates)) for v in sorted(words))
        offset.append(len(ids))
    matrix = csr_matrix(
        (np.ones(len(ids), np.float32), ids, offset), shape=(len(records), len(candidates))
    )
    return list(candidates), matrix, len(context), np.array([rank[v] for v in candidates])


def encode_units(texts, path, *, batch_size=96, device="cuda"):
    """Use the frozen Qwen3 embedding model's normalized last token."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    token = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(path, dtype=dtype, local_files_only=True).to(device).eval()
    order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
    output = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            group = order[i : i + batch_size]
            a = token(
                [texts[j] for j in group],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            t = model(**a, use_cache=False).last_hidden_state[:, -1].float()
            output.append(torch.nn.functional.normalize(t, p=2, dim=1).cpu().numpy())
    return np.vstack(output)[np.argsort(order)]
