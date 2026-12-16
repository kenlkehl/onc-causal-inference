"""Reuse label-free text and event features on unsealed validation studies.

The first layer stores per-patient observations. The second one contains
features fitted to a specific ordered context and projected onto a specific
ordered query. Treatments, outcomes and oracle files enter neither layer.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer

from .heldout_data import TABULAR_SIDECAR_FILE, HeldoutInputReader
from .sealed_featurizers import (
    _STRUCTURED_MODALITIES,
    TextStreamFeaturizer,
    _structured_rows,
    note_numbers,
    patient_notes,
)
from .tiers import assert_not_test_tier


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _cached(folder, key, build):
    """Publish one checksummed file under a per-key lock. Never deserialize pickle."""
    assert_not_test_tier(folder, allow_sealed=False)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (key + ".npz")
    checksum = folder / (key + ".sha256")
    assert_not_test_tier(target, allow_sealed=False)
    with (folder / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if checksum.exists():
            if not target.exists() or checksum.read_text() != _sha(target):
                raise ValueError(f"Damaged validation feature cache entry {key}")
            with np.load(target, allow_pickle=False) as data:
                if data["key"].item() != key:
                    raise ValueError("Mismatched validation feature key")
                return {k: data[k] for k in data.files if k != "key"}
        values = build()
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, key=key, **values)
        tmp.replace(target)
        tmp.write_text(_sha(target))
        tmp.replace(checksum)
        return values


def _count_text(texts):
    """Use lexical ranks as token keys. Keep each patient's first-occurrence order."""
    analyze = TfidfVectorizer(ngram_range=(1, 2)).build_analyzer()
    token_ids = defaultdict()
    token_ids.default_factory = token_ids.__len__
    indices, counts, indptr = array("i"), array("i"), [0]
    for text in texts:
        row = Counter(analyze(text))
        indices.extend(map(token_ids.__getitem__, row))
        counts.extend(row.values())
        indptr.append(len(indices))
    ranks = np.empty(len(token_ids), dtype=np.int32)
    for rank, token in enumerate(sorted(token_ids)):
        ranks[token_ids[token]] = rank
    return csr_matrix(
        (np.asarray(counts), ranks[np.asarray(indices)], np.asarray(indptr)), shape=(len(indptr) - 1, len(ranks))
    )


def _tfidf(counts, rows, n_ctx, min_df, max_features):
    """Reproduce context-only TfidfVectorizer.fit_transform and transform."""
    ctx = counts[rows[:n_ctx]]
    if not ctx.nnz:
        return None
    # Neither the frequency filter nor the feature cap can use query rows.
    df = np.bincount(ctx.indices, minlength=ctx.shape[1])
    keep = np.flatnonzero(df >= min_df)
    if len(keep) > max_features:
        # TfidfVectorizer builds its count CSR in float64. NumPy's default
        # tie ordering at this limit can differ for integer arrays.
        tf = np.bincount(ctx.indices, weights=ctx.data, minlength=ctx.shape[1])
        keep = np.sort(keep[(-tf[keep]).argsort()[:max_features]])
    if not len(keep):
        raise ValueError("After pruning, no terms remain. Try a lower min_df or a higher max_df.")
    # sklearn sorts the context CSR rows by the first occurrence of each
    # token in the context, then relabels columns lexically. Preserve its
    # summation order, including when frequency ties occur at the cap.
    ctx = ctx[:, keep]
    first = np.full(len(keep), ctx.nnz, dtype=ctx.indices.dtype)
    np.minimum.at(first, ctx.indices, np.arange(ctx.nnz, dtype=ctx.indices.dtype))
    order = first.argsort().astype(ctx.indices.dtype)
    ctx = ctx[:, order]
    ctx.sort_indices()
    ctx.data = ctx.data.astype(np.float64)
    ctx.indices = order[ctx.indices]
    ctx.has_sorted_indices = False
    query = counts[rows[n_ctx:]][:, keep].astype(np.float64)
    query.sort_indices()
    transformer = TfidfTransformer(sublinear_tf=True)
    transformer.fit(ctx)
    return transformer.transform(ctx, copy=False), transformer.transform(query, copy=False)


def _observe(frame):
    """No joins, fits or corpus-wide filters. One row per input patient."""
    from oci.longitudinal.events import patient_presence_vector, patient_summary_vector

    counts = _count_text(frame["clinical_text"].fillna("").astype(str))
    numbers, present, summary, presence = [], [], [], []
    for offset in range(0, len(frame), 128):
        part = frame.iloc[offset : offset + 128]
        notes = patient_notes(part)
        numbers.extend(note_numbers(n) for n in notes)
        records = _structured_rows(part, notes, include_empty=True)
        for row in records or ():
            present.append(any(row[s] for s in _STRUCTURED_MODALITIES))
            summary.append(patient_summary_vector(row))
            presence.append(patient_presence_vector(row))
    # Numeric key insertion order breaks ties in the context's top-k filter.
    encoded = json.dumps(numbers, separators=(",", ":")).encode()
    return {
        "counts": counts.data,
        "indices": counts.indices,
        "indptr": counts.indptr,
        "shape": np.asarray(counts.shape),
        "numbers": np.frombuffer(encoded, dtype=np.uint8),
        "present": np.asarray(present, dtype=bool),
        "summary": np.asarray(summary, dtype=np.float64),
        "presence": np.asarray(presence, dtype=np.float64),
    }


class _ObservedFeaturizer(TextStreamFeaturizer):
    def __init__(self, observed, rows):
        super().__init__()
        self.observed = observed
        self.rows = rows

    def _tfidf(self, frame, n_ctx):
        d = self.observed
        counts = csr_matrix((d["counts"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
        return _tfidf(counts, self.rows, n_ctx, min(self.min_df, max(1, n_ctx // 10)), self.max_features)

    def _observed(self, frame, n_ctx):
        numbers = [self.observed["numbers"][i] for i in self.rows]
        present = self.observed["present"]
        if len(present) and present[self.rows[:n_ctx]].any():
            return numbers, (self.observed["summary"][self.rows], self.observed["presence"][self.rows])
        return numbers, ()


class ReferenceReader(HeldoutInputReader):
    """Provide only the matrices and observed context labels to the adjusted comparators."""

    def __init__(self, root, arms, *, cache, code):
        if len(arms) != 1 or arms[0] not in ("pilot", "validation"):
            raise ValueError("The reference feature cache is for unsealed validation only")
        super().__init__(root, arms, cache_one_corpus=True)
        self.cache = Path(cache)
        assert_not_test_tier(self.cache, allow_sealed=False)
        self.code = code
        self.version = _digest(
            [
                code,
                _sha(Path(__file__)),
                TextStreamFeaturizer().identity(),
                np.__version__,
                pd.__version__,
                pyarrow.__version__,
                scipy.__version__,
                sklearn.__version__,
            ]
        )
        self._observed_key, self._observed_data = None, None

    def worker_args(self):
        return (
            "oci.evaluation.reference_cache:ReferenceReader",
            {"root": str(self.root), "arms": list(self.arms), "cache": str(self.cache), "code": self.code},
        )

    def freeze(self):
        self._observed_key, self._observed_data = None, None
        return super().freeze()

    def inputs(self, spec):
        inp = super().inputs(spec)
        files = self.manifest(spec.arm)["files"]
        directory = f"{spec.generator}/{spec.corpus}"
        patients_sha = files[directory + "/patients.parquet"]["sha256"]
        tabular_sha = files.get(directory + "/" + TABULAR_SIDECAR_FILE, {}).get("sha256")
        patient_key = _digest([self.version, patients_sha])
        matrix_key = _digest([patient_key, tabular_sha, inp.tabular_cols, spec.context_ids, spec.query_ids])

        def build():
            frame = self.patients(spec.arm, spec.generator, spec.corpus)
            if patient_key != self._observed_key:
                self._observed_data = self._observed_key = None
                obs = _cached(self.cache / "patients", patient_key, lambda: _observe(frame))
                obs["numbers"] = json.loads(obs["numbers"].tobytes())
                self._observed_key, self._observed_data = patient_key, obs
            positions = frame.index.get_indexer(inp.patients["patient_id"])
            if (positions < 0).any():
                raise ValueError("Cohort has unknown patients")
            x, q, _, _ = _ObservedFeaturizer(self._observed_data, positions).featurize(inp)
            return {"x": x, "q": q}

        data = _cached(self.cache / "cohorts", matrix_key, build)
        return SimpleNamespace(
            spec=spec,
            X_ctx=data["x"],
            X_q=data["q"],
            t_ctx=inp.t_ctx,
            y_ctx=inp.y_ctx,
            outcome_type=inp.outcome_type,
            event_ctx=inp.event_ctx,
        )
