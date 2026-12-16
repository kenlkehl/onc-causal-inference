"""Label-free featurizers for the sealed evaluator's classical baselines.

``TextStreamFeaturizer`` turns a cohort's inputs (notes and structured
modalities) into a numeric matrix without knowing which variables any generator
uses. Its names (``TextStreamFeaturizer``, the ``text_stream`` factory, and the
``text_stream_v2`` identity) are kept because pre-registered methods files and
recorded identities use them:

* TF-IDF word 1-2 grams of ``clinical_text`` reduced by truncated SVD (left
  out only when no context row's text has a token, as in ``pros_only``; any
  other vectorizer failure, such as every term pruned, is raised);
* generic numeric tokens: for every ``<words> <number>`` pair in the notes,
  the value in the most recent note, keyed by the preceding one or two words;
  keys written for at least ``min_key_fraction`` of the context rows are kept
  (missing values stay NaN, so the baselines' context-only preprocessing adds
  missingness indicators);
* the structured modality summary of ``oci.longitudinal.events``
  (``patient_summary_vector``) when the context rows carry structured modalities.

Every fitted piece (vocabulary, SVD, key selection) uses the cohort's context
rows only.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from oci.evaluation.heldout_data import CohortInputs

_PAIR = re.compile(r"([A-Za-z][A-Za-z/()'-]*(?:\s+[A-Za-z][A-Za-z/()'-]*)?)\s*[:=]?\s*(-?\d+(?:\.\d+)?)(?![\d.])")
_STRUCTURED_MODALITIES = ("labs", "encounters", "vitals", "pros")


def to_python(value: Any) -> Any:
    """Parquet list/struct values (numpy arrays of dicts) as plain lists and dicts."""

    if isinstance(value, np.ndarray):
        return [to_python(v) for v in value.tolist()]
    if isinstance(value, list):
        return [to_python(v) for v in value]
    if isinstance(value, dict):
        return {k: to_python(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def note_numbers(notes: list[dict[str, Any]]) -> dict[str, float]:
    """``key -> value`` from the most recent note writing each key."""

    out: dict[str, float] = {}
    for note in sorted(notes, key=lambda n: n.get("day_from_index", 0)):
        for words, number in _PAIR.findall(note.get("text") or ""):
            key = " ".join(words.lower().split()[-2:])
            try:
                out[key] = float(number)
            except ValueError:
                continue
    return out


def patient_notes(frame) -> list[list[dict[str, Any]]]:
    """Each row's notes (the ``notes`` modality, or its ``clinical_text`` as one note)."""

    if "notes" in frame:
        return [to_python(v) if v is not None else [] for v in frame["notes"]]
    return [[{"day_from_index": 0, "text": t}] for t in frame["clinical_text"].fillna("").astype(str)]


def _structured_rows(frame, notes: list[list[dict[str, Any]]] | None = None, *,
                     include_empty: bool = False, n_ctx: int | None = None) -> list[dict[str, Any]] | None:
    if not all(s in frame for s in _STRUCTURED_MODALITIES):
        return None
    notes = patient_notes(frame) if notes is None else notes
    rows = []
    for record, note_list in zip(frame.to_dict("records"), notes):
        row = {s: to_python(record.get(s)) if record.get(s) is not None else [] for s in _STRUCTURED_MODALITIES}
        row["notes"] = note_list
        rows.append(row)
    if not include_empty and not any(row[s] for row in rows[:n_ctx] for s in _STRUCTURED_MODALITIES):
        return None
    return rows


def modality_summary_matrix(frame, notes: list[list[dict[str, Any]]] | None = None, *,
                             n_ctx: int | None = None) -> np.ndarray | None:
    """``patient_summary_vector`` of every row, or ``None`` when no context row has structured modalities."""

    rows = _structured_rows(frame, notes, n_ctx=n_ctx)
    if rows is None:
        return None
    from oci.longitudinal.events import patient_summary_vector

    return np.asarray([patient_summary_vector(r) for r in rows], dtype=np.float64)


def modality_presence_matrix(frame, notes: list[list[dict[str, Any]]] | None = None, *,
                             n_ctx: int | None = None) -> np.ndarray | None:
    """``patient_presence_vector`` of every row, or ``None`` when no context row has structured modalities."""

    rows = _structured_rows(frame, notes, n_ctx=n_ctx)
    if rows is None:
        return None
    from oci.longitudinal.events import patient_presence_vector

    return np.asarray([patient_presence_vector(r) for r in rows], dtype=np.float64)


class TextStreamFeaturizer:
    def __init__(self, svd_dim: int = 64, max_features: int = 20000, min_df: int = 2,
                 max_numeric_keys: int = 96, min_key_fraction: float = 0.2, structured: bool = True):
        self.svd_dim = int(svd_dim)
        self.max_features = int(max_features)
        self.min_df = int(min_df)
        self.max_numeric_keys = int(max_numeric_keys)
        self.min_key_fraction = float(min_key_fraction)
        self.structured = bool(structured)

    def identity(self) -> dict[str, Any]:
        return {"kind": "text_stream_v2", "svd_dim": self.svd_dim, "max_features": self.max_features,
                "min_df": self.min_df, "max_numeric_keys": self.max_numeric_keys,
                "min_key_fraction": self.min_key_fraction, "structured": self.structured}

    def _tfidf(self, frame, n_ctx):
        texts = frame["clinical_text"].fillna("").astype(str).tolist()
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=min(self.min_df, max(1, n_ctx // 10)),
            max_features=self.max_features,
            sublinear_tf=True,
        )
        analyzer = vectorizer.build_analyzer()
        # The TF-IDF block is left out only when no context note has a token
        # (empty text, as in ``pros_only``); any other vectorizer failure is raised.
        if any(analyzer(t) for t in texts[:n_ctx]):
            return vectorizer.fit_transform(texts[:n_ctx]), vectorizer.transform(texts[n_ctx:])
        return None

    def _observed(self, frame, n_ctx):
        notes = patient_notes(frame)
        numbers = [note_numbers(n) for n in notes]
        if self.structured:
            return numbers, (modality_summary_matrix(frame, notes, n_ctx=n_ctx),
                             modality_presence_matrix(frame, notes, n_ctx=n_ctx))
        return numbers, ()

    def featurize(self, inputs: CohortInputs):
        n_ctx = inputs.n_ctx
        frame = inputs.patients
        n_q = len(frame) - n_ctx
        blocks_ctx, blocks_q = [], []

        if inputs.tabular_cols:
            from oci.tabular_pfn.preprocessing import TabularPreprocessor

            tab_cols = [c for c in inputs.tabular_cols if c in frame.columns]
            if tab_cols:
                pre_tab = TabularPreprocessor()
                pre_tab.fit(frame.iloc[:n_ctx], tab_cols, allow_empty=True)
                if pre_tab.feature_names:
                    X_tab_ctx, _ = pre_tab.transform(frame.iloc[:n_ctx])
                    X_tab_q, _ = pre_tab.transform(frame.iloc[n_ctx:])
                    blocks_ctx.append(X_tab_ctx.astype(np.float64))
                    blocks_q.append(X_tab_q.astype(np.float64))

        tfidf = self._tfidf(frame, n_ctx)
        if tfidf is not None:
            tfidf_ctx, tfidf_q = tfidf
            if tfidf_ctx.shape[1] >= 2 and n_ctx >= 2:
                k = max(1, min(self.svd_dim, tfidf_ctx.shape[1] - 1, n_ctx - 1))
                svd = TruncatedSVD(n_components=k, random_state=0)
                blocks_ctx.append(svd.fit_transform(tfidf_ctx))
                blocks_q.append(svd.transform(tfidf_q))
            elif tfidf_ctx.shape[1] == 1:
                blocks_ctx.append(tfidf_ctx.toarray())
                blocks_q.append(tfidf_q.toarray())

        numbers, modalities = self._observed(frame, n_ctx)
        counts = Counter(key for row in numbers[:n_ctx] for key in row)
        keys = [key for key, c in counts.most_common() if c >= self.min_key_fraction * n_ctx][: self.max_numeric_keys]
        if keys:
            matrix = np.array([[row.get(key, np.nan) for key in keys] for row in numbers], dtype=np.float64)
            blocks_ctx.append(matrix[:n_ctx])
            blocks_q.append(matrix[n_ctx:])

        for matrix in modalities:
            if matrix is not None:
                blocks_ctx.append(matrix[:n_ctx])
                blocks_q.append(matrix[n_ctx:])
        if not blocks_ctx:
            return np.zeros((n_ctx, 1), dtype=np.float64), np.zeros((n_q, 1), dtype=np.float64), None, None
        return np.hstack(blocks_ctx), np.hstack(blocks_q), None, None


def text_stream(**kwargs) -> TextStreamFeaturizer:
    return TextStreamFeaturizer(**kwargs)
