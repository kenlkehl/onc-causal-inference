"""Unlabeled measurement groups from recurring short statements.

Every aspect of feature learning uses context text alone. A frozen sentence
encoder is an optional means of transferring estimated evidence to new
wordings. It neither generates a glossary nor supplies clinical labels.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .clauses import clauses
from .incidence import Incidence, categorical_groups
from .inventory import coordinates
from .shared_language import conditioned


def vocabulary(rows, *, limit=1536, minimum=0.02):
    n = len(rows)
    if n < 16 or not 0 < minimum < 0.5 or not 1 <= limit <= 4096:
        raise ValueError("invalid number of patients or phrase settings")
    count = Counter()
    for row in rows:
        count.update(row)
    keys = [key for key, k in count.items() if minimum * n <= k <= n * (1.0 - minimum)]
    return sorted(keys, key=lambda key: (-count[key] * (n - count[key]), key))[:limit]


def indicators(rows, words):
    ix = {s: j for j, s in enumerate(words)}
    cols = []
    offset = [0]
    for row in rows:
        cols.extend(sorted(ix[s] for s in row if s in ix))
        offset.append(len(cols))
    return csr_matrix((np.ones(len(cols), np.float32), cols, offset), shape=(len(rows), len(words)))


def alternatives(x):
    """Retain phrases with evidence for at least one alternative report."""
    g = categorical_groups(x)
    return g.sum(0)[g.argmax(1)] >= 2


def normalize(z):
    return z / np.maximum(1.0e-7, np.linalg.norm(z, axis=1, keepdims=True))


def align(values, query, *, scale=16.0, reject=0.35):
    """Unmatched statements can supply fractional evidence or abstain."""
    if not (0 < scale <= 200 and -1 <= reject <= 1):
        raise ValueError("invalid matching rule")
    center = values.mean(0)
    similarity = normalize(query - center) @ normalize(values - center).T
    mass = np.exp((similarity.astype(float) - reject) * scale)
    return mass / (1.0 + mass.sum(axis=1, keepdims=True))


@dataclass
class PhraseGroups:
    terms: list
    model: Incidence
    vectors: np.ndarray | None
    encoder: object | None

    @classmethod
    def learn(
        cls,
        rows,
        *,
        encoder=None,
        limit=1536,
        minimum=0.02,
        adjust=True,
        link=True,
        restrict=False,
        **options,
    ):
        terms = vocabulary(rows, limit=limit, minimum=minimum)
        if not terms:
            return None
        x = indicators(rows, terms)
        if restrict:
            keep = alternatives(x.toarray().astype(float))
            if not keep.any():
                return None
            x = x[:, keep]
            terms = [t for t, use in zip(terms, keep, strict=True) if use]
        vec = encoder(terms) if encoder is not None else None
        if adjust and vec is not None and link:
            from .language_bridge import bridge

            isolated = bridge(x.toarray(), vec)
            if isolated is not None:
                return cls(terms, isolated, vec, encoder)
        if adjust:
            m, _ = conditioned(x, estimator="pool", **options)
        else:
            m = coordinates(x, **options)
        if not m.axes.shape[1]:
            return None
        return cls(terms, m, vec, encoder)

    @classmethod
    def fit(cls, context, **options):
        return cls.learn([clauses(r or []) for r in context], **options)

    def project(self, rows, *, scale=16.0, reject=0.35, transfer=True):
        x = indicators(rows, self.terms).toarray()
        if transfer and self.encoder is not None:
            # No updating with query frequencies. Only collect the unique
            # strings to avoid encoding the same sentence many times.
            extra = sorted(set().union(*rows) - set(self.terms))
            if extra:
                out = x.astype(float)
                for j in range(0, len(extra), 2048):
                    batch = extra[j : j + 2048]
                    weights = align(self.vectors, self.encoder(batch), scale=scale, reject=reject)
                    out += indicators(rows, batch) @ weights
                x = np.minimum(1.0, out)
        # Binary presence and soft extensions share the same fitted
        # center and log odds. Fractional counts are approximate.
        score = (x - self.model.center) @ self.model.axes + self.model.bias
        return np.tanh(score * self.model.temperature)

    def transform(self, notes, **options):
        return self.project([clauses(r or []) for r in notes], **options)
