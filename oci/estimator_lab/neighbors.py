"""Context co-occurrence for transferring unfamiliar reporting language.

Each unknown sentence has a small list of likely context phrases or no
match. Other sentences in the *same note* can help disambiguate the match.
The note cannot affect its own vocabulary or any other patient's features.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse


def affinity(both, total, *, strength=12, cap=6):
    # A smoothed log observed/expected co-occurrence. When there is no
    # evidence for a pair, use zero. Never support a match with itself.
    both = np.asarray(both, dtype=float)
    if (
        both.ndim != 2
        or both.shape[0] != both.shape[1]
        or not total > 0
        or not strength > 0
        or not cap > 1
    ):
        raise ValueError("invalid counts or parameters")
    n = np.diag(both)
    if (
        not np.isfinite(both).all()
        or np.any(both < 0)
        or not np.allclose(both, both.T)
        or np.any(both > n)
        or np.any(n > total)
    ):
        raise ValueError("invalid co-occurrence")
    expected = n[:, None] * n[None, :] / total
    q = np.log(np.clip((both + strength) / (expected + strength), 1.0 / cap, cap))
    np.fill_diagonal(q, 0.0)
    return q.astype(np.float32)


def nearest(sim, count=8):
    if not 1 <= count <= 256 or sim.ndim != 2 or not sim.shape[1] or not np.isfinite(sim).all():
        raise ValueError("invalid similarity array")
    k = min(count, sim.shape[1])
    cols = np.argpartition(-sim, k - 1, axis=1)[:, :k].copy()
    return cols, np.take_along_axis(sim, cols, axis=1)


def accumulate(values, rows, terms, n, m):
    ri = np.broadcast_to(rows[:, None], values.shape)
    return sparse.csr_matrix((values.ravel(), (ri.ravel(), terms.ravel())), shape=(n, m))


def influence(docs, terms, base, k, aff):
    # One pass from the initial, independent sentence matches. Deduct
    # the whole current sentence so its guesses cannot reinforce each other.
    n = len(aff)
    p = accumulate(base, docs, terms, k, n)
    evidence = (p @ aff)[docs[:, None], terms]
    for j in range(terms.shape[1]):
        evidence -= base[:, j, None] * aff[terms, terms[:, j, None]]
    size = np.asarray(p.sum(1)).ravel()[docs] - base.sum(1)
    return evidence / np.sqrt(np.maximum(1.0, size[:, None]))


def constrain(counts, exact, group):
    # Every row of the grouping matrix belongs to one group of indicators
    # that were never observed together with another member of that group.
    membership = group.argmax(1)
    values = np.asarray(counts).copy()
    values[(exact @ group)[:, membership] > 0] = 0.0
    values /= np.maximum(1.0, (values @ group)[:, membership])
    return exact + values


def evidence(
    patient,
    docs,
    terms,
    sim,
    known,
    exact,
    group,
    aff,
    *,
    scale=32.0,
    reject=0.55,
    weights=(1.0,),
    clip=4.0,
):
    """Yield patients x terms arrays for settings of the neighbor strength.

    patient maps each document to an input patient. docs maps each sentence
    to a document. Explicitly matched observations stay fixed and never
    compete with a new wording. Unmatched sentences can abstain.
    """
    n, m = exact.shape
    if not (
        0.0 < scale <= 100
        and -1 <= reject <= 1
        and len(known) == len(sim) == len(docs)
        and sim.shape == terms.shape
        and aff.shape == (m, m)
        and len(group) == m
    ):
        raise ValueError("invalid language settings")
    if not len(sim):
        for _ in weights:
            yield exact.copy()
        return
    odds = (sim - reject) * scale

    def assign(logits):
        mass = np.exp(np.minimum(logits, 50.0))
        p = mass / (1.0 + mass.sum(1, keepdims=True))
        p[known] = 0.0
        p[known, 0] = 1.0
        return p

    change = influence(docs, terms, assign(odds), len(patient), aff)
    for strength in weights:
        delta = np.clip(change * strength, -clip, clip)
        p = assign(odds + delta)
        p[known] = 0.0
        z = accumulate(p, patient[docs], terms, n, m)
        yield constrain(z.toarray(), exact, group)


def layout(names, rows, count=8):
    """Index observed sentences by patient and individual document."""
    available = set(names)
    unknown = sorted({s for group in rows for doc in group for s in doc if s not in available})
    index = {s: j for j, s in enumerate([*names, *unknown])}
    owners = []
    which = []
    text = []
    for j, group in enumerate(rows):
        for doc in group:
            reps = sorted(doc)
            which.extend([len(owners)] * len(reps))
            owners.append(j)
            text.extend(index[s] for s in reps)
    known = np.asarray(text, dtype=np.int64) < len(names)
    size = min(count, len(names))
    indices = np.zeros((len(names) + len(unknown), size), dtype=np.int32)
    scores = np.zeros_like(indices, dtype=np.float32)
    indices[: len(names), 0] = np.arange(len(names))
    return (
        np.array(owners, dtype=int),
        np.array(which, dtype=int),
        np.array(text, dtype=int),
        unknown,
        indices,
        scores,
        known,
    )


@dataclass
class DocumentFactors:
    """Learn anonymous report factors and the language surrounding them.

    Context scores are computed from exact terms. Transfer to a new chart
    only fills gaps. It can introduce a systematic context/query difference.
    """

    names: list
    model: object
    encoder: object
    center: np.ndarray
    prototype: np.ndarray
    groups: np.ndarray
    affinity: np.ndarray
    fitted: np.ndarray

    @classmethod
    def fit(cls, records, *, encoder, restrict=True):
        from .clauses import clauses
        from .incidence import categorical_groups
        from .phrase_groups import PhraseGroups, indicators, normalize

        if encoder is None:
            raise ValueError("document transfer requires a sentence encoder")
        terms = [clauses(group or []) for group in records]
        learned = PhraseGroups.learn(terms, restrict=restrict)
        if learned is None:
            return None
        names = learned.terms
        x = indicators(terms, names).toarray().astype(float)
        # Count co-reporting at the note level, separately from the
        # patient-level associations that define the measurements.
        obs = np.zeros((len(names), len(names)))
        total = 0
        for j in range(0, len(records), 256):
            part = [clauses([doc]) for items in records[j : j + 256] for doc in (items or [])]
            m = indicators(part, names).astype(float)
            obs += (m.T @ m).toarray()
            total += len(part)
        vectors = encoder(names)
        center = vectors.mean(0)
        return cls(
            names,
            learned.model,
            encoder,
            center,
            normalize(vectors - center),
            categorical_groups(x),
            affinity(obs, total),
            learned.model.transform(x),
        )

    def transform(self, records):
        from .clauses import clauses
        from .phrase_groups import indicators, normalize

        if not len(records):
            return np.empty((0, self.fitted.shape[1]))
        # No sharing of measurements, scores, or threshold estimates
        # among query patients. Batch only to save repeated embedding.
        parts = []
        for offset in range(0, len(records), 128):
            rows = [
                [clauses([doc]) for doc in (group or [])]
                for group in records[offset : offset + 128]
            ]
            exact = (
                indicators([set().union(*row) for row in rows], self.names).toarray().astype(float)
            )
            owners, which, text, unknown, idx, sim, known = layout(self.names, rows)
            n = len(self.names)
            for j in range(0, len(unknown), 2048):
                phrases = unknown[j : j + 2048]
                z = normalize(self.encoder(phrases) - self.center)
                ix = slice(n + j, n + j + len(phrases))
                idx[ix], sim[ix] = nearest(z @ self.prototype.T)
            estimate = next(
                evidence(
                    owners,
                    which,
                    idx[text],
                    sim[text],
                    known,
                    exact,
                    self.groups,
                    self.affinity,
                    weights=(4.0,),
                )
            )
            a = ((estimate - self.model.center) @ self.model.axes) / self.model.scales
            parts.append(np.tanh((a + self.model.bias) * self.model.temperature))
        return np.vstack(parts)
