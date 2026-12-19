"""Find recurring observations when complete statements seldom repeat.

The core of a short statement can recur with variable surrounding text.
Build the dictionary with patient frequency, pruning extensions of rare
phrases. Only the context has a say in which phrases are considered.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def sequence(term):
    return tuple(_WORD.findall(term.lower()))


def counts(rows, minimum, maximum):
    # Compress repeated sentences once. Positions are within a sentence.
    words = {key: sequence(key) for key in set().union(*rows)}
    frequent = {}
    pending = {k: [(j, u[j : j + 2]) for j in range(len(u) - 1)] for k, u in words.items()}
    for size in range(2, maximum + 1):
        appearances = Counter()
        for row in rows:
            candidates = set()
            for k in row:
                candidates.update(token for _, token in pending.get(k, ()))
            appearances.update(candidates)
        kept = {k: v / len(rows) for k, v in appearances.items() if v >= minimum * len(rows)}
        if not kept:
            break
        frequent.update(kept)
        # Both shorter adjacent spans must be frequent if their union is.
        next_spans = {}
        for key, pos in pending.items():
            u = words[key]
            spans = []
            for j, s in pos:
                if j + size < len(u) and s in kept and u[j + 1 : j + size + 1] in kept:
                    spans.append((j, u[j : j + size + 1]))
            if spans:
                next_spans[key] = spans
        pending = next_spans
        if not pending:
            break
    return frequent


def cohesion(rows, rates):
    # Count sentences, including repeated reports in different patients. A
    # word repeated in one sentence still contributes only once. Downward
    # closure of frequent spans guarantees each split has both marginals.
    freq = Counter()
    n = 0
    longest = max(map(len, rates), default=1)
    for key, count in Counter(s for row in rows for s in row).items():
        w = sequence(key)
        seen = set()
        for j in range(len(w)):
            for k in range(j + 1, min(j + longest, len(w)) + 1):
                token = w[j:k]
                if len(token) > 1 and token not in rates:
                    break
                seen.add(token)
        for token in seen:
            freq[token] += count
        n += count
    scores = {}
    for w in rates:
        most = max(freq[w[:j]] * freq[w[j:]] for j in range(1, len(w)))
        scores[w] = max(0.0, math.log(n * freq[w] / most))
    return scores


@dataclass
class Fragments:
    rates: dict
    maximum: int
    scores: dict

    @classmethod
    def fit(cls, rows, *, minimum=0.02, maximum=12, coherent=True):
        if len(rows) < 16 or not 0.0001 <= minimum < 0.5 or not 2 <= maximum <= 32:
            raise ValueError("invalid context or fragment settings")
        rates = counts(rows, minimum, maximum)
        return cls(rates, maximum, cohesion(rows, rates) if coherent else {})

    def core(self, term):
        words = sequence(term)
        best = 0.0
        winner = None
        for j in range(len(words)):
            for k in range(j + 2, min(j + self.maximum, len(words)) + 1):
                piece = words[j:k]
                p = self.rates.get(piece)
                if p is None:
                    break
                # Prefer long spans that distinguish patients over common
                # writing habits. Stop when the phrase becomes too rare.
                rank = (k - j) ** 2 * (1.0 - p) * self.scores.get(piece, 1.0)
                if rank > best:
                    winner = piece
                    best = rank
        if winner is None:
            return None
        return " ".join(winner)

    def project(self, rows):
        shared = {key: self.core(key) for key in set().union(*rows)}
        return [{shared[t] for t in row if shared[t] is not None} for row in rows]


def trim_markers(rows, compressed, *, minimum=0.02):
    """Learn frequent text *around* a discovered phrase, on context only.

    Require the same surround with different central observations. A
    recurring phrase that extends just one observation is never enough.
    These are weak clues to writing habits, not a clinical polarity parser.
    """
    before, after = Counter(), Counter()
    left, right = {}, {}
    num = 0
    for s, count in Counter(s for row in rows for s in row).items():
        if s not in compressed:
            continue
        w = sequence(s)
        center = compressed[s]
        for j in range(len(w) - len(center) + 1):
            if w[j : j + len(center)] == center:
                b, a = w[:j], w[j + len(center) :]
                num += count
                if b:
                    before[b] += count
                    left.setdefault(b, set()).add(center)
                if a:
                    after[a] += count
                    right.setdefault(a, set()).add(center)
                break

    def top(c, diversity):
        return {k for k, v in c.items() if v >= minimum * num and len(diversity[k]) >= 8}

    return top(before, left), top(after, right)


@dataclass
class Reader:
    dictionary: Fragments
    leading: set
    trailing: set
    terms: set

    @classmethod
    def fit(cls, rows, *, restrict=True, minimum=0.02, maximum=12, coherent=True):
        from .phrase_groups import alternatives, indicators, vocabulary

        d = Fragments.fit(rows, minimum=minimum, maximum=maximum, coherent=coherent)
        unique = {s: d.core(s) for s in set().union(*rows)}
        values = [{unique[s] for s in row if unique[s] is not None} for row in rows]
        terms = vocabulary(values, minimum=minimum)
        if restrict and terms:
            keep = alternatives(indicators(values, terms).toarray().astype(float))
            terms = [t for t, use in zip(terms, keep, strict=True) if use]
        allowed = set(terms)
        leading, trailing = trim_markers(
            rows, {s: sequence(w) for s, w in unique.items() if w in allowed}
        )
        return cls(d, leading, trailing, allowed)

    def phrase(self, s, *, retain=False):
        token = self.dictionary.core(s)
        if token in self.terms:
            return token
        if not retain:
            return None
        # An unfamiliar description is eligible for a soft linguistic
        # match once recognized surrounding stock phrases are removed.
        w = sequence(s)
        i = max((i for i in range(1, len(w)) if w[:i] in self.leading), default=0)
        j = min((j for j in range(i + 1, len(w)) if w[j:] in self.trailing), default=len(w))
        return " ".join(w[i:j]) if j - i >= 2 else s

    def project(self, rows, *, retain=False):
        unique = {s: self.phrase(s, retain=retain) for s in set().union(*rows)}
        return [{unique[s] for s in row if unique[s] is not None} for row in rows]


@dataclass
class FragmentFactors:
    reader: Reader
    groups: object

    @classmethod
    def fit(cls, context, *, encoder=None, restrict=True):
        from .clauses import clauses
        from .phrase_groups import PhraseGroups

        rows = [clauses(r or []) for r in context]
        reader = Reader.fit(rows, restrict=restrict)
        groups = PhraseGroups.learn(reader.project(rows), encoder=encoder, recover_dense=True)
        return None if groups is None else cls(reader, groups)

    def transform(self, notes, **options):
        from .clauses import clauses

        rows = [clauses(r or []) for r in notes]
        return self.groups.project(
            self.reader.project(rows, retain=self.groups.encoder is not None), **options
        )
