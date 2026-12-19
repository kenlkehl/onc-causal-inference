"""Dev-only indirect prose. Context and both versions of each query give
exactly the same evidence about the patient, including report absences.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .vignettes import STATEMENTS


@lru_cache(maxsize=1)
def sentences():
    blocks = []
    for section in STATEMENTS.strip().split("\n\n"):
        rows = [line.split(" | ") for line in section.splitlines()]
        blocks.append(rows)
    terms = np.asarray(blocks)
    if terms.shape != (8, 6, 6) or len({s.lower() for s in terms.ravel()}) != terms.size:
        raise ValueError("unusable or ambiguous phrases")
    return terms.reshape(8, 6, 2, 3)


@dataclass
class Narratives:
    # Only context, usual, and changed are inputs to a text reader.
    # The other fields are used in the outcome simulator and metrics.
    context: list
    usual: list
    changed: list
    hidden: np.ndarray
    estimate: np.ndarray
    strength: np.ndarray
    frequency: np.ndarray


def quote(text):
    return " ".join(s + "." for s in text)


def simulate(i, n=4096, q=512, *, strength=None, keep=None, style=None, seed=534106):
    if n < 16 or q <= 0:
        raise ValueError("specify context and query patients")
    if strength is None:
        strength = (0.42, 0.55, 0.67)[i % 3]
    if keep is None:
        keep = (0.78, 0.56, 0.68)[i % 3]
    if style is None:
        style = 0.88 if i % 6 >= 3 else 0.5
    if not 0.0 < keep <= 1.0 or not 0.5 <= style <= 1 or not 0 <= strength < 1.0:
        raise ValueError("invalid report design")
    forms = sentences()
    h, b = forms.shape[:2]
    rng = np.random.default_rng([seed, i, n, q])
    rate = rng.uniform(0.22, 0.78, h)
    actual = rng.uniform(0.76, 1.21, (h, b)) * strength
    actual = actual.clip(0, 0.94)
    # Independent latent signs with varying prevalence and multiple
    # imperfect manifestations. Reports can be absent in either state.
    hidden = 2 * (rng.random((n + q, h)) < rate).astype(np.int8) - 1
    observed = (
        2 * (rng.random((n + q, h, b)) < (1.0 + actual * hidden[:, :, None]) / 2).astype(np.int8)
        - 1
    )
    reported = rng.random(observed.shape) < keep
    # Also vary statement style independently of health.
    author = rng.integers(2, size=(n + q, 1, 1))
    wording = np.where(rng.random(observed.shape) < style, author, 1 - author)
    posterior = np.tanh(
        0.5 * np.log(rate / (1.0 - rate)) + np.sum(reported * observed * np.arctanh(actual), 2)
    )
    # A positive sign makes the first report more probable. Do not reveal
    # the sign, report number, amount of evidence, or grouping of topics.
    regular = forms[np.arange(h)[:, None], np.arange(b), (observed < 0).astype(np.int8), wording]
    other = forms[np.arange(h)[:, None], np.arange(b), (observed < 0).astype(np.int8), 2]
    standard = []
    changed = []
    for j, mask in enumerate(reported):
        words = regular[j][mask]
        order = rng.permutation(len(words))
        parts = np.array_split(order, rng.integers(3, 6))
        times = np.sort(-rng.choice(np.arange(2, 105), len(parts), replace=False))

        def compose(x, parts=parts, times=times):
            return [
                {"day_from_index": int(day), "text": quote(x[idx])}
                for idx, day in zip(parts, times, strict=True)
                if len(idx)
            ]

        standard.append(compose(words))
        if j >= n:
            changed.append(compose(other[j][mask]))
    return Narratives(standard[:n], standard[n:], changed, hidden, posterior, actual, rate)
