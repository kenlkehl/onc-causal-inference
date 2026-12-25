"""Optional soft projection for unseen wording on individual axes.

The input scores and masks must come from fit_sentence_factors on this split.
Known entries keep their original scores. Predictions on novel text are continuous
proxies, never evidence that a support condition has been observed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax

from .neural_text import FrozenClinicalNoteEmbedder
from .phrase_factors import _incidence


class SentenceEncoder:
    """Study-local memoization of one fixed CPU sentence-to-vector map.

    The underlying encoder hashes the input and keeps an instance-local cache.
    A one-item transformer batch avoids numerical changes from neighboring rows.
    Reuse this callable across splits, but refit the projection for each split.
    """

    def __init__(self) -> None:
        self._encoder = FrozenClinicalNoteEmbedder(
            device="cpu",
            precision="fp32",
            batch_size=1,
            strip_markdown=False,
            use_global_cache=False,
            release_model_after_encode=False,
        )

    def __call__(self, statement: str) -> np.ndarray:
        import torch

        # Lazy initialization of a fixed transformer can advance torch's
        # global CPU stream. Novel query wording must not change later fits.
        with torch.random.fork_rng(devices=[]):
            vector: np.ndarray = self._encoder.encode_texts((statement,))[0][0]
            return vector


def _unit(a: np.ndarray) -> np.ndarray:
    """Row normalization, mapping exactly zero vectors to zero."""
    scaled: np.ndarray = a / np.maximum(
        np.linalg.norm(a, axis=-1, keepdims=True), 1e-12
    )
    return scaled


def _labels(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the signed relation of each phrase to each score.

    Regress incidence on all scores at once to reduce associations borrowed
    from other axes. For standardized independent axes the slope divided by
    prevalence estimates the mean score when the phrase is present. A small
    ridge handles collinearity. The threshold screens weak relations, without
    any inferential interpretation after selection of factors on these rows.
    """
    mean = x.mean(axis=0)
    xc = x - mean
    zc = z - z.mean(axis=0)
    slopes = solve(zc.T @ zc + np.eye(z.shape[1]), zc.T @ xc, assume_a="pos").T
    residual = xc - zc @ slopes.T
    rms = np.sqrt(np.maximum(np.mean(residual**2, axis=0), 1e-10))
    strength = np.sqrt(len(x)) * np.abs(slopes) / rms[:, None]
    linked = strength > np.sqrt(2.0 * np.log(2.0 * slopes.size))
    targets = np.clip(slopes / np.maximum(mean[:, None], 1e-12), -2.0, 2.0)
    return targets, linked


def _contrasts(
    h: np.ndarray, targets: np.ndarray, linked: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit topic-specific directions, centered halfway between the two signs."""
    coef = np.zeros((h.shape[1], linked.shape[1]))
    bias = np.zeros(linked.shape[1])
    for j in range(linked.shape[1]):
        mask = linked[:, j]
        y, f = targets[mask, j], h[mask]
        pos, neg = y > 0, y < 0
        # One isolated phrase on either side gives no replication of wording.
        if min(pos.sum(), neg.sum()) < 2:
            continue
        w = np.where(pos, 0.5 / pos.sum(), 0.5 / neg.sum())
        midpoint = w @ f
        g = f - midpoint
        # Unit sentence vectors. A quarter unit of ridge damps poorly resolved
        # directions, with the dual solve bounded by the vocabulary cap.
        alpha = solve(g @ g.T + 0.25 * np.eye(len(g)), y - w @ y, assume_a="pos")
        coef[:, j] = g.T @ alpha
        bias[j] = -midpoint @ coef[:, j]
    return coef, bias


def project_unseen_factors(
    train: Sequence[frozenset[str]],
    evaluation: Sequence[frozenset[str]],
    z: np.ndarray,
    zq: np.ndarray,
    train_known: np.ndarray,
    eval_known: np.ndarray,
    *,
    encode: Callable[[str], np.ndarray],
) -> np.ndarray:
    """Return a copy of evaluation scores with an optional unseen-text proxy.

    Use fit_sentence_factors(..., return_known=True, axis_known=True) and
    the same sequences of sentence sets. Row masks remain supported for
    callers requesting all-or-nothing transfer. The encoder must be a
    fixed row-wise map, e.g. a shared SentenceEncoder. Keep the original masks
    for reporting, support rules and any decision requiring exact evidence.
    """
    z = np.asarray(z, dtype=float)
    out: np.ndarray = np.array(zq, dtype=float, copy=True)
    train_known = np.asarray(train_known, dtype=bool)
    eval_known = np.asarray(eval_known, dtype=bool)
    if (
        z.ndim != 2
        or z.shape[0] != len(train)
        or out.shape != (len(evaluation), z.shape[1])
        or not (
            (train_known.shape == z.shape and eval_known.shape == out.shape)
            or (
                train_known.shape == (len(train),)
                and eval_known.shape == (len(evaluation),)
            )
        )
    ):
        raise ValueError("Mismatched phrase scores, masks or row counts")
    if train_known.ndim == 1:
        train_known = np.broadcast_to(train_known[:, None], z.shape)
        eval_known = np.broadcast_to(eval_known[:, None], out.shape)
    out[~eval_known] = 0.0
    z = np.where(train_known, z, 0.0)
    observed = train_known.any(axis=1)
    if z.shape[1] == 0 or observed.sum() < 16 or np.all(eval_known):
        return out

    # Match the recurrent-phrase budget of fit_sentence_factors. Seen but
    # uninformative statements cannot act as evidence by being re-encoded.
    freq = Counter(s for row in train for s in row)
    n_obs = sum(bool(row) for row in train)
    minimum = max(3, int(np.ceil(n_obs * 0.005)))
    terms = [s for s, count in freq.items() if minimum <= count <= n_obs - minimum]
    terms.sort(key=lambda s: (-freq[s], s))
    terms = terms[:512]
    if len(terms) < 4:
        return out
    unknown = {
        i: tuple(sorted(s for s in evaluation[i] if s not in freq))
        for i in np.flatnonzero(~eval_known.all(axis=1))
    }
    if not any(unknown.values()):
        return out
    # Fix the order of training reductions independently of caller ordering.
    rows = sorted(np.flatnonzero(observed), key=lambda i: tuple(sorted(train[i])))
    x = _incidence([train[i] for i in rows], {s: j for j, s in enumerate(terms)})
    # Never learn a polarity for an axis from rows missing that axis.
    # One solve per distinct observation pattern, at most 16.
    targets = np.zeros((len(terms), z.shape[1]))
    linked = np.zeros_like(targets, dtype=bool)
    patterns, inverse = np.unique(train_known[rows].T, axis=0, return_inverse=True)
    for block, mask in enumerate(patterns):
        if mask.sum() >= 16:
            values, signal = _labels(x[mask], z[rows][mask])
            axes = inverse == block
            targets[:, axes] = values[:, axes]
            linked[:, axes] = signal[:, axes]
    if not np.any(
        (np.sum(linked & (targets > 0), axis=0) >= 2)
        & (np.sum(linked & (targets < 0), axis=0) >= 2)
    ):
        return out

    def vector(s: str) -> np.ndarray:
        a = np.asarray(encode(s), dtype=float)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError("Expected a finite nonempty sentence vector")
        return _unit(a)

    e = np.stack([vector(s) for s in terms])
    if not np.any(np.ptp(e, axis=0) > 1e-12):
        return out
    center = e.mean(axis=0)
    h = _unit(e - center)
    coef, bias = _contrasts(h, targets, linked)
    if not np.any(coef):
        return out
    # Calibrate affinities on the training vocabulary alone. Uniform
    # affinity gives no topical evidence. If every phrase loads on an axis,
    # use absolute similarity instead of comparing to an absent background.
    temperature = max(0.5 * np.std(h @ h.T - np.eye(len(h))), 1e-8)
    prior = linked.mean(axis=0)
    common = prior == 1.0
    indicators: np.ndarray = linked.astype(float)
    memo: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def vote(s: str) -> tuple[np.ndarray, np.ndarray]:
        if s not in memo:
            a = vector(s)
            if a.shape != center.shape:
                raise ValueError("Sentence encoder dimension changed")
            if not np.any(a):
                memo[s] = (np.zeros_like(prior), np.zeros_like(prior))
                return memo[s]
            b = _unit(a - center)
            sim = h @ b
            affinity = softmax(sim / temperature)
            mass = affinity @ indicators
            weight = np.maximum(0.0, (mass - prior) / np.maximum(1.0 - prior, 1e-12))
            weight[common] = np.clip(sim.max(), 0.0, 1.0)
            memo[s] = (weight * np.clip(b @ coef + bias, -2.0, 2.0), weight)
        return memo[s]

    for i, words in unknown.items():
        if words:
            evidence, mass = np.sum([vote(s) for s in words], axis=0)
            aligned = np.clip(evidence / np.maximum(mass, 1.0), -2.0, 2.0)
            missing = ~eval_known[i]
            out[i, missing] = aligned[missing]
    return out
