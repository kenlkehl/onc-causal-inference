"""Training-only latent axes of recurring pre-index statements.

Fit a regularized partial-correlation graph on patient-by-sentence incidence.
Cluster phrases before taking principal components so that a local contrast
can survive even when unrelated documentation dominates global variance.
All fitted quantities are functions of baseline training histories alone.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.spatial.distance import squareform

from oci.swarm_pipeline.schema import PatientHistory

# Keep decimal points within numeric mentions. Repeated values and timestamps
# should not fragment the vocabulary. Magnitudes belong in the numeric model.
_SENTENCE = re.compile(r"[!?;\n\r]+|(?<!\d)\.|\.(?!\d)")
_WORD = re.compile(r"\w+(?:\.\d+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def sentence_set(history: PatientHistory) -> frozenset[str]:
    """Canonical pre-index membership, invariant to note order and duplication."""
    statements = set()
    for note in history.notes:
        if not np.isfinite(note.day) or note.day > 0.0:
            continue
        for segment in _SENTENCE.split(str(note.text or "").casefold()):
            words = _WORD.findall(segment)
            if words:
                statements.add(
                    " ".join("#" if _NUMBER.fullmatch(t) else t for t in words)
                )
    return frozenset(statements)


def _incidence(rows: Sequence[frozenset[str]], vocab: dict[str, int]) -> np.ndarray:
    x: np.ndarray = np.zeros((len(rows), len(vocab)), dtype=np.float64)
    for i, row in enumerate(rows):
        for s in row:
            j = vocab.get(s)
            if j is not None:
                x[i, j] = 1.0
    return x


def _projector_axes(basis: np.ndarray) -> np.ndarray:
    """Orient a repeated eigenspace by projections of vocabulary coordinates.

    Individual eigenvectors can rotate arbitrarily. Their projector is unique.
    Repeatedly project the best remaining anchor and remove that direction.
    Resolve numerical ties in the training vocabulary's fixed lexical order.
    """
    projection = basis @ basis.T
    columns = []
    for _ in range(basis.shape[1]):
        pivot = int(np.argmax(np.round(np.diag(projection), 12)))
        col = projection[:, pivot].copy()
        col /= np.linalg.norm(col)
        projection -= np.outer(col, col)
        columns.append(col)
    return np.column_stack(columns)


def _pca_directions(correlation: np.ndarray, n_observed: int) -> np.ndarray:
    """Block PCA on groups of conditionally associated statements.

    A small ridge keeps the precision matrix defined with redundant statements.
    The upper noise edge for independent standardized columns is a dimension
    heuristic here. Binary occurrences and adaptive grouping violate the null
    model required to treat it as a significance test.
    """
    p = len(correlation)
    chol = cho_factor(correlation + 0.01 * np.eye(p), lower=True, check_finite=False)
    precision = cho_solve(chol, np.eye(p), check_finite=False)
    scale = np.sqrt(np.diag(precision))
    proximity = np.abs(precision) / np.outer(scale, scale)
    dist = squareform(1.0 - np.minimum(proximity, 1.0), checks=False)
    groups = fcluster(linkage(dist, method="average"), 0.75, criterion="distance")

    axes: list[tuple[float, np.ndarray]] = []

    def add_axes(indices: np.ndarray) -> bool:
        if len(indices) < 2:
            return False
        w, v = eigh(correlation[np.ix_(indices, indices)], check_finite=False)
        edge = (1.0 + np.sqrt(len(indices) / n_observed)) ** 2
        added = False
        stop = len(w)
        while stop and w[stop - 1] > edge + 1e-10:
            start = stop - 1
            while start and w[stop - 1] - w[start - 1] < 1e-9 * w[stop - 1]:
                start -= 1
            # Keep a tied block intact at the noise threshold and dimension cap.
            if w[start] > edge + 1e-10 and stop - start <= 16:
                block = v[:, start:stop]
                if stop - start == 1:
                    block = block * np.sign(block[np.argmax(np.abs(block)), 0])
                else:
                    block = _projector_axes(block)
                eigenvalue = float(np.mean(w[start:stop]))
                weights = np.zeros((p, stop - start), dtype=np.float64)
                weights[indices] = block / np.sqrt(eigenvalue)
                axes.append((eigenvalue / edge, weights))
                added = True
            stop = start
        return added

    # A diffuse topic can appear in global co-occurrence without any strong
    # pairwise partial correlations. Also check the as-yet unused statements.
    unused: np.ndarray = np.ones(p, dtype=bool)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        if add_axes(idx):
            unused[idx] = False
    if np.any(unused) and len(np.unique(groups[unused])) >= 2:
        add_axes(np.flatnonzero(unused))
    axes.sort(key=lambda pair: -pair[0])
    keep = []
    room = 16
    for _, block in axes:
        if block.shape[1] <= room:
            keep.append(block)
            room -= block.shape[1]
    return np.column_stack(keep) if keep else np.zeros((p, 0))


def fit_sentence_factors(
    train: Sequence[frozenset[str]],
    evaluation: Sequence[frozenset[str]],
    *,
    return_known: bool = False,
    axis_known: bool = False,
) -> tuple[np.ndarray, ...]:
    """Fit to cached sentence sets. Optionally return two additional masks.

    A known row has a loading above numerical roundoff on at least one
    retained axis. With axis_known=True return row-by-axis masks instead,
    so an unrelated topic cannot imply a known value of another factor.
    These masks do not depend on how the scores are thresholded.
    """
    if axis_known and not return_known:
        raise ValueError("axis_known requires return_known")

    def inactive() -> tuple[np.ndarray, ...]:
        result = (np.zeros((len(train), 0)), np.zeros((len(evaluation), 0)))
        if axis_known:
            return (
                *result,
                np.zeros_like(result[0], bool),
                np.zeros_like(result[1], bool),
            )
        if return_known:
            return (
                *result,
                np.zeros(len(train), dtype=bool),
                np.zeros(len(evaluation), dtype=bool),
            )
        return result

    n_obs = sum(bool(row) for row in train)
    freq = Counter(s for row in train for s in row)
    minimum = max(3, int(np.ceil(n_obs * 0.005)))
    candidates = [s for s, count in freq.items() if minimum <= count <= n_obs - minimum]
    if n_obs < 16 or len(candidates) < 2:
        return inactive()

    # Cap both the matrix and the inverse. Training prevalence and a lexical
    # tie break determine inclusion independently of all evaluation histories.
    candidates.sort(key=lambda s: (-freq[s], s))
    vocab = {s: j for j, s in enumerate(candidates[:512])}
    tr = _incidence(train, vocab)
    present = tr.any(axis=1)
    n_obs = int(present.sum())
    mean = tr[present].mean(axis=0)
    varying = (mean > 0.0) & (mean < 1.0)
    if n_obs < 16 or varying.sum() < 2:
        return inactive()
    mean = mean[varying]
    sd = np.sqrt(mean * (1.0 - mean))
    z = (tr[:, varying] - mean) / sd
    z[~present] = 0.0
    # Compute binary correlations from integer-valued occurrence counts.
    # Independent terms then have an exact zero numerator, unaffected by
    # the summation order of centered floating-point incidence columns.
    raw = tr[:, varying]
    counts = raw.sum(axis=0)
    denom = np.sqrt(counts * (n_obs - counts))
    cross = n_obs * (raw.T @ raw) - np.outer(counts, counts)
    weights = _pca_directions(cross / np.outer(denom, denom), n_obs)
    # A diffuse block can contain several independent topics. Numerical
    # leakage in an eigenvector must not count as an observed topic.
    tol = (
        np.finfo(weights.dtype).eps
        * max(n_obs, len(weights))
        * np.max(np.abs(weights), axis=0)
    )
    weights[np.abs(weights) <= tol] = 0.0

    def project(a: np.ndarray) -> np.ndarray:
        # Fixed per-row summation order also for a single query row.
        scores = np.einsum(
            "ij,jk->ik", np.ascontiguousarray(a), weights, optimize=False
        )
        projected: np.ndarray = np.clip(scores, -5.0, 5.0)
        return projected

    ev = _incidence(evaluation, vocab)
    ze = (ev[:, varying] - mean) / sd
    # Evidence is local to an axis. A statement from a different
    # topic cannot establish a collection of observed negatives here.
    # Opposing known statements may legitimately give a zero score.
    used = weights != 0.0
    train_known = (tr[:, varying] > 0) @ used
    eval_known = (ev[:, varying] > 0) @ used
    scores = (
        np.where(train_known, project(z), 0.0),
        np.where(eval_known, project(ze), 0.0),
    )
    if axis_known:
        return *scores, train_known, eval_known
    if return_known:
        return *scores, train_known.any(axis=1), eval_known.any(axis=1)
    return scores


def phrase_factor_axes(
    train_histories: Sequence[PatientHistory],
    evaluation_histories: Sequence[PatientHistory],
    *,
    return_known: bool = False,
) -> tuple[np.ndarray, ...]:
    """Return train and evaluation scores. Missing and unseen text map to zero."""
    return fit_sentence_factors(
        tuple(map(sentence_set, train_histories)),
        tuple(map(sentence_set, evaluation_histories)),
        return_known=return_known,
    )
