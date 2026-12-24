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
        for j in np.flatnonzero(w > edge + 1e-10)[::-1]:
            # A repeated eigenvalue has no individually identified axes.
            if (j > 0 and w[j] - w[j - 1] < 1e-9 * w[j]) or (
                j + 1 < len(w) and w[j + 1] - w[j] < 1e-9 * w[j]
            ):
                continue
            weights: np.ndarray = np.zeros(p, dtype=np.float64)
            sign = np.sign(v[np.argmax(np.abs(v[:, j])), j])
            weights[indices] = sign * v[:, j] / np.sqrt(w[j])
            axes.append((float(w[j] / edge), weights))
            added = True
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
    if not axes:
        return np.zeros((p, 0))
    directions: np.ndarray = np.column_stack([v for _, v in axes[:16]])
    return directions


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
    # An entirely unseen vocabulary carries no evidence for either sign.
    # Avoid mapping it to the score for a collection of observed negatives.
    used = np.any(weights != 0.0, axis=1)
    train_known = np.asarray(tr[:, varying][:, used].any(axis=1))
    eval_known = np.asarray(ev[:, varying][:, used].any(axis=1))
    z[~train_known] = 0.0
    ze[~eval_known] = 0.0
    if axis_known:
        # Membership is based on exact occurrence and a nonzero loading.
        # A zero score from opposing statements can be informative.
        used_by_axis = weights != 0.0
        return (
            project(z),
            project(ze),
            (tr[:, varying] > 0) @ used_by_axis,
            (ev[:, varying] > 0) @ used_by_axis,
        )
    if return_known:
        return project(z), project(ze), train_known, eval_known
    return project(z), project(ze)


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
