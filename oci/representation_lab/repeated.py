"""Discover features from recurrence across different notes for the same person.

No treatment, outcome, clinical variable names or patient identifiers are
inputs. Within a study only the training histories estimate the language map.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from sklearn.utils.extmath import randomized_svd

from oci.estimator_lab.orient import rotate
from oci.note_learning.records import Histories


@dataclass(frozen=True)
class Panel:
    documents: sparse.csr_matrix
    patient: np.ndarray

    def __post_init__(self):
        p = self.patient
        if (
            p.ndim != 1
            or len(p) < 2
            or p.dtype.kind != "i"
            or p[0] != 0
            or np.any(p[1:] <= p[:-1])
            or p[-1] != self.documents.shape[0]
            or not sparse.isspmatrix_csr(self.documents)
            or not np.isfinite(self.documents.data).all()
        ):
            raise ValueError("each patient needs one or more valid notes")

    @property
    def size(self):
        return np.diff(self.patient)

    def mean(self):
        owner = np.repeat(np.arange(len(self.size), dtype=np.int32), self.size)
        aggregate = sparse.csr_matrix(
            (
                np.ones(len(owner), np.float32),
                (owner, np.arange(len(owner), dtype=np.int32)),
            ),
            shape=(len(self.size), len(owner)),
        )
        return (aggregate @ self.documents).toarray() / self.size[:, None].astype(
            np.float32
        )

    @classmethod
    def from_notes(cls, h: Histories, vocab: int):
        h.validate()
        if not len(h.tokens) or np.max(h.tokens) >= vocab or np.min(h.tokens) < 2:
            raise ValueError("incompatible tokenizer")
        # The same word appearing several times in one note is one vote.
        a = sparse.csr_matrix(
            (
                np.ones(len(h.tokens), np.float32),
                h.tokens.astype(np.int32),
                h.ptr.copy(),
            ),
            shape=(len(h.dates), vocab),
        )
        a.sum_duplicates()
        a.data.fill(1)
        return cls(a, h.patient.copy())


def measurement_noise(docs, ptr):
    """Unbiased average sampling covariance of patient means, under i.i.d. notes.

    The variable number of documents is conditioned upon. This calculation
    uses the full matrix of within-person scatter, not just its diagonal.
    """
    n = np.diff(ptr)
    if (
        len(n) == 0
        or (n < 2).any()
        or ptr[0] != 0
        or ptr[-1] != len(docs)
        or docs.ndim != 2
        or not np.isfinite(docs).all()
    ):
        raise ValueError("a covariance requires two or more documents per person")
    # Use row differences to avoid cancellation for nearly constant signals.
    x = np.asarray(docs, dtype=np.float64)
    mean = np.add.reduceat(x, ptr[:-1], axis=0) / n[:, None]
    owners = np.repeat(np.arange(len(n)), n)
    residual = (x - mean[owners]) / np.sqrt((n * (n - 1))[owners, None].astype(float))
    return (residual.T @ residual) / len(n)


@dataclass(frozen=True)
class Readout:
    center: np.ndarray
    transform: np.ndarray

    def encode(self, means):
        if (
            means.ndim != 2
            or means.shape[1] != len(self.center)
            or not np.isfinite(means).all()
        ):
            raise ValueError("incompatible note means")
        return (means - self.center) @ self.transform

    def read(self, h: Histories):
        return self.encode(Panel.from_notes(h, len(self.center)).mean())


@dataclass(frozen=True)
class Directions:
    """Shared low-rank coordinates. No target-specific feature selection."""

    center: np.ndarray
    vectors: np.ndarray
    scores: np.ndarray
    scatter: np.ndarray
    noise: np.ndarray
    used: int

    def project(self, rank, *, corrected=True, ridge=0.12, steps=50, seed=901314):
        if rank < 1 or rank > len(self.scatter) or ridge <= 0 or steps < 1:
            raise ValueError("invalid projection dimension or regularization")
        signal = self.scatter - (self.noise if corrected else 0.0)
        penalty = self.scatter + np.eye(len(self.scatter)) * ridge
        value, u = linalg.eigh(signal, penalty)
        basis = u[:, -rank:][:, ::-1]
        gram = basis.T @ self.scatter @ basis
        d, q = linalg.eigh(gram)
        if d.min() <= max(1e-9, d.max() * 1e-7):
            raise ValueError("unstable projection")
        white = basis @ ((q / np.sqrt(d)) @ q.T)
        # Symmetric whitening retains the starting ordering of generalized directions.
        aligned = rotate(
            self.scores @ white, iterations=steps, seed=seed, metric="logcosh"
        )
        mapping = Readout(self.center, self.vectors @ (white @ aligned))
        return mapping, value[::-1]


def fit(panel: Panel, rank=256, *, floor=0.005, seed=19309, steps=4):
    """Use a low-rank approximation before estimating note-to-note scatter.

    Context patients with just one note can be transformed, but they cannot
    estimate the covariance between distinct documents.
    """
    multi = panel.size >= 2
    n = int(multi.sum())
    if (
        rank < 1
        or min(n - 1, panel.documents.shape[1]) < rank
        or floor <= 0
        or steps < 1
    ):
        raise ValueError(
            "insufficient patients with repeated documents or invalid rank"
        )
    means = panel.mean()[multi]
    center = means.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.sqrt(means.var(0, ddof=1, dtype=np.float64) + floor**2).astype(
        np.float32
    )
    x = (means - center) / scale
    _, s, right = randomized_svd(x, n_components=rank, n_iter=steps, random_state=seed)
    if not s[-1] > max(1.0e-6, 1.0e-4 * s[0]):
        raise ValueError("not enough varying directions")
    vectors = np.ascontiguousarray(right.T / scale[:, None])
    scores = ((means - center) @ vectors).astype(float)
    counts = panel.size[multi].astype(np.int64)
    p = np.r_[0, np.cumsum(counts)]
    use = (
        panel.documents
        if multi.all()
        else panel.documents[np.repeat(multi, panel.size)]
    )
    # Compute on reduced note vectors to avoid a vocabulary-sized covariance.
    noise = measurement_noise(use @ vectors, p)
    scores -= scores.mean(0)
    scatter = (scores.T @ scores) / (n - 1)
    return Directions(center, vectors, scores, scatter, noise, n)
