"""Context-only coordinates for a new site's spontaneous vocabulary.

Use a frozen background of other pretreatment documents. The arguments
contain lexical counts and optional already-learned text features. The
columns kept for a new study use no named clinical variables or outcomes.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

from .orient import rotate


def dictionary(x, reference, width=4096):
    """Prioritize surprising, variable terms. Use only context variation."""
    if x.shape[0] < 32 or x.shape[1] != len(reference) or not 1 <= width <= 32768:
        raise ValueError("invalid inventory")
    z = sparse.csr_matrix(x, dtype=np.float32)
    if z.data.size and (z.data.min() <= 0 or not np.isfinite(z.data).all()):
        raise ValueError("invalid nonzero counts")
    if not ((reference > 0) & (reference < 1)).all():
        raise ValueError("invalid background rates")
    n = z.shape[0]
    p = np.bincount(z.indices, minlength=z.shape[1]) / n
    repeat = np.bincount(z.indices, weights=(z.data >= 2), minlength=z.shape[1]) / n
    idx = np.flatnonzero((p >= max(8.0 / n, 0.004)) & (p < 0.99))
    a = p[idx]
    b = reference[idx]
    lift = np.log(a / b).clip(0.0)
    score = (a * (1.0 - a)) ** 0.36 * lift**0.65 * (0.6 + repeat[idx] / a) ** 0.4
    order = np.argsort(-score, kind="stable")[:width]
    use = order[score[order] > 0]
    return idx[use], score[use]


def counts(x, mode):
    raw = x.toarray() if sparse.issparse(x) else np.asarray(x)
    if mode == "presence":
        return (raw > 0).astype(np.float32)
    if mode == "count":
        return np.log1p(raw.astype(np.float32))
    raise ValueError("unknown lexical statistic")


def residuals(z, x):
    if z is None:
        return x, np.empty((0, x.shape[1]), np.float32)
    g = z.T @ z
    coef = np.linalg.solve(g + np.eye(len(g), dtype=np.float32) * len(z) * 0.018, z.T @ x)
    return x - z @ coef, coef


def pivots(w, width):
    """Greedy determinant increments via orthogonal residual lengths.

    The j-th gain is the energy of a term after removing the span of
    already selected terms. Carry out a pivoted Gram-Schmidt iteration.
    """
    length = np.sum(w * w, axis=0, dtype=float)
    maximum = length.max(initial=0.0)
    q = np.empty((w.shape[0], min(width, w.shape[1])), w.dtype)
    take = []
    for i in range(q.shape[1]):
        j = int(length.argmax())
        if length[j] <= 1.0e-8 * maximum:
            break
        v = w[:, j].copy()
        if i:
            z = q[:, :i]
            v -= z @ (z.T @ v)
            v -= z @ (z.T @ v)
        v /= max(1.0e-8, np.linalg.norm(v))
        q[:, i] = v
        length -= (v @ w) ** 2
        length[j] = 0.0
        take.append(j)
    return np.array(take, dtype=int)


def directions(w, width, method):
    if method == "direct":
        return np.eye(w.shape[1], min(width, w.shape[1]), dtype=np.float32)
    if method == "pivot":
        ix = pivots(w, width)
        a = np.zeros((w.shape[1], len(ix)), np.float32)
        a[ix, np.arange(len(ix))] = 1.0
        return a
    if method in ("pca", "rotated", "factors", "narrow"):
        _, s, v = randomized_svd(
            w, n_components=min(width, *w.shape), n_iter=4, random_state=152883
        )
        active = s > 1.0e-6 * s.max()
        v = v[active].T
        s = s[active]
        if method == "rotated" and v.shape[1] > 1:
            v = v @ rotate(v, iterations=40)
        if method in ("factors", "narrow") and v.shape[1]:
            # Rotate whitened patient scores and their covariance loadings
            # together. Concentrating the latter favors clinical axes that
            # explain a small, coherent subset of word variation.
            loading = v * s
            rotation = rotate(loading / np.linalg.norm(s), iterations=40)
            if method == "factors":
                v = (v * (np.sqrt(len(w)) / s)) @ rotation
            else:
                a = loading @ rotation
                # Try using only the more strongly associated words as
                # measurements. This changes the subspace as well.
                v = a * np.maximum(
                    0.0, 1.0 - (0.32 * np.max(np.abs(a), axis=0)) ** 2 / np.maximum(a * a, 1e-10)
                )
                v /= np.maximum(np.linalg.norm(v, axis=0), 1.0e-10)

        return v.astype(np.float32)
    raise ValueError("unknown basis")


@dataclass
class TermBasis:
    keys: np.ndarray
    mode: str
    center: np.ndarray
    scale: np.ndarray
    common: np.ndarray
    common_sd: np.ndarray
    axes: np.ndarray
    correction: np.ndarray

    @classmethod
    def learn(
        cls,
        x,
        keys,
        reference,
        *,
        method="pivot",
        mode="count",
        width=64,
        limit=2048,
        background=None,
        weight=1.0,
    ):
        if not 1 <= width <= 512 or len(keys) != x.shape[1] or not 0 <= weight <= 2:
            raise ValueError("invalid width or key set")
        use, score = dictionary(x, reference, limit)
        if not len(use):
            return None
        vals = counts(x[:, use], mode)
        center = vals.mean(0)
        scale = vals.std(0).clip(0.035)
        features = (vals - center) / scale
        mu = sd = np.zeros(0, np.float32)
        common = None
        if background is not None:
            z = np.asarray(background, dtype=np.float32)
            if z.ndim != 2 or len(z) != len(features) or not np.isfinite(z).all():
                raise ValueError("invalid background")
            mu = z.mean(0)
            sd = z.std(0).clip(1.0e-6)
            common = (z - mu) / sd
        y, proj = residuals(common, features)
        prior = (score / score[0]) ** weight
        vec = directions(y * prior.astype(np.float32), width, method)
        if method in ("pca", "rotated", "factors", "narrow"):
            vec *= prior[:, None]
        keep = np.any(vec != 0, axis=1)
        return cls(
            np.asarray(keys)[use[keep]],
            mode,
            center[keep],
            scale[keep],
            mu,
            sd,
            vec[keep],
            proj @ vec,
        )

    def project(self, x, keys, background=None):
        # Absent terms in a new history are zero before centering.
        indices = {k: i for i, k in enumerate(keys)}
        if len(indices) != x.shape[1] or len(keys) != len(indices):
            raise ValueError("wrong input keys")
        positions = np.array([indices.get(k, -1) for k in self.keys], int)
        raw = np.zeros((x.shape[0], len(positions)), np.float32)
        present = positions >= 0
        if present.any():
            raw[:, present] = counts(x[:, positions[present]], self.mode)
        y = ((raw - self.center) / self.scale) @ self.axes
        if len(self.common):
            z = np.asarray(background, dtype=np.float32)
            if z.shape != (len(y), len(self.common)) or not np.isfinite(z).all():
                raise ValueError("need learned background features")
            y -= ((z - self.common) / self.common_sd) @ self.correction
        return y


def word_matrix(histories, *, keys=None):
    """Return a sorted context dictionary or apply a previous one.

    Fit counts from the context only. For a query skip the vocabulary
    pass. The representation of one patient cannot depend on which
    other patients are present in their prediction batch.
    """
    from .tokens import BINS, tokenize

    rows = len(histories)
    ptr = np.zeros(rows + 1, dtype=np.int64)
    indices = []
    data = []
    selector = None
    if keys is not None:
        keys = np.asarray(keys)
        selector = np.full(BINS, -1, dtype=np.int32)
        selector[keys] = np.arange(len(keys), dtype=np.int32)
    for i, r in enumerate(histories):
        terms = tokenize(r)[0][0]
        if selector is not None:
            terms = selector[terms]
            terms = terms[terms >= 0]
        ids, values = np.unique(terms, return_counts=True)
        ptr[i + 1] = ptr[i] + len(ids)
        indices.append(ids.astype(np.int32, copy=False))
        data.append(values.astype(np.float32, copy=False))
    w = BINS if keys is None else len(keys)
    if rows:
        x = sparse.csr_matrix((np.concatenate(data), np.concatenate(indices), ptr), shape=(rows, w))
    else:
        x = sparse.csr_matrix((0, w), dtype=np.float32)
    if keys is None:
        keys = np.flatnonzero(np.bincount(x.indices, minlength=w) >= 8)
        x = x[:, keys]
    return x, keys


def supplement(context, query, background, c, q):
    """Learn new context directions after accounting for shared text features."""
    x, keys = word_matrix(context)
    prior = (background.count[keys] + 1.0) / (background.size + 2.0)
    axes = fit_lexical(x, keys, prior, c)
    if axes is None:
        return np.empty((len(c), 0)), np.empty((len(q), 0))
    extra, names = word_matrix(query, keys=axes.keys)
    return axes.project(x, keys, c), axes.project(extra, names, q)


def fit_lexical(x, keys, prior, shared):
    """Fixed before evaluating these features on development cohorts 2–5."""
    return TermBasis.learn(
        x, keys, prior, width=64, method="factors", mode="presence", background=shared, weight=1.0
    )
