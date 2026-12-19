"""Unsupervised factors from many weak pretreatment indicators.

Learn the vocabulary, number of factors and sparse directions on the context
only. The raw values are dimensionless, with arbitrary orientation. This
module receives no treatment, response, patient labels or expected topics.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .orient import rotate


def _array(x):
    if sparse.issparse(x):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not ((x == 0.0) | (x == 1.0)).all():
        raise ValueError("expected a binary indicator matrix")
    return x


def association(x, center, sd, cutoff):
    n = len(x)
    both = x.T @ x
    expected = n * np.outer(center, center)
    r = (both - expected) / np.maximum(1.0e-10, n * np.outer(sd, sd))
    np.fill_diagonal(r, 0.0)
    # Synonyms and alternate answers can have an exclusion imposed by
    # the format. Do not let this single strong relationship set the
    # direction. Let co-occurrence with other words carry the signal.
    r[(both == 0) & (expected >= 5.0)] = 0.0
    r[abs(r) > 0.93] = 0.0
    t = cutoff**2 / n
    return r * np.maximum(0.0, 1.0 - t / np.maximum(1.0e-10, r * r))


def sparse_axes(v):
    if v.shape[1] == 0:
        return v
    a = v @ rotate(v)
    absolute = np.abs(a)
    noise = np.median(absolute, axis=0) / 0.67449
    threshold = np.maximum(noise * 3.6, 0.30 * absolute.max(0))
    # Keep strong loadings. Shrink spurious alignments among irrelevant
    # words. For a rank-one block the off-diagonal correlations are
    # proportional to products of loadings.
    b = a * np.maximum(0.0, 1.0 - threshold**2 / np.maximum(1.0e-12, a * a))
    ok = (np.abs(b) > 1.0e-8).sum(0) >= 3
    b = b[:, ok]
    return b / np.maximum(1.0e-12, np.linalg.norm(b, axis=0))


def categorical_groups(x):
    """Look for indicators that never co-occur despite enough opportunities.

    Each indicator belongs to at most one categorical question. With
    overlapping groups, prefer pairs with stronger evidence of exclusion.
    """
    n, m = x.shape
    mean = x.mean(0)
    expected = n * np.outer(mean, mean)
    absent = ((x.T @ x) == 0) & (expected >= max(8.0, 2 * np.log(max(m, 2))))
    tag = np.full(m, -1, dtype=int)
    count = 0
    for i in np.argsort(-mean, kind="stable"):
        if tag[i] >= 0:
            continue
        tag[i] = count
        for j in np.argsort(-expected[i], kind="stable"):
            if tag[j] < 0 and absent[i, j] and absent[tag == count, j].all():
                tag[j] = count
        count += 1
    return np.eye(count)[tag]


def dichotomy(x, init, steps=36):
    """Independent categorical measurements of one unnamed binary state.

    Estimate prevalence and both response distributions by EM. Each
    category includes an extra option for an observation of none of its
    terms. This encodes absence as evidence only to the extent supported
    by the data. The state sign is arbitrary.
    """
    from scipy.special import expit

    group = categorical_groups(x)
    missing = 1.0 - x @ group
    if (missing < 0.0).any():
        raise ArithmeticError("invalid grouping")
    z = np.column_stack([x, missing])
    groups = np.vstack([group, np.eye(group.shape[1])])
    count = z.sum(0)
    prob = expit(1.5 * init)
    for _ in range(steps):
        one = z.T @ prob
        total = np.column_stack([count - one, one]) + 1.0
        w = total / (groups @ (groups.T @ total))
        logit = np.log(w[:, 1]) - np.log(w[:, 0])
        prior = np.log((1.0 + prob.sum()) / (1.0 + len(x) - prob.sum()))
        updated = expit(prior + z @ logit)
        change = np.abs(updated - prob).mean()
        prob = updated
        if change < 1.0e-6:
            break
    m = x.shape[1]
    beta = logit[:m] - group @ logit[m:]
    return beta, prior + logit[m:].sum()


def refine(x, axes, scales, p):
    d = axes.shape[1]
    out = np.zeros_like(axes)
    bias = np.zeros(d)
    for j in range(d):
        ix = np.flatnonzero(np.abs(axes[:, j]) > 1.0e-7)
        a = x[:, ix]
        init = (a - p[ix]) @ axes[ix, j] / scales[j]
        b, q = dichotomy(a, init)
        out[ix, j] = b
        bias[j] = q + p[ix] @ b
    return out, bias


@dataclass
class Incidence:
    center: np.ndarray
    axes: np.ndarray
    scales: np.ndarray
    temperature: np.ndarray | None
    noise: float
    bias: np.ndarray | None = None

    @classmethod
    def fit(cls, data, *, limit=32, cutoff=1.2, method="sparse", seed=7719):
        x = _array(data)
        n, m = x.shape
        if n < 16 or m == 0 or not 1 <= limit <= 128 or not 0 <= cutoff <= 6.0:
            raise ValueError("invalid incidence model or sample")
        if method not in {"pca", "rotate", "smooth", "sparse", "categorical"}:
            raise ValueError("invalid factor method")
        p = x.mean(0)
        sd = np.sqrt(p * (1.0 - p))
        active = sd >= 1.0e-6
        std = sd.clip(0.05)
        # For PCA retain the same number as the unthresholded estimator
        # would allow at the specified maximum. It sees no number of traits.
        if method == "pca":
            z = (x - p) / std
            _, v = np.linalg.eigh(z.T @ z / n)
            top = min(limit, int(active.sum()))
            v = v[:, ::-1][:, :top]
            noise = 0.0
        else:
            m0 = association(x, p, std, cutoff)
            rng = np.random.default_rng(seed)
            decoy = rng.permuted(x, axis=0)
            fake = association(decoy, p, std, cutoff)
            noise = max(1.0e-8, float(np.linalg.eigvalsh(fake)[-1]))
            value, v = np.linalg.eigh(m0)
            rank = min(limit, int((value > 1.1 * noise).sum()))
            v = v[:, ::-1][:, :rank]
            if method == "rotate":
                if rank:
                    v = v @ rotate(v)
            else:
                v = sparse_axes(v)
        axes = v / std[:, None]
        scales = np.maximum(((x - p) @ axes).std(0), 1.0e-7)
        if method == "categorical":
            v, bias = refine(x, axes, scales, p)
            return cls(p, v, np.ones_like(scales), np.full_like(scales, 0.5), noise, bias)
        if method == "smooth":
            z = (x - p) @ axes / scales
            # A standardized symmetric two-component Gaussian mixture has
            # fourth moment 3-2*r^4 and posterior sign tanh(r*z/(1-r^2)).
            # This optional nonlinearity is approximate for word counts.
            r = np.clip((3.0 - (z**4).mean(0)) / 2.0, 0.05**4, 0.93**4) ** 0.25
            t = r / (1.0 - r * r)
        else:
            t = None
        return cls(p, axes, scales, t, noise)

    def transform(self, data):
        x = _array(data)
        if x.shape[1] != len(self.center):
            raise ValueError("different vocabulary")
        a = ((x - self.center) @ self.axes) / self.scales
        if self.bias is not None:
            a = a + self.bias
        return np.tanh(a * self.temperature) if self.temperature is not None else a


def _texts(records):
    for history in records:
        parts = []
        for note in history or ():
            day = note["day_from_index"]
            if not np.isfinite(day) or day > 0 or not isinstance(note["text"], str):
                raise ValueError("need dated pretreatment text")
            if note["text"].strip():
                parts.append(note["text"])
        yield " ".join(parts)


def vocabulary(records, *, max_words=768, allow_empty=False):
    from sklearn.feature_extraction.text import CountVectorizer

    if not 4 <= max_words <= 4096:
        raise ValueError("invalid vocabulary limit")
    scan = CountVectorizer(
        binary=True,
        lowercase=True,
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
        min_df=0.02,
        max_df=0.98,
        max_features=max_words,
        dtype=np.float32,
    )
    texts = list(_texts(records))
    ok = np.array([bool(t) for t in texts])
    if ok.sum() < 16:
        raise ValueError("need at least 16 observed histories")
    try:
        x = scan.fit_transform([u for u in texts if u])
    except ValueError as exc:
        if allow_empty and str(exc).lower().startswith(
            ("empty vocabulary", "after pruning, no terms remain")
        ):
            return None, None, ok
        raise
    return scan, x, ok


@dataclass
class WordFactors:
    """Optional standalone reader. The local vocabulary can contain sensitive text.

    Do not serialize a fitted reader for sharing. Only the code travels
    between studies. A zero-column result means no factors were selected.
    """

    vocabulary: object
    model: Incidence

    @classmethod
    def fit(cls, records, *, max_words=768, allow_empty=False, **options):
        scan, x, _ = vocabulary(records, max_words=max_words, allow_empty=allow_empty)
        if scan is None:
            return None
        return cls(scan, Incidence.fit(x, **options))

    def transform(self, records):
        texts = list(_texts(records))
        obs = np.array([bool(t) for t in texts])
        x = self.vocabulary.transform(texts)
        out = self.model.transform(x)
        out[~obs] = np.nan
        return out
