"""Experimental two-report estimator with no supplied concepts.

A model of noisy measurement for the unstructured-data experiments. These
assumptions are substantially stronger than 'the chart has two notes'.
The matrix method targets the two joint, intervention-weighted report
distributions. The class fit imposes nonnegative factors and conditional
independence. Neither routine imports a simulator.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer


def language(context, query):
    """An independent vocabulary for each report stream."""
    reader = CountVectorizer(
        binary=True,
        max_features=256,
        min_df=max(4, int(0.01 * len(context))),
        max_df=0.99,
        dtype=np.float64,
    )
    x = reader.fit_transform(context)
    return x.toarray(), reader.transform(query).toarray()


def whiten(x):
    """Whitening on the observable part of a centered representation."""
    x = np.asarray(x, dtype=float)
    loc = x.mean(0)
    r = x - loc
    gram = r.T @ r / len(x)
    w, v = np.linalg.eigh(gram)
    good = w > max(1.0e-9, 0.001 * w.max(initial=0.0))
    mat = v[:, good] / np.sqrt(w[good])
    return r @ mat, loc, mat


def clusters(x, y, query_x, query_y, *, limit=12, seed=104):
    """Learn each report vocabulary from association across patient views.

    Retain correlations above a patient-permutation control. Cluster each
    report separately. Choose the vocabulary size by agreement in an
    independent set of report pairs, with a complexity penalty.
    No assignment, endpoint, class count or patient identity is supplied.
    """
    if len(x) != len(y) or len(query_x) != len(query_y) or len(x) < 32 or limit < 1:
        raise ValueError("need two aligned report populations")
    rng = np.random.default_rng(seed)
    n = len(x)
    cut = int(0.65 * n)
    order = rng.permutation(n)
    fit, check = order[:cut], order[cut:]
    a, x0, mx = whiten(x[fit])
    b, y0, my = whiten(y[fit])
    cross = a.T @ b / cut
    left, s, right = np.linalg.svd(cross, full_matrices=False)
    noise = max(
        np.linalg.svd(a.T @ rng.permutation(b, axis=0) / cut, compute_uv=False).max(initial=0.0)
        for _ in range(4)
    )
    keep = np.flatnonzero(s > 1.10 * noise)[: limit - 1]

    def one(N):
        return np.zeros((N, 2), dtype=int)

    chosen = one(n), one(len(query_x)), 1, len(keep)
    if not len(keep):
        return chosen
    best = 0.0
    u = left[:, keep] * s[keep]
    v = right[keep].T * s[keep]
    a, b = (x - x0) @ (mx @ u), (y - y0) @ (my @ v)
    # Cluster a bounded subsample. This controls only the feature learning cost.
    sel = fit[:3200]
    z = (query_x - x0) @ (mx @ u)
    w = (query_y - y0) @ (my @ v)
    for k in range(2, min(limit, n // 32) + 1):
        left = KMeans(n_clusters=k, n_init=3, max_iter=60, random_state=seed).fit(a[sel])
        right = KMeans(n_clusters=k, n_init=3, max_iter=60, random_state=seed).fit(b[sel])
        i = left.predict(a)
        j = right.predict(b)
        cnt = joint(i[fit], j[fit], k)
        if min(cnt.sum(1).min(), cnt.sum(0).min()) < 10:
            break
        p = (cnt + 0.5) / (cnt.sum() + 0.5 * k * k)
        ratio = p / (p.sum(0)[None, :] * p.sum(1)[:, None])
        score = np.log(ratio[i[check], j[check]]).sum() - 0.5 * (k - 1) ** 2
        if score > best:
            best = score
            chosen = (
                np.column_stack([i, j]),
                np.column_stack([left.predict(z), right.predict(w)]),
                k,
                len(keep),
            )
        if (
            np.mean(np.min(left.transform(a), 1) ** 2) + np.mean(np.min(right.transform(b), 1) ** 2)
        ) < 1.0e-10:
            break
    return chosen


def joint(i, j, k, w=None):
    return np.bincount(i * k + j, weights=w, minlength=k * k).astype(float).reshape(k, k)


def regular_inverse(matrix, amount=1.0):
    """Damp singular values on a scale comparable to cell noise."""
    if amount < 0:
        raise ValueError("invalid regularization")
    if amount == 0:
        return np.linalg.pinv(matrix)
    r = np.sqrt(np.maximum(matrix.sum(axis=1, keepdims=True), 1.0))
    c = np.sqrt(np.maximum(matrix.sum(axis=0, keepdims=True), 1.0))
    a, s, b = np.linalg.svd(matrix / r / c, full_matrices=False)
    ridge = amount * len(a) / max(1.0, matrix.sum())
    return ((b.T * (s / (s * s + ridge))) @ a.T) / r.T / c.T


def transport(m, r, d, amount=1.0):
    """Both products equal the target in the exact rank model."""
    if r.sum() <= 0:
        raise ValueError("no arm follow-up at this time")
    center = d.sum() / r.sum()
    q = d - center * r
    solve = regular_inverse(r, amount)
    return center * m + 0.5 * (q @ solve @ m + m @ solve @ q)


def matrix_response(base, observed, amount=1.0):
    """Compute a joint mean, or integrate the transported survival matrix.

    'observed' yields (at-risk count, events, next time increment). Use
    a single increment of None for an ordinary outcome sum.
    """
    alive = base.copy()
    integral = np.zeros_like(base)
    for r, d, step in observed:
        lost = transport(alive, r, d, amount)
        if step is None:
            return lost
        alive -= lost
        integral += alive * step
    return integral


def laws(pair, k, a, y, arm, event, horizon):
    use = a == arm
    i, j = pair[use].T
    if event is None:
        yield joint(i, j, k), joint(i, j, k, y[use]), None
        return
    t = y[use]
    fail = event[use]
    grid = np.unique(np.r_[0.0, t[(t < horizon) & (fail == 1)], horizon])
    for start, end in itertools.pairwise(grid):
        yield (
            joint(i, j, k, (t >= start).astype(float)),
            joint(i, j, k, ((t == start) & (fail == 1)).astype(float)),
            end - start,
        )


def outcome_bins(a, y, outcome, event, horizon):
    if outcome == "binary":
        return 2 * a + y.astype(int)
    if outcome == "continuous":
        cut = np.unique(np.quantile(y, np.arange(1, 8) / 8))
        return (len(cut) + 1) * a + np.searchsorted(cut, y)
    # Index censored/event categories by actual visit times.
    times, code = np.unique(np.minimum(y, horizon), return_inverse=True)
    if len(times) > 80:
        raise ValueError("the latent class pilot requires a discrete follow-up grid")
    return 2 * len(times) * a + 2 * code + event


def normalize(x):
    return x / np.maximum(1.0e-20, x.sum(0, keepdims=True))


@dataclass
class Decomposition:
    posterior: np.ndarray
    responsibilities: np.ndarray
    steps: int
    fit: float


def mixture(pair, k, labels, *, steps=200):
    """Fit a nonnegative factorization to the *observed* joint table by EM."""
    if steps < 2:
        raise ValueError("require multiple EM iterations")
    i, j = pair.T
    index, code = np.unique(labels, return_inverse=True)
    cnt = np.bincount((i * k + j) * len(index) + code, minlength=k * k * len(index)).reshape(
        k, k, -1
    )
    ii, jj, zz = np.nonzero(cnt)
    count = cnt[ii, jj, zz].astype(float)
    # Align categories in different vocabularies by patient co-occurrence.
    joint_xy = cnt.sum(2)
    _, perm = linear_sum_assignment(-joint_xy)
    start = normalize(joint_xy[:, perm] + 0.1)
    f = normalize(0.55 * np.eye(k) + 0.45 * start)
    g = normalize(0.55 * np.eye(k)[:, np.argsort(perm)].T + 0.45 * normalize(joint_xy.T + 0.1))
    pi = np.full(k, 1.0 / k)
    h = np.full((len(index), k), 1.0 / len(index))
    prev = -np.inf
    for step in range(steps):
        w = pi * f[ii] * g[jj] * h[zz]
        obj = float(count @ np.log(np.maximum(w.sum(1), 1.0e-30)))
        resp = normalize(w.T).T
        if step > 1 and abs(obj - prev) < len(pair) * 1.0e-8:
            break
        prev = obj
        dec = count[:, None] * resp
        pi = (dec.sum(0) + 0.25) / (dec.sum() + 0.25 * k)

        def update(u, d, prior, dec=dec):
            v = np.full((d, k), prior, float)
            np.add.at(v, u, dec)
            return normalize(v)

        f = update(ii, k, 0.35)
        g = update(jj, k, 0.35)
        h = update(zz, len(index), 0.7 * k / len(index))
    posterior = pi * f[:, None, :] * g[None, :, :]
    posterior /= posterior.sum(2, keepdims=True)
    w = pi * f[i] * g[j] * h[code]
    return Decomposition(posterior, normalize(w.T).T, step + 1, obj)


def mean(y, weights, event, horizon):
    weights = np.asarray(weights)
    if event is None:
        return y @ weights / np.maximum(weights.sum(0), 1.0e-10)
    grid = np.unique(np.r_[0.0, y[(y < horizon) & (event == 1)], horizon])
    s = np.ones(weights.shape[1])
    integral = np.zeros_like(s)
    for start, end in itertools.pairwise(grid):
        risk = (y >= start).astype(float) @ weights
        fail = ((y == start) & (event == 1)).astype(float) @ weights
        s *= 1.0 - fail / np.maximum(1.0e-10, risk)
        integral += s * (end - start)
    return integral


def predict(pair, k, query, a, y, *, outcome, event=None, horizon=None, amount=1.0, steps=180):
    """Compare factual adjustment, unadjusted, transport and fitted classes."""
    a = np.asarray(a)
    y = np.asarray(y, dtype=float)
    if outcome not in {"binary", "continuous", "rmst"} or k < 1 or not np.isfinite(y).all():
        raise ValueError("invalid target")
    if a.shape != y.shape or y.ndim != 1 or not np.array_equal(np.unique(a), [0, 1]):
        raise ValueError("invalid assignment")
    if pair.shape != (len(y), 2) or query.ndim != 2 or query.shape[1] != 2:
        raise ValueError("need an aligned pair per patient")
    if any(t.dtype.kind not in "iu" or t.min() < 0 or t.max() >= k for t in (pair, query)):
        raise ValueError("invalid report code")
    a = a.astype(int)
    if outcome == "binary" and not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("invalid binary outcomes")
    if outcome == "rmst":
        if (
            event is None
            or horizon is None
            or not np.isfinite(horizon)
            or horizon <= 0
            or np.min(y) < 0
        ):
            raise ValueError("missing event or horizon")
        event = np.asarray(event)
        if event.shape != a.shape or not np.isin(event, [0, 1]).all():
            raise ValueError("invalid event")
        event = event.astype(int)
        for a0 in (0, 1):
            arm = a == a0
            if np.max(y[arm]) < horizon and np.any((y[arm] == np.max(y[arm])) & (event[arm] == 0)):
                raise ValueError("trial ends before the requested horizon")
    elif event is not None or horizon is not None:
        raise ValueError("unexpected follow-up information")
    names = ("naive", "reported", "transport", "latent")
    out = {name: np.zeros((len(query), 2)) for name in names}
    source = outcome_bins(a, y, outcome, event, horizon)
    latent = mixture(pair, k, source, steps=steps)
    idx = tuple(query.T)
    cell = joint(*pair.T, k)
    for arm in (0, 1):
        arm_weight = (a == arm).astype(float)
        marginal = mean(y, arm_weight[:, None], event, horizon)[0]
        out["naive"][:, arm] = marginal
        table = list(laws(pair, k, a, y, arm, event, horizon))
        # Per-cell factual mean or product-limit estimate, shrunk to
        # the corresponding arm average when the cell has few observations.
        mu = np.zeros_like(cell)
        s = np.ones_like(cell)
        for risk, obs, width in table:
            if width is None:
                mu = obs / np.maximum(1.0, risk)
            else:
                s *= 1.0 - obs / np.maximum(1.0, risk)
                mu += s * width
        raw = matrix_response(cell, table, amount=amount)
        n = table[0][0]
        out["reported"][:, arm] = ((n * mu + 3.0 * marginal) / (n + 3.0))[idx]
        out["transport"][:, arm] = ((raw + 5.0 * marginal) / (cell + 5.0))[idx]
        adjusted = mean(y, arm_weight[:, None] * latent.responsibilities, event, horizon)
        out["latent"][:, arm] = latent.posterior[idx] @ adjusted
    if outcome != "continuous":
        out = {k: v.clip(0.0, 1.0 if outcome == "binary" else horizon) for k, v in out.items()}
    return out, latent.steps
