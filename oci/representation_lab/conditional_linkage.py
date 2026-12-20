"""Learn the variation of benefit when only a subset can be linked to a second record.

New patients have exactly the same proxy inputs whether or not there was any
linkage in the study. Assignment and risk corrections use observed treatments,
factual binary responses, and the paired measurements in other folds.
"""

from itertools import combinations

import numpy as np

from . import linked_calibration as base

METHODS = ("notes", "augmented", "transfer", "moments", "adjusted", "two", "blend")


def bins(x):
    # Distinguish exact zeros, which may reflect missing records.
    return np.where(x == 0.0, 16, np.floor((x + 1) * 8).astype(int).clip(0, 15))


def moments(x, w, q):
    """Estimate E[W|proxy] and E[W**2|proxy] per sign on historical pairs.

    With W in {-1,0,1}, valid moments require |E[W]| <= E[W**2] <= 1.
    Shrink toward the soft sign and no missingness with 32 observations.
    """
    if (
        x.ndim != 2
        or x.shape != w.shape
        or q.ndim != 2
        or q.shape[1] != x.shape[1]
        or not len(x)
    ):
        raise ValueError("paired signs have different shapes")
    if not np.isin(w, (-1.0, 0.0, 1.0)).all() or not all(
        (np.abs(v) <= 1.00001).all() for v in (x, q)
    ):
        raise ValueError("invalid sign values")
    shifts = 17 * np.arange(x.shape[1])
    train = (bins(x) + shifts).ravel()
    held = bins(q) + shifts
    n = 17 * len(shifts)
    size = np.bincount(train, minlength=n) + 32.0
    change = np.bincount(train, weights=(w - x).ravel(), minlength=n) / size
    missing = np.bincount(train, weights=(w == 0.0).ravel(), minlength=n) / size
    mu = (q + change[held]).clip(-1.0, 1.0)
    second = np.maximum(1.0 - missing[held], np.abs(mu))
    return mu, second


def conditional(model, u, v):
    """Conditional means and covariance under independent signs given the proxies.

    A term in the measured-data model is a product of one to three signs.
    Squaring a shared factor requires its second moment, not its mean.
    Covariance uses the underlying linear predictors before clipping.
    """
    if u.ndim != 2 or u.shape != v.shape or not np.all((np.abs(u) <= v) & (v <= 1.0)):
        raise ValueError("inconsistent sign moments")
    e, m = model.predict(u)
    cov = np.zeros_like(m)
    # Disjoint products are conditionally independent in this approximation.
    # Combine coefficients of matching products before evaluating the terms.
    parts = {}
    for j, left in enumerate(model.terms):
        for k, right in enumerate(model.terms[: j + 1]):
            both = tuple(sorted(set(left).intersection(right)))
            if not both:
                continue
            alone = tuple(sorted(set(left).symmetric_difference(right)))
            coeff = model.propensity[j + 1] * model.arms[k + 1]
            if j != k:
                coeff = coeff + model.propensity[k + 1] * model.arms[j + 1]
            key = (both, alone)
            parts[key] = parts.get(key, 0.0) + coeff
    for (both, alone), c in parts.items():
        z = v[:, both].prod(1) - u[:, both].prod(1) ** 2
        if alone:
            z *= u[:, alone].prod(1)
        cov += z[:, None] * c[None, :]
    return m, cov / np.column_stack((e - 1.0, e))


def simplex(z, y):
    """Regress on up to three columns with free intercept, nonnegative weights
    summing to at most one. Enumerate faces of the simplex including zero.
    """
    if (
        z.ndim != 2
        or y.shape != (len(z),)
        or not 1 <= z.shape[1] <= 3
        or not len(z)
        or not np.isfinite(z).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid projection")
    x = z - z.mean(0)
    r = y - y.mean()
    k = z.shape[1]
    # Enumerate each nonempty set of active coordinates. Include a
    # boundary equality, sum(weights) = 1, as well as its interior.
    best = np.zeros(k)
    loss = 0.0
    gram = x.T @ x
    rhs = x.T @ r
    for size in range(1, k + 1):
        for cols in combinations(range(k), size):
            basis = np.eye(k)[list(cols)]
            sub = gram[np.ix_(cols, cols)]
            b = np.linalg.lstsq(sub, rhs[list(cols)], rcond=1.0e-11)[0]
            start = basis[0]
            diff = basis[1:] - start
            contracted = np.linalg.lstsq(
                diff @ gram @ diff.T, diff @ (rhs - gram @ start), rcond=1.0e-11
            )[0]
            for option in (b @ basis, start + contracted @ diff):
                if option.min() < -1.0e-10 or option.sum() > 1.0 + 1.0e-10:
                    continue
                candidate = option.clip(0.0, 1.0)
                candidate /= max(1.0, candidate.sum())
                val = candidate @ (gram @ candidate - 2.0 * rhs)
                if val < loss:
                    best = candidate
                    loss = val
    return best


def signal(note, linked, rows):
    """Two-phase pseudo-response, preserving the linked correction in the mean."""
    target = base.correction(note, linked, rows)
    response = note.copy().astype(float)
    response[rows] += (linked - note[rows]) * (len(note) / len(rows))
    if not np.allclose(response.mean(0), target):
        raise ArithmeticError("wrong linkage fraction")
    return response


def blend(shapes, values, target):
    def components(x):
        return np.stack([x.mean(-1), x[..., 1] - x[..., 0]], -1)

    def design(rows):
        return np.stack([components(row) for row in rows], axis=-1)

    held = design([shape.held for shape in shapes])
    query = design([shape.queries for shape in shapes])
    weights = np.stack([simplex(held[:, j], components(values)[:, j]) for j in (0, 1)])

    def apply(features):
        r = np.sum(features * weights, axis=-1)
        return (r[..., 0, None] + r[..., 1, None] * np.array([-0.5, 0.5])).clip(
            0.0, 1.0
        )

    fitted = base.Predictions(apply(held), apply(query), values, ())
    return base.center(fitted, target), weights


def estimate(x, a, y, q, blocks, sample, device="cpu"):
    """Fit observed-data models and predict new treatment-specific risks."""
    base.validate(x, a, y, q, blocks, sample)
    rows, w = sample.indices, sample.values
    note = base.fit(x, a, y, q, blocks, device=device)
    held = np.empty((3, len(x), 2))
    query = np.empty((3, len(blocks), len(q), 2))
    scores = np.empty((len(rows), 2))
    for fold, h in enumerate(blocks):
        inside = np.isin(rows, h)
        j = rows[~inside]
        model = base.regress(w[~inside], a[j], y[j], device)
        scores[inside] = base.augment(
            a[rows[inside]], y[rows[inside]], *model.predict(w[inside])
        )
        new = np.vstack([x[h], q])
        original = model.predict(new)[1]
        # Only referenced columns need conditional moments.
        used = np.unique([item for term in model.terms for item in term]).astype(int)
        u = np.zeros_like(new, dtype=float)
        v = np.zeros_like(new, dtype=float)
        if len(used):
            u[:, used], v[:, used] = moments(
                x[np.ix_(j, used)], w[~inside][:, used], new[:, used]
            )
        projected, bias = conditional(model, u, v)
        observed = np.vstack([note.held[h], note.queries[fold]])
        candidates = np.stack([original, projected, (observed - bias).clip(0.0, 1.0)])
        held[:, h] = candidates[:, : len(h)]
        query[:, fold] = candidates[:, len(h) :]
    shape = [
        base.Predictions(m, t, scores, ()) for m, t in zip(held, query, strict=True)
    ]
    target = base.correction(note.scores, scores, rows)
    values = signal(note.scores, scores, rows)
    two, _ = blend([note, shape[1]], values, target)
    all_three, weights = blend([note, shape[1], shape[2]], values, target)
    return {
        "notes": base.center(note, note.scores.mean(0)),
        "augmented": base.center(note, target),
        "transfer": base.center(shape[0], target),
        "moments": base.center(shape[1], target),
        "adjusted": base.center(shape[2], target),
        "two": two,
        "blend": all_three,
    }, weights
