"""Score the information retained by a representation after prediction.

Uses only arrays of similarities and evaluation responses. It never fits,
saves or applies a decoder. In particular the treatment model has no access
to any of these quantities. See the accompanying measurement note.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _u4(m, trace, totals, rows):
    return (trace + totals / ((m - 1) * (m - 2)) - 2 * rows / (m - 2)) / (m * (m - 3))


def covariance_energy(gram, y):
    """Unbiased for c' Q c under independent rows and fixed inner product."""
    k = gram.copy()
    u = y[:, None] * y[None, :]
    np.fill_diagonal(k, 0.0)
    np.fill_diagonal(u, 0.0)
    return _u4(len(y), np.sum(k * u), k.sum() * u.sum(), k.sum(0) @ u.sum(0))


def prediction_variance(gram, y):
    """Unbiased for c' Q Sigma Q c via six distinct patients.

    Fix two indices j, k for the covariance of the covariates. On all
    remaining patients use the degree-four statistic for squared covariance
    of y with t_i = K_ij - K_ik. Total cost is cubic time, quadratic space.
    """
    d = np.diag(gram)
    tj = d[:, None] - gram
    tk = gram - d[None, :]

    def moments(weight):
        a = weight[:, None]
        b = weight[None, :]
        total = gram @ weight
        square = gram.T @ (a * gram)
        norm = np.diag(square)
        one = total[:, None] - total[None, :] - a * tj - b * tk
        two = norm[:, None] + norm[None, :] - 2 * square - a * tj**2 - b * tk**2
        return one, two

    t, tt = moments(np.ones_like(y))
    r, tty = moments(y)
    tyy, q = moments(y * y)
    u = y.sum() - y[:, None] - y[None, :]
    uu = y @ y - y[:, None] ** 2 - y[None, :] ** 2
    trace = r * r - q
    totals = (t * t - tt) * (u * u - uu)
    rows = t * u * r - t * tyy - u * tty + q
    n = len(y)
    ans = _u4(n - 2, trace, totals, rows)
    np.fill_diagonal(ans, 0.0)
    return ans.sum() / (2 * n * (n - 1))


def explained(gram, target):
    """Estimate reduction in centered squared error of a population readout.

    Absolute squared-error moments are unbiased. A ratio of two statistics
    need not be unbiased, bounded or positive. Near-constant outcomes give
    unstable ratios and no evidence for an estimable direction.
    """
    y = np.asarray(target, dtype=np.float64)
    k = np.asarray(gram, dtype=np.float64)
    if (
        y.ndim != 1
        or k.shape != (len(y), len(y))
        or len(y) < 6
        or not np.isfinite(y).all()
        or not np.isfinite(k).all()
        or not np.allclose(k, k.T, atol=1.0e-8)
    ):
        raise ValueError("need a symmetric matrix and at least six independent patients")
    y = y - y.mean()
    # Centering K here is harmless: each statistic involves only differences.
    k = k - k.mean(0, keepdims=True)
    k = k - k.mean(1, keepdims=True)
    a = covariance_energy(k, y)
    b = prediction_variance(k, y)
    total = y @ y / (len(y) - 1)
    return {
        "variation": total,
        "covariance": a,
        "fitted": b,
        "improvement": 2 * a - b,
        "fraction": (2 * a - b) / total if total > 1.0e-12 else np.nan,
    }


def coordinates(ctx, query):
    """Context-only scaling. Missingness indicators are explicit."""
    x = np.asarray(ctx, dtype=float)
    q = np.asarray(query, dtype=float)
    if (
        x.ndim != 2
        or q.ndim != 2
        or not len(x)
        or not len(q)
        or x.shape[1] != q.shape[1]
        or np.isinf(x).any()
        or np.isinf(q).any()
    ):
        raise ValueError("unaligned feature arrays")
    n = len(x)
    z = np.vstack([x, q])
    miss = np.isnan(z)
    total = np.nansum(z[:n], axis=0)
    z = np.nan_to_num(z - total / np.maximum(1, (~miss[:n]).sum(0)))
    extra = miss.astype(float) - miss[:n].mean(0)
    z = np.column_stack([z, extra])
    scale = z[:n].std(0)
    valid = scale > 1e-8
    v = (z[:, valid] / scale[valid]).clip(-5.0, 5.0)
    v -= v[:n].mean(0)
    return v[:n], v[n:]


def gram_matrix(ctx, query, penalty=0.10):
    """The inner product is chosen using only context feature vectors."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("expected positive penalty")
    x, z = coordinates(ctx, query)
    if not x.shape[1]:
        return np.zeros((len(z), len(z)))
    g = (x.T @ x) / len(x)
    g.flat[:: len(g) + 1] += penalty
    return z @ cho_solve(cho_factor(g, check_finite=False), z.T, check_finite=False)
