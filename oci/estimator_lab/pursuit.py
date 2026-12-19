"""Recover products of a few dense linear predictors from factual scores.

The directions in a product are optimized jointly. There is no requirement
for a single direction or a pair to have a marginal association first.
"""

import numpy as np

from .projections import cubic_project, eigenvectors


def project(mats):
    # Closest orthonormal frames, over a small batch of restarts.
    u, _, vt = np.linalg.svd(mats, full_matrices=False)
    return u @ vt


def starts(x, s, d, restarts=5):
    """Use second/third moments, including variation in squared scores."""
    n, p = x.shape
    vals = []
    qr = np.random.default_rng(1934)
    # Clip row leverage for each score.
    radii = np.mean(x * x, axis=1)
    for j in range(s.shape[1]):
        r = s[:, j]
        h = x.T @ (x * r[:, None])
        ev, v = np.linalg.eigh(h)
        if d == 2:
            base = np.column_stack([v[:, 0], v[:, -1]])
            frame = base @ np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
            second = v[:, np.argsort(abs(ev))[-d:]]
        else:
            b = n * (r * r)
            if j == 0 and s.shape[1] > 2:  # shared evidence can identify a confounding subspace
                b = s[:, 2]
            _, second = eigenvectors(x.T @ (x * (b - b.mean())[:, None]), 3, True)
            r = r / np.maximum(radii, 0.85)
            tensor = x.T @ ((x * r[:, None])[:, :, None] * x[:, None, :]).reshape(n, p * p)
            tensor = tensor.reshape(p, p, p)
            lin = x.T @ r
            diag = np.arange(p)
            tensor[diag, diag, :] -= lin
            tensor[diag, :, diag] -= lin
            tensor[:, diag, diag] -= lin[:, None]
            frame, _ = cubic_project(tensor)
        group = [frame, second]
        for k in range(2, restarts):
            group.append(
                (frame if k % 2 == 0 else second) @ np.linalg.qr(qr.normal(size=(d, d)))[0]
            )
        vals.append(np.stack(group))
    return np.asarray(vals, dtype=x.dtype)


def solve(x, s, test, d, restarts=4, iters=16):
    """Maximize empirical correlation using projected ascent."""
    n, p = x.shape
    groups = s.shape[1]
    u = starts(x, s, d, restarts)
    r = np.repeat(s, restarts, axis=1)
    u = u.reshape(-1, p, d)
    count = len(u)
    best = np.full(count, -np.inf)
    frames = u.copy()
    weights = np.zeros(count, dtype=x.dtype)
    for it in range(iters):
        h = x @ u.transpose(1, 0, 2).reshape(p, -1)
        # Smooth saturation reduces the leverage of extreme products.
        g = np.tanh(0.60 * h).reshape(n, count, d)
        a, b = g[:, :, 0], g[:, :, 1]
        if d == 2:
            f = a * b
            deriv = np.stack([b, a], axis=2)
        else:
            c = g[:, :, 2]
            f = a * b * c
            deriv = np.stack([b * c, a * c, a * b], axis=2)
        f -= f.mean(0)
        norm = np.sqrt(np.einsum("ij,ij->j", f, f) / n + 1.0e-6)
        value = np.einsum("ij,ij->j", f, r) / norm
        improved = np.abs(value) > best
        best[improved] = abs(value[improved])
        frames[improved] = u[improved]
        weights[improved] = value[improved] / norm[improved]
        if it + 1 == iters:
            break
        grad = (r - f * (value / (n * norm))[None, :]) * np.sign(value)
        grad3 = (grad[:, :, None] * deriv * (1.0 - g * g)).reshape(n, -1)
        direction = (x.T @ grad3).reshape(p, -1, d).transpose(1, 0, 2)
        align = u.transpose(0, 2, 1) @ direction
        direction -= u @ (0.5 * (align + align.transpose(0, 2, 1)))
        norm = np.sqrt(np.mean(np.sum(direction**2, axis=1), axis=1))
        rate = 0.31 * (0.92**it)
        u = project(u + direction * (rate / np.maximum(1.0e-7, norm))[:, None, None])
    ids = np.arange(groups) * restarts + best.reshape(groups, restarts).argmax(1)
    mat = frames[ids].transpose(1, 0, 2).reshape(p, -1)

    def pred(z):
        return np.prod(np.tanh(0.60 * (z @ mat)).reshape(len(z), groups, d), axis=2)

    return (pred(test) - pred(x).mean(0)) * weights[ids]


def moments(x, s, test, degree=3):
    x = np.ascontiguousarray(x, dtype=np.float32)
    s = np.ascontiguousarray(s, dtype=np.float32)
    test = np.ascontiguousarray(test, dtype=np.float32)
    values = [test @ (x.T @ s)]
    for d in range(2, degree + 1):
        if x.shape[1] < d:
            values.append(np.zeros_like(values[0]))
        else:
            values.append(solve(x, s, test, d))
    return values


def variants(study):
    from .candidates import make_library
    from .projections import folds, grow
    from .pseudo import working_response
    from .sparse import fit, native

    y, _ = working_response(study)
    lib = make_library(study, y)
    b = lib.block
    if not b.shape[1]:
        return {"pursuit": native(study, fit(lib, study.a, y).arms)}
    if lib.native.shape[1] <= 12:
        b = np.column_stack([lib.native, b])
    z = folds(study, b, mapping=moments)
    out = {}
    for name, values in [
        ("pursuit", z),
        ("treat", z[:, ::3]),
        ("both", np.column_stack([z, folds(study, b)[:, 3:]])),
    ]:
        expanded = grow(lib, study, values)
        out[name] = native(study, fit(expanded, study.a, y).arms)
    return out
