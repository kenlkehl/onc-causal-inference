"""Low-dimensional supervised directions recovered using only factual data.

Build predictors from first, second, and third moments of a block of real
vectors. Each patient's scores come from a fit on other context patients.
No observation is assumed to correspond to one coordinate.
"""

from dataclasses import replace

import numpy as np
from sklearn.model_selection import KFold

from .basis import standard
from .candidates import make_library
from .pseudo import working_response
from .sparse import fit, native


def contrasts(a, y):
    rate = a.mean()
    center = (1 - a) * y[a == 0].mean() + a * y[a == 1].mean()
    return np.column_stack((a - rate, y - center, (a - rate) * (y - center)))


def eigenvectors(mat, num, absolute=False):
    lam, v = np.linalg.eigh(mat)
    idx = np.argsort(np.abs(lam) if absolute else lam)[-num:]
    return lam[idx], v[:, idx]


def cubic_project(tensor, rank=3, iters=3):
    """Tucker iteration, which costs little after forming the cubic moment."""
    d = tensor.shape[0]
    flat = tensor.reshape(d, -1)
    _, u = eigenvectors(flat @ flat.T, rank)
    for _ in range(iters):
        uf = (tensor @ u).transpose(0, 2, 1) @ u
        a = uf.reshape(d, -1)
        _, u = eigenvectors(a @ a.T, rank)
    core = np.einsum("ijk,ia,jb,kc->abc", tensor, u, u, u, optimize=True)
    return u, core


def predict_cubic(x, u, core):
    h = x @ u
    a = np.einsum("ijk,ni,nj,nk->n", core, h, h, h, optimize=True)
    return a - 3 * h @ np.einsum("ijj->i", core)


def moments(x, s, test, degree=3):
    """Three projections per score. A Gaussian polynomial basis is a working model."""
    d = x.shape[1]
    linear = x.T @ s
    values = [test @ linear]
    if degree < 2:
        return values
    order2 = []
    order3 = []
    if degree == 3:
        i, j = np.triu_indices(d)
        upper = (x[:, i].astype(np.float32) * x[:, j].astype(np.float32)).T
        diag = np.arange(d)
    for b in range(s.shape[1]):
        r = s[:, b]
        cross = x * r[:, None]
        m = x.T @ cross
        m = (m + m.T) * 0.5 - np.eye(d) * r.sum()
        _, v = eigenvectors(m, 2, True)
        pred = (test @ v) ** 2
        order2.append((pred - 1.0) @ np.diag(v.T @ m @ v))
        if degree == 3:
            t = np.empty((d, d, d))
            t[i, j, :] = t[j, i, :] = upper @ cross.astype(np.float32)
            t[diag, diag, :] -= linear[:, b]
            t[diag, :, diag] -= linear[:, b]
            t[:, diag, diag] -= linear[:, b, None]
            t = (t + t.transpose(2, 0, 1) + t.transpose(1, 2, 0)) / 3.0
            u, core = cubic_project(t)
            order3.append(predict_cubic(test, u, core))
    values.append(np.column_stack(order2))
    if degree == 3:
        values.append(np.column_stack(order3))
    return values


def folds(study, block, degree=3, folds=3, mapping=moments):
    """Fit a direction per order for treatment, outcome and their association."""
    n = study.n
    held_pred = np.zeros((n, 3 * degree))
    predicted = []
    if not block.shape[1]:
        return np.empty((len(block), 0))
    # Bound the norm of high-leverage vectors without choosing individual axes.
    bound = np.sqrt(block.shape[1]) * 1.32
    block = block / np.maximum(1.0, np.linalg.norm(block, axis=1, keepdims=True) / bound)
    for tr, va in KFold(folds, shuffle=True, random_state=23415).split(block[:n]):
        if min(study.a[tr].sum(), (1.0 - study.a[tr]).sum()) < 3:
            return np.empty((len(block), 0))
        train = study.split(tr, va)
        work, _ = working_response(train)
        s = contrasts(train.a, work)
        s = s / np.maximum(s.std(0), 1.0e-8)
        s = np.clip(s, -4.0, 4.0)
        s = (s - s.mean(0)) / len(tr)
        test = np.vstack([block[va], block[n:]])
        value = np.column_stack(mapping(block[tr], s, test, degree))
        held_pred[va] = value[: len(va)]
        predicted.append(value[len(va) :])
    return np.vstack([held_pred, np.mean(predicted, axis=0)])


def grow(lib, study, x, mass=0.25):
    # Fixed width is not required. Null directions can be dropped.
    vals = standard(x, study.n, 4.0)
    p = vals.shape[1]
    if not p:
        return lib
    return replace(
        lib,
        terms=np.column_stack([lib.terms, vals]),
        degree=np.r_[lib.degree, np.zeros(p, dtype=int)],
        prior=np.r_[lib.prior * (1.0 - mass), np.full(p, mass / p)],
    )


def directions(lib, study, degree=3):
    """Use the entire embedding, plus small structured blocks for mixed interactions."""
    if not lib.block.shape[1]:
        return np.empty((len(lib.terms), 0))
    b = lib.block
    if lib.native.shape[1] <= 12:
        b = np.column_stack([lib.native, b])
    return folds(study, b, degree)


def variants(study):
    y, _ = working_response(study)
    lib = make_library(study, y)
    z = directions(lib, study)
    out = {}
    for name, idx in [
        ("prescribing", np.arange(0, z.shape[1], 3)),
        ("linear", slice(3)),
        ("projection", slice(None)),
    ]:
        chosen = grow(lib, study, z[:, idx])
        out[name] = native(study, fit(chosen, study.a, y).arms)
    out["mixed"] = 0.33 * native(study, fit(lib, study.a, y).arms) + 0.67 * out["projection"]
    return out
