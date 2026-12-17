"""Numerics for the tabular PFN's exact leave-one-patient-out ridge fit.

Do not enable TF32 for a normal equation. The mixed path requires IEEE
products and switches to double if the caller has relaxed that policy.
The solver never changes process-wide matmul settings.
"""
from __future__ import annotations

import math
import os

import torch
from torch.utils.checkpoint import checkpoint


def _ieee_matmul(device: torch.device) -> bool:
    if device.type == "cuda":
        if os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
            return False
        # The legacy getters can fail if the application selected the new
        # torch.backends.*.fp32_precision API. Read the override first.
        override = getattr(torch.backends.cuda.matmul, "fp32_precision", "none")
        if override == "none":
            override = getattr(torch.backends, "fp32_precision", "none")
        if override != "none":
            return override == "ieee"
    try:
        return torch.get_float32_matmul_precision() == "highest"
    except RuntimeError:
        # Some combinations of the two precision APIs have no common value.
        return False


def _penalty(lambdas, d, intercept_reg):
    penalty = lambdas.double()[:, None].expand(-1, d).clone()
    penalty[:, 0] = intercept_reg
    return penalty


def _dual(a, y, lambdas, intercept_reg):
    """Apply I - H without subtracting nearly equal numbers in the LOO ratio.

    With x the (possibly weighted) intercept, the dual matrix is
    B + x x.T / intercept_reg, where B = I + A[:, 1:] A[:, 1:].T / lambda.
    Use a rank-one update so that a large intercept term does not swamp
    B. Only two solves and the diagonal of B^-1 are needed per penalty.
    """
    n, _ = a.shape
    x = a[:, 0]
    base = a[:, 1:] @ a[:, 1:].T
    eye = torch.eye(n, device=a.device, dtype=a.dtype)
    chol = torch.linalg.cholesky(eye + base / lambdas[:, None, None])
    inverse = torch.linalg.solve_triangular(chol, eye, upper=False)
    diagonal = inverse.square().sum(1)
    rhs = torch.stack((x, y), dim=-1).expand(len(lambdas), -1, -1)
    bx, by = torch.cholesky_solve(rhs, chol).unbind(-1)
    denom = intercept_reg + (bx * x).sum(-1, keepdim=True)
    diag = diagonal - bx.square() / denom
    action = by - bx * ((bx * y).sum(-1, keepdim=True) / denom)
    return action / diag, 1 - diag


def _solve(factor, rhs):
    return torch.cholesky_solve(
        rhs[None, :, None].expand(len(factor), -1, -1), factor
    ).squeeze(-1)


def _full_leverage(a, chol):
    v = torch.linalg.solve_triangular(chol, a.T, upper=False)
    return v.square().sum(1)


def _full(a, y, grid, intercept_reg):
    a, y, grid = a.double(), y.double(), grid.double()
    penalty = _penalty(grid, a.shape[1], intercept_reg)
    factor = torch.linalg.cholesky((a.T @ a) + torch.diag_embed(penalty))
    w = _solve(factor, a.T @ y)
    if a.shape[0] <= a.shape[1]:
        residual, h = _dual(a, y, grid, intercept_reg)
    else:
        h = _full_leverage(a, factor)
        residual = (y - (a @ w.T).T) / (1 - h)
    return factor, w, residual, h


# Bound the largest N-dependent projection to 32 MiB per working tensor.
# Keeping the tile inputs and recomputing these products on backward avoids
# saving one full K x N x D activation per fit in the training graph.
_PROJECTION_FLOATS = 8 * 1024**2
_GRAM_ROWS = 1024


def _gram(a, y):
    """Accumulate IEEE single products into double normal equations."""
    g = rhs = 0
    for x, b in zip(a.split(_GRAM_ROWS), y.split(_GRAM_ROWS), strict=True):
        g = g + (x.T @ x).double()
        rhs = rhs + (x.T @ b).double()
    return g, rhs


def _tile(a, inverse):
    k, d, _ = inverse.shape
    v = a @ inverse.reshape(k * d, d).T
    return v.view(len(a), k, d).square().sum(-1).T


def _project(a, inverse):
    size = max(1, _PROJECTION_FLOATS // (len(inverse) * a.shape[1]))
    inverse = inverse.float().contiguous()
    need_grad = torch.is_grad_enabled() and (a.requires_grad or inverse.requires_grad)
    parts = []
    for rows in a.split(size):
        if need_grad:
            part = checkpoint(_tile, rows, inverse, use_reentrant=False, preserve_rng_state=False)
        else:
            part = _tile(rows, inverse)
        parts.append(part)
    return torch.cat(parts, dim=1).double()


def retained_penalties(h, max_leverage):
    """Use the whole grid if the leverage limit would exclude every penalty."""
    if max_leverage is None:
        return torch.ones(len(h), dtype=torch.bool, device=h.device)
    keep = h.detach().amax(dim=1) <= max_leverage
    return keep | ~keep.any()


def _mixed(a, y, grid, intercept_reg, max_leverage):
    d = a.shape[1]
    gram, rhs = _gram(a, y)
    penalty = torch.diag_embed(_penalty(grid, d, intercept_reg))
    chol, info = torch.linalg.cholesky_ex(gram + penalty)
    # Positive definiteness alone does not establish accuracy. If the
    # regularizer can disappear under rounding, use the exact primal path.
    diag = gram.diagonal().detach()
    unsafe = info.any() | (diag.max() > 1e7 * grid.detach().min())
    # The model standardizes numerical outcomes. Outside that scale even
    # small relative errors in fitted values can be large on the input scale.
    unsafe |= y.detach().abs().amax() > 64
    if bool(unsafe | ~torch.isfinite(rhs).all()):
        return _full(a, y, grid, intercept_reg)

    eye = torch.eye(d, dtype=torch.float64, device=a.device)
    inverse = torch.linalg.solve_triangular(chol, eye, upper=False)
    with torch.no_grad():
        # Regularized variance inflation. Inactive columns contribute zero.
        inflation = diag * inverse.square().sum(1)
        rebuild = bool((inflation.amax() > 100) | ~torch.isfinite(inflation).all())
    if rebuild:
        # Nearly collinear predictors can cancel even in a successful solve.
        # Rebuild both sufficient statistics and retain double y_hat. The
        # expensive projection across all rows can still use IEEE float32.
        ad = a.double()
        chol = torch.linalg.cholesky(ad.T @ ad + penalty)
        rhs = ad.T @ y.double()
        inverse = torch.linalg.solve_triangular(chol, eye, upper=False)
    w = _solve(chol, rhs)
    h = _project(a, inverse)
    pred = ad @ w.T if rebuild else (a @ w.float().T).double()
    # A small change in h near interpolation can alter the retained grid
    # or amplify residuals. Also guard non-default cutoffs below 0.96.
    mx = h.detach().amax(dim=1)
    finite = torch.isfinite(mx)
    near = mx > 0.96
    if max_leverage is not None:
        near |= (mx - max_leverage).abs() < 1e-3
    if bool(near.any() | ~finite.all()):
        # Replacing infinities by index_copy still backpropagates zero times
        # infinity through the discarded projection. Drop that graph entirely.
        if not bool(finite.all()):
            return _full(a, y, grid, intercept_reg)
        idx = torch.where(near)[0]
        if rebuild:
            precise = _full_leverage(ad, chol.index_select(0, idx))
        elif len(idx) == len(grid):
            return _full(a, y, grid, intercept_reg)
        else:
            ad = a.double()
            selected = torch.linalg.cholesky(ad.T @ ad + penalty.index_select(0, idx))
            precise_w = _solve(selected, ad.T @ y.double())
            precise = _full_leverage(ad, selected)
            chol = chol.index_copy(0, idx, selected)
            w = w.index_copy(0, idx, precise_w)
            pred = pred.index_copy(1, idx, ad @ precise_w.T)
        h = precise if len(idx) == len(grid) else h.index_copy(0, idx, precise)
    if rebuild:
        # Assess flatness *after* resolving borderline leverages. Only the
        # retained errors set the CV scale. An excluded, nearly interpolating
        # fit can otherwise swamp the spread or make the statistic nonfinite.
        with torch.no_grad():
            keep = retained_penalties(h, max_leverage)
            denom = (1 - h).masked_fill(~keep[:, None], 1.0)
            mse = ((y.double() - pred.T) / denom).square().mean(1)
            # Masked moments avoid a device synchronization to size mse[keep].
            count = keep.sum()
            mean = mse.masked_fill(~keep, 0).sum() / count
            variance = (mse - mean).square().masked_fill(~keep, 0).sum() / count
            flat = ~torch.isfinite(variance) | (variance < 1e-6 * mean.square())
            retry = torch.where(keep & ~near & flat & (count > 1))[0]
        if len(retry):
            if len(retry) == len(grid):
                h = _full_leverage(ad, chol)
            else:
                precise = _full_leverage(ad, chol.index_select(0, retry))
                h = h.index_copy(0, retry, precise)
    residual = (y.double() - pred.T) / (1.0 - h)
    return chol, w, residual, h


def _wide(a, y, grid, intercept_reg):
    # The dual residuals have their own N x N factor. Keep the original
    # single-precision D x D query solve where it is well scaled.
    gram = a.T @ a
    rhs = a.T @ y
    penalty = grid[:, None, None] * torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
    penalty[:, 0, 0] = intercept_reg
    chol, info = torch.linalg.cholesky_ex(gram + penalty)
    with torch.no_grad():
        # A small pivot relative to the original column norm can indicate
        # cancellation, especially for duplicate or near-constant columns.
        diag = gram.diagonal()
        pivots = chol.diagonal(dim1=-2, dim2=-1).square()
        risky = (diag.amax() > 2e4 * grid.amin()) | (diag > 100 * pivots).any()
    if bool(info.any() | risky | ~torch.isfinite(rhs).all()):
        return _full(a, y, grid, intercept_reg)
    w = _solve(chol, rhs)
    residual, h = _dual(a.double(), y.double(), grid.double(), intercept_reg)
    return chol, w, residual, h


def factors(a, y, lambdas, intercept_reg, max_leverage):
    """Return the one query factor, per-penalty weights, LOO residual and hat diagonal."""
    with torch.autocast(device_type=a.device.type, enabled=False):
        if not (
            math.isfinite(intercept_reg)
            and intercept_reg > 0
            and bool(
                torch.isfinite(a).all()
                & torch.isfinite(y).all()
                & torch.isfinite(lambdas).all()
                & (lambdas > 0).all()
            )
        ):
            raise torch.linalg.LinAlgError("Ridge needs finite inputs and positive penalties")
        if a.dtype == y.dtype == lambdas.dtype == torch.float32 and _ieee_matmul(a.device):
            if a.shape[0] <= a.shape[1]:
                return _wide(a, y, lambdas, intercept_reg)
            return _mixed(a, y, lambdas, intercept_reg, max_leverage)
        return _full(a, y, lambdas, intercept_reg)
