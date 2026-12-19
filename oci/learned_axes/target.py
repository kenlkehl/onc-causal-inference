"""A pair-deletion training loss for learned linear combinations.

Only training and validation use this module. At deployment the network
receives statistics of the input geometry and no trial information.
"""

import torch

from oci.note_learning.utility import pair_inverse, pair_product, residual_basis


def trial_kernel(w, shared, *, penalty=0.08):
    """Two n by n quadratic forms for the mean and contrast tasks.

    This is pair_moments generalized to all cross-products, with an
    arbitrary number of measurement channels per anchor.
    """
    if (
        w.ndim != 2
        or len(w) < 4
        or len(w) != len(shared)
        or not w.size(1)
        or w.size(1) % 2
        or not torch.isfinite(w).all()
    ):
        raise ValueError("expected two equally sized factual panels")
    n = len(w)
    u, v = residual_basis(shared, penalty)
    r = torch.eye(n, dtype=w.dtype, device=w.device) - 1.0 / n - u @ v
    r = (r + r.T) / 2
    a, b = pair_inverse(r)
    out = []
    for block in w.chunk(2, 1):
        z = r @ (block - block.mean(0))
        g = pair_product((z @ z.T) / z.size(1), a, b)
        # Off-diagonal products contribute to the two cross terms.
        # Diagonal terms sum the contributions for each deleted pair.
        raw = (a * a.T + b.square()) * g
        raw.diagonal().copy_(2.0 * (g * a * b).sum(1))
        h = r @ raw @ r
        out.append((h + h.T) * (0.5 / (n * (n - 1))))
    return torch.stack(out)


def associations(graph, x, kernel, *, chunk=32):
    """Predictive value of any linear combination in a neighborhood."""
    if (
        kernel.shape != (2, len(x), len(x))
        or x.ndim != 2
        or x.size(1) != len(graph.scale)
        or chunk < 1
    ):
        raise ValueError("incompatible kernel and patient measurements")
    scores = []
    for ids, side in zip(graph.indices.split(chunk), graph.orientation.split(chunk), strict=True):
        y = x.T[ids] * side[:, :, None]
        weights = y.flatten(0, 1)
        acc = []
        for g in kernel:
            acc.append((weights @ g).reshape_as(y) @ y.mT)
        scores.append(torch.stack(acc, 1))
    scores = torch.cat(scores)
    return 0.5 * (scores + scores.mT)
