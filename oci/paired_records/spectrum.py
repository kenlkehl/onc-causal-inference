"""A self-supervised spectral objective for matched patient histories.

For independent patients in a study, learn a low-rank approximation to
the dependence between two views. The data contain neither treatments
nor outcomes. Use disjoint patients to estimate the product of marginal
covariances even in small batches.
"""

import numpy as np
import torch
from torch import nn

from oci.note_learning.full_text import FullReader
from oci.trajectory_learning.encoder import Encoder


def covariance_product(f, g):
    """Unbiased trace(Cov(f) Cov(g)) in O(n d^2) with O(d^2) workspace.

    The expectation is over four distinct people. f and g must be paired,
    but need not be independent within a row.
    """
    if f.ndim != 2 or f.shape != g.shape or len(f) < 4:
        raise ValueError("need at least four paired rows")
    n = len(f)
    f = f - f.mean(0)
    g = g - g.mean(0)
    # S_ij = f_i dot g_j. Both its row and column sums vanish.
    norm = ((f.T @ f) * (g.T @ g)).sum()
    fg = f.T @ g
    diag = (f * g).sum(1)
    both = n * diag.square().sum() + norm
    shifted = both - diag.sum().square() - (fg * fg.T).sum()
    return (n * norm - both - shifted / (n - 2)) / (n * (n - 1) * (n - 3))


def criterion(f, g, penalty=0.05):
    if f.ndim != 2 or f.shape != g.shape or not f.shape[1] or not 0 <= penalty < 1 or len(f) < 4:
        raise ValueError("invalid paired embeddings or regularizer")
    n, k = f.shape
    f = f - f.mean(0)
    g = g - g.mean(0)
    agreement = (f * g).sum() / (n - 1)
    spread = (f.square() + g.square()).sum() / (n - 1)
    return torch.stack((covariance_product(f, g), -2 * agreement, penalty * spread)) / k


def indices(order, site, batch, seed):
    """No sorting by note count, availability or identity during grouping."""
    if (
        batch < 8
        or order.ndim != 1
        or not len(order)
        or order.dtype.kind not in "iu"
        or len(np.unique(order)) != len(order)
        or site.ndim != 1
        or order.min() < 0
        or order.max() >= len(site)
    ):
        raise ValueError("need unique patients, site labels and sufficient batch size")
    rng = np.random.default_rng(seed)
    groups = []
    for group in np.unique(site[order]):
        keep = order[site[order] == group]
        if len(keep) < 4:
            raise ValueError("at least four patients per group")
        groups.extend(np.array_split(rng.permutation(keep), int(np.ceil(len(keep) / batch))))
    rng.shuffle(groups)
    return groups


def projection(width, k):
    layer = nn.Linear(width, k, bias=False)
    nn.init.orthogonal_(layer.weight, gain=0.5)
    return nn.Sequential(nn.LayerNorm(width), layer)


class Paired(nn.Module):
    def __init__(self, text, time, k):
        super().__init__()
        if not 1 <= k <= min(text.width, time.width):
            raise ValueError("invalid joint rank")
        self.k = k
        self.reader = FullReader(text)
        self.series = Encoder(time)
        # The observation-only objective has no separate response heads.
        self.series.score = nn.Identity()
        self.left = projection(text.width, k)
        self.right = projection(time.width, k)

    def encode(self, source, visits, *, limit=None):
        f = self.reader(source, limit=limit)
        g = self.series.patient(visits)
        return self.left(f).float(), self.right(g).float()

    def forward(self, source, visits, *, limit=None):
        return self.encode(source, visits, limit=limit)
