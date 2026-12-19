"""Build an interaction dictionary from the factual context of a single study.

Products are scored directly, including those with completely uninformative
main effects. The computation is tiled over pairs rather than allocating a
patient by triple matrix. Only the winning columns need be formed for a
query. The population size of each search enters the learned shrinkage.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Budget:
    main: int = 128
    other: int = 32
    pairs: int = 32
    triples: int = 32
    cells: int = 12_000_000

    @property
    def total(self):
        return self.main + self.other + self.pairs + self.triples

    def __post_init__(self):
        if min(self.main, self.other, self.pairs, self.triples, self.cells) < 1:
            raise ValueError("positive search budgets required")


def normalized(x, n, clip=4.0):
    """Training-only moments, regardless of which queries are requested."""
    if not x.size(1):
        return x
    mean = x[:n].mean(0)
    scale = x[:n].std(0, correction=0)
    raw = ((x - mean) / scale.clamp_min(1.0e-6)).clamp(-clip, clip)
    return (raw - raw[:n].mean(0)) * (scale > 1.0e-6)


def contrasts(x, a, y):
    """Assignment, within-arm prognosis and orthogonal effect scores.

    One ridge adjustment here helps the search find interactions in the
    presence of large main effects. It does not supply labels to learning.
    """
    n = len(a)
    signals = torch.stack([a - a.mean(), y - y.mean()], 1)
    if x.size(1):
        eye = torch.eye(x.size(1), dtype=x.dtype, device=x.device)
        coeff = torch.linalg.solve(x.T @ x + (n * 0.04) * eye, x.T @ signals)
        e, m = (signals - x @ coeff).unbind(1)
        e = e.clamp(-1, 1)
    else:
        e, m = signals.unbind(1)
    m = m.clamp(-4.0, 4.0)
    slope = (e @ m) / (e @ e).clamp_min(0.01)
    r = e * (m - slope * e)
    values = torch.stack([signals[:, 0], signals[:, 1].clamp(-4.0, 4.0), m, r], 1)
    values -= values.mean(0, keepdim=True)
    return values / torch.linalg.vector_norm(values, dim=0).clamp_min(1.0e-6)


def leading(value, k):
    return torch.topk(value, min(value.numel(), k), sorted=True).indices


def top_columns(x, t, k):
    c = x[: len(t)]
    scores = (t.T @ c).abs().amax(0)
    return leading(scores, k)


def score_block(left, x, tests):
    """Absolute contrasts per product, divided by context RMS.

    X and left each have n rows. A constant product may have a large
    uncentered second moment. Centering uses only context observations.
    """
    dots = left.T @ x
    squared = left.square().T @ x.square()
    sumsq = (squared - dots.square() / len(x)).clamp_min(0.0)
    best = torch.zeros_like(dots)
    for t in tests.unbind(1):
        best = torch.maximum(best, ((left * t[:, None]).T @ x).abs())
    return best * (len(x) / sumsq.clamp_min(0.01 * len(x))).sqrt()


def search(x, tests, order, limit, *, cells=12_000_000):
    n, p = x.shape
    if order not in (2, 3) or limit <= 0 or len(tests) != n or cells < 1:
        raise ValueError("invalid product search")
    if p < order:
        return x.new_empty((order, 0), dtype=torch.long)
    if order == 2:
        idx = torch.triu_indices(p, p, offset=1, device=x.device)
        scores = score_block(x, x, tests)
        return idx[:, leading(scores[idx[0], idx[1]], limit)]
    # Tile over pairs. A triple i<j<k has a single admissible index.
    indices = torch.triu_indices(p - 1, p - 1, offset=1, device=x.device)
    proposals = []
    merits = []
    higher = torch.arange(p, device=x.device)
    for pairs in indices.split(max(1, cells // max(n, p)), dim=1):
        i, j = pairs.unbind()
        products = x.index_select(1, i) * x.index_select(1, j)
        scores = score_block(products, x, tests)
        scores.masked_fill_(higher[None, :] <= j[:, None], -torch.inf)
        val, pos = scores.flatten().topk(min(limit, scores.numel()))
        row = pos // p
        proposals.append(torch.stack([i[row], j[row], pos % p]))
        merits.append(val)
    # All retained scores are finite when k <= the number of triples,
    # even when an individual tile had fewer than k valid entries.
    keep = leading(torch.cat(merits), min(math.comb(p, 3), limit))
    return torch.cat(proposals, dim=1)[:, keep]


def products(x, idx):
    v = x.index_select(1, idx[0])
    for j in idx[1:]:
        v = v * x.index_select(1, j)
    return v


DEFAULT = Budget()


@torch.no_grad()
def library(x, missing, a, y, budget=DEFAULT, *, refine=False):
    """Form the same ordered set of coordinates for context and query.

    Output term types are main effects, curved and missingness effects,
    pairs and triples. Scores are computed on real assignments and observed
    outcomes only. Empty slots have zero columns and a negative type.
    """
    n = len(a)
    if x.ndim != 2 or x.shape[0] != missing.shape[0] or n >= len(x) or len(y) != n:
        raise ValueError("inconsistent design")
    x = normalized(x, n)
    if refine:
        from .rescreen import adjusted

        probes = adjusted(x[:n], missing[:n], a, y, cells=budget.cells)
    else:
        probes = contrasts(x[:n], a, y)
    broad = normalized(torch.tanh(1.4 * x), n, clip=2.5)
    m = normalized(missing, n)
    # Curvature and coarse threshold effects compete for a separate budget.
    extra = normalized(torch.cat([m, x.square(), torch.sign(x)], dim=1), n)
    terms = []
    meta = []
    for j, limit in enumerate((budget.main, budget.other, budget.pairs, budget.triples)):
        if j < 2:
            z = x if j == 0 else extra
            size = z.size(1)
            z = z.index_select(1, top_columns(z, probes, limit))
        else:
            size = math.comb(x.size(1), j)
            winners = search(broad[:n], probes, j, limit, cells=budget.cells)
            z = products(broad, winners)
        count = z.size(1)
        zp = torch.nn.functional.pad(z, (0, limit - count))
        tags = x.new_full((limit, 2), -1.0)
        tags[:count, 0] = j
        tags[:count, 1] = math.log(max(1, size))
        terms.append(zp)
        meta.append(tags)
    design = normalized(torch.cat(terms, 1), n, clip=5.0)
    stats = torch.cat(meta)
    stats[:, 0].masked_fill_(design[:n].square().sum(0) < 0.01 * n, -1.0)
    return design, stats
