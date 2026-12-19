"""Build a second contrast from out-of-fold estimates of assignment and response.

A raw product can have zero inner product with every first-pass score in
the presence of confounding. Screening again with estimated interactions
in both nuisance functions can reveal a different set of terms. These
scores are used only to propose regressors, with no inferential guarantee.
"""

import math

import torch

from . import search


def unit(t):
    z = t - t.mean(0)
    return z / torch.linalg.vector_norm(z, dim=0).clamp_min(1.0e-6)


def nuisance(x, missing, signals, train, held, *, cells, terms=24):
    """Select and fit nuisance variables using the training rows alone."""
    n = len(train)
    if len(held) == 0 or n < 2 or terms < 1:
        raise ValueError("invalid nuisance split")
    order = torch.cat([train, held])
    raw = signals.index_select(0, train)
    center = raw.mean(0)
    y = raw - center
    labels = unit(y)
    z = search.normalized(x.index_select(0, order), n)
    v = search.normalized(missing.index_select(0, order), n)
    aux = search.normalized(torch.cat([z.square(), torch.sign(z), v], 1), n)
    measure = search.normalized(torch.tanh(1.4 * z), n, clip=2.5)
    components = []
    penalties = []
    for degree in range(4):
        if degree <= 1:
            columns = z if degree == 0 else aux
            group = columns.size(1)
            chosen = search.top_columns(columns, labels, 128 if degree == 0 else terms)
            u = columns.index_select(1, chosen)
        else:
            group = math.comb(z.size(1), degree)
            idx = search.search(measure[:n], labels, degree, terms, cells=cells)
            u = search.products(measure, idx)
        block = search.normalized(u, n)
        strength = (block[:n].T @ labels).abs().amax(1)
        # Null correlations get more regularization. This is a continuous
        # weight, so selected columns can contribute even below the scale.
        threshold = math.sqrt(2 * math.log(max(1, group)) + 1)
        scale = torch.sigmoid(2 * (strength - threshold))
        penalty = 0.018 + (0.35 if degree == 0 else 1.8) * (1 - scale)
        penalties.append(penalty)
        components.append(block)
    full = torch.cat(components, 1)
    if not full.size(1):
        return center.expand(len(held), 2)
    a = full[:n]
    gram = a.T @ a
    gram.diagonal().add_(n * torch.cat(penalties))
    slopes = torch.linalg.solve(gram, a.T @ y)
    return full[n:] @ slopes + center


def predictions(x, missing, a, y, *, cells=12_000_000, folds=2):
    if (
        x.shape[0] != len(a)
        or missing.shape[0] != len(a)
        or y.shape != a.shape
        or not 2 <= folds <= len(a) // 2
    ):
        raise ValueError("invalid factual input")
    rng = torch.Generator().manual_seed(880411)
    perm = torch.randperm(len(a), generator=rng).to(x.device)
    split = torch.tensor_split(perm, folds)
    signals = torch.stack([a, y], 1)
    fitted = torch.empty_like(signals)
    for k, held in enumerate(split):
        train = torch.cat(split[:k] + split[k + 1 :])
        fitted[held] = nuisance(x, missing, signals, train, held, cells=cells)
    return fitted


@torch.no_grad()
def adjusted(x, missing, a, y, *, cells=12_000_000, folds=2):
    pred = predictions(x, missing, a, y, cells=cells, folds=folds)
    e = a - pred[:, 0].clamp(0.025, 0.975)
    m = (y - pred[:, 1]).clamp(-4, 4)
    theta = (e @ m) / (e @ e).clamp_min(0.01)
    orthogonal = e * (m - theta * e)
    base = search.contrasts(x, a, y)
    # Include the direct discovery channels. The two scores are allowed
    # to compete with them, including on pure treatment interactions.
    return torch.cat([base, unit(torch.stack([m, orthogonal], 1))], dim=1)
