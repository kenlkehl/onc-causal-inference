"""Discover measurement types using the conditional distribution of a missing amount.

The masked mention state is the only network input. The observed scalar is
a *label* for the training loss and is never an input to slot assignment.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("word", "density", "joint")


def buckets(training, limit=256):
    """Contiguous balanced bins allowing a tied amount to occupy one bucket."""
    values = np.asarray(training)
    if (
        values.ndim != 1
        or len(values) < 2
        or limit < 2
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid training amounts")
    # The side of each quantile is fixed so ties never cross a boundary.
    grid = np.unique(
        np.quantile(values, np.arange(1, limit) / limit, method="inverted_cdf")
    )
    grid = grid[grid < np.max(values)]
    if not len(grid):
        raise ValueError("need multiple value bins")
    return grid


class Density(nn.Module):
    def __init__(self, categories, width=192):
        super().__init__()
        self.width = width
        self.categories = categories
        if not 2 <= categories <= 1024 or width <= 0:
            raise ValueError("invalid density dimension")
        self.net = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, width),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, categories),
        )

    def forward(self, context):
        return self.net(context.float())


def coordinates(context, logits):
    if context.ndim != 2 or logits.ndim != 2 or len(context) != len(logits):
        raise ValueError("misaligned mentions")
    word = F.normalize(context.float(), dim=1)
    sign = logits.float().softmax(1).sqrt()
    return {
        "word": word,
        "density": sign,
        "joint": torch.cat([word, sign], 1) * (2.0**-0.5),
    }


def assignment(data, centers, block=16384):
    if (
        data.ndim != 2
        or centers.ndim != 2
        or centers.size(1) != data.size(1)
        or not centers.size(0)
        or block < 1
        or not len(data)
    ):
        raise ValueError("expected a nonempty data and center matrix")
    labels = []
    quality = []
    for start in range(0, len(data), block):
        match, key = (data[start : start + block] @ centers.T).max(1)
        labels.append(key)
        quality.append(match)
    return torch.cat(labels), torch.cat(quality).clamp(-1, 1)


def dictionary(x, slots, seed, rounds=18):
    """Lloyd iteration on unit vectors with deterministic unused-center repair."""
    if (
        x.ndim != 2
        or x.size(0) < slots
        or slots < 2
        or rounds < 1
        or not torch.isfinite(x).all()
    ):
        raise ValueError("invalid dictionary fit")
    if (torch.linalg.norm(x, dim=1) - 1).abs().max() > 1.0e-4:
        raise ValueError("normalize every context")
    g = torch.Generator(device=x.device).manual_seed(seed)
    start = torch.randperm(x.size(0), device=x.device, generator=g)[:slots]
    means = x[start]
    for _ in range(rounds):
        labels, scores = assignment(x, means)
        sums = torch.zeros_like(means).index_add_(0, labels, x)
        good = sums.square().sum(1) > 1.0e-10
        if not good.all():
            empty = int((~good).sum())
            sums[~good] = x[torch.topk(-scores, empty).indices]
        means = F.normalize(sums, dim=1)
    return means


@torch.no_grad()
def infer(net, basis, context, batch=16384):
    if (
        set(basis) != set(MODES)
        or batch < 1
        or context.ndim != 2
        or context.shape[1] != 384
    ):
        raise ValueError("incomplete dictionary or context")
    net.eval()
    output = {k: np.empty(len(context), np.int32) for k in MODES}
    device = next(net.parameters()).device
    for j in range(0, len(context), batch):
        anchor = torch.as_tensor(context[j : j + batch], device=device)
        for name, value in coordinates(anchor, net(anchor)).items():
            index, score = assignment(value, basis[name])
            if not torch.isfinite(score).all():
                raise ValueError("invalid similarities")
            output[name][j : j + batch] = index.cpu().numpy()
    return output
