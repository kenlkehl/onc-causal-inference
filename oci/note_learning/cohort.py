"""Learn a new feature space from the subwords used in a study.

This module receives complete, pretreatment histories. It never observes
an endpoint, a treatment label, a list of findings or a clinical dictionary.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .records import Histories


def counts(histories: Histories, vocab: int):
    """A raw subword count for every token in the complete history."""
    histories.validate()
    if not 3 <= vocab <= 65535 or (
        histories.tokens.size and (histories.tokens.max() >= vocab or histories.tokens.min() < 2)
    ):
        raise ValueError("unexpected vocabulary")
    out = np.zeros((histories.n, vocab), np.float32)
    ptr = histories.ptr[histories.patient]
    for i in range(histories.n):
        out[i] = np.bincount(histories.tokens[ptr[i] : ptr[i + 1]], minlength=vocab)
    return out


@dataclass
class Scale:
    location: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, data, floor=0.1):
        if (
            data.ndim != 2
            or len(data) < 2
            or np.any(data < 0)
            or not np.isfinite(data).all()
            or not np.isfinite(floor)
            or floor <= 0.0
        ):
            raise ValueError("invalid training counts")
        x = np.log1p(data.astype(np.float64))
        sd = x.std(0)
        # A floor prevents a token occurring in only one record from
        # outweighing an entire shared direction. Training constants are
        # removed, including byte sequences only present at prediction time.
        scale = np.where(sd > 1.0e-8, 1.0 / np.sqrt(sd**2 + floor**2), 0.0)
        return cls(x.mean(0).astype(np.float32), scale.astype(np.float32))

    def apply(self, data):
        if (
            data.ndim != 2
            or data.shape[1] != len(self.scale)
            or not np.isfinite(data).all()
            or np.any(data < 0)
        ):
            raise ValueError("invalid prediction counts")
        return (np.log1p(data.astype(np.float32)) - self.location) * self.scale


class Denoiser(nn.Module):
    """Denoise coordinates, removing all copies of a word from the input."""

    def __init__(self, p, width):
        super().__init__()
        self.project = nn.Linear(p, width)
        self.mix = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * width, width),
        )
        self.decoder = nn.Linear(width, p)
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def encode(self, x):
        z = self.project(x)
        return z + self.mix(z)

    def forward(self, x, mask):
        z = self.encode(x.masked_fill(mask, 0.0))
        return self.decoder(z)


def loss(y, x, mask):
    return ((y.float() - x).square() * mask).sum() / mask.sum().clamp_min(1)


@dataclass
class PatternReader:
    scale: Scale
    model: Denoiser
    center: np.ndarray
    axes: np.ndarray

    @torch.no_grad()
    def predict(self, words):
        if self.model.training:
            raise ValueError("switch to evaluation mode")
        x = self.scale.apply(words)
        device = next(self.model.parameters()).device
        latent = self.model.encode(torch.as_tensor(x, device=device)).cpu().numpy()
        principal = (x - self.center) @ self.axes
        # An empty history supplies no evidence even if the all-zero
        # vector extrapolates to an extreme point.
        missing = words.sum(1) == 0
        principal[missing] = np.nan
        latent[missing] = np.nan
        return latent, principal


def fit(
    words,
    *,
    width=128,
    steps=700,
    batch=128,
    lr=0.001,
    mask_fraction=0.50,
    seed=2766,
    device="cpu",
    floor=0.1,
    background=None,
    log=None,
):
    """Learn to reconstruct one random subset of subwords from the rest.

    The return value contains a linear dimensionality reduction baseline
    fitted on the same counts, with no clinical labels or nuisance fits.
    """
    from sklearn.utils.extmath import randomized_svd

    if (
        words.ndim != 2
        or min(words.shape) <= width
        or width < 2
        or not 0 < mask_fraction < 1.0
        or steps < 1
        or batch < 2
        or lr <= 0.0
        or not np.isfinite(lr)
    ):
        raise ValueError("invalid learner settings")
    # Fit only on observed training histories.
    data = words[words.sum(1) > 0]
    if len(data) <= width or (words < 0).any() or not np.isfinite(words).all():
        raise ValueError("invalid or insufficient histories")
    scale = Scale.fit(data, floor)
    if background is not None:
        if (
            background.ndim != 2
            or background.shape[1] != data.shape[1]
            or len(background) < 2
            or (background < 0).any()
            or not np.isfinite(background).all()
        ):
            raise ValueError("invalid background histories")
        # Diagonal generalized PCA. The reference variance is a penalty
        # for explaining the same word variation in every study.
        var = np.log1p(background.astype(np.float64)).var(0)
        gain = np.where(scale.scale > 0, 1.0 / np.sqrt(var + floor**2), 0.0)
        scale = Scale(scale.location, gain.astype(np.float32))
    z = scale.apply(data)
    if background is not None:
        # One common scalar keeps the numerical scale of the optimizer
        # comparable. It leaves the principal directions unchanged.
        normalizer = np.maximum(np.sqrt(np.mean(z * z)), 1.0e-6)
        scale.scale /= normalizer
        z = scale.apply(data)
    center = z.mean(0)
    _, _, vt = randomized_svd(z - center, width, random_state=seed, n_iter=3)
    axes = vt.T.copy()
    device = torch.device(device)
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        x = torch.as_tensor(z, device=device)
        module = Denoiser(words.shape[1], width).to(device)
        optimizer = torch.optim.AdamW(
            module.parameters(), lr=lr, weight_decay=0.05, fused=device.type == "cuda"
        )
        sums = x.new_zeros(2)
        for t in range(1, steps + 1):
            idx = torch.randint(0, len(x), (batch,), device=device)
            current = x[idx]
            mask = torch.rand(current.shape, device=device) < mask_fraction
            optimizer.zero_grad(set_to_none=True)
            pred = module(current, mask)
            cost = loss(pred, current, mask)
            cost.backward()
            optimizer.step()
            sums[0] += cost.detach()
            sums[1] += (current.square() * mask).sum() / mask.sum().clamp_min(1)
            if t % 100 == 0 or t == steps:
                progress = (1.0 - sums[0] / sums[1].clamp_min(1e-12)).item()
                if not np.isfinite(progress):
                    raise ValueError("unstable training")
                if log is not None:
                    log(t, progress)
                sums.zero_()
    return PatternReader(scale, module.eval(), center, axes)
