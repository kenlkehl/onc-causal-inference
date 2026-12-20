"""Learn uncertainty about a measurement history from partially paired records.

The model can see a set of order statistics, days, and values from *one*
source. Percentiles in a second, separately recorded history provide labels
only during historical pretraining and assessment. No treatment information
or rule about the downstream response enters the representation.
"""

from dataclasses import dataclass
from math import pi

import numpy as np
import torch
from scipy.special import ndtri
from torch import nn
from torch.nn import functional as F

from oci.trajectory_learning.observations import Records

from . import irregular_basis, random_curves

GRID = 16
BINS = 8
WIDTH = 8
INPUT = 3 * GRID + WIDTH + 5


def percentile(x, n):
    """Midrank of a measurement relative to available values in the context."""
    v = np.asarray(x, float)
    if v.ndim != 1 or not 0 < n <= len(v) or np.isinf(v).any():
        raise ValueError("invalid reference sample")
    ref = np.sort(v[:n][np.isfinite(v[:n])])
    if not len(ref) or ref[-1] == ref[0]:
        return np.full_like(v, np.nan)
    lo = np.searchsorted(ref, v, side="left")
    hi = np.searchsorted(ref, v, side="right")
    return np.where(np.isnan(v), np.nan, (lo + hi) / (2 * len(ref)))


def select(data, n, limit=32, coverage=0.12):
    """Choose channels with support using only the observable record."""
    if not 2 <= n <= data.n or not 0 < coverage <= 1 or limit < 1:
        raise ValueError("invalid channel selection")
    start = np.searchsorted(data.channel, np.arange(len(data.keys) + 1))
    chosen = []
    for j, name in enumerate(data.keys):
        idx = slice(start[j], start[j + 1])
        r = data.row[idx]
        keep = r < n
        count = (np.bincount(r[keep], minlength=n) >= 4).sum()
        if (
            count >= coverage * n
            and np.ptp(data.value[idx][keep]) > 0
            and np.ptp(data.day[idx][keep]) > 0
        ):
            chosen.append((-count, name))
    if not chosen:
        raise ValueError("no supported measurement")
    return tuple(name for _, name in sorted(chosen)[:limit])


def channel(row, day, value, total, n):
    """One sequence per patient. Inputs have been sorted and deduplicated."""
    x = np.zeros((total, INPUT), np.float32)
    p = np.full((total, WIDTH), np.nan, np.float32)
    valid = row < n
    if not valid.any():
        return x, p
    raw = percentile(value, int(valid.sum()))
    if not np.isfinite(raw).all():
        return x, p
    y = ndtri(raw.clip(0.005, 0.995))
    idx, matrix, energy, count = irregular_basis.grid(row, day, y, GRID, "both")
    by_visit = matrix[:, :GRID]
    span = float(np.ptp(day[valid])) or 1.0
    calendar = np.asarray(day, float) / span
    calendar = calendar.clip(-3.0, 0.0)
    _, tgrid, _, _ = irregular_basis.grid(row, day, calendar, GRID, "visit")
    # Six discrete cosine coefficients locate slow and fast changes. The
    # variance and the RMS first difference describe shorter variation.
    t = (np.arange(GRID) + 0.5) / GRID
    bases = np.cos(pi * t[:, None] * np.arange(WIDTH - 2))
    raw = np.column_stack((by_visit @ bases / GRID, by_visit.std(1), energy))
    probe = np.full((total, WIDTH), np.nan)
    probe[idx] = raw
    # A trajectory with fewer than four visits cannot support the labels.
    # Always retain the observed readings in the predictor, even for people
    # whose *text* contains just one value.
    reliable = np.zeros(total, bool)
    reliable[idx] = count >= 4
    for j in range(WIDTH):
        v = probe[:, j]
        reference = np.where(reliable[:n], v[:n], np.nan)
        p[:, j] = percentile(np.r_[reference, v], n)[n:]
    aux = np.column_stack(
        (
            np.log1p(count),
            np.ptp(tgrid, axis=1),
            np.nan_to_num(energy),
            np.ptp(by_visit, axis=1),
            np.ones(len(idx)),
        )
    )
    ranks = np.nan_to_num(2 * p[idx] - 1)
    x[idx] = np.column_stack((matrix, tgrid, ranks, aux))
    p[~reliable] = np.nan
    return x, p


@dataclass(frozen=True)
class Dataset:
    keys: tuple
    inputs: np.ndarray
    percentiles: np.ndarray

    def check(self):
        n = len(self.inputs)
        if (
            not n
            or not self.keys
            or len(set(self.keys)) != len(self.keys)
            or self.inputs.shape != (n, len(self.keys), INPUT)
            or self.percentiles.shape != (n, len(self.keys), WIDTH)
            or not np.isfinite(self.inputs).all()
            or (self.percentiles < 0).any()
            or (self.percentiles > 1).any()
        ):
            raise ValueError("incompatible measurement histories")

    @property
    def plugin(self):
        return self.inputs[:, :, 3 * GRID : 3 * GRID + WIDTH].copy()


def prepare(obs: Records, n, *, keys=None):
    """Fit on the first n people. Each other record can be transformed alone."""
    if not 2 <= n <= obs.n:
        raise ValueError("invalid context size")
    data = random_curves.by_day(obs)
    keys = select(data, n) if keys is None else tuple(keys)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("invalid measurement dictionary")
    offsets = np.searchsorted(data.channel, np.arange(len(data.keys) + 1))
    xx = np.zeros((obs.n, len(keys), INPUT), np.float32)
    pp = np.full((obs.n, len(keys), WIDTH), np.nan, np.float32)
    for k, name in enumerate(keys):
        if name in data.keys:
            j = data.keys.index(name)
            sl = slice(offsets[j], offsets[j + 1])
            xx[:, k], pp[:, k] = channel(
                data.row[sl], data.day[sl], data.value[sl], obs.n, n
            )
    out = Dataset(keys, xx, pp)
    out.check()
    return out


class Reader(nn.Module):
    """Parameters are shared across measurement type, cohort and cancer."""

    def __init__(self, hidden=144):
        super().__init__()
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(INPUT, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, WIDTH * BINS),
        )

    def forward(self, x):
        return self.net(x).unflatten(-1, (WIDTH, BINS))


def score(logits, percentiles):
    """Strictly proper ranked probability and log losses on eight ordered bins."""
    if logits.shape[:-1] != percentiles.shape or logits.shape[-2:] != (WIDTH, BINS):
        raise ValueError("different target and output")
    ok = torch.isfinite(percentiles)
    # The loss for any absent reference is exactly zero, including gradients.
    index = (percentiles.nan_to_num().clamp(0, 1) * BINS).long().clamp_max(BINS - 1)
    logp = F.log_softmax(logits, dim=-1)
    truth = index.unsqueeze(-1) <= torch.arange(BINS, device=index.device)
    delta = (logp.exp().cumsum(-1) - truth.to(logits.dtype))[..., :-1]
    nll = -logp.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    loss = nll + delta.square().sum(-1)
    return (loss * ok).sum(), ok.sum()


@torch.inference_mode()
def predict(model, data, *, batch=8192):
    """Return centered expected rank and the expected sign at the median."""
    data.check()
    model.eval()
    device = next(model.parameters()).device
    y = data.inputs.reshape(-1, INPUT)
    if batch < 1:
        raise ValueError("invalid batch")
    probs = []
    for start in range(0, len(y), batch):
        x = torch.as_tensor(y[start : start + batch], device=device)
        probs.append(model(x).softmax(-1).cpu().numpy())
    p = np.vstack(probs).reshape(*data.percentiles.shape, BINS)
    if not np.isfinite(p).all() or not np.allclose(p.sum(-1), 1, rtol=1e-5):
        raise ValueError("invalid conditional probabilities")
    means = p @ (2 * (np.arange(BINS, dtype=np.float32) + 0.5) / BINS - 1)
    soft = 2 * p[..., BINS // 2 :].sum(-1) - 1
    return {
        "rank": means,
        "soft": soft,
        "hard": np.where(soft >= 0, 1.0, -1.0).astype(np.float32),
        "plugin": data.plugin,
    }
