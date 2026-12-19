"""Estimate a richer chart reader's coordinates from only the visible visits.

Historical examples provide both observed snippets and richer records. At
application the network receives only retained notes, their dates and the
original text features computed from those same notes. It has no indicator of
which deletion rule applied, no study outcomes and no hidden visit counts.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from oci.note_learning.full_text import segment_sum, statistics

from .each_visit import pooled

SCHEMES = ("full", "window", "delay", "thin")
ARCH = ("aggregate", "notes")


@dataclass(frozen=True)
class Partial:
    x: torch.Tensor
    days: torch.Tensor
    owner: torch.Tensor
    size: int


def draw(starts, days, rng, *, mode=None):
    """Sample a separate coverage scheme for every historical patient."""
    sizes = np.diff(starts)
    n = len(sizes)
    if (
        not n
        or starts[0] != 0
        or starts[-1] != len(days)
        or days.ndim != 1
        or min(sizes) < 0
        or not np.isfinite(days).all()
        or np.any(days > 0.0)
        or mode is not None
        and mode not in SCHEMES
    ):
        raise ValueError("need dated visits and a valid coverage scheme")
    chosen = (
        rng.integers(len(SCHEMES), size=n)
        if mode is None
        else np.full(n, SCHEMES.index(mode))
    )
    owner = np.repeat(np.arange(n), sizes)
    a = chosen[owner]
    span = rng.uniform(35.0, 300.0, n)
    lag = rng.uniform(3.0, 60.0, n)
    prob = rng.uniform(0.08, 0.82, n)
    keep = (
        (a == 0)
        | ((a == 1) & (days >= -span[owner]))
        | ((a == 2) & (days < -lag[owner]))
        | ((a == 3) & (rng.random(len(days)) < prob[owner]))
    )
    return keep


def pack_rows(patient, rows, selected=None):
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or len(rows) == 0
        or rows.max() >= len(patient) - 1
        or rows.min() < 0
    ):
        raise ValueError("invalid patient indices")
    sizes = patient[rows + 1] - patient[rows]
    ix = np.repeat(np.arange(len(rows)), sizes)
    visits = patient[rows[ix]] + np.arange(len(ix)) - (sizes.cumsum() - sizes)[ix]
    if selected is not None:
        if selected.dtype != bool or selected.shape != (patient[-1],):
            raise ValueError("need one coverage indicator per visit")
        keep = selected[visits]
        visits, ix = visits[keep], ix[keep]
    # Reindex only the nonempty patients. Never replace an absent record by a
    # randomly restored visit. Missing predictions remain missing downstream.
    present, owner = np.unique(ix, return_inverse=True)
    return visits, present, owner.ravel()


class Panel:
    def __init__(self, z, device):
        self.n = z.n
        self.starts = z.patients.astype(np.int64)
        self.dates = z.dates.astype(np.float32)
        self.features = torch.as_tensor(z.features, device=device, dtype=torch.float32)
        self.days = torch.as_tensor(self.dates, device=device)
        self.device = device

    def batch(self, rows, selected=None):
        ix, present, owner = pack_rows(self.starts, rows, selected)
        ids = torch.as_tensor(ix, device=self.device, dtype=torch.long)
        return present, Partial(
            self.features.index_select(0, ids),
            self.days.index_select(0, ids),
            torch.as_tensor(owner, device=self.device, dtype=torch.long),
            len(present),
        )


class Fixed(nn.Module):
    """The original trained history encoder, without the final local lexicon."""

    def __init__(self, reader):
        super().__init__()
        self.sequence = reader.sequence.eval().requires_grad_(False)
        device = reader.device
        reader.basis.validate()
        self.register_buffer(
            "center",
            torch.tensor(reader.basis.center, device=device, dtype=torch.float64),
        )
        self.register_buffer(
            "basis",
            torch.tensor(
                reader.basis.basis @ reader.basis.rotation,
                device=device,
                dtype=torch.float64,
            ),
        )

    @torch.no_grad()
    def forward(self, data):
        if data.size == 0 or self.sequence.training:
            raise ValueError("need observed notes and a frozen source reader")
        old = pooled(self.sequence, data.x, data.days, data.owner, data.size)
        return ((old.double() - self.center) @ self.basis).float()


def clock(data):
    """Four continuous summaries of visible note dates and one measure of size."""
    value = torch.log1p(-data.days)
    matrix = torch.stack([torch.ones_like(value), value, value.square()], 1)
    count, total, square = segment_sum(matrix, data.owner, data.size).unbind(1)
    avg = total / count
    spread = (square / count - avg.square()).clamp_min(0.0).sqrt()
    low = avg.scatter_reduce(0, data.owner, value, reduce="amin", include_self=False)
    high = avg.scatter_reduce(0, data.owner, value, reduce="amax", include_self=False)
    return torch.stack([count.log1p(), avg, spread, low, high], 1) * 0.25


class Adapter(nn.Module):
    """Predict all frozen coordinates, including those irrelevant to treatment."""

    def __init__(self, mode, *, latent=80, note=96, hidden=192):
        super().__init__()
        if mode not in ARCH or min(latent, note, hidden) < 1:
            raise ValueError("invalid correction architecture")
        self.mode = mode
        self.latent = latent
        dim = latent + 5
        if mode == "notes":
            self.pool = nn.Sequential(
                nn.Linear(note + 1, 128), nn.SiLU(), nn.Linear(128, 128)
            )
            self.norm = nn.LayerNorm(128)
            dim += 128
        self.fit = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.08),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent),
        )
        nn.init.zeros_(self.fit[-1].weight)
        nn.init.zeros_(self.fit[-1].bias)

    def forward(self, data, old):
        if old.shape != (data.size, self.latent) or not data.size:
            raise ValueError("expected a source vector for every represented person")
        inputs = [old, clock(data)]
        if self.mode == "notes":
            inp = torch.cat((data.x, torch.log1p(-data.days[:, None])), 1)
            scores, values = self.pool(inp).float().chunk(2, -1)
            w = scores.clamp(-8.0, 8.0).exp()
            grouped = segment_sum(torch.cat([w, w * values], 1), data.owner, data.size)
            inputs.append(self.norm(statistics(grouped)))
        return old + self.fit(torch.cat(inputs, 1))


@torch.no_grad()
def encode(panel, reference, models, *, rows=None, selected=None, batch=256):
    """Rows with no retained notes never pass through the neural network."""
    if (
        batch < 1
        or reference.training
        or "identity" in models
        or any(net.training for net in models.values())
    ):
        raise ValueError("evaluation models required")
    if rows is None:
        rows = np.arange(panel.n)
    out = {
        k: np.full((len(rows), reference.basis.shape[1]), np.nan, dtype=np.float32)
        for k in ("identity", *models)
    }
    for lo in range(0, len(rows), batch):
        here = rows[lo : lo + batch]
        idx, data = panel.batch(here, selected)
        if len(idx) == 0:
            continue
        base = reference(data)
        outputs = {"identity": base, **{k: m(data, base) for k, m in models.items()}}
        for tag, v in outputs.items():
            values = v.cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("invalid adapter prediction")
            out[tag][lo + idx] = values
    return out
