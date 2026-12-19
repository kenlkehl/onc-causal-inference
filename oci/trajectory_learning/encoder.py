"""A shared time-value encoder trained from factual observations in other studies."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .panel import Scale


@dataclass(frozen=True)
class Config:
    channels: int
    targets: int
    width: int = 128
    heads: int = 12
    features: int = 6
    dropout: float = 0.08

    def __post_init__(self):
        if (
            min(self.channels, self.targets, self.width, self.heads, self.features) < 1
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("invalid temporal encoder")


class Encoder(nn.Module):
    """Learn one map for any channel, then combine the measurements."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.measure = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2 * cfg.heads)
        )
        self.series = nn.Sequential(
            nn.Linear(cfg.heads * 3, 32), nn.SiLU(), nn.Linear(32, cfg.features)
        )
        self.mix = nn.Sequential(
            nn.Dropout(cfg.dropout), nn.Linear(cfg.features * cfg.channels, cfg.width)
        )
        self.context = nn.Sequential(
            nn.LayerNorm(cfg.width),
            nn.Linear(cfg.width, 2 * cfg.width),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * cfg.width, cfg.width),
        )
        self.score = nn.Sequential(
            nn.Dropout(cfg.dropout), nn.Linear(cfg.width, cfg.targets, bias=False)
        )
        nn.init.normal_(self.score[-1].weight, std=0.005)

    def local(self, batch):
        """Learn a set function of (observed time, measured value) pairs.

        All observations are retained. Compute learned positive-weight moments
        over the same patient's same measurement channel. Empty series always
        map to zero, with the total weight distinguishing sparse observations.
        """
        x, owner, n = batch
        h = self.cfg.heads
        att, value = self.measure(x).chunk(2, dim=-1)
        w = att.float().clamp(-8.0, 8.0).exp()
        v = value.float()
        table = x.new_zeros((n * self.cfg.channels, 3 * h), dtype=torch.float32)
        table.index_add_(0, owner, torch.cat([w, w * v, w * v.square()], 1))
        weight, first, second = table.chunk(3, dim=1)
        denom = weight.clamp_min(0.0001)
        mean = first / denom
        variance = (second / denom - mean.square()).clamp_min(0)
        hidden = self.series(torch.cat((mean, variance.log1p(), weight.log1p()), 1))
        return (hidden * (weight[:, :1] > 0)).view(n, self.cfg.channels, self.cfg.features)

    def patient(self, batch):
        h = self.mix(self.local(batch).flatten(1))
        return h + self.context(h)

    def forward(self, batch):
        return self.score(self.patient(batch)).float()


@torch.no_grad()
def read(model, store, batch_size=256, *, output="patient"):
    if (
        model.training
        or batch_size < 1
        or output not in ("patient", "local", "score")
        or model.cfg.channels != store.p
    ):
        raise ValueError("need a frozen model and compatible input")
    use = model if output == "score" else getattr(model, output)
    rows = []
    for j in range(0, store.n, batch_size):
        z = use(store.batch(range(j, min(store.n, j + batch_size))))
        rows.append(z.float().cpu())
    out = torch.cat(rows)
    if not torch.isfinite(out).all():
        raise ValueError("invalid patient output")
    return out.numpy()


def save(model, scale, info, path):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "format": "trajectory_reader_v1",
            "config": asdict(model.cfg),
            "scale": asdict(scale),
            "info": info,
            "weights": {k: t.detach().cpu() for k, t in model.state_dict().items()},
        },
        temp,
    )
    temp.replace(path)


def load(path, *, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    scale = Scale(**data["scale"])
    cfg = Config(**data["config"])
    if data["format"] != "trajectory_reader_v1" or len(scale.keys) != cfg.channels:
        raise ValueError("incompatible temporal model")
    with torch.random.fork_rng(devices=[]):
        model = Encoder(cfg)
        model.load_state_dict(data["weights"], strict=True)
    return model.eval().to(device), scale, data["info"]
