"""A fitted text encoder with its portable token vocabulary and normalization."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .tokens import Vocabulary


class LexicalEncoder(nn.Module):
    def __init__(self, vocab, dim=32, hidden=128, dropout=0.25):
        super().__init__()
        self.vocab = vocab
        width = vocab.dimension
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.dropout = nn.Dropout(dropout)
        self.project = nn.Linear(width, hidden)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        self.direct = nn.Linear(hidden, dim)

    def standardize(self, x):
        z = (x.float() - self.center) / self.scale
        return z.nan_to_num().clamp(-6.0, 6.0)

    def latent(self, z):
        h = self.project(self.dropout(z))
        return self.direct(h) + self.net(h)

    def forward(self, x):
        return self.latent(self.standardize(x))

    @torch.inference_mode()
    def encode(self, records, batch=128):
        if self.training:
            raise ValueError("switch to eval mode before encoding")
        if batch < 1 or not len(records):
            raise ValueError("expected a nonempty batch")
        result = []
        for start in range(0, len(records), batch):
            x = np.concatenate([self.vocab.transform(a) for a in records[start : start + batch]])
            # Match the compressed training inputs.
            t = torch.as_tensor(x.astype(np.float16), device=self.center.device)
            # A one-row matrix-vector kernel can round differently from a
            # matrix-matrix kernel. Keep the inference shape fixed even
            # for a final singleton near a learned threshold.
            z = self.forward_batch(t, batch=batch)
            result.append(z.cpu().numpy())
        z = np.vstack(result)
        if not np.isfinite(z).all():
            raise ValueError("invalid embeddings")
        return z

    @torch.inference_mode()
    def forward_batch(self, t, *, batch=128):
        if self.training or t.ndim != 2 or len(t) > batch or len(t) < 1:
            raise ValueError("expected a nonempty inference batch")
        size = len(t)
        if size < batch:
            t = torch.nn.functional.pad(t, (0, 0, 0, batch - size))
        return self(t)[:size]

    def save(self, path):
        # Plain tensors enable weights_only loading. The normalization and
        # column identities travel with the network weights.
        torch.save(
            {
                "version": 1,
                "words": torch.tensor(self.vocab.words),
                "anchors": torch.tensor(self.vocab.anchors),
                "recent": self.vocab.recent,
                "params": (self.direct.out_features, self.project.out_features, self.dropout.p),
                "weights": self.state_dict(),
            },
            Path(path),
        )

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] != 1:
            raise ValueError("unsupported vocabulary or encoder format")
        vocab = Vocabulary(state["words"].numpy(), state["anchors"].numpy(), state["recent"])
        net = cls(vocab, *state["params"])
        net.load_state_dict(state["weights"])
        if not torch.all(net.scale > 0) or not torch.isfinite(net.center).all():
            raise ValueError("invalid standardization")
        return net.to(device).eval()
