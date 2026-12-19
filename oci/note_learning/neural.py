"""Hierarchical self-supervision on token sequences and acquisition days.

The student network can only consume byte-pair token IDs, dates and
boundaries between patients, windows and notes. No treatment, clinician
label, supplied type, structured measurement or simulator parameter enters.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Settings:
    vocab: int
    dim: int = 128
    width: int = 128
    layers: int = 3
    heads: int = 4
    length: int = 128
    dropout: float = 0.06

    def __post_init__(self):
        if not (
            258 <= self.vocab <= 65535
            and self.heads >= 1
            and self.layers >= 1
            and self.dim >= 16
            and self.dim % self.heads == 0
            and self.width > 0
            and self.length >= 8
            and 0 <= self.dropout < 1
        ):
            raise ValueError("invalid neural text configuration")


class Transformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.dim
        self.d = d
        self.h = c.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(approximate="tanh"), nn.Linear(2 * d, d)
        )
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, attend):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .reshape(b, n, 3, self.h, d // self.h)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=attend)
        x = x + self.drop(self.proj(result.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(x))


class Reader(nn.Module):
    """Local token attention followed by learned temporal pooling.

    Attention over windows is separable across patients. This allows long
    histories to be evaluated in pieces without truncating earlier text.
    """

    def __init__(self, c):
        super().__init__()
        self.config = c
        d = c.dim
        self.words = nn.Embedding(c.vocab, d, padding_idx=0)
        nn.init.normal_(self.words.weight, std=0.08)
        self.pos = nn.Parameter(torch.empty(c.length, d).normal_(std=0.025))
        self.blocks = nn.ModuleList(Transformer(c) for _ in range(c.layers))
        self.token_norm = nn.LayerNorm(d)
        self.read = nn.Linear(d, 2 * d)
        self.clock = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, d))
        self.fuse = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(approximate="tanh"), nn.Linear(2 * d, d)
        )
        self.pool = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * c.width))
        self.project = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, 2 * c.width),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * c.width, c.width),
        )
        self.logtemp = nn.Parameter(torch.tensor(math.log(12.0)))

    def windows(self, ids, when, *, positions=None):
        """Return two vectors per text window, and optional token states.

        when has columns age in days, window number starting at zero and
        number of windows of the source note. Caller ensures at least one
        real token in each window and positive window counts.
        """
        if ids.ndim != 2 or ids.shape[1] != self.config.length or when.shape != (len(ids), 3):
            raise ValueError("invalid token windows")
        valid = ids.ne(0)
        keep = valid[:, None, None, :]
        x = self.words(ids) + self.pos
        for block in self.blocks:
            x = block(x, keep)
        x = self.token_norm(x)
        token = (
            None
            if positions is None
            else torch.gather(x, 1, positions[:, :, None].expand(-1, -1, self.config.dim))
        )
        key, value = self.read(x).chunk(2, dim=-1)
        key = key.masked_fill(~valid[:, :, None], -1.0e4)
        doc = (torch.softmax(key, dim=1) * value).sum(1)
        age, index, count = when.float().unbind(-1)
        clock = torch.stack([torch.log1p(age) / 6.0, index / count, torch.log(count) / 3.0], dim=1)
        doc = doc + self.clock(clock)
        doc = doc + self.fuse(doc)
        logit, value = self.pool(doc).float().chunk(2, -1)
        return logit, value, token

    @staticmethod
    def attend(logit, value, weight=None):
        if weight is not None:
            logit = logit + weight[..., None]
        return (logit.softmax(dim=-2) * value).sum(-2)

    def embed(self, z):
        return self.project(z)

    def forward(self, ids, when, *, positions=None):
        if ids.ndim != 3 or when.shape != (*ids.shape[:2], 3):
            raise ValueError("expected complete patient views")
        b, n, _ = ids.shape
        key, value, states = self.windows(
            ids.flatten(0, 1), when.flatten(0, 1), positions=positions
        )
        z = self.attend(key.reshape(b, n, -1), value.reshape(b, n, -1))
        return z, self.embed(z), states


class SelfSupervision(nn.Module):
    """Predict other observations of a patient. Both views receive gradients."""

    def __init__(self, config):
        super().__init__()
        self.reader = Reader(config)
        self.retrieval = nn.Sequential(
            nn.LayerNorm(config.width), nn.Linear(config.width, config.vocab, bias=False)
        )
        self.language = nn.Sequential(
            nn.Linear(config.dim + config.width, config.dim),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(config.dim),
            nn.Linear(config.dim, config.vocab),
        )
        self.norm = nn.LayerNorm(config.width)
        self.c = config

    def forward(self, views, time, *, mask_count=4, matching=1.0, terms=0.45, language=0.15):
        """Views are [2, patients, documents, length] with disjoint documents."""
        if (
            views.ndim != 4
            or views.shape[0] != 2
            or views.shape[1] < 2
            or time.shape != (*views.shape[:-1], 3)
        ):
            raise ValueError("need two patient views")
        device = views.device
        _, b, n, l = views.shape
        original = views.flatten(0, 2)
        if not 1 <= mask_count <= l:
            raise ValueError("invalid mask width")
        # One uniformly placed span per passage. Each token after the end
        # of a short passage is excluded from the language objective.
        valid = original.ne(0).sum(1)
        r = torch.rand(len(valid), device=device)
        first = (r * (valid - mask_count + 1).clamp(min=1)).long()
        pos = first[:, None] + torch.arange(mask_count, device=device)
        targets = original.gather(1, pos)
        source = original.scatter(1, pos, targets.ne(0).to(original.dtype))
        z, h, t = self.reader(source.reshape(2 * b, n, l), time.reshape(2 * b, n, 3), positions=pos)
        a, d = F.normalize(h.float(), dim=1).chunk(2, 0)
        logit = (a @ d.T).float() * self.reader.logtemp.clamp(0.0, 4.6).exp()
        label = torch.arange(b, device=device)
        match = 0.5 * (F.cross_entropy(logit, label) + F.cross_entropy(logit.T, label))
        acc = 0.5 * (
            (logit.argmax(0) == label).float().mean() + (logit.argmax(1) == label).float().mean()
        )
        # For each observed subword, predict *whose other view* contains it.
        # Use conditional distributions within a cohort instead of paying
        # the loss for decoding frequent expressions common to everyone.
        other = z.reshape(2, b, -1).flip(0).reshape(2 * b, -1)
        pred = self.retrieval(other).float().reshape(2, b, -1)
        incidence = torch.zeros_like(pred).scatter_(2, views.reshape(2, b, -1).long(), 1.0)
        incidence[:, :, :2] = 0.0
        count = incidence.sum(1, keepdim=True)
        w = incidence / count.clamp(min=1.0).sqrt()
        recovery = -(w * pred.log_softmax(1)).sum() / w.sum().clamp(min=1.0)
        # Condition masked tokens on text from the *other* set of notes.
        extra = self.norm(other)[:, None, None, :].expand(-1, n, mask_count, -1)
        inputs = torch.cat((t.reshape(2 * b, n, mask_count, -1), extra), dim=-1)
        lm = self.language(inputs.reshape(-1, inputs.shape[-1]))
        mlm = F.cross_entropy(lm.float(), targets.long().reshape(-1), ignore_index=0)
        loss = matching * match + terms * recovery + language * mlm
        return loss, torch.stack((loss, match, acc, recovery, mlm)).detach()
