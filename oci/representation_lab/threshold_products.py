"""Factual treatment scores and an implicit search over thresholds and products.

Each baseline measurement supplies signed expectations for several alternative
cuts. At most one cut per measurement enters any one product. No marginal
screen is applied. This module never receives the outcome-generating program.
"""

from dataclasses import dataclass
from math import comb, log

import numpy as np
import torch

from .trial_products import WIDTHS


@dataclass(frozen=True)
class Layout:
    """Block of pairs with an optional third measurement strictly to the left."""

    start: int
    end: int
    width: int
    flat: slice


@dataclass(frozen=True)
class Response:
    intercept: torch.Tensor
    coefficients: torch.Tensor
    probabilities: torch.Tensor


def layout(p, choices, batch):
    """Pair indices (b,c), with slot (a,b,c) whenever a's group precedes b's."""
    if p < 1 or choices < 1 or batch < 1:
        raise ValueError("bad geometry")
    width = p * choices
    b, c = np.triu_indices(width, 1)
    ok = b // choices < c // choices
    b, c = b[ok], c[ok]
    pieces = []
    start = width + len(b)
    first = next((j for j, v in enumerate(b) if v >= choices), len(b))
    for lo in range(first, len(b), batch):
        hi = min(len(b), lo + batch)
        d = int(b[hi - 1] // choices) * choices
        stop = start + (hi - lo) * d
        pieces.append(Layout(lo, hi, d, slice(start, stop)))
        start = stop
    return b, c, pieces, start


class Terms:
    """Represent all signed product features up to order three using bounded blocks."""

    @torch.no_grad()
    def __init__(
        self,
        x,
        *,
        prior=(0.25, 0.5, 0.25),
        device="cpu",
        dtype=torch.float64,
        batch=1024,
        pack=2**20,
    ):
        prior = np.asarray(prior, dtype=float)
        if (
            dtype not in (torch.float64, torch.float32)
            or prior.ndim != 1
            or not np.all(prior > 0)
            or not np.isclose(prior.sum(), 1.0, atol=1e-12, rtol=0)
            or pack < 1
        ):
            raise ValueError("invalid numeric settings")
        self.options = {"device": device, "dtype": dtype}
        self.pack = pack
        self.cuts = len(prior)
        self.shape = np.shape(x)[1:]
        self.x = self.measurements(x)
        self.n, self.width = self.x.shape
        self.p = self.shape[0]
        if self.n < 2 or self.width > 768:
            raise ValueError("unsupported size")
        b, c, self.blocks, self.length = layout(self.p, self.cuts, batch)
        self.b = torch.as_tensor(b, device=device)
        self.c = torch.as_tensor(c, device=device)
        self.counts = tuple(comb(self.p, i) * self.cuts**i for i in (1, 2, 3))
        self.offset = self.width + len(b)
        self.divisions = (self.width, len(b), self.length - self.offset)
        self.log_prior = self.make_prior(prior)
        v = self.x.new_ones(self.n)
        self.mean = self.project(v) / self.n
        self.energy = self.project(v, square=True)
        for m, e in zip(
            self.mean.split(self.pack), self.energy.split(self.pack), strict=True
        ):
            raw = e - self.n * m.square()
            e.copy_(torch.where(raw > 20 * torch.finfo(dtype).eps * e, raw, 0.0))

    def measurements(self, values):
        x = np.asarray(values)
        if (
            x.ndim != 3
            or not len(x)
            or x.shape[1:] != self.shape
            or x.shape[-1] != self.cuts
            or not np.isfinite(x).all()
            or not np.all(np.abs(x) <= 1.00001)
        ):
            raise ValueError("bad signed expectations")
        return torch.tensor(x.reshape(len(x), -1), **self.options)

    def make_prior(self, prior):
        weight = torch.tensor(np.log(prior), **self.options).repeat(self.p)
        log_prior = self.x.new_empty(self.length)
        order = min(3, self.p)

        def uniform(k):
            return -log(2 * order * comb(self.p, k))

        log_prior[: self.width] = weight + uniform(1)
        pair = weight[self.b] + weight[self.c]
        if self.p >= 2:
            log_prior[self.width : self.offset] = pair + uniform(2)
        col = torch.arange(self.width, device=self.x.device)
        for t in self.blocks:
            size = t.width
            z = slice(t.start, t.end)
            band = pair[z, None] + weight[None, :size] + uniform(3)
            band.masked_fill_(
                col[None, :size] // self.cuts >= self.b[z, None] // self.cuts,
                -torch.inf,
            )
            log_prior[t.flat] = band.flatten()
        return log_prior

    def pair(self, x, t):
        rows = slice(t.start, t.end)
        return x.index_select(1, self.b[rows]) * x.index_select(1, self.c[rows])

    @torch.no_grad()
    def project(self, r, *, square=False):
        """Transpose of the implicit product matrix, including unused zero-prior slots."""
        x = self.x.square() if square else self.x
        weighted = x * r[:, None]
        v = x.new_empty(self.length)
        v[: self.width] = weighted.sum(0)
        v[self.width : self.offset] = (x.T @ weighted)[self.b, self.c]
        for t in self.blocks:
            v[t.flat] = (self.pair(x, t).T @ weighted[:, : t.width]).flatten()
        return v

    @torch.no_grad()
    def posterior(self, signal):
        y = np.asarray(signal, dtype=float)
        if y.shape != (self.n,) or not np.isfinite(y).all():
            raise ValueError("one score per treatment observation required")
        v = max(float(y.var()), 0.01)
        obs = torch.tensor(y, **self.options)
        center = obs.mean()
        score = self.project(obs - center)
        beta = torch.empty_like(score)
        for s, g, base, coef in zip(
            score.split(self.pack),
            self.energy.split(self.pack),
            self.log_prior.split(self.pack),
            beta.split(self.pack),
            strict=True,
        ):
            s.masked_fill_(g == 0, 0.0)
            mass = None
            for w in WIDTHS:
                scale = w * w
                mean = s * (scale / (v + g * scale))
                ev = 0.5 * (s * mean / v - torch.log1p(g * (scale / v)))
                if mass is None:
                    mass = ev
                    coef.copy_(mean)
                else:
                    coef.lerp_(mean, torch.sigmoid(ev - mass))
                    mass = torch.logaddexp(mass, ev)
            s.copy_(mass + base - log(len(WIDTHS)))
        # Add a separate atom of probability one half for an intercept only.
        # Normalize in place, so no additional full dictionary is needed.
        null = score.new_tensor(-log(2))
        top = torch.maximum(score.max(), null)
        score.sub_(top).exp_()
        zero = (null - top).exp()
        total = score.sum() + zero
        probs = (
            torch.stack([zero, *[x.sum() for x in score.split(self.divisions)]]) / total
        )
        beta.mul_(score.div_(total))
        return Response(center - self.mean @ beta, beta, probs)

    @torch.no_grad()
    def predict(self, fit, query):
        x = self.measurements(query)
        if fit.coefficients.shape != (self.length,):
            raise ValueError("wrong coefficient count")
        b = fit.coefficients
        mat = x.new_zeros((self.width, self.width))
        mat[self.b, self.c] = b[self.width : self.offset]
        val = fit.intercept + x @ b[: self.width] + (x * (x @ mat)).sum(1)
        for t in self.blocks:
            coef = b[t.flat].view(-1, t.width)
            val.add_((self.pair(x, t) * (x[:, : t.width] @ coef.T)).sum(1))
        return val.cpu().numpy()
