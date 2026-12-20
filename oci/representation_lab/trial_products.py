"""Estimate heterogeneous benefit in a fair randomized binary trial.

This experiment exploits the *known* 1:1 randomization. No observational
adjustment is implied. The input contains anonymous baseline measurements
and the observed trial only. Products up to order three are all evaluated.
"""

from dataclasses import dataclass
from math import comb, log

import numpy as np
import torch
from sklearn.model_selection import KFold

WIDTHS = (0.015, 0.04, 0.10, 0.25)


def validate(x):
    x = np.asarray(x)
    if (
        x.ndim != 2
        or not x.shape[0]
        or not x.shape[1]
        or x.shape[1] > 512
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) > 100.0
    ):
        raise ValueError("expected finite measurements on a comparable scale")
    return np.ascontiguousarray(x)


@dataclass(frozen=True)
class Prediction:
    shift: float
    coefficients: torch.Tensor
    mass: torch.Tensor


class Dictionary:
    """Implicit columns x_j, x_j*x_k, x_j*x_k*x_l with j<k<l.

    Materialize one block of pair products at a time. Storage grows as
    O(p^3 + n*p + n*chunk). No n by choose(p,3) table is required.
    """

    @torch.no_grad()
    def __init__(self, x, *, device="cpu", dtype=torch.float64, chunk=256):
        if chunk <= 0 or dtype not in (torch.float32, torch.float64):
            raise ValueError("expected a positive block size and float32 or float64")
        self.x = torch.tensor(validate(x), dtype=dtype, device=device)
        self.options = {"device": device, "dtype": dtype}
        self.chunk = chunk
        self.n, self.p = self.x.shape
        self.counts = tuple(comb(self.p, k) for k in range(1, 4))
        self.j, self.k = torch.triu_indices(self.p, self.p, offset=1, device=device)
        # Only the final 1/3 of these pair-column combinations are distinct.
        # Form offsets solely from width. No column sees any score here.
        l = torch.arange(self.p, device=device)
        self.pick = torch.nonzero((l > self.k[:, None]).flatten(), as_tuple=True)[0]
        if len(self.pick) != self.counts[2]:
            raise ArithmeticError("triple geometry changed")
        prior = []
        degree = sum(n > 0 for n in self.counts)
        for n in self.counts:
            if n:
                prior.append(torch.full((n,), -log(2 * degree * n), **self.options))
        self.logprior = torch.cat(prior)
        one = self.x.new_ones(self.n)
        self.mean = self.project(one) / self.n
        second = self.project(one, squared=True)
        # Remove cancellation at constant columns with finite precision.
        energy = second - self.n * self.mean.square()
        roundoff = 20 * torch.finfo(dtype).eps * second
        self.energy = torch.where(energy > roundoff, energy, 0.0)

    def blocks(self, x):
        for i in range(0, len(self.j), self.chunk):
            s = slice(i, i + self.chunk)
            yield s, x.index_select(1, self.j[s]) * x.index_select(1, self.k[s])

    @torch.no_grad()
    def project(self, response, *, squared=False):
        """Transpose of the full design applied to a context vector."""
        x = self.x.square() if squared else self.x
        weighted = x * response[:, None]
        pair = (x.T @ weighted)[self.j, self.k]
        flat = x.new_empty((len(self.j), self.p))
        for s, products in self.blocks(x):
            flat[s] = products.T @ weighted
        return torch.cat((weighted.sum(0), pair, flat.flatten()[self.pick]))

    @torch.no_grad()
    def evaluate(self, values, coefficient):
        """Apply an arbitrary set of coefficients to new rows."""
        x = torch.tensor(validate(values), **self.options)
        p = self.p
        if x.shape[1] != p or coefficient.shape != (sum(self.counts),):
            raise ValueError("different product dictionary")
        a, b, c = coefficient.split(self.counts)
        matrix = x.new_zeros((p, p))
        matrix[self.j, self.k] = b
        value = x @ a + (x * (x @ matrix)).sum(1)
        triple = x.new_zeros((len(self.j), p))
        triple.flatten()[self.pick] = c
        for s, products in self.blocks(x):
            value += (products * (x @ triple[s].T)).sum(1)
        return value

    @torch.no_grad()
    def regress(self, signal, *, variance=None):
        """Average over an unknown coefficient, its sign, scale, order and location.

        This uses a Gaussian working likelihood for a randomized score. It
        is a posterior under this approximation, not a binary likelihood.
        """
        if np.asarray(signal).shape != (self.n,) or not np.isfinite(signal).all():
            raise ValueError("one finite factual signal per context patient required")
        if variance is None:
            variance = max(0.01, float(np.var(signal)))
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("invalid residual scale")
        r = torch.tensor(signal, **self.options)
        level = r.mean()
        score = self.project(r - level)
        score = torch.where(self.energy > 0, score, 0.0)
        # Marginalize the four prior standard deviations without a large
        # coefficient by variance tensor. Scale components are equally likely.
        log_mass = None
        beta = None
        for width in WIDTHS:
            scale = width**2
            total = variance + scale * self.energy
            current = score * (scale / total)
            evidence = 0.5 * (
                score * current / variance
                - torch.log1p(self.energy * (scale / variance))
            )
            if log_mass is None:
                log_mass, beta = evidence, current
            else:
                rate = torch.sigmoid(evidence - log_mass)
                beta = beta + rate * (current - beta)
                log_mass = torch.logaddexp(log_mass, evidence)
        log_mass = log_mass + self.logprior - log(len(WIDTHS))
        null = self.x.new_tensor([-log(2.0)])
        probs = torch.softmax(torch.cat((null, log_mass)), dim=0)
        mass = torch.stack([probs[0], *[w.sum() for w in probs[1:].split(self.counts)]])
        coefficient = probs[1:] * beta
        return Prediction(float(level - self.mean @ coefficient), coefficient, mass)

    def predict(self, fit, query):
        values = self.evaluate(query, fit.coefficients)
        return values.cpu().numpy().astype(float) + fit.shift


class Marginal:
    """Pooled ridge with a penalty chosen by generalized cross-validation."""

    def __init__(self, x):
        x = validate(x).astype(float, copy=False)
        self.center = x.mean(0)
        self.z = x - self.center
        values, U = np.linalg.eigh(self.z.T @ self.z)
        self.values = values.clip(min=0.0)
        self.axes = U
        self.ridge = len(x) * np.logspace(-4.0, 3.0, 18)
        self.denom = self.values[:, None] + self.ridge
        self.df = (self.values[:, None] / self.denom).sum(0) + 1.0

    def estimate(self, y, query):
        if (
            len(y) != len(self.z)
            or not np.isin(y, [0, 1]).all()
            or query.ndim != 2
            or query.shape[1] != len(self.center)
        ):
            raise ValueError("incompatible binary study")
        z = y - y.mean()
        score = (z @ self.z) @ self.axes
        delta = (self.values[:, None] + 2 * self.ridge) / self.denom**2
        residual = np.maximum(0.0, z @ z - score**2 @ delta)
        cost = residual / np.maximum(1.0, len(z) - self.df) ** 2
        coef = self.axes @ (score / self.denom[:, cost.argmin()])
        return (y.mean() + (query - self.center) @ coef).clip(0.0, 1.0)


class Pool:
    """Cache only trial covariate transformations and random folds."""

    def __init__(self, x):
        self.x = validate(x).astype(float, copy=False)
        if len(x) < 30:
            raise ValueError("insufficient trial rows")
        self.parts = [
            (tr, va, Marginal(self.x[tr]))
            for tr, va in KFold(3, shuffle=True, random_state=291668).split(self.x)
        ]
        self.level = Marginal(self.x)

    def predict(self, y, query):
        y = np.asarray(y, float)
        if y.shape != (len(self.x),):
            raise ValueError("different trial population")
        result = np.empty(len(y))
        for train, held, model in self.parts:
            result[held] = model.estimate(y[train], self.x[held])
        return result, self.level.estimate(y, validate(query))


def scores(a, y, m):
    """Two scores whose conditional means equal benefit under 1:1 randomization."""
    a, y, m = (np.asarray(v, float) for v in (a, y, m))
    if (
        a.ndim != 1
        or a.shape != y.shape
        or a.shape != m.shape
        or not np.isin(a, [0, 1]).all()
        or not np.isin(y, [0, 1]).all()
        or not ((m >= 0) & (m <= 1)).all()
    ):
        raise ValueError("invalid observations")
    sign = 2 * a - 1
    return sign * (2 * y - 1), 2 * sign * (y - m)


def arms(m, difference):
    """Preserve the fitted difference when feasible, with bounded arm risks."""
    if (
        m.shape != difference.shape
        or m.ndim != 1
        or not np.isfinite(difference).all()
        or not ((m >= 0) & (m <= 1)).all()
    ):
        raise ValueError("invalid forecasts")
    t = difference.clip(-1.0, 1.0)
    limit = 0.5 * abs(t)
    mid = m.clip(limit, 1.0 - limit)
    return np.column_stack([mid - t / 2, mid + t / 2]).clip(0.0, 1.0)
