"""Encourage grouping of words unusually frequent in the current study.

The reference is learned only from separate pretreatment records.
No patient response data are used to stabilize the covariance.
"""

from dataclasses import dataclass

import numpy as np

from .incidence import Incidence, _array, association, refine, sparse_axes
from .phrases import Reader, local_terms, presence


def weighted_axes(x, p, background, power, cutoff, seed, limit):
    # Compare each term with how common it was among other patients.
    q = np.asarray(background, dtype=float)
    if q.shape != p.shape or (q <= 0.0).any() or (q >= 1.0).any() or not np.isfinite(q).all():
        raise ValueError("invalid background rates")
    excess = np.maximum(np.log(np.maximum(p, 1.0e-14) / q), 0.0)
    sd = np.sqrt(p * (1.0 - p)).clip(0.05)
    weights = (excess / np.maximum(1.0e-12, np.max(excess))) ** power

    def covariance(rows):
        r = association(rows, p, sd, cutoff)
        return weights[:, None] * r * weights[None, :]

    r = covariance(x)
    noise = max(
        1.0e-8,
        float(np.linalg.eigvalsh(covariance(np.random.default_rng(seed).permuted(x, axis=0)))[-1]),
    )
    value, v = np.linalg.eigh(r)
    rank = min(limit, int((value > 1.1 * noise).sum()))
    axes = sparse_axes(v[:, ::-1][:, :rank])
    return axes * weights[:, None] / sd[:, None], noise


def fit(x, background, *, power=2.0, limit=32, cutoff=1.2, seed=7719):
    x = _array(x)
    if len(x) < 16 or not x.shape[1] or not 0.0 <= power <= 6.0 or not 1 <= limit <= 128:
        raise ValueError("invalid inputs")
    p = x.mean(0)
    axes, noise = weighted_axes(x, p, background, power, cutoff, seed, limit)
    scale = ((x - p) @ axes).std(0).clip(1.0e-7)
    coeff, bias = refine(x, axes, scale, p)
    return Incidence(p, coeff, np.ones_like(scale), np.full_like(scale, 0.5), noise, bias)


@dataclass
class Enriched:
    keys: np.ndarray
    coordinates: Incidence

    @classmethod
    def learn(cls, keys, x, ref, **options):
        if not len(keys):
            return None
        bg = (ref.count[keys] + 1.0) / (ref.size + 2.0)
        return cls(keys, fit(x, bg, **options))

    @classmethod
    def fit(cls, records, ref, *, width=1536, **options):
        scan = Reader()
        keys, x, _, _ = local_terms([scan(r) for r in records], ref, limit=width)
        return cls.learn(keys, x, ref, **options)

    def transform(self, records):
        if not len(records):
            return np.empty((0, len(self.coordinates.scales)))
        use = Reader()
        x = presence(self.keys, [use(r)[0] for r in records])
        return self.coordinates.transform(x)
