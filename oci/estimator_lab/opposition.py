"""Learn to distinguish contradictory evidence from unreported findings.

Pairs of recurring words have opposite meanings in a statistical sense if
they exclude one another consistently in context. For such a pair, lack
of either cue can be represented by its learned mean. This does not require
knowing which pole is clinically favorable or even what it measures.
"""

from dataclasses import dataclass

import numpy as np

from .phrases import PhraseBasis, Reader, local_terms, presence


@dataclass
class Opposition:
    basis: PhraseBasis
    paired: np.ndarray
    prior: np.ndarray

    def evidence(self, x):
        w = self.basis.weights

        # Normalize the two sides separately so that one repeated wording
        # does not dominate a conflicting wording just by prevalence.
        def counts(v):
            v = np.maximum(v, 0.0)
            return x @ (v / np.maximum(v.sum(0), 1.0e-8))

        p = counts(w)
        m = counts(-w)
        return np.divide(p, p + m, out=np.zeros_like(p), where=(p + m) > 1.0e-6), (p + m) > 1.0e-6

    @classmethod
    def learn(cls, keys, x, quality, multiple, *, width=24):
        base = PhraseBasis.learn(keys, x, quality, multiple, method="contrast", width=width)
        loc = {k: i for i, k in enumerate(keys)}
        t = x[:, np.asarray([loc[k] for k in base.keys], dtype=int)]
        model = cls(base, None, None)
        positive, seen = model.evidence(t)
        model.prior = positive.sum(0) / np.maximum(1, seen.sum(0))
        # Require support at each pole. Otherwise keep the original linear
        # feature so one-sided descriptions can still carry information.
        model.paired = (model.prior > 0.01) & (model.prior < 0.99)
        return model

    @classmethod
    def fit(cls, records, background, width=24):
        read = Reader()
        observed = [read(z) for z in records]
        return cls.learn(*local_terms(observed, background), width=width)

    def project(self, x, keys=None):
        if keys is not None:
            idx = {k: i for i, k in enumerate(keys)}
            x = x[:, np.asarray([idx[k] for k in self.basis.keys], dtype=int)]
        values, seen = self.evidence(x)
        ratio = np.where(seen, values - self.prior[None, :], 0.0)
        scale = np.sqrt(np.maximum(self.prior * (1 - self.prior), 0.01))
        return np.where(self.paired[None, :], ratio / scale, self.basis.project(x))

    def transform(self, records):
        read = Reader()
        occ = presence(self.basis.keys, [read(z)[0] for z in records])
        return self.project(occ)
