"""The complete, factual-only interface between an experiment and an estimator."""

from dataclasses import dataclass

import numpy as np

ENDPOINTS = ("binary", "continuous", "rmst")


def _immutable(a, ndim, size=None, missing=False):
    x = np.array(a, copy=True, dtype=np.float64, order="C")
    if x.ndim != ndim or not len(x) or (size is not None and len(x) != size):
        raise ValueError("wrong number of rows or dimensions")
    if np.isinf(x).any() or (not missing and np.isnan(x).any()):
        raise ValueError("invalid input values")
    x.setflags(write=False)
    return x


@dataclass(frozen=True, slots=True)
class Study:
    """One study and new patients. A trailing block of columns may be a dense embedding.

    Times are in the supplied horizon's units. Treat observations beyond that
    horizon as administratively censored. Only missing covariates can be NaN.
    """

    x: np.ndarray
    a: np.ndarray
    y: np.ndarray
    query: np.ndarray
    outcome: str
    event: np.ndarray | None = None
    horizon: float | None = None
    embedded: int = 0

    def __post_init__(self):
        if self.outcome not in ENDPOINTS:
            raise ValueError("unknown endpoint")
        x = _immutable(self.x, 2, missing=True)
        query = _immutable(self.query, 2, missing=True)
        n, p = x.shape
        if (
            not p
            or query.shape[1] != p
            or not isinstance(self.embedded, (int, np.integer))
            or not 0 <= self.embedded <= p
        ):
            raise ValueError("invalid structured/embedded columns")
        a = _immutable(self.a, 1, n)
        y = _immutable(self.y, 1, n)
        if set(a) != {0.0, 1.0} or min(a.sum(), n - a.sum()) < 3:
            raise ValueError("need two treatment groups with >= 3 patients in each")
        if self.outcome == "binary" and not np.isin(y, [0, 1]).all():
            raise ValueError("outcome must be binary")
        if self.outcome == "rmst":
            h = self.horizon
            if h is None or not np.isfinite(h) or h <= 0 or min(y) < 0:
                raise ValueError("invalid survival horizon or times")
            ev = _immutable(self.event, 1, n)
            if not np.isin(ev, [0, 1]).all():
                raise ValueError("event indicator must be binary")
            object.__setattr__(self, "event", _immutable(ev * (y <= h), 1))
            y = _immutable(np.minimum(y, h), 1)
        elif self.horizon is not None or self.event is not None:
            raise ValueError("only survival studies have follow-up fields")
        for key, value in {"x": x, "query": query, "a": a, "y": y}.items():
            object.__setattr__(self, key, value)

    @property
    def n(self):
        return len(self.a)

    @property
    def unit(self):
        """Convert a predicted fraction of follow-up into native time units."""
        return float(self.horizon) if self.outcome == "rmst" else 1.0

    def split(self, train, held):
        """Cross-fit within context. Held-out outcomes never enter the returned object."""
        if np.intersect1d(train, held).size:
            raise ValueError("overlapping rows")
        return Study(
            self.x[train],
            self.a[train],
            self.y[train],
            self.x[held],
            self.outcome,
            None if self.event is None else self.event[train],
            self.horizon,
            self.embedded,
        )
