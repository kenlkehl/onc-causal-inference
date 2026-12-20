"""Check an interaction learned from treatment choices on different patients.

The conditional randomization reference applies to a uniform treatment draw
within the confirmation group, given its treated count. A rejection says
nothing about whether the selected direction is also prognostic. This
module estimates no causal effects without an external arm estimator.
"""

from dataclasses import dataclass

import numpy as np

from . import residual_block, selection_product

LIMIT = selection_product.DEFAULT_LIMIT
METHODS = (
    "reference",
    "ungated",
    "shift",
    "prognosis",
    "repeat",
    "intersect",
    "repeat_prognosis",
)


def standardized(rows, n):
    """Column scales and availability indicators estimated on context alone."""
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or np.isinf(x).any() or n >= len(x) or n < 32:
        raise ValueError("need context, prediction and finite or missing measurements")
    seen = np.isfinite(x)
    count = seen[:n].sum(0)
    center = np.nansum(x[:n], axis=0) / np.maximum(1, count)
    missing = (count > 0) & (count < n)
    combined = np.column_stack([np.where(seen, x, center), seen[:, missing]])
    return selection_product.columns(combined, n)


def assignment_test(score, assignment, *, seed, repetitions=511):
    """Plus-one, upper-tail Monte Carlo comparison conditional on sample sizes."""
    s = np.asarray(score, dtype=float)
    a = np.asarray(assignment, dtype=float)
    if (
        s.ndim != 1
        or a.shape != s.shape
        or len(s) < 4
        or not np.isfinite(s).all()
        or not np.isin(a, [0.0, 1.0]).all()
        or repetitions < 1
    ):
        raise ValueError("invalid test vector or treatment")
    s = s - s.mean()
    norm = np.linalg.norm(s)
    if norm < 1.0e-9 or a.min() == a.max():
        return 1.0
    s = s / norm
    obs = s @ a
    # Conservative tolerance for ties in sparse or rounded features.
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, repetitions, 64):
        sims = rng.permuted(
            np.broadcast_to(a, (min(64, repetitions - start), len(a))), axis=1
        )
        count += int(np.sum(sims @ s >= obs - 1.0e-11))
    return (1.0 + count) / (1.0 + repetitions)


@dataclass(frozen=True)
class Space:
    """Two fitted coordinate sets. Every column transformation is outcome-free."""

    leading: np.ndarray
    weak: np.ndarray
    n: int

    @classmethod
    def fit(cls, rows, n, *, width=24):
        values = standardized(rows, n)
        s, v = np.linalg.eigh(values[:n].T @ values[:n] / n)
        if (
            width < 1
            or len(s) <= width
            or np.sum(s > max(1.0e-7, s[-1] * 1.0e-7)) <= width
        ):
            raise ValueError("too few distinct directions")
        h = values @ v[:, -width:]
        z = residual_block.Remainder.fit(h[:n], values[:n]).apply(h, values)
        return cls(h, z, n)

    def partial(self, learn, hold):
        """Prepare both maps without treatment, with outcomes kept separate."""
        ix = np.r_[learn, hold]
        if len(ix) != self.n or not np.array_equal(np.sort(ix), np.arange(self.n)):
            raise ValueError("not a partition of context")
        high = self.leading[ix]
        other = self.weak[ix]
        m = len(learn)
        low = residual_block.Remainder.fit(high[:m], other[:m]).apply(high, other)
        # A held covariate can be constant in one fold. Span drops dependencies.
        columns = np.column_stack([np.ones(len(hold)), high[m:], other[m:]])
        q = selection_product.span(columns, len(hold))
        return Half(learn, hold, high, low, q)


@dataclass(frozen=True)
class Half:
    learn: np.ndarray
    hold: np.ndarray
    h: np.ndarray
    z: np.ndarray
    main: np.ndarray

    def score(self, assignment):
        # Neither the chosen product nor these fitted regression coefficients
        # can use assignment on the holdout patients.
        fitted = selection_product.Projection.fit(
            self.h, self.z, assignment[self.learn]
        )
        score = fitted.product[len(self.learn) :] @ fitted.coordinate
        return score - self.main @ (self.main.T @ score)

    def test(self, assignment, seed):
        return assignment_test(self.score(assignment), assignment[self.hold], seed=seed)


@dataclass(frozen=True)
class Consistency:
    x: np.ndarray
    space: Space
    halves: tuple[Half, Half]

    @classmethod
    def fit(cls, x, query, *, width=24):
        n = len(x)
        combined = np.vstack([x, query])
        space = Space.fit(combined, n, width=width)
        a, b = np.array_split(np.random.default_rng(832757).permutation(n), 2)
        return cls(combined, space, (space.partial(a, b), space.partial(b, a)))

    def search(self, assignment):
        if len(assignment) != self.space.n:
            raise ValueError("different context")
        first, second = (
            part.test(assignment, [521784, j]) for j, part in enumerate(self.halves)
        )
        one = selection_product.Projection.fit(
            self.space.leading, self.space.weak, assignment
        )
        return Fit(self, one, first, second)


@dataclass(frozen=True)
class Fit:
    prepared: Consistency
    projection: selection_product.Projection
    first: float
    second: float

    def alternatives(self, study, forecast):
        n = study.n
        if (
            n != self.prepared.space.n
            or not np.array_equal(self.prepared.x[:n], study.x, equal_nan=True)
            or not np.array_equal(self.prepared.x[n:], study.query, equal_nan=True)
        ):
            raise ValueError("different patients from the fitted search")
        out, info = selection_product.alternatives(
            study, forecast, self.projection, limit=1.0
        )
        base = out["joint"]
        np.testing.assert_allclose(base, forecast, rtol=1.0e-12, atol=1.0e-12)
        active = info["criterion"] <= LIMIT
        p = min(1.0, 2.0 * min(self.first, self.second))
        checked = p <= LIMIT
        results = {
            "reference": base,
            "ungated": out["ungated"],
            "shift": out["shift"] if active else base,
            "prognosis": out["prognosis"] if active else base,
            "repeat": out["shift"] if checked else base,
            "intersect": out["shift"] if checked and active else base,
            "repeat_prognosis": out["prognosis"] if checked else base,
        }
        applied = info.pop("shift_after")
        info.update(
            selected=int(active),
            first=self.first,
            second=self.second,
            checked=int(checked),
            test=p,
            intersection=int(checked and active),
            regular=applied,
        )
        return results, info
