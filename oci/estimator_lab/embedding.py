"""Optional dimension choice for wide, low-rank embeddings.

Use context vectors only. No assignment, study outcomes or query features
are used to select the rank. The reference calculation assumes independent,
complete, spherical Gaussian noise. It says nothing about the clinical
relevance of any discarded direction.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import f


def _axes(x):
    n, p = x.shape
    if n >= p:
        values, axes = np.linalg.eigh((x.T @ x) / (n - 1))
        return axes[:, ::-1], values[::-1].clip(0.0)
    # Thin decomposition for p>n. Keep the right singular vectors only.
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    return vt.T, s * s / (n - 1)


def stable_rank(x, *, alpha=0.05, seed=831715):
    """Compare out-of-sample directional variances with a reference tail."""
    n, p = x.shape
    if not 0.0 < alpha < 1.0 or n < 20 or p < 3 or not np.isfinite(x).all():
        raise ValueError("need at least 20 complete vectors of width >= 3")
    a, b = np.array_split(np.random.default_rng(seed).permutation(n), 2)
    z = x[a] - x[a].mean(0)
    axes, _ = _axes(z)
    k = min(32, axes.shape[1] // 3)
    projected = x[b] @ axes
    v = projected.var(0, ddof=1)
    noise = float(v[-k:].mean())
    critical = float(f.isf(alpha / (len(v) - k), len(b) - 1, k * (len(b) - 1)))
    threshold = max(critical * noise, v.max() * 1.0e-7)
    # Pool and refit by leading variance after estimating how many
    # distinguishable components are supported, not their actual loadings.
    return int((v[:-k] > threshold).sum()), noise, critical


@dataclass(frozen=True)
class Reduction:
    center: np.ndarray
    directions: np.ndarray
    retained: float
    selected: int
    noise: float | None
    critical: float | None

    @classmethod
    def fit(cls, values, rank):
        x = np.asarray(values, dtype=float)
        if x.ndim != 2 or min(x.shape) < 1 or np.isinf(x).any():
            raise ValueError("need dense context observations")
        mask = np.isfinite(x).all(1)
        if not (mask | np.isnan(x).all(1)).all():
            raise ValueError(
                "supply complete vectors or whole-vector missingness for rank selection"
            )
        x = x[mask]
        if len(x) < 3:
            raise ValueError("need at least three complete vectors")
        critical = noise = None
        if rank == "auto":
            keep, noise, critical = stable_rank(x)
            if keep == 0:
                raise ValueError(
                    "no directions separate from the reference variance; use a chosen rank or retain the original embedding"
                )
        elif (
            isinstance(rank, (int, np.integer))
            and not isinstance(rank, bool)
            and 1 <= int(rank) <= x.shape[1]
        ):
            keep = int(rank)
        else:
            raise ValueError(
                "embedding rank must be auto or a positive number within the supplied width"
            )
        mu = x.mean(0)
        axes, values = _axes(x - mu)
        if not np.isfinite(values).all() or values[0] <= 0:
            raise ValueError("constant or invalid embedding")
        width = min(keep, int((values > 1.0e-7 * values[0]).sum()))
        return cls(
            mu,
            axes[:, :width].copy(),
            float(values[:width].sum() / values.sum()),
            keep,
            noise,
            critical,
        )

    def transform(self, x):
        m = np.asarray(x, dtype=float)
        if m.ndim != 2 or m.shape[1] != len(self.center) or np.isinf(m).any():
            raise ValueError("different vector width or nonfinite values")
        missing = np.isnan(m).all(1)
        if not (missing | np.isfinite(m).all(1)).all():
            raise ValueError("whole-vector missingness required")
        y = (m - self.center) @ self.directions
        y[missing] = np.nan
        return y


def reduce_embedding(x, query, width, rank):
    if not 0 < width <= x.shape[1] or query.shape[1] != x.shape[1]:
        raise ValueError("specify the trailing dense embedding before reducing it")
    chosen = Reduction.fit(x[:, -width:], rank)

    def project(v):
        return np.column_stack([v[:, :-width], chosen.transform(v[:, -width:])])

    columns = chosen.directions.shape[1]
    details = {
        "original": int(width),
        "selected": chosen.selected,
        "retained": columns,
        "variance_fraction": chosen.retained,
        "reference_variance": chosen.noise,
        "variance_ratio_threshold": chosen.critical,
    }
    return project(x), project(query), columns, details
