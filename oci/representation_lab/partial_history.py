"""Project predictions from richer histories onto a reduced observation scheme.

All records for the calibration patients must predate treatment. We need both
views for them, no treatment or outcome. New patients supply the reduced
view only. Effect variation and midpoint variation are projected separately.
"""

from dataclasses import dataclass

import numpy as np

PENALTY = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, np.inf)
METHODS = ("observed", "shift", "affine", "projected")


@dataclass(frozen=True)
class Transform:
    mean: np.ndarray
    scale: np.ndarray
    indicators: np.ndarray

    @classmethod
    def fit(cls, x):
        valid = np.isfinite(x)
        p = valid.sum(0).clip(min=1)
        mean = np.where(valid, x, 0.0).sum(0) / p
        std = np.sqrt(np.square(np.where(valid, x - mean, 0.0)).sum(0) / p)
        scale = np.where(std >= 1.0e-8, std, np.inf)
        mask = (p < len(x)) & valid.any(0)
        return cls(mean, scale, mask)

    def apply(self, x):
        observed = np.isfinite(x)
        z = np.where(observed, x - self.mean, 0.0) / self.scale
        return np.column_stack(
            [z.clip(-6.0, 6.0), (~observed[:, self.indicators]).astype(float)]
        )


@dataclass(frozen=True)
class Surface:
    intercept: float
    base: float
    center: np.ndarray
    response_slope: float
    explained: np.ndarray
    coefficient: np.ndarray
    scale: float
    complexity: float

    def apply(self, z, score, *, affine=False):
        weight = score - self.base
        out = self.intercept + self.response_slope * weight
        if not affine:
            out = (
                out
                + (z - self.center - weight[:, None] * self.explained)
                @ self.coefficient
            )
        return out


def fit_surface(z, score, target, *, grid=PENALTY):
    """Unpenalized affine calibration, then ridge on orthogonal residuals.

    Generalized cross-validation predicts the richer-record forecast. The fit
    never receives clinical outcomes or the predictions for future patients.
    """
    n = len(z)
    if n < 5 or score.shape != (n,) or target.shape != (n,) or z.ndim != 2:
        raise ValueError("need aligned pairs for calibration")
    center = z.mean(0)
    h = z - center
    base = score.mean()
    intercept = target.mean()
    s = score - base
    r = target - intercept
    gram = s @ s
    varying = gram > max(1.0e-16, 1.0e-9 * (r @ r))
    slope = float((s @ r) / gram) if varying else 0.0
    adjustment = (s @ h) / gram if varying else np.zeros(h.shape[1])
    x = h - s[:, None] * adjustment
    residual = r - s * slope
    values, vectors = np.linalg.eigh(x.T @ x / n)
    values = values.clip(min=0.0)
    cross = (vectors.T @ (x.T @ residual)) / n
    losses = []
    for scale in grid:
        if not 0.0 < scale <= np.inf:
            raise ValueError("expected positive ridge constants")
        factor = cross / (values + scale)
        df = 1.0 + int(varying) + float(np.sum(values / (values + scale)))
        err = (residual @ residual) / n - float(
            2 * factor @ cross - (values * factor) @ factor
        )
        losses.append((max(0.0, err) / max(1.0 - df / n, 1.0e-8) ** 2, -scale, df))
    _, minus, df = min(losses)
    ridge = -minus
    beta = vectors @ (cross / (values + ridge))
    return Surface(intercept, base, center, slope, adjustment, beta, ridge, df)


def split(values):
    mu0, mu1 = values.T
    return (mu0 + mu1) * 0.5, mu1 - mu0


def join(mid, effect):
    return mid[:, None] + effect[:, None] * np.array([-0.5, 0.5])


@dataclass(frozen=True)
class Bridge:
    transform: Transform
    level: Surface
    effect: Surface
    shift: np.ndarray

    @classmethod
    def fit(cls, reduced, teacher, partial):
        n = len(reduced)
        if (
            reduced.ndim != 2
            or not reduced.shape[1]
            or teacher.shape != (n, 2)
            or partial.shape != (n, 2)
            or np.isinf(reduced).any()
            or not np.isfinite(teacher).all()
            or not np.isfinite(partial).all()
        ):
            raise ValueError("paired records and two forecast pairs are required")
        transform = Transform.fit(reduced)
        x = transform.apply(reduced)
        mu, d = split(partial)
        m0, d0 = split(teacher)
        return cls(
            transform,
            fit_surface(x, mu, m0),
            fit_surface(x, d, d0),
            (teacher - partial).mean(0),
        )

    def apply(self, x, observed, *, upper=None):
        if (
            x.ndim != 2
            or x.shape[1] != len(self.transform.mean)
            or observed.shape != (len(x), 2)
            or np.isinf(x).any()
            or not np.isfinite(observed).all()
        ):
            raise ValueError("unaligned observations")
        z = self.transform.apply(x)
        base, contrast = split(observed)
        results = {"observed": observed.copy(), "shift": observed + self.shift}
        for m in ("affine", "projected"):
            mid = self.level.apply(z, base, affine=m == "affine")
            effect = self.effect.apply(z, contrast, affine=m == "affine")
            results[m] = join(mid, effect)
        if any(not np.isfinite(a).all() for a in results.values()):
            raise ArithmeticError("non-finite forecast")
        if upper is not None:
            if not 0 < upper < np.inf:
                raise ValueError("expected finite positive horizon")
            return {k: a.clip(0.0, upper) for k, a in results.items()}
        return results
