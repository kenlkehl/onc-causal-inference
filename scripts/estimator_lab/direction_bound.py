"""Finite-sample information limits for a trait with an unknown direction.

No model checkpoints or clinical files are used. The lower comparison is
an analytic risk calculation for a fixed, optimally scaled linear rule.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, roots_hermitenorm


@dataclass(frozen=True)
class Law:
    ot: str
    spread: float
    retained: float
    incidence: float
    observed: float
    intercept: float
    coefficient: float
    available: float
    linear: float
    info: float
    variance: float
    excess: float

    def check(self):
        if (
            not np.isfinite([v for k, v in asdict(self).items() if k != "ot"]).all()
            or not self.spread > 0
            or self.linear**2 > self.available + 1.0e-12
            or not 0.0 <= self.available <= self.spread**2 + 1.0e-12
            or self.info < 0.0
            or self.variance <= 0.0
        ):
            raise ValueError("invalid information")
        return self

    def ceiling(self, n, p):
        if not (p >= 2 and n >= 0):
            raise ValueError("invalid study size")
        return (
            self.available - self.linear**2 * (p - 1) / (p - 1 + n * self.info)
        ) / self.spread**2

    def attainable(self, n, p):
        """Exact average gain of a fixed linear moment predictor with a known scale."""
        if not (p >= 2 and n >= 1):
            raise ValueError("invalid study size")
        second = p * self.variance + self.excess
        value = (
            n
            * self.linear**4
            / (self.spread**2 * (4 * second + (n - 1) * self.linear**2))
        )
        if not 0.0 <= value <= self.ceiling(n, p) + 1.0e-10:
            raise ValueError("inconsistent bound")
        return value

    def necessary(self, p, fraction=0.5):
        """Necessary real-valued sample size. Infinity means no finite n qualifies."""
        if p < 2 or not 0.0 < fraction < 1.0:
            raise ValueError("invalid goal")
        gap = self.available - fraction * self.spread**2
        if gap <= 1.0e-14 or self.info == 0.0:
            return np.inf
        return max(0.0, (p - 1) * (self.linear**2 / gap - 1.0) / self.info)


@lru_cache(maxsize=16)
def nodes(order):
    if order < 12:
        raise ValueError("insufficient quadrature")
    z, w = roots_hermitenorm(order)
    w /= w.sum()
    z.flags.writeable = w.flags.writeable = False
    return z, w


@lru_cache(maxsize=256)
def design(incidence, sd, order):
    if not 0.0 < incidence < 1.0 or not 0.0 < sd < min(
        1.0, sqrt(2 * min(incidence, 1 - incidence))
    ):
        raise ValueError("incompatible probability and effect scale")
    z, w = nodes(order)

    def location(b):
        if incidence == 0.5:
            return 0.0
        return brentq(
            lambda a: w @ expit(a + 2 * b * z) - incidence, -45.0, 45.0, xtol=1.0e-14
        )

    def spread(b):
        a = location(b)
        f = expit(a + 2 * b * z) - expit(a - 2 * b * z)
        return sqrt(w @ (f * f))

    b = brentq(lambda t: spread(t) - sd, 0.0, 4.0, xtol=1.0e-14)
    return location(b), b


def moments(ot, spread, retained, incidence, observed, order):
    """Mean-zero effects. Use the link and the observable likelihood of each family."""
    if (
        not 0.0 <= retained <= 1.0
        or not 0.0 < observed <= 1.0
        or not spread > 0.0
        or (ot != "rmst" and observed != 1.0)
    ):
        raise ValueError("invalid retention, censoring or contrast size")
    rho = sqrt(retained)
    if ot == "continuous":
        linear = spread * rho
        return Law(
            ot,
            spread,
            retained,
            0.0,
            1.0,
            0.0,
            spread / 2,
            linear**2,
            linear,
            linear**2 / (4 + spread**2 * (1 - retained)),
            1.0 + spread**2 / 4,
            linear**2 / 2,
        ).check()
    if ot not in ("binary", "rmst"):
        raise ValueError("unknown response")
    delta = 1.0 if ot == "binary" else 0.8
    a, b = design(incidence, spread / delta, order)
    z, w = nodes(order)
    obs = a + 2 * b * (rho * z[:, None] + sqrt(1 - retained) * z[None, :])
    pp, pn = expit(obs), expit(-obs)
    h, bottom = pp @ w, pn @ w
    deriv = 2 * b * rho * ((pp * pn) @ w)
    available = delta * (h - h[::-1])
    linear = float((z * w) @ available)
    info = observed * (w @ (deriv**2 / (h * bottom)))
    variance = delta**2 * incidence * (1 - incidence) / observed
    excess = (
        delta**2
        / observed
        * ((w * (z * z - 1.0)) @ (incidence**2 + (1 - 2 * incidence) * h))
    )
    return Law(
        ot,
        spread,
        retained,
        incidence,
        observed,
        a,
        b,
        float(w @ available**2),
        linear,
        float(info),
        variance,
        float(excess),
    ).check()


def law(ot, spread, retained=1.0, *, incidence=0.5, observed=1.0):
    """Cross-check numerical integration at two orders."""
    one = moments(ot, spread, retained, incidence, observed, 96)
    two = moments(ot, spread, retained, incidence, observed, 192)
    for k, v in asdict(one).items():
        if k != "ot" and not np.isclose(v, getattr(two, k), atol=2.0e-12, rtol=1.0e-9):
            raise ValueError("quadrature did not converge")
    return two


def catalog():
    for retention in (1.0, 0.8, 0.6, 0.3, 0.1):
        for scale in (0.025, 0.05, 0.10, 0.15, 0.20):
            for rate in (0.5, 0.2):
                yield law("binary", scale, retention, incidence=rate)
            yield law("continuous", scale * 3, retention)
            for proportion in (1.0, 0.7, 0.4):
                yield law("rmst", scale, retention, observed=proportion)
