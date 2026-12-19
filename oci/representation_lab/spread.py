"""Calibrate the spread of effect and midpoint forecasts using factual outcomes.

Only second moments from other studies enter fitting. All inputs to the
correction at prediction time are summaries of the observed context.
"""

from dataclasses import dataclass

import numpy as np

from oci.estimator_lab import information, network

FLOOR = 0.04
PENALTY = 0.1
CHANNELS = (1, 3)


def damp(x, w, base):
    """Vectorized version of the post-fit attenuation of the frozen network."""
    if str(base["shrinkage"]) != "free" or "evidence_scale" not in base:
        raise ValueError("need the reference post-fit settings")
    multiplier = information.attenuation(
        x,
        base["evidence_scale"],
        overlap=bool(base.get("overlap_adjustment", False)),
        wide=bool(base.get("wide_only", False)),
        residual=bool(base.get("residual_check", False)),
    )
    if (
        w.shape != (len(x), 4, 14)
        or not np.isfinite(w).all()
        or w.min() < 0
        or not np.allclose(w.sum(-1), 1.0)
    ):
        raise ValueError("unrecognized combination weights")
    result = w.copy()
    result[:, 3] *= multiplier
    result[:, 3, 2] += np.sum(w[:, 3] * (1.0 - multiplier), axis=1)
    return result


def inputs(features, weights, target):
    """A predetermined basis for predicting relative calibration from context.

    The sum of weighted standard deviations on the context anchors bounds
    the standard deviation of the mixture there (subject to caps on the
    diagnostics). This avoids using any query patient to choose a multiplier.
    """
    x = np.asarray(features)
    if (
        target not in (0, 1)
        or x.ndim != 2
        or x.shape[1] != 120
        or not len(x)
        or weights.shape != (len(x), 4, 14)
        or not np.isfinite(x).all()
        or not np.isfinite(weights).all()
        or not np.isin(x[:, :3], [0.0, 1.0]).all()
        or not np.all(x[:, :3].sum(1) == 1)
        or np.min(weights) < 0
        or not np.allclose(weights.sum(-1), 1.0)
    ):
        raise ValueError("invalid context summaries")
    w = weights[:, CHANNELS[target]]
    start = (62, 76)[target]
    sd = x[:, start : start + 14]
    if (sd < 0).any():
        raise ValueError("invalid spread")
    proxy = np.sum(w * sd, axis=1)
    unit = np.where(x[:, 1] == 1, 1.0, np.maximum(x[:, 9], 0.07) / 0.4)
    size = proxy * unit
    signal, bar = information.diagnostics(x)
    index = signal[:, 8] / bar
    p = np.log1p(size / FLOOR)
    q = np.log1p(np.sum(w * signal, axis=1) / bar)
    # Fixed knot at about one standard deviation of the search threshold.
    terms = np.column_stack(
        (
            x[:, 3],
            x[:, 4],
            x[:, 6],
            x[:, 13],
            x[:, 15],
            x[:, 16].clip(-0.25, 1.0),
            x[:, 17].clip(-0.25, 1.0),
            x[:, 9],
            np.log1p(index),
            p,
            p**2,
            q,
            np.maximum(q - np.log(2.0), 0.0),
            (x[:, 3] - x[:, 4]) * p,
            x[:, 6] * p,
            x[:, 16].clip(-0.25, 1.0) * p,
            np.sum(w * w, axis=1),
        )
    )
    if not np.isfinite(terms).all():
        raise ValueError("nonfinite context basis")
    return terms, size


def statistics(gram, rhs, w):
    """Forecast variance and a noisy but unbiased covariance with its target."""
    n, k = w.shape
    if (
        gram.shape != (n, k, k)
        or rhs.shape != (n, k)
        or not np.isfinite(gram).all()
        or not np.isfinite(rhs).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("incompatible moments")
    v = np.einsum("ni,nij,nj->n", w, gram, w)
    c = np.sum(w * rhs, 1)
    if np.min(v) < -1.0e-8:
        raise ValueError("negative variance")
    return np.maximum(v, 0.0), c


def regression(x, v, c, proxy, *, penalty=PENALTY):
    if (
        x.ndim != 2
        or len(x) < 1
        or x.shape[1] < 1
        or not 0 < penalty < np.inf
        or any(a.shape != (len(x),) for a in (v, c, proxy))
        or not all(np.isfinite(a).all() for a in (x, v, c, proxy))
        or np.min(v) < 0
        or np.min(proxy) < 0
    ):
        raise ValueError("invalid inputs for calibration")
    s = proxy**2 + FLOOR**2
    g = x.T @ ((v / s)[:, None] * x)
    return np.linalg.solve(
        g + len(x) * penalty * np.eye(x.shape[1]), x.T @ ((c - v) / s)
    )


@dataclass(frozen=True)
class Scale:
    mean: np.ndarray
    deviation: np.ndarray
    coefficient: np.ndarray

    @classmethod
    def fit(cls, features, w, g, rhs, *, constant=False):
        models = []
        for t, j in enumerate(CHANNELS):
            b, proxy = inputs(features, w, t)
            v, c = statistics(g[:, t], rhs[:, t], w[:, j])
            parts = []
            for k in range(3):
                rows = features[:, k] == 1
                if rows.sum() < 5:
                    raise ValueError("need historical studies of every type")
                center = b[rows].mean(0)
                width = np.maximum(b[rows].std(0), 0.04)
                z = ((b[rows] - center) / width).clip(-3.0, 3.0)
                if constant:
                    z[:] = 0.0
                coef = regression(
                    np.column_stack((np.ones(len(z)), z)), v[rows], c[rows], proxy[rows]
                )
                parts.append((center, width, coef))
            models.append(parts)
        return cls(
            *(np.array([[m[i] for m in part] for part in models]) for i in range(3))
        )

    def predict(self, features, w):
        out = []
        for j in range(2):
            b, _ = inputs(features, w, j)
            k = features[:, :3].argmax(1)
            center, sd, coefficient = (
                a[j, k] for a in (self.mean, self.deviation, self.coefficient)
            )
            z = ((b - center) / sd).clip(-3.0, 3.0)
            change = coefficient[:, 0] + np.sum(z * coefficient[:, 1:], 1)
            out.append((1.0 + change).clip(0.0, 2.0))
        scale = np.column_stack(out)
        if not np.isfinite(scale).all():
            raise ValueError("nonfinite scales")
        return scale


def rescale(study, bank, w, multiplier):
    value = np.asarray(multiplier)
    if (
        value.shape != (2,)
        or not np.isfinite(value).all()
        or np.min(value) < 0
        or np.max(value) > 2
    ):
        raise ValueError("invalid multiplier")
    # Delegate all normalization and clipping checks to the original implementation.
    if np.array_equal(value, [1.0, 1.0]):
        return network.combine(study, bank, w)
    if (
        w.shape != (4, bank.output.shape[-1])
        or np.min(w) < 0
        or not np.allclose(w.sum(1), 1.0)
    ):
        raise ValueError("invalid weights")
    terms = np.einsum("nck,ck->nc", bank.design(), w)
    level = terms[:, 0] + value[0] * terms[:, 1]
    delta = terms[:, 2] + value[1] * terms[:, 3]
    result = level[:, None] + np.array([-0.5, 0.5]) * delta[:, None]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite predictions")
    if study.outcome != "continuous":
        result = result.clip(0.0, study.unit)
    return result
