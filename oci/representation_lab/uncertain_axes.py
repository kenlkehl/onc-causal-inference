"""Predictive sensitivity to uncertain coordinates of a dense embedding.

The representation is learned on study covariates. A treatment estimator
can use the higher-variance subspace for a sparse search while retaining a
separate, rotation-invariant linear model on the remaining coordinates.
These are working small-error and spherical approximations, not probability
statements about the clinical identity of any predicted measurement.
"""

from dataclasses import dataclass, replace
from math import log

import numpy as np
from scipy.special import erf, expit, softmax

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.adjustment import crossfit
from oci.estimator_lab.embedding import Reduction

from . import geometry, guided

REPS = 10
MODELS = ("reference", "fixed", "soft", "integrated", "remainder", "combined")


@dataclass(frozen=True)
class Coordinates:
    axes: np.ndarray
    offset: np.ndarray
    scales: np.ndarray
    fixed: int

    @classmethod
    def fit(cls, x):
        """Keep detected independent directions. Decompose the remaining covariance."""
        fit = geometry.fit(x)
        k = int(fit.accepted.sum())
        p = len(fit.center)
        anchors = fit.directions[:, :k]
        parts = [anchors]
        scales = np.ones(p, dtype=np.float64)
        if k < p:
            z = x - fit.center
            a = z @ anchors
            residual = np.eye(p)
            if k:
                residual -= anchors @ np.linalg.solve(a.T @ a, a.T @ z)
            r = z @ residual
            s, u = np.linalg.eigh(r.T @ r / len(r))
            if s[k] <= max(1.0e-12, 1.0e-10 * s[-1]):
                raise ValueError("rank-deficient residual covariance")
            scales[k:] = s[k:][::-1]
            parts.append((residual @ u[:, k:][:, ::-1]) / np.sqrt(scales[k:]))
        return cls(np.column_stack(parts), fit.center, scales, k)

    def apply(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.offset) or not np.isfinite(x).all():
            raise ValueError("incompatible input coordinates")
        return (x - self.offset) @ self.axes

    def variances(self, n):
        """Small-angle uncertainty for estimated sample principal directions.

        The denominator is ridge-stabilized where eigenvalue spacing is weak.
        Ratios of scales translate perturbations to standardized coordinates.
        """
        if n < 2:
            raise ValueError("too few context patients")
        s = self.scales
        numer = s[:, None] * s
        var = numer / (n * (s[:, None] - s) ** 2 + 4 * numer)
        np.fill_diagonal(var, 0.0)
        var[: self.fixed] = 0.0
        var[:, : self.fixed] = 0.0
        return var

    def softened(self, z, n):
        var = self.variances(n)
        noise = z**2 @ (var * self.scales[:, None] / self.scales)
        return erf(z / np.sqrt(2 * np.maximum(noise, 1.0e-12)))

    def rotations(self, n, *, seed=171401, reps=REPS):
        """Random orthonormal perturbations using a Cayley transform."""
        if reps < 2 or reps % 2:
            raise ValueError("need pairs of rotations")
        rng = np.random.default_rng(seed)
        sd = np.sqrt(self.variances(n))
        eye = np.eye(len(sd))
        for j in range(reps // 2):
            a = np.triu(sd * rng.normal(size=sd.shape), 1)
            skew = (a - a.T) / 2
            r = np.linalg.solve(eye - skew, eye + skew)
            for matrix in (r, r.T):
                # A PC rotation is in original units, before standardization.
                basis = matrix * np.sqrt(self.scales)[:, None]
                yield basis / np.linalg.norm(basis, axis=0)


@dataclass(frozen=True)
class ResidualSpace:
    mean: np.ndarray
    projection: np.ndarray
    scale: float
    dimension: float

    @classmethod
    def fit(cls, x, reduction):
        # Use one common scale, avoiding arbitrary directions in a nearly
        # isotropic subspace. Keep the residual in the original coordinates.
        basis = reduction.directions
        if (
            x.ndim != 2
            or x.shape[1] != len(reduction.center)
            or not np.isfinite(x).all()
            or x.shape[1] <= basis.shape[1]
            or len(x) < 3
        ):
            raise ValueError("need a nonempty remainder")
        z = x - reduction.center
        v = z - (z @ basis) @ basis.T
        g = (v.T @ v) / len(z)
        trace = float(np.trace(g))
        if not np.isfinite(trace) or trace <= 1.0e-12:
            raise ValueError("no residual variance")
        dimension = trace**2 / np.sum(g**2)
        return cls(
            reduction.center,
            basis,
            np.sqrt(trace / (x.shape[1] - basis.shape[1])),
            float(dimension),
        )

    def apply(self, x):
        z = x - self.mean
        return (z - (z @ self.projection) @ self.projection.T) / self.scale


def shrink(ratio, d):
    """Mixture over signal-to-noise ratios for an isotropic coefficient."""
    if d < 1.0 - 1.0e-7 or ratio < 0 or not np.isfinite([ratio, d]).all():
        raise ValueError("invalid variance or dimension")
    g = np.array([0.0, 0.1, 0.3, 1.0, 3.0])
    weight = g / (1.0 + g)
    logmass = np.log([0.80, 0.05, 0.05, 0.05, 0.05]) + 0.5 * d * (
        ratio * weight - np.log1p(g)
    )
    return float(softmax(logmass) @ weight)


def remainder(x, score, weight, dimension):
    """Linear correction orthogonal in sample to retained main effects."""
    if (
        x.ndim != 2
        or score.shape != weight.shape
        or score.ndim != 1
        or not 1 < len(score) < len(x)
        or np.min(weight) < 0
        or weight.sum() <= 0
        or any(not np.isfinite(v).all() for v in (x, score, weight))
    ):
        raise ValueError("invalid residual data")
    v = x[: len(score)]
    signal = score - weight * (score.sum() / weight.sum())
    level = v.T @ signal
    noise = (signal * signal) @ np.einsum("ij,ij->i", v, v)
    if noise < 1.0e-20:
        return np.zeros(len(x)), 0.0, 0.0
    ratio = float(level @ level / noise)
    alpha = shrink(ratio, dimension)
    return x @ (level * (alpha / weight.sum())), alpha, ratio


@dataclass(frozen=True)
class Design:
    reduced: Reduction
    axes: Coordinates
    tail: ResidualSpace

    @classmethod
    def fit(cls, x):
        projection = Reduction.fit(x, "auto")
        width = projection.directions.shape[1]
        if not 3 <= width <= 64 or not np.isfinite(x).all():
            raise ValueError("pilot requires 3 to 64 stable dense coordinates")
        a = Coordinates.fit(projection.transform(x))
        rest = ResidualSpace.fit(x, projection)
        return cls(projection, a, rest)

    def blocks(self, x):
        pc = self.reduced.transform(x)
        return pc, self.axes.apply(pc), self.tail.apply(x)


def unit(x, n):
    z = x - x[:n].mean(0)
    return np.clip(z / np.maximum(z[:n].std(0), 1.0e-6), -4.0, 4.0)


def posterior(x, score, weight, device):
    prior = np.full(x.shape[1], 1.0 / x.shape[1])
    parts = [
        guided.integrate(x, score, weight, prior, d, device=device, block=512)[
            "uniform"
        ]
        for d in (1, 2, 3)
    ]
    return guided.mix(parts, [0.25, 0.4, 0.35])


def candidates(axes, z, score, weight, *, device="cpu", reps=REPS):
    """Integrate over type of response function, interaction order and orientation."""
    n = len(score)
    common = posterior(unit(np.clip(z, -2.5, 2.5), n), score, weight, device)
    hard = posterior(unit(np.sign(z), n), score, weight, device)
    point = guided.mix([common, hard], [0.5, 0.5])
    if axes.fixed >= z.shape[1] - 1:
        return dict.fromkeys(("fixed", "soft", "integrated"), point)
    smooth = posterior(unit(axes.softened(z, n), n), score, weight, device)
    soft = guided.mix([common, hard, smooth], [0.5, 0.25, 0.25])
    alt = []
    for rotation in axes.rotations(n, reps=reps):
        q = unit(np.sign(z @ rotation), n)
        alt.append(posterior(q, score, weight, device))
    mixture = guided.mix([soft, *alt], [0.5, *[0.5 / len(alt)] * len(alt)])
    return {"fixed": point, "soft": soft, "integrated": mixture}


def forecast(study, reference, indices, fits, additional, confidence):
    """Adjust contrasts about fixed context arm means. Preserve legal bounds."""
    k = len(indices)
    if (
        reference.shape != (1 + len(study.query), 2)
        or not 0 < k <= study.n
        or not 0 <= confidence <= 1
        or additional.shape != (study.n + len(study.query),)
        or not np.array_equal(indices, np.linspace(0, study.n - 1, k, dtype=int))
    ):
        raise ValueError("unexpected study anchor scheme")

    # The compact reference bank retains only the mean of the component
    # predictions on the fixed context anchors. Use the same centering for
    # every proposal. Final clipping can change the mean.
    def center(delta):
        return (delta[study.n :] - delta[indices].mean()) * study.unit

    base = reference[1:, 1] - reference[1:, 0] - (reference[0, 1] - reference[0, 0])
    change = {"reference": np.zeros_like(base)}
    stats = {}
    for name in ("fixed", "soft", "integrated"):
        if not fits:
            change[name] = change["reference"]
            stats[name] = 0.0
            continue
        post = fits[name]
        probability = expit(post.evidence - log(9.0))
        strength = confidence * max(0.0, float((probability - 0.10) / 0.90))
        change[name] = strength * (center(post.delta) - base)
        stats[name] = strength
    change["remainder"] = center(additional)
    change["combined"] = change["integrated"] + change["remainder"]
    limit = None if study.outcome == "continuous" else study.unit
    forecasts = {}
    for key, delta in change.items():
        v = reference[1:] + delta[:, None] * np.array([-0.5, 0.5])
        forecasts[key] = v if limit is None else v.clip(0.0, limit)
    return forecasts, stats


def anchor_bank(s, model, bank=None):
    if bank is None:
        bank = adaptive.candidates(s)
    if not all(bank.support) or tuple(model["names"]) != adaptive.NAMES:
        raise ValueError("unsupported outcome or model version")
    w = network.channel_weights(bank.features, model)
    reference = network.combine(s, bank, w)
    anchors = network.combine(
        s, replace(bank, output=bank.anchors.mean(0, keepdims=True)), w
    )
    indices = np.linspace(0, s.n - 1, min(512, s.n), dtype=int)
    return np.vstack([anchors, reference]), indices


def compare(compact, design, z, tail, anchor, *, device="cpu", reps=REPS):
    """Use the factual study only. Prognosis, treatment and contrasts may overlap."""
    if (
        len(z) != len(tail)
        or z.shape != (compact.n + len(compact.query), compact.embedded)
        or compact.x.shape[1] != compact.embedded
        or len(design.axes.offset) != compact.embedded
    ):
        raise ValueError("inconsistent embedding dimensions")
    work = replace(compact, x=z[: compact.n], query=z[compact.n :], embedded=0)
    y, support, _ = adaptive._signal(work)
    if not all(support):
        raise ValueError("unsupported horizon")
    noise = crossfit(work, y)
    w = noise.r**2
    s = noise.r * noise.u
    g = s - w * (noise.out_of_fold[:, 1] - noise.out_of_fold[:, 0])
    extra, a, h = remainder(tail, g, w, design.tail.dimension)
    free = 1.0 - design.axes.fixed / z.shape[1]
    fits = (
        candidates(design.axes, z, s, w, device=device, reps=reps) if free > 0 else {}
    )
    ref, indices = anchor
    result, weight = forecast(compact, ref, indices, fits, extra, free)
    return result, {
        "tail_mass": a,
        "ratio": h,
        "dimension": design.tail.dimension,
        "fixed_axes": design.axes.fixed,
        "width": compact.embedded,
        **{"mass_" + k: v for k, v in weight.items()},
    }


def predict(study, model, *, device="cpu"):
    """Experimental, complete dense input only. Fit before indexing queries."""
    if study.embedded != study.x.shape[1]:
        raise ValueError("a single dense block is required")
    design = Design.fit(study.x)
    h, z, t = design.blocks(np.vstack([study.x, study.query]))
    head = replace(study, x=h[: study.n], query=h[study.n :], embedded=h.shape[1])
    return compare(head, design, z, t, anchor_bank(head, model), device=device)
