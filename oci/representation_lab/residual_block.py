"""Recover variation and arm imbalance in a block of weak measurements.

The main reader supplies a compact patient representation. The optional
additional measurements have no coordinate-wise interpretation here. They
are residualized and treated as a group. All fits use context rows only.

The regression error and spherical random-effects models are working
approximations. The updates neither establish causal identification nor
provide valid uncertainty intervals.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp, softmax

from oci.estimator_lab import adaptive
from oci.estimator_lab.adjustment import crossfit

from . import geometry
from . import uncertain_axes as axes


@dataclass(frozen=True)
class Remainder:
    """Frisch-Waugh residuals, whitened in the context population."""

    mean: np.ndarray
    center: np.ndarray
    regress: np.ndarray
    matrix: np.ndarray

    @classmethod
    def fit(cls, head, other, *, threshold=1.0e-7):
        if (
            head.ndim != 2
            or other.ndim != 2
            or len(head) != len(other)
            or len(head) <= head.shape[1] + 1
            or not np.isfinite(head).all()
            or not np.isfinite(other).all()
            or not 0 < threshold < 1
            or not other.shape[1]
        ):
            raise ValueError("need two complete measurement matrices")
        head = np.asarray(head, dtype=np.float64)
        other = np.asarray(other, dtype=np.float64)
        mean = head.mean(0)
        center = other.mean(0)
        a, b = head - mean, other - center
        # Solve from the small matrix of inner products.
        regress = np.linalg.pinv(a.T @ a, rcond=1.0e-10, hermitian=True) @ (a.T @ b)
        residual = b - a @ regress
        values, vectors = np.linalg.eigh((residual.T @ residual) / len(b))
        # An absolute scale from the original block prevents division by
        # roundoff when the entire addition is redundant.
        limit = threshold * max(values[-1], b.var(0).mean())
        keep = values > limit
        if not keep.any():
            raise ValueError("no independent residual information")
        matrix = vectors[:, keep] / np.sqrt(values[keep])
        return cls(mean, center, regress, matrix)

    def apply(self, head, other):
        if (
            head.shape != (len(other), len(self.mean))
            or other.shape != (len(head), len(self.center))
            or not np.isfinite(head).all()
            or not np.isfinite(other).all()
        ):
            raise ValueError("unexpected patient features")
        return (other - self.center - (head - self.mean) @ self.regress) @ self.matrix


@dataclass(frozen=True)
class ArmFit:
    indices: np.ndarray
    center: np.ndarray
    inverse: np.ndarray

    @classmethod
    def fit(cls, z, take):
        idx = np.flatnonzero(take)
        if len(idx) < z.shape[1] + 16:
            raise ValueError("insufficient patients per arm for residual regression")
        arm = z[idx]
        mean = arm.mean(0)
        x = arm - mean
        try:
            inverse = cho_solve(cho_factor(x.T @ x), np.eye(x.shape[1]))
        except np.linalg.LinAlgError as exc:
            raise ValueError("rank-deficient treatment arm") from exc
        if inverse.trace() > 50 * x.shape[1] / (len(arm) - x.shape[1] - 1):
            raise ValueError("unstable arm coefficients")
        return cls(idx, mean, inverse)

    def slopes(self, z, response):
        u = response[self.indices]
        u = u - u.mean()
        x = z[self.indices] - self.center
        estimate = self.inverse @ (x.T @ u)
        resid = u - x @ estimate
        sigma = float(resid @ resid) / (len(u) - len(estimate) - 1)
        return estimate, max(sigma, 1.0e-15) * self.inverse


def mixture(statistic, dimension, *, aligned=False):
    """Posterior mass and mean multiplier in a spherical working model."""
    if (
        not np.isfinite(statistic).all()
        or dimension < 1.0
        or not np.isfinite(dimension)
    ):
        raise ValueError("invalid block moments")
    if aligned:
        # One direction, with occasional high signal-to-noise ratio.
        g = np.array([0.0, 1.0, 8.0, 64.0, 512.0, 4096.0, 1.0e7])
        p = np.array([0.35, 0.20, 0.18, 0.14, 0.09, 0.035, 0.005])
    else:
        g = np.array([0.0, 0.08, 0.2, 0.5, 1.0, 3.0, 10.0, 40.0, 1.0e7])
        p = np.array([0.78, 0.05, 0.05, 0.04, 0.03, 0.025, 0.015, 0.009, 0.001])
    w = g / (1.0 + g)
    log = np.log(p) + 0.5 * dimension * (
        np.asarray(statistic)[..., None] * w - np.log1p(g)
    )
    return softmax(log, axis=-1) @ w


def shrink(estimate, v, noise):
    """Pool common slopes, while allowing different slopes for treatment."""
    if (
        estimate.shape != (len(v), 2)
        or noise.shape != (2, len(v), len(v))
        or len(v) < 3
    ):
        raise ValueError("need at least three directions and two arms")
    axis = v @ estimate
    var = (noise @ v) @ v
    # Orthogonal, noise-whitened contrasts for one specified axis.
    te = var.clip(min=1.0e-15) ** 0.5
    rotation = np.array([[te[1], -te[0]], [te[0], te[1]]]) / np.linalg.norm(te)
    coord = (axis / te) @ rotation
    weight = mixture(coord**2, 1.0, aligned=True)
    on_axis = ((coord * weight) @ rotation.T) * te

    other = estimate - v[:, None] * axis
    traces = np.trace(noise, axis1=1, axis2=2) - var
    # tr((P C P)^2) = tr(C^2) - 2||Cv||^2 + (v'Cv)^2
    squared = (
        np.sum(noise**2, axis=(1, 2)) - 2 * np.sum((noise @ v) ** 2, axis=1) + var**2
    )
    dim = max(1.0, float(np.min(traces**2 / np.maximum(squared, 1.0e-40))))
    scale = np.sqrt(np.maximum(traces, 1.0e-15))
    standardized = other / scale
    energy, basis = np.linalg.eigh(standardized.T @ standardized)
    gain = mixture(energy, dim)
    partial = ((standardized @ basis) * gain @ basis.T) * scale
    restored = partial + v[:, None] * on_axis
    return restored, {
        "common": float(weight[0]),
        "contrast": float(weight[1]),
        "minor": float(gain[0]),
        "major": float(gain[1]),
        "rank": dim,
    }


@dataclass(frozen=True)
class TailRegression:
    z: np.ndarray
    a: np.ndarray
    center: np.ndarray
    axis: np.ndarray
    arms: tuple[ArmFit, ...]

    @classmethod
    def fit(cls, z, a):
        z = np.asarray(z, dtype=np.float64)
        if (
            z.ndim != 2
            or len(a) >= len(z)
            or z.shape[1] < 3
            or not np.isfinite(z).all()
            or a.shape != (len(a),)
            or not np.isin(a, [0, 1]).all()
        ):
            raise ValueError("invalid whitened covariates")
        if np.abs(z[: len(a)].mean(0)).max() > 1.0e-6:
            raise ValueError("expected centered context")
        fits = tuple(ArmFit.fit(z, a == j) for j in (0, 1))
        means = np.stack([f.center for f in fits])
        d = means[1] - means[0]
        v = d / np.linalg.norm(d) if np.linalg.norm(d) > 1.0e-10 else np.zeros_like(d)
        return cls(z, np.array(a, copy=True), means, v, fits)

    def correct(self, response):
        if response.shape != self.a.shape or not np.isfinite(response).all():
            raise ValueError("need one residual per study patient")
        b, c = zip(*(arm.slopes(self.z, response) for arm in self.arms), strict=True)
        estimate = np.column_stack(b)
        stabilized, diagnostics = shrink(estimate, self.axis, np.stack(c))
        full_mean = -np.einsum("ij,ji->i", self.center, estimate)
        corrected_mean = -np.einsum("ij,ji->i", self.center, stabilized)
        variation = self.z[len(self.a) :] @ stabilized
        return full_mean, corrected_mean, variation, diagnostics


def blocks(head, n):
    """Candidate modulation by a single higher-variance trait or a pair."""
    if (
        head.ndim != 2
        or not np.isfinite(head).all()
        or not 1 < head.shape[1] <= 64
        or not 2 <= n < len(head)
    ):
        raise ValueError("need multiple leading coordinates with query rows")
    x = head - head[:n].mean(0)
    x = x / np.maximum(x[:n].std(0), 1.0e-8)
    for view in (np.sign(x), x.clip(-2.5, 2.5)):
        for j in range(1, 3):
            i, k = np.triu_indices(view.shape[1], 1)
            yield view, (np.arange(view.shape[1]), None) if j == 1 else (i, k)


def interacting(head, z, score, weight, *, device="cpu", chunk=128):
    """Average over groups with one unknown linear combination of the tail.

    A column in the leading block, or a product of two such columns, can
    modulate this combination. Columns are never selected by marginal
    associations. The posterior uses a self-normalized working likelihood.
    """
    import torch

    n = len(score)
    if (
        z.ndim != 2
        or len(z) != len(head)
        or score.shape != weight.shape
        or score.ndim != 1
        or np.any(weight < 0)
        or weight.sum() <= 0
        or min(chunk, z.shape[1]) <= 0
        or not all(np.isfinite(line).all() for line in (z, score, weight))
    ):
        raise ValueError("invalid interaction design")
    g = np.array([0.08, 0.2, 0.5, 1.0, 3.0, 10.0])
    multiplier = g / (1.0 + g)

    def tensor(v):
        return torch.as_tensor(
            v, device=device, dtype=torch.float32 if device != "cpu" else torch.float64
        )

    signal = score - weight * (score.sum() / weight.sum())
    w = tensor(weight / weight.sum())
    context = tensor(z[:n])
    target = tensor(z[n:])
    norm2 = (context * context).sum(1)
    s = tensor(signal)
    weighted = context * s[:, None]
    variance = norm2 * s.square()
    results = []
    for view, (a, b) in blocks(head, n):
        cols = tensor(view)
        for off in range(0, len(a), chunk):
            sl = slice(off, off + chunk)
            h = cols[:, a[sl]]
            if b is not None:
                h = h * cols[:, b[sl]]
            h = h - w @ h[:n]
            scale = w @ h[:n].square()
            h = h / torch.sqrt(scale.clamp(min=1.0e-6))
            vect = weighted.T @ h[:n]
            noise = variance @ h[:n].square()
            ok = (scale > 1.0e-6) & (noise > 1.0e-20)
            energy = (vect.square().sum(0) / noise.clamp(min=1.0e-20)).cpu().numpy()
            # Prior probability .80 on no such interaction, .05 on
            # each of the two orders in each of the two shapes. Working
            # dimension is the number of whitened directions.
            k = energy[:, None]
            likelihood = 0.5 * z.shape[1] * (k * multiplier - np.log1p(g))
            logw = logsumexp(likelihood, axis=1) + np.log(0.05 / (len(g) * len(a)))
            logw[~ok.cpu().numpy()] = -np.inf
            shrunk = softmax(likelihood, axis=1) @ multiplier
            weight_raw = vect / float(weight.sum())
            # Apply to queries and subtract the empirical context mean
            # without forming the full set of in-sample predictions.
            center = ((context.T @ h[:n]) * weight_raw).sum(0) / n
            out = (target @ weight_raw) * h[n:] - center
            results.append((logw, shrunk, out.cpu().numpy(), int(b is not None)))
    logw = np.concatenate([r[0] for r in results])
    p = softmax(np.r_[np.log(0.80), logw])[1:]
    value = np.column_stack([r[2] for r in results]) @ (
        p * np.concatenate([r[1] for r in results])
    )
    order = np.concatenate([np.full(len(r[0]), r[3]) for r in results])
    return value, {
        "pair_mass": float(p[order == 0].sum()),
        "triple_mass": float(p[order == 1].sum()),
        "largest": float(p.max()),
    }


VARIANTS = (
    "core",
    "plain",
    "regularized",
    "arms",
    "arms_plain",
    "interaction",
    "joint",
)


def usable(outcome, x):
    return x if outcome == "continuous" else x.clip(0.0, 1.0)


def compare(s, tail, reference, *, device="cpu"):
    """Augment a reference prediction using only a factual Study and covariates.

    s.x and s.query contain the leading features in a useful orientation.
    tail has already been fitted from the context with these same rows.
    """
    if (
        s.embedded
        or len(tail.z) != s.n + len(s.query)
        or not np.array_equal(tail.a, s.a)
        or reference.shape != (len(s.query), 2)
        or not np.isfinite(reference).all()
    ):
        raise ValueError("misaligned studies or reference predictions")
    y, support, _ = adaptive._signal(s)
    if not all(support):
        raise ValueError("unsupported horizon")
    held = crossfit(s, y)
    corrections, stats = updates(s, tail, y, held, device=device)
    return corrected(s, reference, corrections), stats


def corrected(s, reference, corrections):
    estimates = {
        k: usable(s.outcome, reference / s.unit + adj) * s.unit
        for k, adj in corrections.items()
    }
    if not all(np.isfinite(x).all() for x in estimates.values()):
        raise ValueError("invalid arm forecast")
    return estimates


def updates(s, tail, y, held, *, device):
    # Factual residual in the endpoint's working response units.
    loss = y - held.out_of_fold[np.arange(s.n), s.a.astype(int)]
    raw, reg, patient, stats = tail.correct(loss)
    high = np.vstack([s.x, s.query])
    change, prob = interacting(high, tail.z, loss * held.r, held.r**2, device=device)
    mixed = change[:, None] * np.array([-0.5, 0.5])
    corrections = {
        "core": 0.0,
        "plain": raw,
        "regularized": reg,
        "arms": patient + reg,
        "arms_plain": patient + raw,
        "interaction": mixed,
        "joint": patient + reg + mixed,
    }
    return corrections, {
        **stats,
        **prob,
        "raw_shift": float(np.diff(raw)[0]),
        "adjusted_shift": float(np.diff(reg)[0]),
    }


METHODS = (*VARIANTS, "reference", "integrated", "combined", "all")


@dataclass(frozen=True)
class Context:
    """Compute the same unsupervised reduction once across many tasks."""

    observation: np.ndarray
    n: int
    design: axes.Design
    pc: np.ndarray
    exposed: np.ndarray
    residual: np.ndarray
    whitened: np.ndarray

    @classmethod
    def fit(cls, x, query):
        obs = np.vstack([x, query])
        n = len(x)
        design = axes.Design.fit(obs[:n])
        pc, exposed, remainder = design.blocks(obs)
        white = Remainder.fit(exposed[:n], obs[:n]).apply(exposed, obs)
        return cls(obs, n, design, pc, exposed, remainder, white)

    def fit_arms(self, a):
        if a.shape != (self.n,):
            raise ValueError("inconsistent assignments")
        return TailRegression.fit(self.whitened, a)

    def estimate(self, study, model, *, device="cpu", tail=None):
        n = self.n
        if (
            study.embedded != study.x.shape[1]
            or not np.array_equal(study.x, self.observation[:n])
            or not np.array_equal(study.query, self.observation[n:])
        ):
            raise ValueError(
                "one complete dense block with identical patients is required"
            )
        if tail is None:
            tail = self.fit_arms(study.a)
        if tail.z is not self.whitened or not np.array_equal(tail.a, study.a):
            raise ValueError("reused a regression from another study")
        width = self.pc.shape[1]
        compact = replace(study, x=self.pc[:n], query=self.pc[n:], embedded=width)
        main, index = axes.anchor_bank(compact, model)
        fixed = self.design.axes.fixed
        frac = fixed / width
        other = (
            axes.anchor_bank(replace(compact, embedded=0), model)[0]
            if frac < 1.0
            else main
        )
        base = geometry.average(main, other, frac)
        s = replace(study, x=self.exposed[:n], query=self.exposed[n:], embedded=0)
        y, ok, _ = adaptive._signal(s)
        if not all(ok):
            raise ValueError("unsupported horizon")
        held = crossfit(s, y)
        mods, stats = updates(s, tail, y, held, device=device)
        answers = corrected(s, base[1:], mods)
        w = held.r**2
        score = held.r * held.u
        rem = score - w * (held.out_of_fold[:, 1] - held.out_of_fold[:, 0])
        extra, _, _ = axes.remainder(self.residual, rem, w, self.design.tail.dimension)
        fits = (
            axes.candidates(self.design.axes, self.exposed, score, w, device=device)
            if frac < 1.0
            else {}
        )
        earlier, _ = axes.forecast(compact, main, index, fits, extra, 1.0 - frac)
        for k in ("reference", "integrated", "combined"):
            answers[k] = earlier[k]
        merged, info = axes.forecast(
            compact, base, index, fits, np.zeros_like(extra), 1.0 - frac
        )
        answers["all"] = corrected(s, merged["integrated"], {"all": mods["joint"]})[
            "all"
        ]
        return answers, {
            **stats,
            "leading": width,
            "independent": fixed,
            "orientation_update": info["integrated"],
        }


def predict(study, model, *, device="cpu"):
    """Research comparison of two-arm estimates for complete patient vectors."""
    return Context.fit(study.x, study.query).estimate(study, model, device=device)
