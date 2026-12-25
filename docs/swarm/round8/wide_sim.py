"""Public invented examples for the optional Round 8 manual screen."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.special import bdtr, expit, ndtr

from oci.swarm_pipeline import wide_screen as screen
from oci.swarm_pipeline.sparse_propensity import _fit_logistic


def _unit(x):
    z = x - x.mean(axis=0)
    return z / np.maximum(np.sqrt(np.mean(z * z, axis=0)), 1e-12)


def _scores(x, residual):
    u = x * residual[:, None]
    return np.abs(u.sum(axis=0)) / np.maximum(np.sqrt((u * u).sum(axis=0)), 1e-12)


def _pilot(x, a, y):
    b = _fit_logistic(x, a)
    e = expit(x @ b[1:] + b[0])
    d = np.column_stack((a - a.mean(), x))
    g = d.T @ d + np.eye(d.shape[1])
    g[0, 0] -= 1.0
    r = y - d @ np.linalg.solve(g, d.T @ y)
    return a - e, r


def original(z, a, y):
    """First prototype. These simulations always supply a wide matrix and both arms."""
    n, p = z.shape
    full = np.ones(p, dtype=bool)
    if p <= max(32, math.ceil(math.sqrt(n))):
        return full, "narrow"
    if n < 20 or min(a.sum(), n - a.sum()) < 4:
        return full, "small"
    x = _unit(np.clip(_unit(z), -5.0, 5.0))
    response = _unit(np.clip(_unit(y), -5.0, 5.0))
    assign = np.asarray(a, dtype=float)
    penalty = math.sqrt(2 * math.log(2 * p))
    budget = max(6, math.ceil(math.sqrt(n)))
    selected = np.zeros(p, dtype=bool)
    centered = assign - assign.mean()
    w = centered
    residual = response - centered * (centered @ response) / (centered @ centered)
    for _ in range(2):
        new = (_scores(x, w) >= penalty) | (_scores(x, residual) >= penalty)
        if not np.any(new & ~selected):
            break
        selected |= new
        if selected.sum() > budget:
            return full, "diffuse"
        try:
            w, residual = _pilot(x[:, selected], assign, response)
        except ArithmeticError:
            return full, "unstable"
    u = w * residual
    u -= u.mean()
    score = _scores(x, u)
    selected |= score >= math.sqrt(2 * math.log(p))
    if not selected.any():
        return full, "weak"
    return selected, "reduced"


CASES = (
    "mixed",
    "disjoint",
    "shared",
    "product",
    "curved",
    "binary",
    "diffuse_effect",
    "diffuse_null",
    "correlated_null",
    "aligned_null",
    "iid_null",
    "variable",
    "marginal",
    "variable_null",
    "ordinal",
)


def example(case, draw, n, width, nq=400):
    """Rotating locations, signs, amplitudes and extra noise dimensions."""
    rng = np.random.default_rng([491723, draw, CASES.index(case)])
    k = 32
    z = rng.standard_normal((n + nq, k))
    eta = rng.uniform(0.75, 1.25) * (z[:, 0] - 0.7 * z[:, 1] + 0.32 * z[:, 2])
    b = 0.92 * z[:, 0] + 0.70 * z[:, 1] - 0.40 * z[:, 3]
    conf = [(0,), (1,)]
    tau = {}
    if case in ("mixed", "binary"):
        tau = {(0,): 0.23, (2,): -0.43, (4,): -0.36}
    elif case == "shared":
        tau = {(2,): 0.48, (1,): -0.18, (3,): 0.36}
    elif case == "disjoint":
        tau = {(4,): -0.49, (5,): 0.32, (6,): -0.27}
    elif case == "product":
        tau = {(1, 5): 0.65, (4, 6): 0.58}
        b = b + 0.50 * z[:, 7] * z[:, 8]
    elif case == "curved":
        tau = {(4, 4): 0.36, (5,): -0.42}
        b = b + 0.54 * (z[:, 6] ** 2 - 1)
        eta = eta + 0.72 * (z[:, 6] ** 2 - 1)
        conf += [(6,)]
    elif case == "diffuse_effect":
        coeff = rng.normal(size=k)
        tau = {(j,): v for j, v in enumerate(0.97 * coeff / np.linalg.norm(coeff))}
    elif case == "diffuse_null":
        u = rng.normal(size=k)
        eta = 1.4 * z @ u / np.linalg.norm(u)
        b = eta + 0.7 * z[:, 1]
        conf = [(j,) for j in range(k)]
    elif case == "correlated_null":
        r = rng.uniform(0.86, 0.99)
        z[:, 1] = r * z[:, 0] + math.sqrt(1 - r * r) * z[:, 1]
        contrast = (z[:, 0] - z[:, 1]) / math.sqrt(2 - 2 * r)
        b = 0.8 * contrast + 0.7 * z[:, 3]
        eta = 1.1 * contrast + 0.6 * z[:, 2]
        conf = [(0, 1)]
    elif case == "aligned_null":
        common = np.sign(z[:, 0] * z[:, 1])
        eta = 1.6 * common
        b = 0.6 * common + common * z[:, 3] + 0.5 * z[:, 2]
        conf = [(0, 1)]
    elif case in ("variable", "marginal", "variable_null"):
        # Draw random shared and independent coefficients in a correlated block.
        kx = rng.integers(3, 8)
        g = rng.uniform(0.0, 0.70)
        z[:, :kx] = math.sqrt(1 - g) * z[:, :kx] + math.sqrt(g) * rng.normal(
            size=(n + nq, 1)
        )
        u = rng.normal(size=kx)
        zproj = z[:, :kx] @ (u / np.linalg.norm(u))
        eta = rng.uniform(0.7, 1.6) * zproj
        b = rng.uniform(-1.0, 1.0) * zproj + 0.65 * z[:, 9] + 0.50 * np.tanh(z[:, 10])
        conf = [(j,) for j in range(kx)]
        if case != "variable_null":
            shared = rng.choice(kx, size=rng.integers(1, 4), replace=False)
            separate = rng.choice(
                np.arange(11, k), size=rng.integers(1, 5), replace=False
            )
            idx = np.r_[shared, separate]
            weight = rng.normal(size=len(idx))
            coeff = rng.uniform(0.42, 0.95) * weight / np.linalg.norm(weight)
            tau = {(j,): v for j, v in zip(idx, coeff, strict=True)}
    elif case == "ordinal":
        probs = rng.uniform(0.12, 0.45, size=k)
        z = (rng.binomial(1, probs, size=z.shape) - probs) / np.sqrt(
            probs * (1 - probs)
        )
        eta = 0.73 * z[:, 0] - 0.71 * z[:, 1] + 0.30 * z[:, 2]
        b = 0.45 * z[:, 0] + 0.77 * z[:, 1] + 0.72 * z[:, 3]
        tau = {(0,): 0.35, (2,): -0.37, (7,): 0.56}
    elif case == "iid_null":
        b = eta = np.zeros(n + nq)
        conf = []
    else:
        raise ValueError(case)

    t = np.zeros(n + nq)
    for idx, v in tau.items():
        t += v * (np.prod(z[:, idx], axis=1) - (len(set(idx)) < len(idx)))
    t *= rng.uniform(0.80, 1.20)
    propensity = 0.03 + 0.94 * expit(eta[:n] + rng.normal(0.0, 0.27))
    a = rng.binomial(1, propensity)
    if case == "binary":
        y = rng.binomial(1, expit(b[:n] + (a - 0.5) * t[:n]))
        t = expit(b + 0.5 * t) - expit(b - 0.5 * t)
    else:
        center = propensity if case == "marginal" else 0.5
        y = b[:n] + (a - center) * t[:n] + rng.normal(size=n)
    ng = np.random.default_rng([882569, draw, width])
    extra = ng.normal(size=(n + nq, width - k))
    if case == "ordinal":
        extra = ng.binomial(1, ng.uniform(0.12, 0.45, width - k), size=extra.shape)
    x = np.column_stack((z, extra))
    x *= ng.choice([-1, 1], size=width) * np.exp(ng.normal(size=width))
    perm = ng.permutation(width)
    return x[:, perm], a, y, t[n:], tau, conf, perm


def proxy(x, a, y, mask):
    """Simple baseline-plus-treatment-interaction ridge stress check."""
    n, p = len(y), int(mask.sum())
    z = x[:, mask]
    u = (z - z[:n].mean(axis=0)) / np.maximum(z[:n].std(axis=0), 1e-8)
    # Add a small, independently constructed library of products to the ridge check.
    arm = a.astype(float) - 0.5
    ay = np.column_stack((a, y, arm * (y - y.mean())))
    marginal = np.sum((u[:n].T @ _unit(ay)) ** 2, axis=1)
    ids = np.argsort(-marginal)[: min(p, 16)]
    i, j = np.triu_indices(len(ids))
    products = u[:, ids[i]] * u[:, ids[j]]
    q = (products - products[:n].mean(axis=0)) / np.maximum(
        products[:n].std(axis=0), 1e-8
    )
    keep = np.max((q[:n].T @ _unit(ay)) ** 2 / n, axis=1) > 2 * math.log(4 * len(i))
    d = np.column_stack((u, q[:, keep]))
    k = d.shape[1]
    g = np.column_stack((np.ones(n), arm, d[:n], d[:n] * arm[:, None]))
    penalty = np.r_[0.0, 0.0, np.full(k, 0.25 * k), np.full(k, 1.6 * k)]
    coef = np.linalg.solve(g.T @ g + np.diag(penalty), g.T @ y)
    return coef[1] + d[n:] @ coef[-k:], coef[0] + d[n:] @ coef[2 : 2 + k], coef[1]


def measures(data, fn, fit, case, cv):
    x, a, y, t, tau, conf, perm = data
    mask, reason = fn(x[: len(a)], a, y)
    original_mask = mask[np.argsort(perm)]

    def coverage(terms):
        if len(terms) == 0:
            return np.nan
        return np.mean([original_mask[list(idx)].all() for idx in terms])

    variable = case in ("variable", "marginal", "variable_null")
    out = {
        "selected": float(mask.sum()),
        "full": float(mask.all()),
        "extra": float(sum(original_mask[32:])) if reason == "reduced" else np.nan,
        "coverage": coverage(tau),
        "confounding": coverage(conf),
        "weak_modifier": coverage([(2,)]) if (2,) in tau and not variable else np.nan,
        "pure_modifier": coverage(
            [idx for idx in tau if min(idx) >= (11 if variable else 4)]
        ),
    }
    if fit:
        pred, _, _ = proxy(x, a, y, mask)
        out["pehe"] = np.sqrt(np.mean((pred - t) ** 2))
        out["ate"] = abs(pred.mean() - t.mean())
    if cv:
        gain = np.zeros(len(a))
        for fold in range(3):
            hold = np.arange(len(a)) % 3 == fold
            src = ~hold
            keep, _ = fn(x[: len(a)][src], a[src], y[src])
            xp = np.vstack((x[: len(a)][src], x[: len(a)][hold]))
            pred, baseline, constant = proxy(xp, a[src], y[src], keep)
            residual = y[hold] - baseline
            design = a[hold] - 0.5
            gain[hold] = (residual - design * constant) ** 2 - (
                residual - design * pred
            ) ** 2
        out["cv_gain"] = np.mean(gain)
        out["cv_positive"] = float(gain.mean() > 0.0)
    return out


def _initial_parents(
    x: np.ndarray, v: np.ndarray, linear: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find products, squares and differences of highly correlated variables."""
    n, p = x.shape
    ids = screen._strongest(np.sum(linear**2, axis=1), 384) if p > 384 else np.arange(p)
    keep = np.zeros(p, dtype=bool)
    if not len(ids):
        return keep, np.empty((n, 0))

    # Bounded factors limit leverage in this quadratic search. A direct scan
    # allows both parents to have negligible marginal evidence.
    z = np.clip(x[:, ids], -2.0, 2.0)
    z -= z.mean(axis=0)
    z2 = z * z
    i, j = np.triu_indices(len(ids))
    var = ((z2.T @ z2) / n - (z.T @ z / n) ** 2)[i, j]
    raw = np.column_stack([(z.T @ (c[:, None] * z))[i, j] for c in v.T])
    s2 = raw**2 / np.maximum(var[:, None], 1e-8)
    chosen = (var > 1e-8) & np.where(
        i == j,
        screen._joint(s2, 4.0 * p),
        screen._joint(s2, 2.0 * p * (p + 1)),
    )
    pi, pj = i[chosen], j[chosen]
    keep[ids[pi]] = keep[ids[pj]] = True

    # A large opposite-signed pair can be nearly invisible on either marginal.
    r = (x[:, ids].T @ x[:, ids] / n)[i, j]
    ok = (i != j) & (np.abs(r) > 0.5) & (np.abs(r) < 1.0 - 1e-8)
    if ok.any():
        first, second = ids[i[ok]], ids[j[ok]]
        u = linear[first] - np.sign(r[ok, None]) * linear[second]
        paired = u**2 / (2.0 * (1.0 - np.abs(r[ok, None])))
        hit = screen._joint(paired, 4.0 * max(p, len(paired)))
        keep[first[hit]] = keep[second[hit]] = True
    if len(pi) > max(6, math.ceil(math.sqrt(n))):
        return np.ones(p, dtype=bool), np.empty((n, 0))
    return keep, screen._unit(z[:, pi] * z[:, pj])


def _initial_screen(
    x: np.ndarray, a: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, str]:
    n, p = x.shape
    full = np.ones(p, dtype=bool)
    budget = max(6, math.ceil(math.sqrt(n)))
    selected = np.zeros(p, dtype=bool)
    extra = x[:, :0]
    for step in range(3):
        d = np.column_stack((x[:, selected], extra))
        w, r = screen._pilot(d, a, y)
        v = screen._channels(w, r, a)
        linear = x.T @ v
        if step == 2:
            break
        selected |= screen._joint(linear[:, :2] ** 2, 4.0 * p)
        if step == 1:
            parents, extra = screen._parents(x, v, linear)
            selected |= parents
        if selected.sum() > budget:
            return full, "diffuse"

    s2 = linear**2
    remaining = s2[~selected]
    # Large aggregate residual scores after trimming isolated extremes can
    # indicate diffuse signal. Preserve the entire block in this case.
    total = np.minimum(remaining, 2.0 * math.log(p)).sum(axis=0)
    if np.any(total > len(remaining) + 3.0 * math.sqrt(2.0 * len(remaining))):
        return full, "diffuse"
    selected |= screen._joint(s2, p)
    if selected.sum() > budget:
        return full, "diffuse"
    if not selected.any():
        return full, "weak"
    return selected, "reduced"


def historical(method):
    """Replay pre-revision pilots in one process. Production functions remain unmodified on disk."""

    def apply(x, a, y):
        with (
            patch.object(screen, "_parents", _initial_parents),
            patch.object(screen, "_screen", _initial_screen),
        ):
            return method(x, a, y)

    return apply


def variant(name):
    def apply(x, a, y):
        p = x.shape[1]
        joint = screen._joint

        def alt(s2, count):
            if count != p:
                return joint(s2, count)
            if name == "broad":
                return joint(s2, p / 2.0)
            if name == "strict":
                return joint(s2, 2.0 * p)
            if name == "uniform":
                return s2.sum(axis=1) >= 2.0 * math.log(p * math.log(p))
            if name == "priority":
                return joint(s2, p) | (s2[:, 0] + s2[:, 2] >= 2.0 * math.log(p))
            if name == "assignment":
                return joint(s2, p) | (s2[:, 0] >= 2.0 * math.log(p / math.log(p)))
            if name == "reliance":
                return joint(s2, 2.0 * p) | (s2[:, 0] + s2[:, 2] >= 2.0 * math.log(p))
            if name == "shared":
                return joint(s2, 2.0 * p) | (
                    s2[:, 0] + 0.5 * s2[:, 2] >= 2.0 * math.log(p / math.log(p))
                )
            raise ValueError(name)

        with patch.object(screen, "_joint", alt):
            return screen.select_columns(x, a, y)

    return apply


def _adjusted(x, a, y):
    """Optional pilot with mildly shrunken treatment interactions."""
    n, k = x.shape
    w, r = screen_pilot(x, a, y)
    if not k:
        return w, r
    t = (a[:, None] - 0.5) * x
    d = np.column_stack((a - a.mean(), x, t - t.mean(axis=0)))
    penalty = np.r_[0.0, np.ones(k), np.full(k, n / 8.0)]
    return w, y - d @ np.linalg.solve(d.T @ d + np.diag(penalty), d.T @ y)


screen_pilot = screen._pilot


def guard_variant(name):
    def apply(x, a, y):
        n, p = x.shape
        joint = screen._joint
        parents = screen._parents
        channels = screen._channels
        active = False
        use_guard = name in ("guard", "sparse", "bic", "adapt", "combined")

        def on_channels(w, r, t):
            nonlocal active
            v = channels(w, r, t)
            if use_guard:
                z = screen._unit(np.clip(screen._unit(x), -5.0, 5.0))
                active = active or joint((z.T @ v) ** 2, 16.0 * p).any()
            return v

        def on_parents(z, v, lins):
            nonlocal active
            keep, extra = parents(z, v, lins)
            active = active or keep.any()
            return keep, extra

        def alt(s2, count):
            if count != p:
                if name in ("sparse", "combined") and s2.shape[1] == 3:
                    return joint(s2, 4.0 * count)
                return joint(s2, count)
            if name in ("bic", "combined"):
                cost = math.log(n)
                return (
                    np.maximum(s2 - cost, 0.0).sum(axis=1) >= 2.0 * math.log(p) - cost
                )
            if name == "adapt":
                tt = s2[:, 2]
                # Increase the penalty for isolated effect scores with little
                # overall or joint support for differential response.
                if tt.max() < 2.0 * math.log(4.0 * p) and tt.sum() < p + 2 * math.sqrt(
                    2 * p
                ):
                    return joint(s2[:, :2], count) | joint(s2, 4.0 * p)
            return joint(s2, count)

        pilot = _adjusted if name in ("adjusted", "combined") else screen_pilot
        with (
            patch.object(screen, "_joint", alt),
            patch.object(screen, "_channels", on_channels),
            patch.object(screen, "_parents", on_parents),
            patch.object(screen, "_pilot", pilot),
        ):
            keep, reason = screen.select_columns(x, a, y)
            if use_guard and reason == "reduced" and not active:
                return np.ones(p, dtype=bool), "weak"
            return keep, reason

    return apply


def bayes_variant(name):
    """Compare conditional slab odds under several omission penalties."""

    def apply(x, a, y):
        p = x.shape[1]
        joint = screen._joint
        count = np.zeros(p, dtype=bool)

        def alt(s2, size):
            if size != p:
                keep = joint(s2, size)
                if s2.shape == (p, 2):
                    count[:] |= keep
                return keep
            # Each nonempty subset of channels has equal prior mass.
            # Gaussian slab variance on the standardized score scale is 2 log p.
            g = 2.0 * math.log(p)
            log_bf = 0.5 * ((g / (1.0 + g)) * s2 - math.log1p(g))
            log_sum = np.logaddexp(0.0, log_bf).sum(axis=1)
            log_joint = log_sum + np.log1p(-np.exp(-log_sum)) - math.log(7)
            expected = 1 + count.sum() if name == "empirical" else math.log(p)
            cost = 1 if name == "symmetric" else 3
            return log_joint >= math.log((p - expected) / (cost * expected))

        with patch.object(screen, "_joint", alt):
            return screen.select_columns(x, a, y)

    return apply


def centered(name):
    def apply(x, a, y):
        original_channels = screen._channels

        def contrast(w, r, assign):
            blend = 1.0 if name == "orthogonal" else 0.5
            delta = (1.0 - blend) * (assign - 0.5) + blend * w
            return original_channels(w, r, delta + 0.5)

        with patch.object(screen, "_channels", contrast):
            return screen.select_columns(x, a, y)

    return apply


def variants():
    trial = (
        "broad",
        "strict",
        "uniform",
        "priority",
        "assignment",
        "reliance",
        "shared",
    )
    other = ("guard", "bic", "sparse", "adjusted", "adapt", "combined")
    return {
        "prototype": original,
        "unfiltered": lambda x, a, y: (np.ones(x.shape[1], dtype=bool), "full"),
        "joint": historical(screen.select_columns),
        "candidate": screen.select_columns,
        **{k: centered(k) for k in ("orthogonal", "blend")},
        **{k: bayes_variant(k) for k in ("slab", "symmetric", "empirical")},
        **{k: historical(variant(k)) for k in trial},
        **{k: historical(guard_variant(k)) for k in other},
    }


def run(args):
    methods = variants()
    if args.width < 32 or args.draws < 1 or min(args.rows) < 1:
        raise ValueError(
            "Expected a width of at least 32 and positive draws and row counts"
        )
    if args.paired and (
        not args.fit or "candidate" not in args.methods or args.draws < 2
    ):
        raise ValueError(
            "Paired comparisons require --fit, candidate and at least two draws"
        )
    with (
        Path(args.out).open("x", newline="") if args.out else nullcontext(sys.stdout)
    ) as fp:
        writer = None
        for n in args.rows:
            for case in args.cases:
                records = {k: [] for k in args.methods}
                if args.paired:
                    records = {"clean": [], **records}
                    methods["clean"] = screen.select_columns
                for draw in range(args.start, args.start + args.draws):
                    data = example(case, draw, n, args.width)
                    if args.paired:
                        clean = example(case, draw, n, 32)
                        for i in (1, 2, 3):
                            np.testing.assert_array_equal(clean[i], data[i])
                    for key, series in records.items():
                        series.append(
                            measures(
                                clean if key == "clean" else data,
                                methods[key],
                                args.fit,
                                case,
                                args.cv,
                            )
                        )
                for key, rows in records.items():
                    values = {
                        "case": case,
                        "rows": n,
                        "width": 32 if key == "clean" else args.width,
                        "method": key,
                        "draws": args.draws,
                    }
                    for col in rows[0]:
                        arr = np.array([row[col] for row in rows])
                        values[col] = (
                            round(float(np.nanmean(arr)), 5)
                            if np.isfinite(arr).any()
                            else ""
                        )
                    if args.paired:
                        for col in ("pehe", "ate"):
                            diffs = np.array(
                                [
                                    b[col] - old[col]
                                    for b, old in zip(
                                        records["candidate"], rows, strict=True
                                    )
                                ]
                            )
                            values[f"candidate_minus_{col}"] = round(
                                float(diffs.mean()), 5
                            )
                            values[f"paired_se_{col}"] = round(
                                float(diffs.std(ddof=1) / math.sqrt(len(diffs))), 5
                            )
                    if writer is None:
                        writer = csv.DictWriter(
                            fp, fieldnames=values, lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(values)
                fp.flush()


def checks():
    """Standalone score illustration and permutation stress check."""

    def chance(n, rank):
        mu = 0.36 * math.sqrt(n) / 2

        def density(z):
            norm = math.exp(-0.5 * (z - mu) ** 2) / math.sqrt(2 * math.pi)
            return norm * bdtr(rank - 1, 192, 2 * ndtr(-abs(z)))

        return round(quad(density, -15, 15)[0], 3)

    for n in (192, 384, 576):
        print(n, chance(n, 1), chance(n, 3))
    reasons = Counter()
    for draw in range(96):
        rng = np.random.default_rng([832415, draw])
        n, p = rng.integers([38, 37], [380, 222])
        x = rng.normal(size=(n, p))
        x[:, ::7] = x[:, ::7] > 0.25
        x[:, 11::23] = 0.01
        x[:, 17] = x[:, 13] + 0.02 * x[:, 17]
        a = rng.binomial(1, expit(x[:, 0] + 0.7 * x[:, 3] - 0.4 * x[:, 4]))
        y = (
            x[:, 4]
            + 2 * x[:, 5]
            + (a - 0.5) * (0.7 * x[:, 18] - 0.3 * x[:, 4])
            + rng.normal(size=n)
        )
        if draw % 2:
            y = rng.binomial(1, expit(y))
        keep, reason = screen.select_columns(x, a, y)
        reasons[reason] += 1
        rows, cols = rng.permutation(n), rng.permutation(p)
        signs = rng.choice([-1.0, 1.0], size=p)
        xp = (x + rng.normal(size=p)) * signs * 10.0 ** rng.uniform(-120, 120, p)
        other, why = screen.select_columns(
            xp[rows][:, cols], 1 - a[rows], -3 * y[rows] + 1 + 7 * a[rows]
        )
        np.testing.assert_array_equal(other, keep[cols])
        if why != reason:
            raise AssertionError((draw, why, reason))
    print(dict(reasons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", nargs="+", type=int, default=[384])
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--draws", type=int, default=40)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["prototype", "joint", "candidate"],
        choices=variants(),
    )
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--cv", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--out", type=str)
    parser.add_argument("--checks", action="store_true")
    args = parser.parse_args()
    if args.checks:
        checks()
    else:
        run(args)
