"""Rotate a block of measurements to find axes concentrated at two levels.

Use pretreatment vectors from the context only. Starting from approximate
independent components, optimize the squared quantization error over
orthogonal maps and per-coordinate two-centre fits. The default output is
the full continuous vector. No selected component or sign is required.
"""

from dataclasses import dataclass

import numpy as np

from oci.estimator_lab import basis


def matrix(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected finite patient measurements")
    return x


@dataclass(frozen=True)
class Cuts:
    low: np.ndarray
    high: np.ndarray
    loss: np.ndarray
    relative: np.ndarray

    def assign(self, x):
        x = matrix(x)
        if x.shape[1] != len(self.low):
            raise ValueError("incompatible measurement width")
        return np.where(x > 0.5 * (self.low + self.high), self.high, self.low)


def levels(v):
    """Least-squares two-level approximation to each column.

    A minimizer is a split of the sorted observations. For a split after j,
    the reduction in squared error is n * C[j]**2 / (j*(n-j)), where C is the
    cumulative sum of centred observations. No fixed frequency or sign.
    """
    x = matrix(v)
    n, d = x.shape
    if n < 2:
        raise ValueError("insufficient observations for two levels")
    mu = x.mean(0)
    low = mu.copy()
    high = mu.copy()
    j = np.arange(1, n, dtype=float)
    for start in range(0, d, 64):
        span = slice(start, start + 64)
        a = (x[:, span] - mu[span]).T.copy()
        a.sort(axis=1)
        c = np.cumsum(a, axis=1)[:, :-1]
        i = np.argmax(c**2 / (j * (n - j)), axis=1)
        m = c[np.arange(len(a)), i]
        low[span] += m / (1 + i)
        high[span] -= m / (n - 1 - i)
    mean_pred = np.where(x > 0.5 * (low + high), high, low)
    loss = ((x - mean_pred) ** 2).mean(0)
    relative = loss / np.maximum(1.0e-30, x.var(0))
    return Cuts(low, high, loss, relative)


@dataclass(frozen=True)
class Axes:
    center: np.ndarray
    rotation: np.ndarray
    cuts: Cuts
    initial: np.ndarray
    history: np.ndarray

    def apply(self, values, *, start=False, merge=False):
        """The optional merge restores ties on nearly exact two-level axes."""
        x = matrix(values)
        if x.shape[1] != len(self.center) or (start and merge):
            raise ValueError("incompatible input or transformation")
        u = self.initial if start else self.rotation
        v = (x - self.center) @ u
        if merge:
            exact = (self.cuts.relative < 1.0e-9) & (
                self.cuts.high - self.cuts.low > 1.0e-9
            )
            v[:, exact] = self.cuts.assign(v)[:, exact]
        return v


def initialize(z, steps):
    """Symmetric FastICA on whitened vectors, returned to an orthogonal map."""
    n, p = z.shape
    block = basis.whiten(z, n)
    if block.shape[1] != p:
        raise ValueError("need a full rank patient block")
    sources, _ = basis.sources(block, n, iterations=steps)
    # The polar factor aligns in the input metric rather than the whitened one.
    return basis.polar(z.T @ sources)


def fit(x, *, updates=20, start_steps=36, tolerance=1.0e-9):
    x = matrix(x)
    n, p = x.shape
    if n <= p or min(updates, start_steps) < 0 or not 0 <= tolerance <= 1:
        raise ValueError(
            "need more patients than dimensions and valid iteration settings"
        )
    center = x.mean(0)
    z = x - center
    initial = initialize(z, start_steps)
    rotation = initial.copy()
    state = z @ rotation
    scale = np.square(z).sum() / n
    cuts = levels(state)
    history = [cuts.loss.sum() / scale]
    for _ in range(updates):
        chosen = cuts.assign(state)
        rotation = basis.polar(z.T @ chosen)
        state = z @ rotation
        cuts = levels(state)
        history.append(cuts.loss.sum() / scale)
        change = history[-2] - history[-1]
        if change < -2.0e-11:
            raise ArithmeticError("two-level criterion increased")
        if change <= tolerance:
            break
    return Axes(center, rotation, cuts, initial, np.array(history))


@dataclass(frozen=True)
class Checked:
    """Axes selected by concentration in a held-out part of the same study."""

    axes: Axes
    n_selected: int
    n_exact: int
    confirm: np.ndarray


def standardize_columns(x):
    return x / np.maximum(np.linalg.norm(x, axis=0), 1.0e-20)


def skew_rotation(z, steps=25):
    """One update per direction, followed by symmetric orthogonalization.

    The squared activation emphasizes skewness. Its derivative has mean
    zero on centered data. It complements the odd tanh activation.
    """
    n, p = z.shape
    start = np.random.default_rng(710).normal(size=(min(n, 2 * p), p))
    rot = basis.polar(z[: len(start)].T @ start)
    for _ in range(steps):
        rot = basis.polar(z.T @ (z @ rot) ** 2 / n)
    return rot


def whitener(x):
    value, vector = np.linalg.eigh(x.T @ x / len(x))
    if value[0] <= max(1.0e-12, 1.0e-7 * value[-1]):
        raise ValueError("need a full rank patient block")
    return vector / np.sqrt(value)


def polish(z, starts, updates):
    """Alternating two-means and linear regression, separately on each axis.

    z is centered with z.T @ z / n equal to identity. Each step chooses
    the best binary split of the current projection, then the best linear
    predictor of that binary vector. Components may become collinear.
    """
    coeff = standardize_columns(starts)
    for _ in range(updates):
        state = z @ coeff
        cuts = levels(state)
        coeff = standardize_columns(z.T @ cuts.assign(state) / len(z))
    return coeff


def choose(directions, quality, *, cutoff=0.20):
    """Retain concentrated directions with little overlap with earlier ones."""
    d = directions.shape[0]
    kept = []
    q = np.zeros((d, d))
    for j in np.argsort(quality, kind="stable"):
        if len(kept) == d or quality[j] > cutoff:
            break
        w = directions[:, j]
        v = q[:, : len(kept)]
        u = w - v @ (v.T @ w)
        size = np.linalg.norm(u)
        if size * size >= 0.8:
            q[:, len(kept)] = u / size
            kept.append(j)
    return np.asarray(kept, dtype=int)


def fill(selected, initial):
    """Use the best-concentrated measurements first. Keep an orthogonal completion."""
    d = initial.shape[1]
    if selected.shape[1] == 0:
        return initial.copy()
    # The remaining directions come from projecting the initial frame onto
    # the orthogonal complement. Pivot away from nearly duplicate columns.
    from scipy.linalg import qr

    q, _ = np.linalg.qr(selected)
    if q.shape[1] == d:
        return q
    v = initial - q @ (q.T @ initial)
    _, _, idx = qr(v, mode="economic", pivoting=True)
    result, _ = np.linalg.qr(np.column_stack([q, initial[:, idx[: d - q.shape[1]]]]))
    return result


def checked(x, *, updates=6, cutoff=0.20, initial=None):
    """Find two-level directions without seeing the assignment or outcome.

    Hold out one quarter to check each direction's two-level fit. This is a
    predictive screen with no inferential significance guarantee. Refit the
    accepted directions with all context covariates before final rotation.
    """
    x = matrix(x)
    n, d = x.shape
    m = n * 3 // 4
    if m <= d or n - m < 4 or updates < 0 or not 0 <= cutoff <= 1:
        raise ValueError("not enough context or invalid settings")
    perm = np.random.default_rng(824193).permutation(n)
    fit = x[perm[:m]]
    mean = fit.mean(0)
    w = whitener(fit - mean)
    z = (fit - mean) @ w
    src, _ = basis.sources(z, m)
    start = np.column_stack([basis.polar(z.T @ src), skew_rotation(z)])
    coeff = polish(z, start, updates)
    train = z @ coeff
    cuts = levels(train)
    rotation = w @ coeff
    held = (x[perm[m:]] - mean) @ rotation
    pred = cuts.assign(held)
    quality = np.mean((held - pred) ** 2, axis=0) / np.maximum(held.var(0), 1.0e-14)
    ix = choose(standardize_columns(rotation), quality, cutoff=cutoff)
    center = x.mean(0)
    v = x - center
    if initial is None:
        initial = initialize(v, 36)
    elif initial.shape != (d, d) or not np.allclose(
        initial.T @ initial, np.eye(d), atol=1.0e-9
    ):
        raise ValueError("unexpected initial orientation")
    selected = np.empty((d, 0))
    if len(ix):
        w = whitener(v)
        z = v @ w
        coeff = polish(z, z.T @ (v @ rotation[:, ix]) / n, updates)
        selected = standardize_columns(w @ coeff)
        # A refit can coalesce final directions. Test independence again.
        second = choose(selected, quality[ix], cutoff=cutoff)
        selected = selected[:, second]
        ix = ix[second]
    rot = fill(selected, initial)
    cuts = levels(v @ rot)
    ans = Axes(center, rot, cuts, initial, np.empty(0))
    return Checked(
        ans, len(ix), int(np.sum(cuts.relative < 1.0e-9)), quality[ix].copy()
    )
