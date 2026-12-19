"""Independent, unsealed follow-up stress tests. Only the Study crosses the fit boundary."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import Study

from .development import Example

SCENARIOS = ("observed", "arm", "simple", "pair", "switch", "weak", "hidden")
POLICIES = ("randomized", "selected")


@dataclass(frozen=True)
class Case:
    query: Example
    factual_mean: np.ndarray
    complete: np.ndarray


def restrict(rates, widths):
    """Integrate a piecewise exponential survivor exactly in unit time."""
    mass = rates * widths
    entered = np.exp(-np.cumsum(mass, axis=-1) + mass)
    portions = np.divide(
        -np.expm1(-mass),
        rates,
        out=np.broadcast_to(widths, rates.shape).copy(),
        where=rates > 0,
    )
    return (entered * portions).sum(-1)


def time_draw(exponential, rates, widths):
    """Invert the event clock. The return is truncated at the horizon."""
    mass = rates * widths
    rest = exponential[..., None] - (mass.cumsum(-1) - mass)
    elapsed = np.divide(
        rest, rates, out=np.broadcast_to(widths, rest.shape).copy(), where=rates > 0
    )
    parts = np.where(rest <= 0, 0.0, np.minimum(widths, elapsed))
    return np.where(exponential >= mass.sum(-1), 1.0, np.minimum(1.0, parts.sum(-1)))


def loss_rates(arm, mode, primary, interaction, hidden, shape, direction):
    if mode == "observed":
        return np.zeros((len(arm), len(shape)))
    sign = 2 * arm[:, None] - 1
    x = primary[:, None]
    side = direction * sign
    base = 0.7 + 0.2 * sign
    if mode == "arm":
        return base * shape
    if mode == "simple":
        return (0.11 + 1.55 * expit(3.5 * side * x + 0.4 * sign)) * shape
    if mode == "pair":
        return (
            0.1 + 1.65 * expit(3.8 * side * interaction[:, None] + 0.3 * sign)
        ) * shape
    if mode == "switch":
        moving = np.array([1.0, 1.0, -1.0, -1.0])
        return (0.10 + 1.65 * expit(4.1 * side * x * moving + 0.3 * sign)) * shape
    if mode == "weak":
        return (0.12 + 4.65 * expit(7 * side * x - 3.25)) * shape
    if mode == "hidden":
        return (0.08 + 1.87 * expit(3.8 * side * hidden[:, None] + 0.6 * x)) * shape
    raise ValueError("unknown loss mechanism")


def generate(rep, n, policy, scenario, *, nq=1024, p=32):
    if (
        n < 100
        or nq < 1
        or p < 8
        or policy not in POLICIES
        or scenario not in SCENARIOS
    ):
        raise ValueError("invalid case")
    # Independent streams for parameters and patient variables. The follow-up
    # scenarios share patients, random clocks and observed treatment.
    rng = np.random.default_rng([876150, rep])
    draw = np.random.default_rng([971203, rep, n, nq, p])
    m = n + nq
    x = draw.normal(size=(m, p))
    # Draw the measurement type independently of the effect law.
    if rng.random() < 0.5:
        x[:, 0] = np.where(x[:, 0] > 0, 1.0, -1.0)
    u = np.tanh(x[:, 0] * 1.1)
    v = np.sign(x[:, 1] * x[:, 2])
    w = np.sign(x[:, 3] * x[:, 4] * x[:, 5])
    h = draw.choice([-1.0, 1.0], m)
    base = rng.uniform(-0.78, 0.78)
    arms = np.arange(2)
    chance = expit(
        base + rng.uniform(0.52, 1.3) * u + rng.uniform(-0.8, 0.8) * v + 0.45 * x[:, 7]
    ).clip(0.06, 0.94)
    ps = chance[:n] if policy == "selected" else chance[:n].mean()
    a = (draw.random(n) < ps).astype(int)
    widths = np.diff(
        np.r_[
            0.0,
            rng.uniform(0.12, 0.23),
            rng.uniform(0.36, 0.49),
            rng.uniform(0.58, 0.81),
            1.0,
        ]
    )
    step = np.array([-1.0, -0.25, 0.55, 1.0])
    level = rng.uniform(-0.62, 0.68, 4)
    main = u[:, None] * (rng.uniform(0.6, 1.08) + rng.uniform(-0.35, 0.35) * step)
    common = v[:, None] * (rng.uniform(0.48, 0.85) + rng.uniform(-0.26, 0.26) * step)
    base_log = level + main + common + 0.2 * x[:, [6]]
    size = rng.uniform(0.3, 1.15)
    offset = rng.choice([-1, 1]) * rng.uniform(0.08, 0.59)
    slope = rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.77)
    law = ("zero", "relative", "one", "triple")[rep % 4]
    effect = np.zeros((m, 4))
    if law != "zero":
        effect[:] = offset + slope * step
    if law == "one":
        effect += size * np.tanh(x[:, [3]])
    elif law == "triple":
        effect += size * w[:, None]
    # The hidden binary variable is independent of measured X and treatment.
    # It affects the event in every setting, so the true observed-X mean is
    # identical for all censoring alternatives. Only the hidden case uses it
    # in the censoring equation.
    latent = rng.uniform(0.52, 0.91) * (1.0 - 0.17 * step)
    eta = base_log[:, None, :] + effect[:, None, :] * arms[None, :, None]
    truth = 0.5 * (
        restrict(np.exp(eta + latent), widths) + restrict(np.exp(eta - latent), widths)
    )
    ir = (np.arange(n), a)
    rates = np.exp(eta[ir] + h[:n, None] * latent)
    shape = rng.uniform(0.55, 1.6, 4)
    shape /= shape @ widths
    # Direction varies independently of the effect family.
    direction = rng.choice([-1.0, 1.0])
    g = loss_rates(a, scenario, u[:n], v[:n], h[:n], shape, direction)
    t = time_draw(draw.exponential(size=n), rates, widths)
    c = time_draw(draw.exponential(size=n), g, widths)
    y = np.minimum(t, c)
    event = (t <= c) & (t < 1.0)
    horizon = float(rng.choice([180, 365, 730, 1095, 1825]))
    order = rng.permutation(p)
    # Permute feature positions. No position or label describes the parents.
    study = Study(x[:n, order], a, horizon * y, x[n:, order], "rmst", event, horizon)
    labels = {
        "rep": rep,
        "n": n,
        "p": p,
        "scenario": scenario,
        "policy": policy,
        "law": law,
        "direction": int(direction),
        "horizon": horizon,
        "gmin": float(np.exp(-(g @ widths)).min()),
        "lost": float(np.mean(c < t)),
        "fraction": float(a.mean()),
    }
    return Case(Example(study, truth[n:] * horizon, horizon, labels), truth[ir], t)
