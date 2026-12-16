"""Continuous validation laws. The training simulator does not call this module."""
from __future__ import annotations

from pathlib import Path
import numpy as np

DEFAULT_DESIGN = Path(__file__).resolve().parents[1] / "benchmarks" / "continuous_validation.json"
NOISE = ("gaussian", "student_t", "skewed")
VARIANCE = ("constant", "prognosis", "arm_and_prognosis")
EFFECTS = ("zero", "constant", "source", "threshold", "interaction")


def designs(config, index=0, *, generator_code=0, tabular=False):
    """Rotate nine noise/variance pairs. Every three draws cover all three noise families."""
    if (config.get("schema") != "continuous_validation_v1"
            or config.get("estimand") != "conditional_mean_treated_minus_control"
            or sorted(config.get("noise", [])) != sorted(NOISE)
            or sorted(config.get("variance", [])) != sorted(VARIANCE)):
        raise ValueError("Incompatible continuous validation design")
    rng = np.random.default_rng([int(config["seed"]), int(index), int(generator_code)])
    noise = rng.permutation(config["noise"]).tolist()
    variance = rng.permutation(config["variance"]).tolist()
    effects = config.get("tabular_effect_cycle", [])
    if len(effects) != 9 or set(effects) != set(EFFECTS):
        raise ValueError("Expected nine positions covering all continuous tabular effect families")
    # For 27 tabular draws, pair every noise/variance cell with three distinct
    # positions in the effect cycle. Shuffle patient-independent factors only.
    grid = []
    for block in range(3 if tabular else 1):
        order = rng.permutation(3)
        for shift in order:
            for j in rng.permutation(3):
                cell = dict(noise=noise[j], variance=variance[(j + shift) % 3])
                if tabular:
                    cell["effect"] = effects[int((3 * shift + j + block * 4) % 9)]
                grid.append(cell)
    return grid


def noise_sd(params, prognosis, arm):
    """Conditional standard deviation. Prognosis is a pre-treatment structural score."""
    mode = params["variance"]
    x = np.tanh(np.asarray(prognosis, dtype=float))
    if mode == "constant":
        multiplier = np.ones_like(x)
    elif mode == "prognosis":
        multiplier = 1. + .65 * x
    elif mode == "arm_and_prognosis":
        multiplier = np.exp(.45 * x + .55 * (np.asarray(arm) - .5))
    else:
        raise ValueError("Unknown continuous variance pattern")
    return params["noise_sd"] * multiplier


def sample_outcome(mu0, mu1, treatment, prognosis, params, rng):
    """Add independent mean-zero noise with analytic variance one before scaling."""
    n = len(treatment)
    distribution = params["noise"]
    if distribution == "gaussian":
        z = rng.normal(size=n)
    elif distribution == "student_t":
        z = rng.standard_t(4., size=n) / np.sqrt(2.)
    elif distribution == "skewed":
        sigma = .85
        z = np.expm1(sigma * rng.normal(size=n) - .5 * sigma**2) / np.sqrt(np.expm1(sigma**2))
    else:
        raise ValueError("Unknown continuous noise distribution")
    return np.where(treatment, mu1, mu0) + noise_sd(params, prognosis, treatment) * z


def simulate_study(study, rng, *, design):
    """Keep an assigned program's patients and assignment. Map its risk surfaces to continuous means.

    Each patient's truth depends only on that patient's structural scores and
    fixed study parameters. Changing the other patients leaves it unchanged.
    All stochastic variation in observations comes after the two means.
    """
    if study["meta"].get("outcome_type", "binary") != "binary":
        raise ValueError("Continuous validation requires a binary source program")
    p0 = np.asarray(study["true_y0"], dtype=float)
    p1 = np.asarray(study["true_y1"], dtype=float)
    x = 2 * p0 - 1.
    d = np.tanh(4 * (p1 - p0))
    origin = float(rng.uniform(-20., 80.))
    unit = float(np.exp(rng.uniform(np.log(.4), np.log(25.))))
    sign = float(rng.choice([-1., 1.]))
    amp = sign * float(rng.uniform(.25, .85))
    cut = float(rng.uniform(-.4, .4))
    mu0 = origin + unit * (1.8 * x + .4 * np.sin(4 * x))
    effect = design["effect"]
    if effect == "zero":
        contrast = np.zeros_like(x)
    elif effect == "constant":
        contrast = np.full_like(x, amp)
    elif effect == "source":
        contrast = amp * d
    elif effect == "threshold":
        contrast = amp * np.where(x > cut, 1., -.5)
    elif effect == "interaction":
        contrast = amp * (np.sin(np.pi * x) + x * d)
    else:
        raise ValueError("Unknown continuous effect pattern")
    mu1 = mu0 + unit * contrast
    law = dict(**design, version=1, location=origin, unit=unit, amplitude=amp, threshold=cut,
               noise_sd=unit * float(rng.uniform(.35, 1.1)))
    y = sample_outcome(mu0, mu1, study["t"], x, law, rng)
    meta = dict(study["meta"], outcome_type="continuous", continuous=law,
                is_null_hte=bool(np.std(mu1 - mu0) <= unit * 1e-7))
    return {**study, "meta": meta, "y": y, "true_y0": mu0, "true_y1": mu1, "true_ite": mu1 - mu0}
