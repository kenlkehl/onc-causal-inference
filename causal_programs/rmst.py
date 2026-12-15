"""Single-event survival experiments with exact piecewise-exponential RMST targets.

All public simulation quantities use days. Censoring is a separate observation
process. No realized times or treatment assignments enter the arm means.
"""
from __future__ import annotations

import numpy as np

HORIZONS = (180, 365, 730)
PATTERNS = ("exponential", "weibull", "delayed", "waning", "crossing")
CENSORING = ("complete", "administrative", "independent", "differential", "covariate")
# Integrate Weibull survival after t = h*x**3 to resolve early events.
_nodes, _weights = np.polynomial.legendre.leggauss(48)
_X = (_nodes + 1) / 2
_W = _weights * 1.5 * _X**2


def horizon_days(value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError("RMST requires a numeric horizon_days")
    if not np.isfinite(value) or value <= 0:
        raise ValueError("horizon_days must be finite and positive")
    return float(value)


def draw_parameters(rng, *, horizon=None, pattern=None, censoring=None, held_out=False):
    """Sample the event law before the censoring law. Store the entire law for replay."""
    h = horizon_days(rng.choice(HORIZONS) if horizon is None else horizon)
    pattern = str(rng.choice(PATTERNS)) if pattern is None else pattern
    if pattern not in PATTERNS:
        raise ValueError(f"Unsupported RMST pattern {pattern}")
    # Change points have physical times independent of the realized follow-up.
    change = float(rng.uniform(40, 150) if not held_out else rng.uniform(25, 170))
    shape = float(rng.uniform(0.65, 2.0)) if pattern == "weibull" else 1.0
    early, late = {
        "exponential": (1., 1.), "weibull": (1., 1.), "delayed": (0., 1.),
        "waning": (1., 0.), "crossing": (-0.7, 1.2),
    }[pattern]
    # Validation permits a secular hazard change as well as a treatment change.
    drift = float(rng.uniform(0.4, 1.9)) if held_out and pattern in PATTERNS[2:] else 1.
    scale = float(np.exp(rng.uniform(np.log(140.), np.log(1250.))))
    censoring = str(rng.choice(CENSORING)) if censoring is None else censoring
    if censoring not in CENSORING:
        raise ValueError(f"Unsupported censoring {censoring}")
    return dict(estimand="rmst", horizon_days=h, time_unit="days", time_origin="treatment_index",
                endpoint="single_absorbing_event", version=1, pattern=pattern, change_day=change,
                shape=shape, scale_days=scale, early=early, late=late, drift=drift,
                censoring=censoring, censor_scale_days=float(rng.uniform(550., 2500.)),
                censor_arm=float(rng.choice([-1., 1.]) * rng.uniform(0.45, 1.4)))


def _rates(eta, effect, params):
    base = np.asarray(eta, dtype=np.float64)
    effect = np.asarray(effect, dtype=np.float64)
    scale = params["scale_days"]
    early = np.exp(np.clip(base + params["early"] * effect, -6., 6.)) / scale
    late = params["drift"] * np.exp(np.clip(base + params["late"] * effect, -6., 6.)) / scale
    return early, late


def arm_mean(eta, effect, params):
    """E[min(T,h)] in days. effect is zero under control."""
    h = horizon_days(params["horizon_days"])
    r1, r2 = _rates(eta, effect, params)
    if params["pattern"] == "weibull":
        power = params["shape"]
        z = r1 * params["scale_days"] * (h / params["scale_days"]) ** power
        return h * sum(w * np.exp(-z * (x ** (3 * power))) for x, w in zip(_X, _W))
    cut = min(h, params["change_day"])
    return -np.expm1(-r1 * cut) / r1 + np.exp(-r1 * cut) * (-np.expm1(-r2 * (h - cut)) / r2)


def event_times(eta, effect, params, exponential):
    """Invert the same integrated hazard used to compute the arm means."""
    z = np.asarray(exponential, dtype=np.float64)
    r1, r2 = _rates(eta, effect, params)
    if params["pattern"] == "weibull":
        scale = params["scale_days"]
        return scale * (z / (r1 * scale)) ** (1. / params["shape"])
    cut = params["change_day"]
    return np.where(z <= r1 * cut, z / r1, cut + (z - r1 * cut) / r2)


def observe(times, censor, horizon):
    h = horizon_days(horizon)
    t, c = np.broadcast_arrays(np.asarray(times, dtype=float), np.asarray(censor, dtype=float))
    if not (np.all(t > 0) and np.all(c > 0)):
        raise ValueError("Event and censoring times must be positive")
    return np.minimum(np.minimum(t, c), h), ((t <= c) & (t <= h)).astype(np.int8)


def sample_followup(eta, effect, treatment, params, rng):
    """Generate factual follow-up. Conditional dropout uses baseline prognosis and arm."""
    a = np.asarray(treatment, dtype=float)
    t = event_times(eta, a * effect, params, np.maximum(rng.exponential(size=len(a)), 1e-12))
    mode = params["censoring"]
    if mode == "complete":
        c = np.inf
    elif mode == "administrative":
        c = rng.uniform(90., 1100., size=len(a))
    elif mode in ("independent", "differential", "covariate"):
        log_rate = 0. if mode == "independent" else params["censor_arm"] * (a - 0.5)
        if mode == "covariate":
            log_rate += 0.9 * np.tanh(eta)
        c = np.maximum(rng.exponential(size=len(a)), 1e-12) * params["censor_scale_days"] * np.exp(-log_rate)
    else:
        raise ValueError(f"Unknown censoring process {mode}")
    return observe(t, c, params["horizon_days"])


def simulate_study(study, rng, *, params=None, normalized=False):
    """Reuse pretreatment covariates, assignment and structural scores from a binary study.

    The model consumes fractions of the horizon. Benchmark exports retain days.
    """
    meta = dict(study.get("meta", {}))
    if meta.get("outcome_type", "binary") != "binary":
        raise ValueError("An RMST draw requires a binary source study")
    params = draw_parameters(rng) if params is None else dict(params)
    h = horizon_days(params["horizon_days"])
    def logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-5, 1 - 1e-5)
        return np.log(p) - np.log1p(-p)
    score = logit(study["true_y0"])
    contrast = logit(study["true_y1"]) - score
    # Fixed transformations avoid changing a patient's truth with the query mix.
    eta = 2.5 * np.tanh(score / 3.)
    effect = 1.8 * np.tanh(contrast / 1.8)
    m0 = arm_mean(eta, 0., params)
    m1 = arm_mean(eta, effect, params)
    y, event = sample_followup(eta, effect, study["t"], params, rng)
    unit = h if normalized else 1.
    cast = np.float32 if normalized else np.float64
    meta.update(outcome_type="rmst", horizon_days=h, scale="fraction_of_horizon" if normalized else "days",
                rmst=params, source_is_null_hte=meta.get("is_null_hte"),
                is_null_hte=bool(np.std(m1 - m0) <= h * 1e-7),
                event_rate_realized=float(event.mean()))
    return {**study, "y": (y / unit).astype(cast), "time": (y / unit).astype(cast),
            "event": event.astype(np.float32), "true_y0": (m0 / unit).astype(cast),
            "true_y1": (m1 / unit).astype(cast), "true_ite": ((m1 - m0) / unit).astype(cast), "meta": meta}
