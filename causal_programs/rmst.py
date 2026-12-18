"""Single-event survival experiments with exact piecewise-exponential RMST targets.

All public simulation quantities use days. Censoring is a separate observation
process. No realized times or treatment assignments enter the arm means.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HORIZONS = (180, 365, 730)
PATTERNS = ("exponential", "weibull", "delayed", "waning", "crossing")
CENSORING = ("complete", "administrative", "independent", "differential", "covariate")
SENSITIVITY_CENSORING = ("informative",)
ALL_CENSORING = (*CENSORING, *SENSITIVITY_CENSORING)
DEFAULT_DESIGN = Path(__file__).resolve().parents[1] / "benchmarks/rmst_validation.json"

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


def designs(config, index=0, *, generator_code: int = 0):
    """Permute a full factorial block. Rotate draws across independent worlds and generators."""
    if (
        config["schema"] != "rmst_validation_v1"
        or config["estimand"] != "rmst_treated_minus_control_days"
        or config["time_origin"] != "treatment_index"
        or config["endpoint"] != "single_absorbing_event"
    ):
        raise ValueError("Incompatible RMST design")
    if not set(config["patterns"]) <= set(PATTERNS) or not set(config["censoring"]) <= set(ALL_CENSORING):
        raise ValueError("Unknown event or observation process")
    for key in ("horizons_days", "patterns", "censoring"):
        if not config[key] or len(set(config[key])) != len(config[key]):
            raise ValueError(f"Empty or duplicate RMST design values in {key}")
    # Even small corpora see each horizon once per block of three draws.
    seed_parts = [int(config["seed"]), int(index)]
    if int(generator_code) != 0:
        seed_parts.append(int(generator_code))
    rng = np.random.default_rng(seed_parts)
    blocks = []
    for h in config["horizons_days"]:
        block = [
            dict(horizon=horizon_days(h), pattern=p, censoring=c)
            for p in config["patterns"]
            for c in config["censoring"]
        ]
        rng.shuffle(block)
        blocks.append(block)
    return [group[i] for group in zip(*blocks, strict=True) for i in rng.permutation(len(blocks))]


def draw_parameters(rng, *, horizon=None, pattern=None, censoring=None, held_out=False):
    """Sample the event law before the censoring law. Store the entire law for replay."""
    h = horizon_days(rng.choice(HORIZONS) if horizon is None else horizon)
    pattern = str(rng.choice(PATTERNS)) if pattern is None else pattern
    if pattern not in PATTERNS:
        raise ValueError(f"Unsupported RMST pattern {pattern}")
    # Change points scale proportionally with the horizon so delayed/waning/crossing
    # regimes remain meaningful across 180, 365, and 730 days while remaining independent
    # of realized follow-up.
    change = float(rng.uniform(0.18 * h, 0.55 * h) if not held_out else rng.uniform(0.12 * h, 0.60 * h))
    shape = float(rng.uniform(0.65, 2.0)) if pattern == "weibull" else 1.0
    early, late = {
        "exponential": (1., 1.), "weibull": (1., 1.), "delayed": (0., 1.),
        "waning": (1., 0.), "crossing": (-0.7, 1.2),
    }[pattern]
    # Validation permits a secular hazard change as well as a treatment change.
    drift = float(rng.uniform(0.4, 1.9)) if held_out and pattern in PATTERNS[2:] else 1.
    scale = float(np.exp(rng.uniform(np.log(140.), np.log(1250.))))
    censoring = str(rng.choice(CENSORING)) if censoring is None else censoring
    if censoring not in ALL_CENSORING:
        raise ValueError(f"Unsupported censoring {censoring}")
    return dict(estimand="rmst", horizon_days=h, time_unit="days", time_origin="treatment_index",
                endpoint="single_absorbing_event", version=2, pattern=pattern, change_day=change,
                shape=shape, scale_days=scale, early=early, late=late, drift=drift,
                censoring=censoring, censor_scale_days=float(rng.uniform(550., 2500.)),
                censor_arm=float(rng.choice([-1., 1.]) * rng.uniform(0.45, 1.4)),
                # For source studies with a constant but nonzero link-scale effect,
                # mix true nulls and uniform log-hazard shifts, fixed before sampling patients.
                homogeneous_log_hr=(0.0 if rng.random() < 0.5 else
                                    float(rng.choice([-1., 1.]) * rng.uniform(0.15, 0.8))))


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


def sample_followup(eta, effect, treatment, params, rng, *, censor_score=None):
    """Generate factual follow-up.

    Under ``censoring='covariate'``, censoring depends on arm and ``censor_score`` (which
    callers on partial-modality benchmarks supply from strictly *observed* pretreatment
    covariates so conditional independence ``C _|_ T | (A, X_obs)`` holds). Under ``censoring='informative'``
    (MNAR sensitivity), censoring always depends on the true latent prognostic score ``eta``.
    """
    a = np.asarray(treatment, dtype=float)
    t = event_times(eta, a * effect, params, np.maximum(rng.exponential(size=len(a)), 1e-12))
    mode = params["censoring"]
    if mode == "complete":
        c = np.inf
    elif mode == "administrative":
        c = rng.uniform(90., 1100., size=len(a))
    elif mode in ("independent", "differential", "covariate", "informative"):
        log_rate = np.zeros(len(a), dtype=np.float64) if mode == "independent" else params["censor_arm"] * (a - 0.5)
        if mode == "covariate":
            score = np.asarray(censor_score, dtype=np.float64)
            if score.shape != a.shape or not np.isfinite(score).all():
                raise ValueError("Covariate censoring requires a finite observed score per patient")
            log_rate = log_rate + 0.9 * np.tanh(score)
        elif mode == "informative":
            log_rate = log_rate + 0.9 * np.tanh(np.asarray(eta, dtype=np.float64))
        c = np.maximum(rng.exponential(size=len(a)), 1e-12) * params["censor_scale_days"] * np.exp(-log_rate)
    else:
        raise ValueError(f"Unknown censoring process {mode}")
    return observe(t, c, params["horizon_days"])


def observed_censor_score(x, missing=None, roles=None, *, reference=None):
    """Dropout driver from observed baseline measurements on comparable scales.

    Source training generators calibrate their synthetic population before the
    split. For validation, pass an independent, column-aligned reference draw
    so that adding patients never changes another patient's score. Masked
    values, treatment and outcomes never contribute to the calibration.
    """
    x = np.asarray(x)
    if x.ndim != 2 or not x.shape[1]:
        raise ValueError("Covariate censoring requires observed baseline columns")
    idx = np.flatnonzero(np.isin(roles, [2, 3, 5]))[:4] if roles is not None else []
    if not len(idx):
        idx = np.arange(min(4, x.shape[1]))
    display = x[:, idx].astype(np.float64)
    if missing is not None:
        display[np.asarray(missing)[:, idx] > 0] = np.nan
    ref = display if reference is None else np.asarray(reference)[:, idx].astype(np.float64)
    ok = np.isfinite(ref)
    counts = np.maximum(1, ok.sum(axis=0))
    center = np.where(ok, ref, 0.).sum(axis=0) / counts
    sd = np.sqrt((np.where(ok, ref - center, 0.) ** 2).sum(axis=0) / counts)
    # A constant or singly observed reference column has no identifiable scale.
    # Center it as usual and do not inject its arbitrary units into censoring.
    z = np.divide(display - center, sd, out=np.zeros_like(display), where=sd > 1e-8)
    return np.where(np.isfinite(display), np.tanh(z), 0.).sum(axis=1) / np.sqrt(len(idx))


def _recompute_rmst_roles(roles, *, constant_coefficient, baseline_roles=None):
    """Use the shared treatment, baseline prognosis and coefficient ontology.

    A common log HR can yield heterogeneous days gained. Only actual changes
    to the hazard coefficient warrant structural modifier labels. Removing
    that slot restores the original assignment and baseline memberships.
    """
    out = np.asarray(roles, dtype=np.int64).copy()
    if not constant_coefficient:
        return out
    if baseline_roles is not None:
        baseline = np.asarray(baseline_roles, dtype=np.int64)
        if baseline.shape != out.shape or not np.isin(baseline, [0, 1, 2, 3]).all():
            raise ValueError("Expected one baseline role (0–3) per source feature")
        return baseline.copy()
    # Legacy generators have already removed modifiers for a constant
    # coefficient. Older inputs may only carry the coarse six-class labels.
    out[out == 5] = 3
    out[out == 4] = 0
    return out


def structural_scores(study):
    """Baseline and structural contrast before the survival law is applied."""
    meta = dict(study.get("meta", {}))
    src_otype = meta.get("outcome_type", "binary")
    if src_otype not in ("binary", "survival"):
        raise ValueError("An RMST draw requires a binary or survival source study")
    if src_otype == "binary":
        def logit(p):
            p = np.clip(np.asarray(p, dtype=float), 1e-5, 1 - 1e-5)
            return np.log(p) - np.log1p(-p)
        score = logit(study["true_y0"])
        contrast = logit(study["true_y1"]) - score
    else:
        score = np.asarray(study["true_y0"], dtype=float)
        contrast = np.asarray(study["true_y1"], dtype=float) - score

    if study.get("_conversion_effect") is not None:
        contrast = np.asarray(study["_conversion_effect"], dtype=np.float64)
        if contrast.shape != score.shape or not np.isfinite(contrast).all():
            raise ValueError("Expected one finite source treatment coefficient per patient")
    return 2.5 * np.tanh(score / 3.), 1.8 * np.tanh(contrast / 1.8)


def structural_effect(contrast, meta, params):
    """Preserve exact nulls and restore a common coefficient only when appropriate."""
    source_is_null = bool(meta.get("is_null_hte", False))
    if "controlled_log_hr" in params:
        if params["pattern"] not in ("exponential", "weibull") or not np.isfinite(params["controlled_log_hr"]):
            raise ValueError("A controlled log HR requires a finite value and a PH pattern")
        effect = np.full_like(contrast, float(params["controlled_log_hr"]))
    elif not np.any(contrast):
        effect = np.zeros_like(contrast)
    elif source_is_null:
        # A homogeneous link-scale treatment effect can modify absolute time gained.
        # Preserve true zero contrasts above, including all explicit null programs.
        effect = np.full_like(contrast, float(params.get("homogeneous_log_hr", 0.0)))
    else:
        effect = contrast
    return effect


def followup_fraction(time, event, horizon):
    """Preserve lack of support when a censor just before the horizon rounds up."""
    t = np.asarray(time, dtype=np.float64)
    fraction = np.clip(t / horizon, 1e-7, 1.).astype(np.float32)
    early = (np.asarray(event) == 0) & (t < horizon)
    return np.where(early, np.minimum(fraction, np.nextafter(np.float32(1), np.float32(0))), fraction)


def simulate_study(study, rng, *, params=None, normalized=False, censor_score=None):
    """Reuse pretreatment covariates, assignment and structural scores from a binary or Cox study.

    The model consumes fractions of the horizon. Benchmark exports retain days.
    """
    meta = dict(study.get("meta", {}))
    eta, contrast = structural_scores(study)
    params = draw_parameters(rng) if params is None else dict(params)
    h = horizon_days(params["horizon_days"])

    effect = structural_effect(contrast, meta, params)
    m0 = arm_mean(eta, 0., params)
    m1 = arm_mean(eta, effect, params)
    if params["censoring"] == "covariate" and censor_score is None:
        censor_score = observed_censor_score(study.get("X"), study.get("M"), study.get("roles"))
    y, event = sample_followup(eta, effect, study["t"], params, rng, censor_score=censor_score)
    unit = h if normalized else 1.
    cast = np.float32 if normalized else np.float64
    is_null_rmst = bool(np.std(m1 - m0) <= h * 1e-7)
    params["effect_structure"] = ("zero" if not np.any(effect) else
                                  "homogeneous" if np.ptp(effect) < 1e-7 else "heterogeneous")
    meta.update(outcome_type="rmst", horizon_days=h, scale="fraction_of_horizon" if normalized else "days",
                rmst=params, source_is_null_hte=meta.get("is_null_hte"),
                is_null_hte=is_null_rmst, ite_sd_days=float(np.std(m1 - m0)),
                event_rate_realized=float(event.mean()))
    meta["is_constant_cate"] = is_null_rmst
    meta["is_structural_constant"] = params["effect_structure"] != "heterogeneous"
    observed = followup_fraction(y, event, h) if normalized else y.astype(cast)
    out = {**study, "y": observed, "time": observed.copy(),
           "event": event.astype(np.float32), "true_y0": (m0 / unit).astype(cast),
           "true_y1": (m1 / unit).astype(cast), "true_ite": ((m1 - m0) / unit).astype(cast), "meta": meta}
    if "roles" in study and study["roles"] is not None:
        meta["source_roles_present"] = True
        out["roles"] = _recompute_rmst_roles(
            study["roles"], constant_coefficient=params["effect_structure"] != "heterogeneous",
            baseline_roles=meta.get("baseline_roles"),
        )
        for code, name in enumerate(("n_inst", "n_prog", "n_conf", "n_mod", "n_dual"), 1):
            meta[name] = int(np.sum(out["roles"] == code))
        meta["n_active"] = int(np.sum(out["roles"] >= 2))
    return out
