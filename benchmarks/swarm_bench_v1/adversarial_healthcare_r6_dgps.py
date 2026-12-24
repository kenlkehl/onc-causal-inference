"""Sealed R6 synthetic studies. There is no corresponding development split.

The population in each study is a distribution over chart entries. Enumerating
these entries gives population means, support sets and bounds without reference
sample error. The only random variation in the chart rendering is ancillary.
Two draws per law support a small stress test. They cannot establish coverage.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from .repeated_draw_eval import RepeatedDrawLaw
from .schema import FactualStudy, OracleTruth, OutcomeType, PatientHistory, PatientNote

_SEED = 0xD3BC79BFB842615CCE863E693A839F25
_REPS = 2
_NQ = 192
_H = 180.0
_TOKENIZER_SHA = "9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748"


@dataclass(frozen=True)
class _Spec:
    law_id: str
    family: str
    kind: OutcomeType
    n: int
    null: bool = False
    partial: bool = False


_SPECS = (
    _Spec("r6_01_reserve_null", "reserve", "continuous", 360, null=True),
    _Spec("r6_02_reserve_response", "reserve", "continuous", 360),
    _Spec("r6_03_recovery_null", "recovery", "binary", 440, null=True),
    _Spec("r6_04_recovery_response", "recovery", "continuous", 440),
    _Spec("r6_05_route_restrictions", "route", "binary", 400, partial=True),
    _Spec("r6_06_route_choice", "route", "binary", 400),
    _Spec("r6_07_linkage_ends", "linkage", "rmst", 480, partial=True),
    _Spec("r6_08_linkage_continues", "linkage", "rmst", 480),
)
ADVERSARIAL_R6_LAW_IDS = tuple(s.law_id for s in _SPECS)
_NAMES = {
    "reserve": ("hemoglobin_g_dl", "pulse_bpm", "days_since_cycle", "prior_units", "ecog"),
    "recovery": ("age_years", "baseline_fatigue", "prior_visits"),
    "route": ("travel_difficulty", "tablet_difficulty", "refill_gaps", "ecog", "age_years"),
    "linkage": ("registry", "tumor_grade", "prior_lines", "age_years", "lesion_count"),
}


# Each note describes a graded symptom at its own visit. Baseline and follow-up
# use disjoint slots, so repeating a status cannot create a duplicate sentence.
def _slots(templates: tuple[str, ...], adverse: str, favorable: str) -> tuple[dict[str, str], ...]:
    return tuple(
        {"affirmed_active": t.format(adverse), "negated_absent": t.format(favorable)}
        for t in templates
    )


R6_SEALED_CTX_LEXICON = {
    "sleep": _slots(
        (
            "The intake form lists {} sleep over the past week.",
            "At entry the patient describes {} sleep at home.",
            "Initial nursing screen indicates {} sleep most nights.",
            "Baseline sleep quality has been {} during this cycle.",
            "Today's check suggests {} sleep since the previous visit.",
            "Patient rates recent sleep as {} on review.",
            "Interval history includes {} sleep despite a steady routine.",
            "The latest diary records {} sleep throughout the week.",
        ),
        "poor",
        "good",
    )
}
R6_SEALED_Q_LEXICON = {
    "sleep": _slots(
        (
            "Nighttime rest was {} before registration.",
            "On arrival the overnight sleep pattern appears {}.",
            "The opening interview describes {} sleep at night.",
            "Family recalls {} periods of sleep before admission.",
            "This morning the client reported {} overnight rest.",
            "Recent nights feature {} stretches of sleep.",
            "On reassessment sleep continuity remains {}.",
            "The current log shows {} sleep between dusk and dawn.",
        ),
        "broken",
        "intact",
    )
}


def _histories(
    rows: np.ndarray, rng: np.random.Generator, query: bool
) -> tuple[PatientHistory, ...]:
    slots = (R6_SEALED_Q_LEXICON if query else R6_SEALED_CTX_LEXICON)["sleep"]
    out = []
    for row, choices in zip(rows, rng.integers(0, 4, size=(len(rows), 2))):
        notes = []
        walks = []
        for j, day in enumerate((-42.0, -4.0)):
            state = "affirmed_active" if row[5 + j] else "negated_absent"
            text = slots[4 * j + choices[j]][state]
            notes.append(PatientNote(day, "telephone_review" if query else "clinic_diary", text))
            walks.append((day, float(row[3 + j])))
        out.append(PatientHistory(notes=tuple(notes), pros={"walk_minutes_daily": tuple(walks)}))
    return tuple(out)


@dataclass
class _Population:
    rows: np.ndarray
    mass: np.ndarray
    e: np.ndarray
    mu: np.ndarray  # (chart, arm)
    var: np.ndarray  # conditional variance before censoring
    eif_var: np.ndarray  # conditional residual variance after censoring
    lower: np.ndarray  # arm-specific compatible means
    upper: np.ndarray
    scale: float
    hazard: np.ndarray | None = None
    dropout: np.ndarray | None = None

    @property
    def unsupported(self) -> np.ndarray:
        return (self.upper > self.lower).any(axis=1)


def _grid(*axes: list[float]) -> np.ndarray:
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes)).astype(float)


def _uncensored(
    s: _Spec,
    rows: np.ndarray,
    mass: np.ndarray,
    e: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray | None = None,
) -> _Population:
    if s.kind == "binary":
        var = mu * (1 - mu)
        scale = 1.0
    else:
        assert sd is not None
        var = np.column_stack((sd**2, sd**2))
        scale = float(
            np.sqrt(mass @ (var.mean(axis=1) + (mu.mean(axis=1) - mass @ mu.mean(axis=1)) ** 2))
        )
    lo, hi = mu.copy(), mu.copy()
    if s.partial:
        # A missing arm may take any conditional risk, independently by chart.
        missing = np.column_stack((e == 1, e == 0))
        lo[missing], hi[missing] = 0.0, 1.0
    return _Population(rows, mass, e, mu, var, var, lo, hi, scale)


def _reserve(s: _Spec) -> _Population:
    """Symptom score after anemia support, with pulse and cycle timing affecting assignment."""
    rows = _grid(
        [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12],
        list(range(60, 116, 5)),
        [3, 7, 10, 14, 21, 28],
        [0, 1, 2],
        [0, 1, 2],
    )
    hb, pulse, days, units, grade = rows.T
    mass = np.exp(
        -0.3 * (hb - 10.6 + 0.5 * grade) ** 2
        - 0.003 * (pulse - 85 + 4 * (hb - 10)) ** 2
        - 0.7 * units
        - 0.35 * grade
    )
    mass /= mass.sum()
    deficit = (10 - hb) / 1.3
    strain = (pulse - 85) / 16
    early = np.exp(-(((days - 8) / 6) ** 2))
    e = 0.08 + 0.84 * expit(-0.5 + 1.3 * deficit + strain + 0.65 * early * grade - 0.58 * units)
    score = (
        1.1 * deficit
        + 0.85 * strain
        + 0.8 * grade
        + 0.55 * units
        + early * np.maximum(0, deficit + 0.8 * strain)
    )
    tau = 0 if s.null else 0.35 - 2.4 * deficit - 1.25 * early + 0.55 * units
    mu = np.column_stack((score, score + tau))
    return _uncensored(s, rows, mass, e, mu, 0.85 + 0.18 * grade + 0.15 * early)


def _recovery(s: _Spec) -> _Population:
    """Joint sleep and ambulation history. Only the rendered notes expose sleep."""
    rows = _grid(
        [45, 55, 65, 75, 85],
        [0, 2, 4, 6, 8, 10],
        [1, 2, 3, 4],
        [5, 15, 25, 35],
        [5, 15, 25, 35],
        [0, 1],
        [0, 1],
    )
    age, fatigue, visits, old, new, past, recent = rows.T
    f = (fatigue - 5) / 3
    slow = (20 - new) / 15
    loss = (old - new) / 15
    persistent = past * recent
    mass = np.exp(
        -0.3 * f**2
        - 0.003 * (new - old) ** 2
        + 0.88 * (past == recent)
        + 0.4 * f * (recent - 0.5)
        + 0.3 * slow * f
        - 0.2 * visits
    )
    mass /= mass.sum()
    e = 0.10 + 0.80 * expit(
        -1.1
        + 1.05 * f
        + 1.4 * recent
        + 0.75 * persistent
        + 0.8 * loss
        + 0.5 * slow
        - 0.22 * (visits - 2)
    )
    score = (
        f
        + 0.78 * slow
        + 0.6 * loss
        + 0.9 * persistent
        + 0.95 * recent
        + 0.3 * (visits - 2)
        + (age - 65) / 42
    )
    if s.null:
        risk = expit(score - 0.9)
        return _uncensored(s, rows, mass, e, np.column_stack((risk, risk)))
    tau = 0.6 - 1.65 * f - 1.1 * loss - 1.5 * recent - 0.65 * persistent
    mu = np.column_stack((score - tau / 2, score + tau / 2))
    return _uncensored(s, rows, mass, e, mu, 1.2 + 0.15 * visits)


def _route(s: _Spec) -> _Population:
    """Missed doses under oral versus infusion treatment with competing access barriers."""
    rows = _grid([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 1, 2], [0, 1, 2], [45, 55, 65, 75, 85])
    travel, pills, gaps, grade, age = rows.T
    mass = np.exp(
        -0.18 * ((travel - 1.6) ** 2 + (pills - 1.6) ** 2)
        + 0.16 * (travel + pills - 4) * grade
        - 0.42 * grade
        - 0.65 * gaps
    )
    mass /= mass.sum()
    gap = pills - travel
    e = expit(0.62 * gap + 0.4 * gaps - 0.28 * grade)
    edge = 0.0 if s.partial else 0.18
    e = np.where(gap >= 2, 1 - edge, np.where(gap <= -2, edge, e))
    score = 0.48 * gaps + 0.52 * grade + 0.015 * (age - 65) - 0.9
    mu = np.column_stack(
        (expit(score + 1.35 * (pills - 2)), expit(score + 1.25 * (travel - 2) - 0.25))
    )
    return _uncensored(s, rows, mass, e, mu)


# Event time is uniform inside one of six follow-up periods or after H.
# Censoring can occur only between periods, before the next outcome is observed.
_CUTS = np.arange(15.0, _H, 30.0)
_MIDS = _CUTS + 7.5
_HALF_WIDTH = 7.5


def _rmst(hazard: np.ndarray, dropout: np.ndarray) -> tuple[np.ndarray, ...]:
    """Exact backward recursion, including censoring-adjusted residual variance.

    At period j the martingale increment is the change in expected restricted
    time upon seeing this period's event time or survival. Its variance is
    weighted by survival to j, then divided by G_j for the observed-data EIF.
    At a support endpoint, survivors can contribute any remaining time up to H.
    Bounds are closures in the unrestricted continuous event-time model.
    """
    g = np.cumprod(1 - dropout, axis=2)
    mu = np.full(hazard.shape[:2], _H)
    lo, hi = mu.copy(), mu.copy()
    var, adj = np.zeros_like(mu), np.zeros_like(mu)
    for j in reversed(range(len(_CUTS))):
        h, gj, t = hazard[:, :, j], g[:, :, j], _MIDS[j]
        inc = h * _HALF_WIDTH**2 / 3 + h * (1 - h) * (t - mu) ** 2
        var = (1 - h) * var + inc
        adj = (1 - h) * adj + inc / np.where(gj > 0, gj, np.nan)
        mu = h * t + (1 - h) * mu
        lo = np.where(gj == 0, _CUTS[j], h * t + (1 - h) * lo)
        hi = np.where(gj == 0, _H, h * t + (1 - h) * hi)
    return mu, var, adj, lo, hi


def _linkage(s: _Spec) -> _Population:
    """Restricted time to progression with crossing hazards and staggered registry linkage."""
    rows = _grid([0, 1, 2], [1, 2, 3], [0, 1, 2, 3], [45, 55, 65, 75, 85], [1, 2, 3, 4])
    registry, grade, lines, age, lesions = rows.T
    mass = np.exp(-0.33 * lines - 0.3 * lesions - 0.3 * (grade - 2) ** 2 + 0.22 * (registry == 0))
    mass /= mass.sum()
    burden = 0.62 * (grade - 2) + 0.3 * (lesions - 2) + 0.22 * (lines - 1)
    e = 0.15 + 0.7 * expit(burden - 0.022 * (age - 65) + 0.45 * (registry - 1))
    arm = np.arange(2)[None, :, None]
    late = _CUTS >= 75
    logit = -2.25 + burden[:, None, None] + 0.012 * (age[:, None, None] - 65)
    effect = np.where(late, -1.2, 0.45) - 0.92 * (grade[:, None, None] - 2)
    hazard = expit(logit + arm * effect + 0.35 * late)
    dropout = expit(-3.25 + 0.5 * burden[:, None, None] + 0.48 * arm + 0.3 * late)
    for reg, a, cut in ((1, 0, 75), (2, 1, 105)):
        dropout[registry == reg, a, _CUTS == cut] = 1.0 if s.partial else 0.46
    return _Population(rows, mass, e, *_rmst(hazard, dropout), _H, hazard, dropout)


_BUILDERS = {"reserve": _reserve, "recovery": _recovery, "route": _route, "linkage": _linkage}


def _reference(s: _Spec, p: _Population) -> dict[str, Any]:
    mass, e, v = p.mass, p.e, p.eif_var
    tau = p.mu[:, 1] - p.mu[:, 0]
    ate = float(mass @ tau)
    naive = mass @ (e * p.mu[:, 1]) / (mass @ e) - mass @ ((1 - e) * p.mu[:, 0]) / (mass @ (1 - e))
    w = e * (1 - e)
    kappa = float(mass @ (0.25 / w)) if np.all(w > 0) else np.inf
    if s.partial:
        # No regular point-ATE EIF exists. Do not clip structural zeros.
        variance, z, regime = np.nan, None, "partial_id_stress"
    else:
        variance = float(mass @ (v[:, 1] / e + v[:, 0] / (1 - e) + (tau - ate) ** 2))
        # The oracle Robinson score measures signal in a known direction.
        # Power of a learned CATE procedure remains an empirical question.
        d2 = (tau - (mass @ (w * tau)) / (mass @ w)) ** 2
        noise = mass @ (d2 * w * ((1 - e) * v[:, 1] + e * v[:, 0]))
        z = 0.0 if s.null else float(np.sqrt(s.n) * (mass @ (w * d2)) / np.sqrt(noise))
        regime = (
            "null"
            if s.null
            else "adequately_powered_hte"
            if z >= 8
            else "underpowered_hte"
            if z <= 2
            else "heterogeneous"
        )
    return {
        "ate_pop": ate,
        "eif_var_pop": variance,
        "eif_se_n": float(np.sqrt(variance / s.n)),
        "kappa_ess": kappa,
        "ess_n": s.n / kappa,
        "metadata": {
            "law_id": s.law_id,
            "round": 6,
            "split": "sealed_eval",
            "pair_id": s.family,
            "identifiable": not s.partial,
            "hte_power_regime": regime,
            "z_robinson_1d_ref": z,
            "naive_bias_pop": float(naive - ate),
            "true_cate_sd_ref": float(np.sqrt(mass @ (tau - ate) ** 2)),
            "target_unsupported_mass": float(mass @ p.unsupported),
            "structural_positivity_violation": s.partial and s.kind == "binary",
            "structural_followup_violation": s.partial and s.kind == "rmst",
        },
    }


def _bounds(p: _Population, idx: np.ndarray | None = None) -> list[float]:
    lo = p.lower[:, 1] - p.upper[:, 0]
    hi = p.upper[:, 1] - p.lower[:, 0]
    if idx is None:
        return [float(p.mass @ lo), float(p.mass @ hi)]
    return [float(lo[idx].mean()), float(hi[idx].mean())]


def _survival(
    p: _Population,
    idx: np.ndarray,
    a: np.ndarray,
    event_rng: np.random.Generator,
    censor_rng: np.random.Generator,
) -> tuple[dict[str, Any], np.ndarray]:
    assert p.hazard is not None and p.dropout is not None
    h, d = p.hazard[idx, a], p.dropout[idx, a]
    times = _MIDS + _HALF_WIDTH * (1 - 2 * event_rng.random(h.shape))
    event = np.where(event_rng.random(h.shape) < h, times, _H + 30).min(axis=1)
    censor = np.where(censor_rng.random(h.shape) < d, _CUTS, _H + 15).min(axis=1)
    observed = np.minimum(event, censor)
    # G(t) = P(C >= t) includes censoring exactly at t.
    g = np.prod(np.where(_CUTS < observed[:, None], 1 - d, 1), axis=1)
    return {
        "event_indicator_ctx": event <= censor,
        "event_time_ctx": observed,
        "Y_ctx": np.minimum(observed, _H),
        "rmst_horizon": _H,
    }, g


def _sample(
    draw_idx: int, *, s: _Spec, p: _Population, n_q: int = _NQ
) -> tuple[FactualStudy, OracleTruth]:
    # All draws, chart roles, and noise sources have independent streams.
    key = ADVERSARIAL_R6_LAW_IDS.index(s.law_id)

    def rng(stream: int) -> np.random.Generator:
        return np.random.default_rng([_SEED, key, draw_idx, stream])

    ctx = rng(0).choice(len(p.mass), s.n, p=p.mass)
    q = rng(1).choice(len(p.mass), n_q, p=p.mass)
    a = (rng(2).random(s.n) < p.e[ctx]).astype(np.int8)
    study_id = "ahr6_" + hashlib.sha256(f"{_SEED}/{draw_idx}/{key}".encode()).hexdigest()[:16]
    names = _NAMES[s.family]
    multi = s.family == "recovery"
    ref = _reference(s, p)
    md = ref.pop("metadata")
    md.update(
        true_prop_ctx=p.e[ctx],
        true_y0_ctx=p.mu[ctx, 0],
        true_y1_ctx=p.mu[ctx, 1],
        true_ite_ctx=p.mu[ctx, 1] - p.mu[ctx, 0],
        unsupported_ctx_mask=p.unsupported[ctx],
        unsupported_q_mask=p.unsupported[q],
        unsupported_ctx_frac=float(p.unsupported[ctx].mean()),
        unsupported_query_share=float(p.unsupported[q].mean()),
    )
    if multi:
        md.update(sleep_ctx=p.rows[ctx, 6], sleep_q=p.rows[q, 6])
    if s.partial:
        md.update(
            manski_ate_bounds=_bounds(p),
            manski_query_bounds=_bounds(p, q),
            outcome_domain_bounds=[0.0, p.scale],
            outcome_domain_known_to_estimator=True,
            unsupported_arm_ctx_mask=p.upper[ctx] > p.lower[ctx],
            unsupported_arm_q_mask=p.upper[q] > p.lower[q],
            compatible_mu_lower_q=p.lower[q],
            compatible_mu_upper_q=p.upper[q],
        )
    censor_rate = None
    if s.kind == "rmst":
        outcomes, md["true_g_obs_ctx"] = _survival(p, ctx, a, rng(3), rng(4))
        censor_rate = float(
            np.mean((~outcomes["event_indicator_ctx"]) & (outcomes["event_time_ctx"] < _H))
        )
    elif s.kind == "binary":
        outcomes = {"Y_ctx": rng(3).random(s.n) < p.mu[ctx, a]}
    else:
        outcomes = {"Y_ctx": p.mu[ctx, a] + np.sqrt(p.var[ctx, a]) * rng(3).standard_normal(s.n)}
    study = FactualStudy(
        study_id=study_id,
        outcome_type=s.kind,
        modality="multimodal" if multi else "tabular_only",
        A_ctx=a,
        n_q=n_q,
        manual_feature_names=names,
        X_manual_ctx=p.rows[ctx, : len(names)],
        X_manual_q=p.rows[q, : len(names)],
        histories_ctx=_histories(p.rows[ctx], rng(5), False) if multi else None,
        histories_q=_histories(p.rows[q], rng(6), True) if multi else None,
        **outcomes,
    )
    tau = p.mu[q, 1] - p.mu[q, 0]
    truth = OracleTruth(
        study_id=study_id,
        tier="adversarial_healthcare_r6_sealed_eval",
        regime=s.law_id,
        outcome_type=s.kind,
        modality=study.modality,
        n_ctx=s.n,
        n_q=n_q,
        mu0_q=p.mu[q, 0],
        mu1_q=p.mu[q, 1],
        prop_q=p.e[q],
        cate_q=tau,
        sigma0_sq_q=p.var[q, 0],
        sigma1_sq_q=p.var[q, 1],
        ate_query=float(tau.mean()),
        outcome_scale=p.scale,
        horizon=study.horizon,
        censor_rate_ctx=censor_rate,
        is_null_cate=s.null,
        is_exact_zero_effect=s.null,
        metadata=md,
        **ref,
    )
    return study, truth


def _law(s: _Spec) -> RepeatedDrawLaw:
    p = _BUILDERS[s.family](s)
    return RepeatedDrawLaw(
        law_id=s.law_id,
        concealed_prefix="ahr6",
        description=_BUILDERS[s.family].__doc__ or "",
        identification_stratum="partial_id_stress" if s.partial else "identifiable",
        outcome_type=s.kind,
        modality="multimodal" if s.family == "recovery" else "tabular_only",
        n_ctx=s.n,
        n_q=_NQ,
        default_reps=_REPS,
        is_null_cate=s.null,
        is_exact_zero_effect=s.null,
        target_population="Same patient distribution at both sites, standardized over baseline charts",
        adjustment_assumption="Conditional exchangeability given all observed pre-index measurements",
        censoring_assumption=(
            "Independent given arm and chart, with linkage limits as specified"
            if s.kind == "rmst"
            else "Uncensored"
        ),
        sampler=partial(_sample, s=s, p=p),
        metadata=_reference(s, p)["metadata"],
    )


def get_adversarial_healthcare_r6_sealed_eval_laws() -> list[RepeatedDrawLaw]:
    return [_law(s) for s in _SPECS]


def compute_r6_sealed_eval_manifest() -> dict[str, Any]:
    """Bind the roster, generator (including seed bank), contracts and score dependencies."""
    here = Path(__file__).resolve()
    deps = [
        "schema.py",
        "oracles.py",
        "metrics.py",
        "repeated_draw_eval.py",
        "content_free_text_controls.py",
        "tokenizer_surface_controls.py",
        "assertion_lexical_controls.py",
    ]
    hashes = {f: hashlib.sha256((here.parent / f).read_bytes()).hexdigest() for f in deps}
    schema = here.parents[2] / "oci" / "swarm_pipeline" / "schema.py"
    hashes["oci/swarm_pipeline/schema.py"] = hashlib.sha256(schema.read_bytes()).hexdigest()
    payload = {
        "suite": "adversarial_healthcare_r6_sealed_eval",
        "version": 1,
        "round": 6,
        "law_ids": list(ADVERSARIAL_R6_LAW_IDS),
        "n_laws": len(_SPECS),
        "default_reps": _REPS,
        "generator_source_sha256": hashlib.sha256(here.read_bytes()).hexdigest(),
        "dependency_sha256": hashes,
        "tokenizer_sha256": _TOKENIZER_SHA,
    }
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "manifest_sha256": hashlib.sha256(data).hexdigest()}
