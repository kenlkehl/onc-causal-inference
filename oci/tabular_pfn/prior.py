"""Shared study interface. Archived family equations live in historical_families."""
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtri

UNIFIED_LIBRARY = "benchmarks/prior_rounds/library/unified_v5.json"

ROLE_NAMES = (
    "noise",
    "instrument",
    "prognostic",
    "confounder",
    "modifier",
    "dual_role",
)
ROLE_TO_ID = {name: idx for idx, name in enumerate(ROLE_NAMES)}
DGP_FAMILIES = (
    "sparse_oci",
    "reequation_calc",
    "nemotron_design",
    "tree_subgroup",
    "causal_scm",
    "interacting_clinical",
    "universal_nonparametric",
    "informative_presence_ehr",
)

@dataclass(frozen=True)
class PriorConfig:
    min_features: int = 20
    max_features: int = 2000
    min_active: int = 2
    max_active: int = 18
    null_hte_prob: float = 0.25
    instrument_prob: float = 0.70
    max_instruments: int = 8
    max_proxies: int = 24
    missing_study_prob: float = 0.75
    max_missing_rate: float = 0.45
    factor_noise_rank: int = 12
    # OCI-aligned 8-family universal multi-DGP mixture settings
    family_weights: tuple[float, ...] = (0.14, 0.08, 0.14, 0.14, 0.12, 0.12, 0.12, 0.14)
    design_bank_path: str | None = None
    design_split: str = "train"
    unmeasured_conf_prob: float = 0.25
    extraction_noise_prob: float = 0.35
    fragmented_dup_prob: float = 0.55
    collider_prob: float = 0.45
    dense_conf_prob: float = 0.15
    mnar_prob: float = 0.50
    rd_scale_prob: float = 0.25
    rct_prob: float = 0.08
    max_treatment_logit_std: float = 3.2
    categorical_block_prob: float = 0.70
    # ``informative_presence_ehr`` only. True: the sampled modality-block set decides which
    # clinical, presence, and SES/access columns exist (causal terms come only from present
    # blocks, with no block-less padding instruments), and presence/count columns and
    # absent-block zero columns are never NaN-masked. False: every study holds every column
    # group and the study-wide missingness can mask any column.
    presence_modality_blocks: bool = False
    # This low-level record preserves defaults for historical checkpoint deserialization.
    # The active API uses DEFAULT_PRIOR or a resolved unified preset.
    # None explicitly selects the historical family mixture.
    library_path: str | None = None
    # Multi-outcome & user role-hint training probabilities (default 0.0 preserves legacy binary prior).
    continuous_outcome_prob: float = 0.0
    survival_outcome_prob: float = 0.0
    survival_estimand: str = "log_hr"
    role_hint_prob: float = 0.0

    def __post_init__(self):
        fw = tuple(float(w) for w in self.family_weights)
        # Gracefully pad archived 3-, 5-, 6-, or 7-family checkpoints with zeros for newer families
        if len(fw) < len(DGP_FAMILIES) and len(fw) in (3, 5, 6, 7):
            fw = fw + (0.0,) * (len(DGP_FAMILIES) - len(fw))
        object.__setattr__(self, "family_weights", fw)
        if len(self.family_weights) != len(DGP_FAMILIES) or any(w < 0 for w in self.family_weights):
            raise ValueError(f"family_weights must be {len(DGP_FAMILIES)} non-negative floats")
        if sum(self.family_weights) <= 0:
            raise ValueError("At least one family weight must be positive")
        if self.design_split not in ("train", "held_out"):
            raise ValueError("design_split must be 'train' or 'held_out'")
        if self.survival_estimand not in {"log_hr", "rmst"}:
            raise ValueError("survival_estimand must be log_hr or rmst")
        if (
            self.continuous_outcome_prob < 0.0
            or self.survival_outcome_prob < 0.0
            or self.continuous_outcome_prob + self.survival_outcome_prob > 1.0 + 1e-9
        ):
            raise ValueError("continuous_outcome_prob + survival_outcome_prob must lie in [0, 1]")
        if not 0.0 <= self.role_hint_prob <= 1.0:
            raise ValueError("role_hint_prob must lie in [0, 1]")


def _standardize_vec(v: np.ndarray) -> np.ndarray:
    sd = float(v.std())
    if sd > 1e-6:
        return ((v - float(v.mean())) / sd).astype(np.float32)
    return np.zeros_like(v, dtype=np.float32)


def _expit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _realize_column_types(
    Z: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized conversion of latent N(0, 1) columns to mixed clinical types."""
    n, p = Z.shape
    if p == 0:
        return np.empty((n, 0), dtype=np.float32), np.zeros(0, dtype=bool)
    X = Z.astype(np.float32, copy=True)
    is_binary = np.zeros(p, dtype=bool)

    # 40% binary, 14% ordinal (0..3), 22% Gaussian, 12% skewed log-normal,
    # 6% heavy-tailed Student-t (lab outliers), 6% zero-inflated counts (ED/hosp visits)
    u = rng.random(p)
    bin_cols = np.where(u < 0.40)[0]
    ord_cols = np.where((u >= 0.40) & (u < 0.54))[0]
    log_cols = np.where((u >= 0.76) & (u < 0.88))[0]
    ht_cols = np.where((u >= 0.88) & (u < 0.94))[0]
    cnt_cols = np.where(u >= 0.94)[0]

    if len(bin_cols):
        prev = np.exp(rng.uniform(math.log(0.03), math.log(0.55), size=len(bin_cols)))
        thresh = ndtri(1.0 - prev).astype(np.float32)
        X[:, bin_cols] = (Z[:, bin_cols] >= thresh[None, :]).astype(np.float32)
        is_binary[bin_cols] = True

    if len(ord_cols):
        # Vectorized 4-level clinical scores (ECOG / stage / grade-like)
        c1 = rng.uniform(-1.3, -0.3, size=len(ord_cols)).astype(np.float32)
        c2 = c1 + rng.uniform(0.4, 1.0, size=len(ord_cols)).astype(np.float32)
        c3 = c2 + rng.uniform(0.4, 1.1, size=len(ord_cols)).astype(np.float32)
        zo = Z[:, ord_cols]
        X[:, ord_cols] = (
            (zo > c1[None, :]).astype(np.float32)
            + (zo > c2[None, :]).astype(np.float32)
            + (zo > c3[None, :]).astype(np.float32)
        )

    if len(log_cols):
        scales = rng.uniform(0.3, 0.85, size=len(log_cols)).astype(np.float32)
        X[:, log_cols] = np.exp(np.clip(Z[:, log_cols] * scales[None, :], -4.0, 4.0))

    if len(ht_cols):
        # Heavy-tailed Student-t-like lab values (df ~ 3) with realistic extreme outliers
        df = rng.uniform(2.5, 4.5, size=len(ht_cols)).astype(np.float32)
        chi = rng.chisquare(df[None, :], size=(n, len(ht_cols))).astype(np.float32)
        scale_t = np.sqrt(df[None, :] / np.maximum(chi, 0.25))
        X[:, ht_cols] = np.clip(Z[:, ht_cols] * scale_t, -18.0, 18.0).astype(np.float32)

    if len(cnt_cols):
        # Zero-inflated clinical utilization counts (hospitalizations, ED visits, met sites)
        zi_cut = rng.uniform(-0.2, 1.1, size=len(cnt_cols)).astype(np.float32)
        rate = np.exp(np.clip(0.85 * Z[:, cnt_cols] - 0.3, -3.0, 2.6))
        cnt = rng.poisson(rate).astype(np.float32)
        X[:, cnt_cols] = np.where(Z[:, cnt_cols] > zi_cut[None, :], np.minimum(cnt, 25.0), 0.0)

    return X, is_binary


def _solve_censor_intercept(
    eta_obs: np.ndarray, c_lin: np.ndarray, k_shape: float, target_event_rate: float
) -> float:
    lo, hi = -30.0, 30.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        rate = float(_expit(eta_obs - c_lin + k_shape * mid).mean())
        if rate < target_event_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_outcome_type(prior: PriorConfig, rng: np.random.Generator) -> str:
    """Draw the configured endpoint without consuming RNG when binary-only."""
    p_cont = float(prior.continuous_outcome_prob)
    p_surv = float(prior.survival_outcome_prob)
    if p_cont <= 0.0 and p_surv <= 0.0:
        return "binary"
    u = float(rng.random())
    if u < p_cont:
        return "continuous"
    if u < p_cont + p_surv:
        return "rmst" if prior.survival_estimand == "rmst" else "survival"
    return "binary"


def convert_study_outcome(
    study: dict[str, Any],
    outcome_type: str,
    rng: np.random.Generator,
    *,
    censor_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Reuse baseline covariates and assignment for a continuous, Cox or RMST study."""
    if outcome_type == "binary" or study.get("meta", {}).get("outcome_type") == outcome_type:
        return study

    if study.get("_unified") is not None:
        from causal_programs.unified import render

        # Record episodes choose the endpoint after selecting the visible feeds.
        # Reuse the structural draw, including assignment, without inverting binary risks.
        mechanism = study["_unified"]
        if not np.array_equal(study["t"], mechanism.t):
            raise ValueError("record rows differ from the unified treatment draw")
        if outcome_type == "rmst" and censor_score is None:
            if study.get("X") is not None:
                from causal_programs.rmst import observed_censor_score
                censor_score = observed_censor_score(study["X"], study.get("M"), study.get("roles"))
            else:
                censor_score = study.get("_censor_score")
        native = render(mechanism, outcome_type, censor_score=censor_score)
        prev = study.get("meta", {})
        meta = {k: v for k, v in prev.items() if k not in {
            "risk_margin", "binary_baseline_band", "target_baseline_risk", "effect_multiplier",
            "requested_mean_rd", "rmst", "horizon_days", "event_rate_realized", "ite_sd_days",
            "noise_unit", "noise", "heteroskedastic", "source_is_null_hte", "effect_sign",
        }}
        meta.update(native["meta"])
        for key in ("support", "permutation_sensitivity"):
            if key in prev:
                meta[key] = prev[key]
        return {**{k: v for k, v in study.items() if k not in ("time", "event")}, **native, "meta": meta}

    if outcome_type == "rmst":
        from causal_programs.rmst import simulate_study

        return simulate_study(study, rng, normalized=True, censor_score=censor_score)

    t = np.asarray(study["t"], dtype=np.float64)
    p0 = np.clip(np.asarray(study["true_y0"], dtype=np.float64), 1e-4, 1.0 - 1e-4)
    p1 = np.clip(np.asarray(study["true_y1"], dtype=np.float64), 1e-4, 1.0 - 1e-4)
    prop = np.clip(np.asarray(study["true_propensity"], dtype=np.float64), 1e-4, 1.0 - 1e-4)
    n = len(t)
    lp0 = np.log(p0 / (1.0 - p0))
    lp1 = np.log(p1 / (1.0 - p1))
    coefficient = study.get("_conversion_effect")
    tau_lat = lp1 - lp0 if coefficient is None else np.asarray(coefficient, dtype=np.float64)
    meta = dict(study.get("meta", {}))
    is_null = bool(meta.get("is_null_hte", False))

    lp0_c = lp0 - float(lp0.mean())
    lp0_sd = float(lp0_c.std())
    lp0_unit = (lp0_c / lp0_sd) if lp0_sd > 1e-6 else np.zeros(n, dtype=np.float64)

    tau_mean = float(tau_lat.mean())
    tau_c = tau_lat - tau_mean
    tau_sd = float(tau_c.std())
    if is_null or tau_sd <= 1e-6:
        from causal_programs.rmst import _recompute_rmst_roles
        meta.update(is_null_hte=True, is_constant_cate=True, is_structural_constant=True)
        if study.get("roles") is not None:
            roles = _recompute_rmst_roles(study["roles"], constant_coefficient=True,
                                          baseline_roles=meta.get("baseline_roles"))
            study = {**study, "roles": roles}
            for i, name in enumerate(("n_inst", "n_prog", "n_conf", "n_mod", "n_dual"), 1):
                meta[name] = int((roles == i).sum())
            meta["n_active"] = int((roles >= 2).sum())

    if outcome_type == "continuous":
        y0_strength = float(rng.uniform(0.5, 1.8)) if lp0_sd > 1e-6 else 0.0
        if is_null or tau_sd <= 1e-6:
            ate_u = float(np.clip(tau_mean, -1.2, 1.2))
            tau_u = np.full(n, ate_u, dtype=np.float64)
        else:
            ate_u = float(np.clip(tau_mean, -1.0, 1.0)) * float(rng.uniform(0.5, 1.2))
            hte_sd_u = float(rng.uniform(0.25, 1.25))
            tau_u = ate_u + (tau_c / tau_sd) * hte_sd_u

        # Random affine location & scale so the PFN trains strict affine scale invariance.
        loc = float(rng.normal(0.0, 10.0))
        scale_val = float(np.exp(rng.uniform(math.log(0.05), math.log(50.0))))
        mu0 = loc + scale_val * (y0_strength * lp0_unit)
        mu1 = mu0 + scale_val * tau_u
        mu_obs = np.where(t > 0.5, mu1, mu0)

        sig_sd = max(float(mu_obs.std()), 0.25 * scale_val)
        target_r2 = float(rng.uniform(0.15, 0.85))
        noise_sd = sig_sd * math.sqrt((1.0 - target_r2) / max(target_r2, 1e-3))
        noise_roll = float(rng.random())
        if noise_roll < 0.65:
            eps = rng.standard_normal(n)
            noise_kind = "gaussian"
        elif noise_roll < 0.85:
            df = 4.0
            eps = rng.standard_t(df, size=n) / math.sqrt(df / (df - 2.0))
            noise_kind = "student_t"
        else:
            raw_ln = np.exp(0.6 * rng.standard_normal(n))
            eps = (raw_ln - float(raw_ln.mean())) / max(float(raw_ln.std()), 1e-6)
            noise_kind = "skewed"
        if float(rng.random()) < 0.25:
            het = 1.0 + 0.45 * np.tanh(0.6 * lp0_unit)
            eps = eps * het
        y_obs = (mu_obs + noise_sd * eps).astype(np.float32)

        meta.update(
            outcome_type="continuous",
            scale="continuous",
            noise_sd=float(noise_sd),
            noise_kind=noise_kind,
            affine_scale=float(scale_val),
        )
        return {
            **study,
            "y": y_obs,
            "true_y0": mu0.astype(np.float32),
            "true_y1": mu1.astype(np.float32),
            "true_ite": (mu1 - mu0).astype(np.float32),
            "meta": meta,
        }

    if outcome_type == "survival":
        y0_strength = float(rng.uniform(0.35, 1.35)) if lp0_sd > 1e-6 else 0.0
        if is_null or tau_sd <= 1e-6:
            ate_hr = float(np.clip(tau_mean, -1.0, 1.0))
            tau_hr = np.full(n, ate_hr, dtype=np.float64)
        else:
            ate_hr = float(np.clip(tau_mean, -0.8, 0.8)) * float(rng.uniform(0.4, 1.0))
            hte_hr_sd = float(rng.uniform(0.25, 0.95))
            tau_hr = ate_hr + (tau_c / tau_sd) * hte_hr_sd

        eta0_raw = y0_strength * lp0_unit
        eta1_raw = eta0_raw + tau_hr
        eta_obs_raw = np.where(t > 0.5, eta1_raw, eta0_raw)
        shift = float(eta_obs_raw.mean())
        eta0 = eta0_raw - shift
        eta1 = eta1_raw - shift
        eta_obs = eta_obs_raw - shift

        k_shape = float(np.exp(rng.uniform(math.log(0.5), math.log(2.5))))
        ev_target = float(rng.uniform(0.22, 0.85))
        time_scale = float(np.exp(rng.uniform(math.log(0.1), math.log(1000.0))))
        c_dep = float(rng.uniform(0.15, 0.80)) if float(rng.random()) < 0.40 else 0.0
        prop_lp = np.log(prop / (1.0 - prop))
        prop_sd = float(prop_lp.std())
        prop_unit = (prop_lp - float(prop_lp.mean())) / prop_sd if prop_sd > 1e-6 else np.zeros(n)
        c_lin = np.clip(c_dep * (0.6 * lp0_unit - 0.4 * prop_unit), -5.0, 5.0)
        b_cens = _solve_censor_intercept(eta_obs, c_lin, k_shape, ev_target)

        u_ev = np.clip(rng.random(n), 1e-12, 1.0 - 1e-12)
        u_c = np.clip(rng.random(n), 1e-12, 1.0 - 1e-12)
        t_ev = time_scale * ((-np.log(u_ev) / np.exp(np.clip(eta_obs, -15.0, 15.0))) ** (1.0 / k_shape))
        t_c = time_scale * np.exp(b_cens) * ((-np.log(u_c) / np.exp(c_lin)) ** (1.0 / k_shape))
        obs_time = np.maximum(np.minimum(t_ev, t_c), 1e-6).astype(np.float32)
        obs_event = (t_ev <= t_c).astype(np.float32)

        meta.update(
            outcome_type="survival",
            scale="logHR",
            weibull_shape=float(k_shape),
            time_scale=float(time_scale),
            censor_dependence=float(c_dep),
            event_rate_realized=float(obs_event.mean()),
        )
        return {
            **study,
            "y": obs_time,
            "time": obs_time,
            "event": obs_event,
            "true_y0": eta0.astype(np.float32),
            "true_y1": eta1.astype(np.float32),
            "true_ite": (eta1 - eta0).astype(np.float32),
            "meta": meta,
        }

    raise ValueError(f"Unsupported outcome_type {outcome_type!r}")


DEFAULT_PRIOR = PriorConfig(library_path=UNIFIED_LIBRARY, survival_estimand="rmst")


def sample_tabular_study(
    seed: int,
    n_total: int,
    *,
    num_features: int | None = None,
    prior: PriorConfig = DEFAULT_PRIOR,
    family: str | None = None,
    n_ctx: int | None = None,
) -> dict:
    """Sample a unified study, or explicitly replay a historical family or library.

    Pass the context count separately when the cohort includes query patients.
    The endpoint determines the units of the factual and oracle outcomes.
      - ``X``: ``(N, P)`` float32 array with ``np.nan`` for missing values
      - ``M``: ``(N, P)`` float32 missingness indicator (1.0 where missing, else 0.0)
      - ``t``: ``(N,)`` float32 binary treatment indicator
      - ``y``: ``(N,)`` float32 factual outcome or normalized follow-up
      - ``true_propensity``: ``(N,)`` float32 true treatment probability
      - ``true_y0``: ``(N,)`` float32 control mean (risk, continuous mean or RMST fraction)
      - ``true_y1``: ``(N,)`` float32 treated mean on the same scale
      - ``true_ite``: ``(N,)`` float32 true ``y1 - y0``
      - ``roles``: ``(P,)`` int64 ground-truth role IDs (``ROLE_NAMES``)
      - ``meta``: dict of study-level metadata (``family, p, n_active, is_null_hte, ...``)

    The library selects the generator. An explicit ``family`` runs that
    historical family sampler.
    """
    if prior.library_path is not None and family is None:
        from .program_prior import load_library, sample_library_study

        return sample_library_study(
            seed, n_total, library=load_library(prior.library_path), prior=prior, n_ctx=n_ctx,
            num_features=num_features,
        )

    from .historical_families import replay_study

    return replay_study(seed, n_total, num_features=num_features, prior=prior, family=family)


def __getattr__(name):
    # Compatibility for archived analyses that imported private simulator helpers.
    if name.startswith("__"):
        raise AttributeError(name)
    from . import historical_families
    return getattr(historical_families, name)
