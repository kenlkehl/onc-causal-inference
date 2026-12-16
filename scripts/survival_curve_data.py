"""Selection-tier synthetic data for the time-to-event curve experiment.

No dates, treatment labels or outcomes from query patients enter CurveInputs.
This module supplies truth labels separately, after the law is fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from causal_programs import rmst
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.program_prior import load_library, sample_library_study
from oci.tabular_pfn.survival_curve import ENDS, CurveInputs
from oci.tabular_pfn.training import selection_episode_seeds

N_QUERY = 32
MAX_STUDIES = {"train": 16384, "dev": 50, "selection": 125}


@lru_cache
def _selection():
    return tuple(selection_episode_seeds(512))


def episode_seed(split: str, index: int) -> int:
    if split not in MAX_STUDIES or not 0 <= index < MAX_STUDIES[split]:
        raise ValueError("Outside curve pilot episode range")
    if split == "train":
        return 122_000_002 + 2 * index
    return int(_selection()[(400 if split == "dev" else 128) + index])


@lru_cache
def _prior(held_out: bool) -> PriorConfig:
    # Ask only for the structural source. Follow-up is sampled independently
    # below. No scalar outcome from the original study is treated as a time.
    top = get_preset("SparseTabularCausalPFN")["prior"]
    return PriorConfig(
        **{
            **top,
            "design_split": "held_out" if held_out else "train",
            "survival_outcome_prob": 0.0,
            "continuous_outcome_prob": 0.0,
            "survival_estimand": "log_hr",
            "role_hint_prob": 0.0,
        }
    )


def oracle_curves(eta, effect, params, times=ENDS):
    """Latent arm primitives, independent of treatment draw and censoring."""
    t = np.asarray(times, float)
    if t.ndim != 1 or not len(t) or not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError("Expected a vector of positive horizons")
    score = np.asarray(eta, dtype=float)[:, None]
    shift = np.asarray(effect, dtype=float)[:, None] * np.arange(2)
    r1, r2 = rmst._rates(score, shift, params)
    cut, scale = params["change_day"], params["scale_days"]
    if params["pattern"] == "weibull":
        cumulative = r1[..., None] * scale * (t / scale) ** params["shape"]
    else:
        cumulative = r1[..., None] * np.minimum(cut, t) + r2[..., None] * np.maximum(
            t - cut, 0.0
        )
    integral = np.stack(
        [rmst.arm_mean(score, shift, {**params, "horizon_days": h}) for h in t], axis=-1
    )
    return np.exp(-cumulative), integral


def _end(days, event, cutoff):
    if not 0 < cutoff <= ENDS[-1]:
        raise ValueError("Unsupported follow-up cutoff")
    return np.minimum(days, cutoff), np.where(days <= cutoff, event, 0)


def limit_context(data: CurveInputs, cutoff: float) -> CurveInputs:
    u, d = _end(data.days, data.event, cutoff)
    return replace(data, days=u, event=d)


@dataclass
class Episode:
    observed: CurveInputs
    query_t: np.ndarray
    query_days: np.ndarray
    query_event: np.ndarray
    survival: np.ndarray
    restricted: np.ndarray
    meta: dict

    def at_cutoff(self, cutoff: float) -> Episode:
        """Change administrative follow-up without redrawing anyone or changing truth."""
        if cutoff > self.meta["cutoff"]:
            raise ValueError("Cannot extend follow-up past the recorded cutoff")
        u, d = _end(self.query_days, self.query_event, cutoff)
        return replace(
            self,
            observed=limit_context(self.observed, cutoff),
            query_days=u,
            query_event=d,
            meta={**self.meta, "cutoff": cutoff},
        )


def _library_source(seed, n, p, held_out):
    prior = _prior(held_out)
    study = sample_library_study(
        seed,
        n,
        library=load_library(prior.library_path),
        prior=prior,
        num_features=p,
        include_conversion_effect=True,
    )
    eta, beta = rmst.structural_scores(study)
    study.pop("_conversion_effect", None)
    return study, eta, beta


def _subgroup_source(rng, n):
    # Two observed strata with random or confounded assignment. Allow either
    # risk group to benefit or be harmed. Vary prevalence and prognosis.
    high = rng.binomial(1, rng.uniform(0.2, 0.8), n)
    prob = rng.uniform(0.15, 0.85, 2) if rng.random() < 0.5 else np.full(2, 0.5)
    treatment = rng.binomial(1, prob[high])
    eta = high * rng.uniform(-2.0, 2.0)
    beta = np.array([0.0, rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 1.8)])
    if rng.random() < 0.5:
        beta = beta[::-1]
    x = high[:, None].astype(np.float32)
    study = {
        "X": x,
        "M": np.zeros_like(x),
        "t": treatment,
        "meta": {"source": "two_groups", "family": "two_groups"},
    }
    return study, eta, beta[high]


def make_episode(split: str, index: int, *, randomized: bool = False) -> Episode:
    """Sample a fixed 5-year law, then censor the observations separately."""
    seed = episode_seed(split, index)
    held = split != "train"
    rng = np.random.default_rng([seed, 617630])
    context = int(rng.choice([160, 320, 640, 800])) if not held else 800
    n = context + N_QUERY
    p = int(rng.choice([8, 32, 64, 128, 500], p=[0.15, 0.3, 0.25, 0.2, 0.1]))
    if not held and rng.random() < 0.2:
        source, eta, beta = _subgroup_source(rng, n)
    else:
        source, eta, beta = _library_source(seed, n, p, held)
    x, m, a = (np.asarray(source[k], np.float32) for k in ("X", "M", "t"))
    if randomized:
        # Pair assignment regimes on the exact population, time law and noise.
        # This stream is used for the development comparison only.
        if split != "selection":
            raise ValueError("Randomized comparator is selection-only")
        a = np.random.default_rng([seed, 1931]).integers(2, size=n).astype(np.float32)
    if len(np.unique(a[:context])) < 2:
        raise ValueError(f"One-arm context for episode {seed}")
    meta = source["meta"]
    # Balance all 25 cells in each block and separate calendar scale from
    # follow-up. The administrative censor law can end before the last landmark.
    law = rmst.PATTERNS[index % len(rmst.PATTERNS)]
    dropout = rmst.CENSORING[(index // len(rmst.PATTERNS)) % len(rmst.CENSORING)]
    params = rmst.draw_parameters(
        rng, horizon=ENDS[-1], pattern=law, censoring=dropout, held_out=held
    )
    params["scale_days"] = float(np.exp(rng.uniform(np.log(120.0), np.log(3800.0))))
    params["change_day"] = float(np.exp(rng.uniform(np.log(45.0), np.log(950.0))))
    beta = rmst.structural_effect(beta, meta, params)
    structure = (
        "zero" if not np.any(beta) else "constant" if np.ptp(beta) < 1e-7 else "varying"
    )
    ref = np.where(m[:context] > 0, np.nan, x[:context])
    censor_score = rmst.observed_censor_score(x, m, source.get("roles"), reference=ref)
    u, d = rmst.sample_followup(eta, beta, a, params, rng, censor_score=censor_score)
    s, r = oracle_curves(eta[context:], beta[context:], params)
    info = {
        "split": split,
        "index": index,
        "seed": seed,
        "n": context,
        "p": x.shape[1],
        "source": meta["source"],
        "family": meta["family"],
        "structure": structure,
        "randomized": randomized,
        "hidden_common_cause": bool(
            meta.get("n_hidden_common_causes", 0)
            or meta.get("n_unmeasured", 0)
            or meta.get("proxy_only", False)
        )
        and bool(np.ptp(source["true_propensity"]) > 0),
        "pattern": law,
        "censoring": dropout,
        "cutoff": ENDS[-1],
        "law": params,
    }
    data = CurveInputs(
        x[:context],
        a[:context],
        u[:context],
        d[:context],
        x[context:],
        m[:context],
        m[context:],
    )
    sample = Episode(data, a[context:], u[context:], d[context:], s, r, info)
    if not held:
        cutoff = int(
            rng.choice([180, 365, 730, 1095, 1825], p=[0.05, 0.1, 0.15, 0.1, 0.6])
        )
        sample = sample.at_cutoff(cutoff)
    return sample
