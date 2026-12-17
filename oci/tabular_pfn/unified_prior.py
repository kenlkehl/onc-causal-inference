"""Synthetic population and measurement adapter for the unified study generator."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit

from causal_programs import rmst
from causal_programs.unified import (
    UnifiedPrior,
    _log_integer,
    _rng,
    _unit,
    draw_mechanism,
    render,
)

from .prior import _realize_column_types, sample_outcome_type


def generator_hashes():
    """Identify the common engine, outcome laws and tabular adapter alongside the prior bytes."""
    from causal_programs import numeric, unified

    from . import prior

    paths = [
        Path(p)
        for p in (
            __file__,
            unified.__file__,
            numeric.__file__,
            rmst.__file__,
            prior.__file__,
        )
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def validate_endpoints(prior):
    if prior.survival_outcome_prob > 0 and prior.survival_estimand != "rmst":
        raise ValueError(
            "unified_prior_v1 requires survival_estimand='rmst' for time-to-event outcomes"
        )


def _population(seed, n):
    rng = _rng(seed, 2)
    rank = int(rng.integers(2, 9))
    selection = rng.uniform(-2.0, 2.0) if rng.random() < 0.5 else 0.0
    # Sample without replacement from a larger source population when ascertainment varies.
    factors = rng.standard_normal((n * (2 if selection else 1), rank), dtype=np.float32)
    if selection:
        prob = expit(selection * factors[:, 0].astype(float))
        factors = factors[
            rng.choice(len(factors), n, replace=False, p=prob / prob.sum())
        ]
    return factors, float(selection), rng.uniform(0.12, 0.84)


def _measure(factors, strength, p, rng, mask_rng, missing, parents=None):
    n, rank = factors.shape
    loadings = rng.normal(size=(rank, p)).astype(np.float32)
    loadings /= np.linalg.norm(loadings, axis=0).clip(min=1e-8)
    latent = (factors @ loadings) * np.float32(strength)
    latent += np.sqrt(np.float32(1.0 - strength**2)) * rng.standard_normal(
        (n, p), dtype=np.float32
    )
    if parents is not None:
        rho = rng.uniform(0.55, 0.95, parents.shape[1]).astype(np.float32)
        latent[:, : len(rho)] = parents * rho + latent[:, : len(rho)] * np.sqrt(
            1.0 - rho**2
        )
    x, binary = _realize_column_types(latent, rng)
    if missing != "complete":
        # Documentation depends on access to care, before assignment and outcomes.
        rate = mask_rng.uniform(0.03, 0.48, p).astype(np.float32)
        if missing == "access":
            rate = expit(np.log(rate / (1.0 - rate)) + factors[:, :1])
        x[mask_rng.random(x.shape, dtype=np.float32) < rate] = np.nan
    return x, binary


def sample_unified_study(
    seed,
    n_total,
    *,
    library: UnifiedPrior,
    prior,
    num_features=None,
    extra_features=0,
    effect=None,
    binary_scale=None,
    include_conversion_effect=False,
):
    """Extra columns leave all structural draws, patient rows and factual labels intact."""
    validate_endpoints(prior)
    p = library.width(seed) if num_features is None else int(num_features)
    if p < 1 or extra_features < 0 or n_total < 2:
        raise ValueError(
            "need at least one feature, two patients and nonnegative extra_features"
        )
    k = min(p, _log_integer(_rng(seed, 3), *library.raw["pool_size"]))
    p += int(extra_features)
    factors, selection, strength = _population(seed, n_total)
    obs = _rng(seed, 4)
    missing = "complete"
    if obs.random() < library.raw["missing_probability"]:
        missing = str(obs.choice(["mcar", "access"]))
    core, binary = _measure(factors, strength, k, _rng(seed, 5), _rng(seed, 6), missing)
    mechanism = draw_mechanism(
        library, seed, core, effect=effect, table_width=p - extra_features
    )
    endpoint = sample_outcome_type(prior, _rng(seed, 7))
    censor = (
        rmst.observed_censor_score(core, roles=mechanism.roles)
        if endpoint == "rmst"
        else None
    )
    episode = render(
        mechanism, endpoint, binary_scale=binary_scale, censor_score=censor
    )
    if include_conversion_effect:
        episode["_unified"] = mechanism
    # Permute while assembling the table. Bounded blocks keep working memory
    # independent of the number of distractors, including at N=20k and P=3500.
    dest = _rng(seed, 8).permutation(p)
    x = np.empty((n_total, p), dtype=np.float32)
    x[:, dest[:k]] = core
    roles = np.zeros(p, dtype=np.int64)
    roles[dest[:k]] = mechanism.roles
    pad, pad_mask = _rng(seed, 30), _rng(seed, 31)
    parents = None
    if p > k and pad.random() < library.raw["proxy_probability"]:
        idx = pad.integers(k, size=int(pad.integers(1, min(8, p - k) + 1)))
        values = core[:, idx]
        ok = np.isfinite(values)
        mean = np.where(ok, values, 0.0).sum(0) / np.maximum(ok.sum(0), 1)
        parents = _unit(np.where(ok, values, mean))
    for start in range(k, p, 128):
        cols = dest[start : start + 128]
        x[:, cols] = _measure(
            factors,
            strength,
            len(cols),
            pad,
            pad_mask,
            missing,
            parents if start == k else None,
        )[0]
    episode.update(X=x, M=np.isnan(x).astype(np.float32), roles=roles)
    meta = episode["meta"]
    support = {key: dest[indices].tolist() for key, indices in meta["support"].items()}
    meta.update(
        p=p,
        pool_size=k,
        support=support,
        selection=selection,
        missingness=missing,
        single_binary=bool(p == 1 and binary[0]),
        n_proxy=0 if parents is None else parents.shape[1],
    )
    return episode
