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
    collider_parents,
    draw_mechanism,
    render,
    reserved_count,
)

from .prior import _realize_column_types, sample_outcome_type


def generator_hashes():
    """Identify the common engine, outcome laws and tabular adapter alongside the prior bytes."""
    from causal_programs import numeric, unified

    from . import prior, program_prior

    paths = [
        Path(p)
        for p in (
            __file__,
            unified.__file__,
            numeric.__file__,
            rmst.__file__,
            prior.__file__,
            program_prior.__file__,
        )
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def validate_endpoints(prior):
    if prior.survival_outcome_prob > 0 and prior.survival_estimand != "rmst":
        raise ValueError(
            "unified prior requires survival_estimand='rmst' for time-to-event outcomes"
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


def _measure(factors, strength, p, rng, family="factor"):
    n, rank = factors.shape
    # Draw parents and distractors from the same family. None of these
    # column types identifies the number, location or role of the parents.
    if family == "independent_binary":
        rate = rng.uniform(0.20, 0.80, p)
        return (rng.random((n, p), dtype=np.float32) < rate).astype(
            np.float32
        ), np.ones(p, bool)
    if family == "independent_balanced":
        return rng.integers(0, 2, (n, p), dtype=np.int8).astype(np.float32), np.ones(
            p, bool
        )
    if family == "independent_normal":
        return rng.standard_normal((n, p), dtype=np.float32), np.zeros(p, bool)
    loadings = rng.normal(size=(rank, p)).astype(np.float32)
    loadings /= np.linalg.norm(loadings, axis=0).clip(min=1e-8)
    latent = (factors @ loadings) * np.float32(strength)
    latent += np.sqrt(np.float32(1.0 - strength**2)) * rng.standard_normal(
        (n, p), dtype=np.float32
    )
    return _realize_column_types(latent, rng)


def _mask(values, access, rng, missing, heavy, n_ctx):
    if missing == "complete":
        return np.zeros(values.shape, bool)
    rate = rng.uniform(
        *((0.55, 0.95) if heavy else (0.03, 0.48)), size=values.shape[1]
    ).astype(np.float32)
    if missing != "mcar":
        logit = np.log(rate / (1.0 - rate)) + access
        if missing == "mnar":
            logit += _unit(values).astype(np.float32) * rng.uniform(
                -1.7, 1.7, values.shape[1]
            )
        rate = expit(logit)
    mask = rng.random(values.shape, dtype=np.float32) < rate
    # Enforce minimal observation support without looking at treatments or labels.
    for j in np.flatnonzero((~mask[:n_ctx]).sum(0) < 2):
        mask[rng.choice(n_ctx, min(2, n_ctx), replace=False), j] = False
    return mask


def _clinical_inputs(core, mask, width, factors, seed, options, missing, heavy, n_ctx):
    """Create pre-treatment utilization and recording states before structural draws."""
    n, k = core.shape
    rng = _rng(seed, 73)
    active = np.flatnonzero(core.std(0, dtype=np.float64) > 1e-7)
    extra, parents = [], {}
    if len(active) and width - k >= 5 and rng.random() < options.get("presence", 0.0):
        severity = int(rng.choice(active))
        parents.update(access=k, severity=severity)
        z = _unit(core[:, severity])
        access = rng.normal(size=n)
        visits = rng.poisson(np.exp(np.clip(0.5 + 0.8 * z + 0.7 * access, -3, 3)))
        visits[rng.random(n) < 0.2] = 0
        burst = rng.poisson(visits * expit(z + access))
        dropout = (visits > 0) & (rng.random(n) < expit(-1 + z - access))
        extra.extend([access, visits, burst, dropout, visits > 0])
    sources = active[mask[:, active].any(0)]
    if (
        len(sources)
        and width > k + len(extra)
        and rng.random() < options.get("unknown", 0.0)
    ):
        parent = int(rng.choice(sources))
        unknown = mask[:, parent] & (rng.random(n) < 0.45)
        if unknown.any() and not unknown.all():
            parents.update(unknown_parent=parent, unknown=k + len(extra))
            extra.append(unknown)
    if extra:
        values = np.column_stack(extra).astype(np.float32)
        flags = _mask(values, factors[:, :1], _rng(seed, 74), missing, heavy, n_ctx)
        core = np.column_stack((core, values))
        mask = np.column_stack((mask, flags))
    return core, mask, parents


def _clinical_columns(x, core, roles, seed, options, meta):
    """Populate reserved distractor columns with independent measurement processes."""
    rng = _rng(seed, 68)
    active = np.flatnonzero(roles)
    n, width = x.shape
    j = 0

    def reserve(name, count, probability):
        nonlocal j
        if j + count > width or rng.random() >= probability:
            return None
        meta[name] = list(range(j, j + count))
        j += count
        return x[:, j - count : j]

    cols = reserve("collider", 1, float(meta["collider_parents"]))
    if cols is not None:
        left, right = collider_parents(seed, n)
        cols[:, 0] = left + right + rng.normal(0, 0.3, n)
    if not len(active):
        return j
    parent = int(rng.choice(active))
    z = _unit(core[:, parent])
    cols = reserve("fragment", 3, options.get("fragment", 0))
    if cols is not None:
        cols[:] = np.column_stack((z, -z, z > 0.25)) + rng.normal(0, 0.07, (n, 3))
        meta["fragment_parent"] = parent
    cols = reserve("similarity", 4, options.get("similarity", 0))
    if cols is not None:
        emb = rng.normal(size=(n, 3, 8))
        emb[:, :, 0] += z[:, None]
        emb /= np.maximum(np.linalg.norm(emb, axis=2, keepdims=True), 1e-10)
        refs = rng.normal(size=(8, 4))
        refs /= np.linalg.norm(refs, axis=0)
        cols[:] = (emb @ refs).max(axis=1)
    return j


def sample_unified_study(
    seed,
    n_total,
    *,
    library: UnifiedPrior,
    prior,
    num_features=None,
    extra_features=0,
    n_ctx=None,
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
    n_ctx = n_total if n_ctx is None else int(n_ctx)
    if not 1 <= n_ctx <= n_total:
        raise ValueError("invalid context length")
    options = library.raw.get("clinical", {})
    coverage = library.raw.get("coverage", {})
    family = "factor"
    if coverage:
        # Use the native width, never the optional padded width, for feasibility.
        k = min(p, max(k, reserved_count(library, seed) + 1))
        population = _rng(seed, 86)
        if population.random() < coverage["independent_columns"]:
            family = str(
                population.choice(
                    ["independent_binary", "independent_balanced", "independent_normal"]
                )
            )
    if p >= 15 and _rng(seed, 61).random() < options.get("dense", 0):
        k = min(p, max(k, int(_rng(seed, 71).integers(15, 41))))
    p += int(extra_features)
    factors, selection, strength = _population(seed, n_total)
    obs = _rng(seed, 4)
    missing = "complete"
    if obs.random() < library.raw["missing_probability"]:
        missing = (
            "mnar"
            if obs.random() < options.get("mnar", 0)
            else str(obs.choice(["mcar", "access"]))
        )
    heavy = missing != "complete" and obs.random() < options.get("heavy", 0)
    core, binary = _measure(factors, strength, k, _rng(seed, 5), family)
    dag = family == "factor" and k >= 2 and obs.random() < options.get("dag", 0)
    if dag:
        core[:, 1] += np.sin(_unit(core[:, 0])) * 0.9
        binary[1] = False
    categories = (
        family == "factor" and k >= 5 and obs.random() < options.get("one_hot", 0)
    )
    if categories:
        stage = np.digitize(_unit(core[:, -1]), [-0.8, 0, 0.8])
        core[:, -4:] = np.eye(4)[stage]
        binary[-4:] = True
    mask = _mask(core, factors[:, :1], _rng(seed, 6), missing, heavy, n_ctx)
    original_k = k
    core, mask, inputs = _clinical_inputs(
        core, mask, p - extra_features, factors, seed, options, missing, heavy, n_ctx
    )
    k = core.shape[1]
    mechanism = draw_mechanism(
        library,
        seed,
        core,
        n_ctx=n_ctx,
        effect=effect,
        table_width=p - extra_features,
        mask=mask,
        clinical_inputs=inputs,
    )
    observed = core.copy()
    extraction = obs.random() < options.get("extraction", 0) and not mechanism.meta.get(
        "shared_adjustment"
    )
    if extraction:
        ix = obs.random(core.shape) < obs.uniform(0.02, 0.17)
        observed[ix] = core[obs.permutation(n_total)][ix]
    observed[mask] = np.nan
    endpoint = sample_outcome_type(prior, _rng(seed, 7))
    censor = (
        rmst.observed_censor_score(observed, roles=mechanism.roles)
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
    x[:, dest[:k]] = observed
    roles = np.zeros(p, dtype=np.int64)
    roles[dest[:k]] = mechanism.roles
    pad, pad_mask = _rng(seed, 30), _rng(seed, 31)
    meta = episode["meta"]
    if "access" in inputs:
        i = inputs["access"]
        meta.update(
            presence=dest[i : i + 5].tolist(),
            severity_parent=int(dest[inputs["severity"]]),
        )
    if "unknown" in inputs:
        meta.update(
            unknown=[int(dest[inputs["unknown"]])],
            unknown_parent=int(dest[inputs["unknown_parent"]]),
        )
    reserved = np.empty((n_total, min(p - k, 8)), dtype=np.float32)
    used = _clinical_columns(reserved, core, mechanism.roles, seed, options, meta)
    if used:
        block = reserved[:, :used]
        block[_mask(block, factors[:, :1], pad_mask, missing, heavy, n_ctx)] = np.nan
        x[:, dest[k : k + used]] = block
    for name in ("collider", "fragment", "similarity"):
        if name in meta:
            meta[name] = dest[k + np.asarray(meta[name])].tolist()
    if "fragment_parent" in meta:
        meta["fragment_parent"] = int(dest[meta["fragment_parent"]])
    active = np.flatnonzero(mechanism.roles)
    count = 0
    if len(active) and p > k + used and pad.random() < library.raw["proxy_probability"]:
        count = int(pad.integers(1, min(8, p - k - used) + 1))
        idx = pad.choice(active, size=count)
        values = _unit(core[:, idx])
        rho = pad.uniform(0.65, 0.95, count)
        # Orthogonalize the measurement error to keep the intended correlation
        # even in small cohorts or when the parent is a rare indicator.
        error = _unit(pad.normal(size=values.shape))
        error = _unit(error - values * (error * values).mean(axis=0))
        proxies = values * rho + error * np.sqrt(1.0 - rho**2)
        pmask = _mask(proxies, factors[:, :1], pad_mask, missing, heavy, n_ctx)
        cols = dest[k + used : k + used + count]
        meta["proxy_parents"] = list(zip(cols.tolist(), dest[idx].tolist()))
        meta["proxy_correlations"] = (_unit(proxies) * values).mean(0).tolist()
        proxies[pmask] = np.nan
        x[:, cols] = proxies
    for start in range(k + used + count, p, 128):
        cols = dest[start : start + 128]
        block = _measure(factors, strength, len(cols), pad, family)[0]
        block[_mask(block, factors[:, :1], pad_mask, missing, heavy, n_ctx)] = np.nan
        x[:, cols] = block
    # Copies can substitute for a poorly measured cause without being a
    # structural parent. Keep them out of both screening and role losses.
    role_targets = roles.copy()
    for key in ("fragment", "similarity"):
        role_targets[meta.get(key, [])] = -1
    if count:
        role_targets[[c for c, _ in meta["proxy_parents"]]] = -1
    episode.update(
        X=x, M=np.isnan(x).astype(np.float32), roles=roles, role_targets=role_targets
    )
    meta = episode["meta"]
    if coverage:
        meta["column_family"] = family
    support = {key: dest[indices].tolist() for key, indices in meta["support"].items()}
    meta.update(
        p=p,
        pool_size=k,
        support=support,
        selection=selection,
        missingness=missing,
        single_binary=bool(p == 1 and binary[0]),
        n_proxy=count,
        heavy_missingness=bool(heavy),
        extraction=bool(extraction),
        one_hot=dest[original_k - 4 : original_k].tolist() if categories else [],
        dag=bool(dag),
        permutation_sensitivity={
            key: {str(dest[int(i)]): value for i, value in data.items()}
            for key, data in meta["permutation_sensitivity"].items()
        },
    )
    return episode
