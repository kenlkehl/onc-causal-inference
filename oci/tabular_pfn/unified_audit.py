"""Profile realized study diversity before spending a training budget."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from causal_programs import unified

from . import unified_prior
from .presets import get_preset
from .prior import PriorConfig, sample_tabular_study
from .program_prior import load_library

PRESET = "SparseTabularCausalPFN"


def _quantiles(values):
    return (
        dict(zip(("p10", "p50", "p90"), np.quantile(values, [0.1, 0.5, 0.9]).tolist()))
        if values
        else {}
    )


def _rate_summary(rows):
    """Keep marginal rates distinct from extreme probabilities within a study."""
    if not rows:
        return {"studies": 0}
    means = np.array([r["mean"] for r in rows])
    return {
        "studies": len(rows),
        "draws": dict(Counter(r["band"] for r in rows)),
        "study_means": {
            **_quantiles(means.tolist()),
            "minimum": float(means.min()),
            "maximum": float(means.max()),
            "below_05": int((means < 0.05).sum()),
            "below_10": int((means < 0.10).sum()),
            "above_90": int((means > 0.90).sum()),
            "above_95": int((means > 0.95).sum()),
        },
        "patients": {
            k: sum(r[k] for r in rows) for k in ("total", "below_05", "above_95")
        },
    }


def _rates(band, probabilities):
    return {
        "band": band,
        "mean": float(np.mean(probabilities, dtype=np.float64)),
        "total": len(probabilities),
        "below_05": int((probabilities < 0.05).sum()),
        "above_95": int((probabilities > 0.95).sum()),
    }


def realized_coverage(ep):
    """Joint events in the generated data, rather than counts of proposed operators.

    The margins are diagnostic cutoffs in probability, noise SD and horizon
    fractions. Nothing in this function influences sampling or retries.
    """
    m = ep["meta"]
    t, y, h = (set(m["support"][k]) for k in ("t", "y", "tau"))
    endpoint = m["outcome_type"]
    unit = m["noise_unit"] if endpoint == "continuous" else 1.0
    margin = 0.2 if endpoint == "continuous" else 0.03
    effect = ep["true_ite"].astype(float) / unit
    two_sided = min(np.mean(effect > margin), np.mean(effect < -margin)) >= 0.1
    separate = bool(h) and not h.intersection(t | y)
    # A two-way product plus a main effect isn't a three-way interaction.
    joint = separate and m["operators"]["tau"] in (["product"], ["epistasis"])
    pair = joint and len(h) == 2
    complete = m["missingness"] == "complete" and not m["extraction"]
    n = m["n_ctx"]
    quiet = False
    if pair and complete and n >= 1000:
        # Small marginal correlations are a descriptive check only. Skip
        # degenerate columns instead of crediting undefined correlations.
        x = np.column_stack((ep["X"][:n, sorted(h)], ep["t"][:n], ep["y"][:n]))
        if (np.ptp(x, axis=0) > 0).all():
            quiet = bool(np.max(np.abs(np.corrcoef(x.T)[:2, 2:])) < 0.10)
    # Expected crude difference under a null effect, conditional on context X.
    # No sampling noise from the realized treatment or outcome draws.
    e = ep["true_propensity"][:n].astype(float)
    base = ep["true_y0"][:n].astype(float) / unit
    gap = np.mean((base - base.mean()) * (e - e.mean())) / max(
        e.mean() * (1 - e.mean()), 1e-12
    )
    measured = complete and not m["unmeasured"] and not m["collider_parents"]
    confounded_null = measured and bool(t & y) and m["effect_structure"] == "zero"
    return {
        "separate_main": separate and len(h) == 1,
        "separate_pair": pair,
        "separate_triple": joint and len(h) == 3,
        "separate_pair_complete": pair and complete,
        "low_marginal_pair": quiet,
        "separate_pair_two_sided": pair and bool(two_sided),
        "two_sided": bool(two_sided),
        "measured_confounding_null": confounded_null,
        "measured_null_positive_gap": confounded_null and bool(gap > margin),
        "measured_null_negative_gap": confounded_null and bool(gap < -margin),
        "measured_shared_support": measured and bool(t) and t == y,
    }


def _describe(rows):
    one_unit = len({m["outcome_type"] for m in rows}) == 1
    signals = {}
    for axis in ("propensity", "baseline", "effect"):
        values = [m["signals"][axis] for m in rows]
        targeted = [v for v in values if v["floor"] > 0]
        signals[axis] = {
            "bands": dict(Counter(v["band"] for v in values)),
            "targeted": len(targeted),
            "retried": sum(v["attempts"] > 1 for v in values),
            "missed": sum(v["missed"] for v in values),
            "targeted_values": {
                metric: _quantiles(
                    [v["value"] for v in targeted if v["metric"] == metric]
                )
                for metric in sorted({v["metric"] for v in targeted})
            }
            if one_unit or axis == "propensity"
            else None,
        }
    return {
        "studies": len(rows),
        "realized_coverage": {
            k: sum(m["coverage_counts"][k] for m in rows)
            for k in rows[0]["coverage_counts"]
        }
        if rows
        else {},
        "exact_zero": sum(m["effect_structure"] == "zero" for m in rows),
        "sign_change": sum(m["sign_change"] for m in rows),
        "randomized": sum(m["randomized"] for m in rows),
        "assignment_and_outcome_shared": sum(
            m["n_conf"] + m["n_dual"] > 0 for m in rows
        ),
        "realized_constant": sum(m["effect_sd"] < 1e-7 for m in rows),
        "collapsed_support": sum(
            m["requested_structure"] != m["effect_structure"] for m in rows
        ),
        "treatment_scales": dict(Counter(m["treatment_scale"] for m in rows)),
        "structures": dict(Counter(m["effect_structure"] for m in rows)),
        "active_columns": _quantiles([m["n_active"] for m in rows]),
        "needle_eligible": sum(m["needle_eligible"] for m in rows),
        "needle_draws": sum(m["needle"] for m in rows),
        "needle_structural_columns": dict(
            Counter(m["structural_columns"] for m in rows if m["needle"])
        ),
        "realized_one_or_two": sum(
            m["needle_eligible"] and 1 <= m["structural_columns"] <= 2 for m in rows
        ),
        "varying_effect_sd": _quantiles(
            [
                m["effect_sd"] / m.get("noise_unit", 1.0)
                for m in rows
                if not m["is_constant_cate"]
            ]
        )
        if one_unit
        else None,
        "signals": signals,
    }


def profile(prior, *, studies, patients, seed, single_draws, queries=0):
    """Ordinary study mix plus a separate probe conditional on one complete binary variable."""
    lib = load_library(prior.library_path)
    if not isinstance(lib, unified.UnifiedPrior):
        raise TypeError("expected a unified prior")
    if studies < 1 or patients < 4 or single_draws < 0:
        raise ValueError("invalid audit dimensions")
    cells = defaultdict(list)
    operators = Counter()
    if queries < 0:
        raise ValueError("queries must be nonnegative")
    assignment_rates, untreated_rates, smaller_arms = [], [], []
    treated_rates, factors, sensitivity = [], [], []
    signs = defaultdict(list)
    constant_binary = 0
    for i in range(studies):
        ep = sample_tabular_study(
            seed + 2 * i, patients + queries, n_ctx=patients, prior=prior
        )
        m = dict(ep["meta"], coverage_counts=realized_coverage(ep))
        for key, columns in m["support"].items():
            sensitivity.extend(
                m["permutation_sensitivity"][key][str(j)] for j in columns
            )
        assignment = m.get("propensity_band", "ordinary")
        cells["propensity/" + assignment].append(m)
        assignment_rates.append(_rates(assignment, ep["true_propensity"][:patients]))
        treated = int(ep["t"][:patients].sum())
        smaller_arms.append(min(treated, patients - treated))
        if m["outcome_type"] == "binary":
            baseline = m.get("binary_baseline_band", "ordinary")
            cells["binary_baseline/" + baseline].append(m)
            untreated_rates.append(_rates(baseline, ep["true_y0"][:patients]))
            treated_rates.append(_rates(baseline, ep["true_y1"][:patients]))
            factors.append(m["effect_multiplier"])
            constant_binary += int(np.ptp(ep["y"][:patients]) == 0)
            ate = m["mean_effect"]
            signs[f"{baseline}/{m['treatment_scale']}/{np.sign(ate):+.0f}"].append(
                abs(ate)
            )
        if m["needle_eligible"]:
            cells["wide/needle" if m["needle"] else "wide/ordinary"].append(m)
        for group in m["operators"].values():
            operators.update(group)
        width = "1-5" if m["p"] <= 5 else "6-19" if m["p"] <= 19 else "20+"
        cells["population/" + m.get("column_family", "factor")].append(m)
        if m["p"] >= 200:
            cells["200+"].append(m)
            cells[m["outcome_type"] + "/200+"].append(m)
        for key in (
            "all",
            width,
            m["outcome_type"],
            m["outcome_type"] + "/" + width,
            m["outcome_type"] + "/" + m["treatment_scale"],
            "observation/" + m["missingness"],
        ):
            cells[key].append(m)
    single = []
    signatures = Counter()
    directions = Counter()
    binary = replace(prior, continuous_outcome_prob=0.0, survival_outcome_prob=0.0)
    for i in range(single_draws):
        ep = sample_tabular_study(
            seed + 2 * (studies + i), patients, num_features=1, prior=binary
        )
        x = ep["X"][:, 0]
        if (
            not ep["meta"]["single_binary"]
            or not np.isfinite(x).all()
            or np.ptp(x) == 0
        ):
            continue
        single.append(dict(ep["meta"], coverage_counts=realized_coverage(ep)))
        a, b = [float(ep["true_ite"][x == level].mean()) for level in (0, 1)]
        # Count repeated treatment surfaces to 0.1 percentage point. The deliberate
        # zero has its own count and does not mask collapse among active effects.
        if ep["meta"]["effect_structure"] != "zero":
            signatures[round(a, 3), round(b, 3)] += 1
            directions[
                "higher" if b > a + 0.001 else "lower" if b < a - 0.001 else "similar"
            ] += 1
    cells["single_complete_binary"] = single
    return {
        "schema": "unified_profile_v1",
        "prior": lib.name,
        "prior_sha256": lib.sha256,
        "code_sha256": unified_prior.generator_hashes(),
        "seed": seed,
        "patients": patients,
        "queries": queries,
        "permutation": {
            "checks": len(sensitivity),
            "inert": sum(v <= 1e-6 for v in sensitivity),
            "minimum": min(sensitivity, default=None),
        },
        "studies": studies,
        "single_draws": single_draws,
        "endpoint_probabilities": {
            "continuous": prior.continuous_outcome_prob,
            "rmst": prior.survival_outcome_prob,
        },
        "operators": dict(operators),
        "rates": {
            "treatment": _rate_summary(assignment_rates),
            "binary_untreated": _rate_summary(untreated_rates),
            "binary_treated": _rate_summary(treated_rates),
            "constant_binary_contexts": constant_binary,
            "contraction": _quantiles(factors),
            "absolute_ate_by_sign": {
                k: {"n": len(v), **_quantiles(v)} for k, v in signs.items()
            },
            "observed_smaller_arm": {
                **_quantiles(smaller_arms),
                "minimum": min(smaller_arms),
                "empty": smaller_arms.count(0),
                "below_10": sum(n < 10 for n in smaller_arms),
            },
        },
        "cells": {k: _describe(v) for k, v in cells.items()},
        "single_nonzero": {
            "studies": sum(signatures.values()),
            "distinct_pairs": len(signatures),
            "largest_repeat": max(signatures.values(), default=0),
            "contrast_direction": dict(directions),
        },
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--prior", default=get_preset(PRESET)["prior"]["library_path"])
    args.add_argument("--studies", type=int, default=2000)
    args.add_argument("--single-draws", type=int, default=4000)
    args.add_argument("--patients", type=int, default=80, help="Context patients")
    args.add_argument("--queries", type=int, default=128)
    args.add_argument("--seed", type=int, default=73819001)
    args.add_argument("--out", type=Path, required=True)
    a = args.parse_args()
    prior = PriorConfig(**{**get_preset(PRESET)["prior"], "library_path": a.prior})
    result = profile(
        prior,
        studies=a.studies,
        patients=a.patients,
        queries=a.queries,
        seed=a.seed,
        single_draws=a.single_draws,
    )
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with a.out.open("x") as fp:
        fp.write(encoded + "\n")
    print(
        json.dumps(
            {
                "needle": {
                    k: result["cells"]["all"][k]
                    for k in (
                        "needle_eligible",
                        "needle_draws",
                        "needle_structural_columns",
                        "realized_one_or_two",
                    )
                },
                "signals": result["cells"]["all"]["signals"],
                "single_nonzero": result["single_nonzero"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
