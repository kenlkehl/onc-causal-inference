"""Reproduce the public column order and missingness examples without a benchmark.

Run against either the locked estimator or the proposed post-score repair.
Only --full runs the eight full fits of the 56-patient hand-built fixture.
"""

import argparse
import json

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy
from scripts.swarm.round7_factual import SETTINGS
from tests.test_round7_repairs import _stub_propensities


def covariates(n, kind):
    i = np.arange(n)
    if kind == "assignment":
        nuisance = np.tile(
            (((np.arange(28)[:, None] + 1) * np.arange(1, 33)[None, :]) % 37) < 18,
            (2, 1),
        )
        return np.column_stack([i < 24, nuisance]).astype(float)
    if kind == "tied":
        v = np.r_[i[:28] < 24, np.arange(28) >= 14]
        low = np.r_[i[:28] < 24, np.arange(28) < 14]
        choices = np.random.default_rng(53299)
        extra = [
            np.r_[
                i[:28] < 24,
                np.isin(
                    np.arange(28), np.r_[0, choices.choice(27, 13, replace=False) + 1]
                ),
            ]
            for _ in range(31)
        ]
        return np.column_stack([v, low, *extra]).astype(float)
    if kind == "rmst":
        return np.column_stack([i % 24 < 10] + [i % 2] * 64).astype(float)
    if kind == "assignment_na":
        x = (i < 24).astype(float)[:, None]
        x[32:38] = np.nan
        return x
    if kind == "rmst_na":
        x = (i % 24 < 10).astype(float)[:, None]
        x[[10, 11, 34, 35]] = np.nan
        return x
    raise ValueError(kind)


def example(kind, reverse=False, flip=False, method="reference", full=False, when=0.4):
    rmst = kind.startswith("rmst")
    n = 48 if rmst else 56
    i = np.arange(n)
    a = (i < n // 2).astype(np.int8)
    if flip:
        a = 1 - a
    x = covariates(n, kind)
    if reverse:
        if kind == "tied":
            x = np.roll(x, -1, axis=1)
        elif kind.endswith("na"):
            x = 1 - x
        else:
            x = x[:, ::-1].copy()
    if rmst:
        t = np.where(i < 10, when, 1.0)
        ev = np.zeros(48, dtype=np.int8)
        d = u._check_conditional_rmst_support_and_bounds(
            x, a, t, ev, horizon=1.0, Z_q=x[[0, 12, 10]], v35_enhanced=True
        )
        return {
            "held": d["support_failed"],
            "warnings": d["followup_unsupported_query_mask"],
            "leaves": len(d["failed_leaves"]),
            "reason": d["abstention_reason"],
        }
    query = [0, 30] if full else [0, 30, 34]
    study = FactualStudy(
        "toy", "continuous", "tabular_only", a, np.cos(i), len(query), x, x[query]
    )
    with pytest.MonkeyPatch.context() as m:
        if not full:
            folds = u._swap_symmetric_folds(a, 5, seed=17)
            _stub_propensities(m, folds, np.full(n, 0.5), study.n_q, [0.01] * 5)
        pred = u.UnifiedCausalPipelineV35(**SETTINGS[method]).fit_predict(study, seed=0)
        pred.validate(study.n_q, study.outcome_type)
        e = pred.extra
        obs = e["observed_support"]
        return {
            "held": e["point_estimate_withheld"],
            "reason": e.get("abstention_reason"),
            "cells": len(obs["discrete_zero_cells"]),
            "family": obs["n_1d_cells_tested"],
            "warnings": [not v for v in e["query_positivity_supported"]],
            "ate": pred.ate if not e["point_estimate_withheld"] else None,
        }


def checks(full):
    for kind in ("assignment", "assignment_na", "tied", "rmst", "rmst_na"):
        for when in (0.4, 0.97) if kind.startswith("rmst") else (0.4,):
            for flip in (False, True):
                for reverse in (False, True):
                    yield dict(
                        kind=kind,
                        when=when if kind.startswith("rmst") else None,
                        flip=flip,
                        reverse=reverse,
                        **example(kind, reverse, flip, when=when),
                    )
    if full:
        for flip in (False, True):
            for method in SETTINGS:
                for reverse in (False, True):
                    yield dict(
                        kind="full",
                        method=method,
                        flip=flip,
                        reverse=reverse,
                        **example(
                            "assignment", reverse, flip, method=method, full=True
                        ),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(list(checks(args.full)), allow_nan=False, indent=2, sort_keys=True)
    )
