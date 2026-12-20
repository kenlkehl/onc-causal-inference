"""Tests for the paired study design, scoring boundary and grouped sampling."""

import copy
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from oci.representation_lab import incidence as inc
from scripts.estimator_lab import event_experiment as run
from scripts.estimator_lab import event_population as design
from scripts.estimator_lab import metrics


def test_case_matching_and_effect_scales():
    for i in range(6):
        p = design.people(i, limit=1024, q=96, auxiliary=1500)
        for r in (0.00015, 0.35):
            p0 = design.risks(p, r)
            assert p0.min() > 0.35 * r and p0.max() < 0.65 + 0.35 * r
            for k in design.LAWS:
                a = design.example(p, p0, r, k, "randomized", 512)
                b = design.example(p, p0, r, k, "randomized", 960)
                c = design.example(p, p0, r, k, "confounded", 512)
                np.testing.assert_array_equal(a.target, b.target)
                np.testing.assert_array_equal(a.target, c.target)
                np.testing.assert_array_equal(a.study.y, b.study.y[:512])
                np.testing.assert_array_equal(a.study.x, b.study.x[:512])
                np.testing.assert_array_equal(a.study.a, b.study.a[:512])
                np.testing.assert_array_equal(a.study.query, c.study.query)
                assert (a.study.a != c.study.a).sum() > 4
                assert (np.abs(a.target[:, 0] - p0[p.limit :]) == 0.0).all()
                if k == "zero":
                    assert a.labels["effect_sd"] == 0.0
                if k == "common_odds":
                    np.testing.assert_allclose(
                        np.diff(logit(a.target), axis=1), p.sign * p.scale
                    )
                if k == "common_difference":
                    np.testing.assert_allclose(
                        np.diff(a.target, axis=1), 0.28 * r * p.sign
                    )
                if k == "mixed_sign":
                    diff = np.diff(a.target)
                    assert diff.max() > 0.0 and diff.min() < 0.0


def test_only_factual_observations_used_for_outcome():
    p = design.people(5, limit=720, q=41)
    p0 = design.risks(p, 0.1)
    a = design.example(p, p0, 0.1, "mixed_sign", "confounded", 512)
    poisoned = p0.copy()
    poisoned[512:] = 0.79
    b = design.example(p, poisoned, 0.1, "mixed_sign", "confounded", 512)
    assert not np.array_equal(a.target, b.target)
    for key in ("x", "a", "y", "query"):
        np.testing.assert_array_equal(getattr(a.study, key), getattr(b.study, key))
    assert metrics.fingerprint(a) != metrics.fingerprint(b)


def test_paired_differences_resample_populations_with_fixed_case_mix():
    b = run.weights(run.BOOT, 105)
    np.testing.assert_array_equal(run.weights(run.BOOT, 105), b)
    np.testing.assert_allclose(b.sum(1), 1.0)
    for j in range(6):
        np.testing.assert_allclose(b[:, j::6].sum(1), 1.0 / 6)
    rows = []
    for i, policy, law, method in product(
        range(design.COUNT), design.POLICIES, design.LAWS, inc.METHODS
    ):
        v = 1.0e-8 if method == "baseline" else 4.0e-8
        rows.append(
            {
                "method": method,
                "n": 1024,
                "rate": 0.01,
                "law": law,
                "policy": policy,
                "block": i,
                "dmse": v,
                "dave": v,
                "cmse": v,
                "tmse": v,
                "ccalsq": v,
                "tcalsq": v,
                "dvar": 0.0,
                "dpvar": 0.0,
                "dcov": 0.0,
            }
        )
    frame = pd.DataFrame(rows)
    paired = run.paired(frame)
    assert set(paired.metric) == set(run.EVAL)
    np.testing.assert_allclose(paired[["lo", "hi", "change"]], 1.0)
    assert paired.lower.max() == 0
    with pytest.raises(ValueError):
        run.paired(frame.iloc[1:])


def test_accept_only_matched_cases():
    x = design.people(2, limit=220, q=64)
    p0 = design.risks(x, 0.35)
    ex = design.example(x, p0, 0.35, "common_odds", "confounded", 200)
    n = ex.study.n
    z = np.random.default_rng(24).uniform(0.01, 0.98, (n + 64, 2))
    pred, diag = inc.alternatives(z, ex.study.a, ex.study.y)
    key = tuple(ex.labels[k] for k in run.FIELDS)
    saved = {
        "labels": ex.labels,
        "sample": metrics.fingerprint(ex),
        "info": diag,
        "scores": {k: metrics.score(b, ex) for k, b in pred.items()},
        "version": "v",
    }
    assert run.checked(saved, key, "v") is saved
    with pytest.raises(ValueError):
        run.checked(saved, key, "mismatch")
    bad = copy.deepcopy(saved)
    bad["scores"]["boundary"]["dvar"] += 0.15
    with pytest.raises(ValueError):
        run.checked(bad, key, "v")
    bad = copy.deepcopy(saved)
    bad["info"]["events"] += 1
    with pytest.raises(ValueError):
        run.checked(bad, key, "v")
