"""Invented patients only. Exercise the real V3.5 fit and explicit split paths."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from oci.swarm_pipeline import encounter_splits
from oci.swarm_pipeline import unified_v3 as v
from oci.swarm_pipeline.schema import FactualStudy, PatientEncounter, PatientHistory


def history(sign):
    # Identical days, settings, code counts and last-day completeness.
    letters = ("K20.9", "D50.9") if sign > 0 else ("D50.9", "K20.9")
    return PatientHistory(
        encounters=tuple(
            PatientEncounter(day, "clinic", (code,), ("00100",))
            for day, code in zip((-51, -3), letters, strict=True)
        )
    )


def study(n=64, q=12, outcome="continuous", manual=False):
    rng = np.random.default_rng(130)
    x = rng.choice((-1, 1), size=n + q)
    z = rng.normal(size=(n + q, 2))
    a = (rng.random(n) < 0.5 + 0.14 * x[:n]).astype(int)
    y = x[:n] + a * 0.3 + rng.normal(size=n) * 0.6
    extra = {}
    if manual:
        extra.update(X_manual_ctx=z[:n], X_manual_q=z[n:])
    if outcome == "binary":
        y = (y > 0).astype(int)
    if outcome == "rmst":
        t = rng.exponential(8 * np.exp(y * 0.4))
        y = np.minimum(10, t)
        extra.update(
            event_indicator_ctx=(t <= 10).astype(int),
            event_time_ctx=y,
            rmst_horizon=10.0,
        )
    return FactualStudy(
        "probe",
        outcome,
        "multimodal",
        a,
        y,
        q,
        histories_ctx=tuple(map(history, x[:n])),
        histories_q=tuple(map(history, x[n:])),
        **extra,
    )


def model(mode, jobs=1):
    return v.UnifiedCausalPipelineV35(
        encounter_mode=mode,
        n_folds=2,
        n_fold_jobs=jobs,
        use_neural_text=False,
        use_neural_numeric=False,
        cf_trees=8,
    )


def same(a, b, skip=0):
    for name in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
        np.testing.assert_allclose(
            getattr(a, name), getattr(b, name), atol=1e-10, rtol=0
        )
    for name in ("mu0", "mu1", "cate", "propensity_q"):
        np.testing.assert_allclose(
            getattr(a, name)[skip:], getattr(b, name)[skip:], atol=1e-10, rtol=0
        )
    assert a.extra["abstained"] == b.extra["abstained"]
    assert (
        a.extra["query_positivity_supported"][skip:]
        == b.extra["query_positivity_supported"][skip:]
    )
    for key, x in a.extra["_oof_audit_arrays"].items():
        np.testing.assert_allclose(
            x, b.extra["_oof_audit_arrays"][key], atol=1e-10, rtol=0
        )


def test_request_and_early_exit():
    for bad in ("codes", 1, False, [], "ALL"):
        with pytest.raises(ValueError, match="encounter_mode"):
            model(bad)
    with pytest.raises(ValueError, match="exclude_cadence"):
        v.UnifiedCausalPipelineV35(encounter_mode="sequence", exclude_cadence=True)
    s = study()
    a = np.zeros(s.n_ctx, dtype=int)
    a[0] = 1
    s = replace(
        s,
        A_ctx=a,
        histories_q=(
            PatientHistory(),
            PatientHistory(encounters=()),
            *s.histories_q[2:],
        ),
    )
    with pytest.warns(UserWarning, match="encounter_mode"):
        p = model(None).fit_predict(s)
    assert p.extra["encounters"]["inactive_reason"] == "disabled"
    p = model("sequence").fit_predict(s)
    trace = p.extra["encounters"]
    assert p.extra["point_estimate_withheld"]
    assert (
        trace["folds"] == [] and trace["inactive_reason"] == "withheld_before_fitting"
    )
    assert trace["query"] == {"missing": 1, "empty": 1, "populated": 10, "visits": 20}


@pytest.mark.parametrize("kind", ["continuous", "binary", "rmst"])
def test_sequence_only_affects_predictions_when_dates_are_informative(kind):
    s = study(outcome=kind)
    a = model("off").fit_predict(s)
    b = model("bag").fit_predict(s)
    same(a, b)
    pred = model("sequence").fit_predict(s)
    pred.validate(s.n_q, s.outcome_type, horizon=s.rmst_horizon)
    assert not pred.extra["abstained"]
    assert np.ptp(pred.mu0) > 0.05
    assert not np.allclose(a.mu0, pred.mu0)
    for fold in pred.extra["encounters"]["folds"]:
        assert fold["widths"]["sequence"] >= 2
        assert fold["widths"]["presence"] == fold["widths"]["bag"] == 0
        assert fold["inactive_reason"] is None
        assert fold["training"]["visits"] == 2 * fold["training"]["populated"]


def test_context_off_unknown_queries_and_reuse():
    s = study(manual=True)
    missing = replace(s, histories_ctx=(PatientHistory(),) * s.n_ctx)
    est = model("sequence")
    b = est.fit_predict(s)
    c = est.fit_predict(missing)
    assert c.extra["encounters"]["inactive_reason"] == "no_training_feed"
    assert all(sum(f["widths"].values()) == 0 for f in c.extra["encounters"]["folds"])
    same(c, model("off").fit_predict(missing))
    same(model("off").fit_predict(s), c)
    # Vary a single query's number, novelty and pattern of visits.
    novel = PatientHistory(
        encounters=(PatientEncounter(-10, "new", None, ("00395",)),) * 5
    )
    d = est.fit_predict(replace(s, histories_q=(novel, *s.histories_q[1:])))
    same(b, d, 1)
    assert b.extra["encounters"]["folds"] == d.extra["encounters"]["folds"]


@pytest.mark.parametrize("n", [88, 138])
def test_real_maps_only_see_corresponding_training_histories(monkeypatch, n):
    s = study(n=n, manual=True)
    # Vary the raw encounter tuple identity, not any derived predictors.
    lookup = {id(h.encounters): i for i, h in enumerate(s.histories_ctx)}
    log = []
    original = encounter_splits.fit_encounter_features

    def observer(train, *, mode):
        log.append(frozenset(lookup[id(h.encounters)] for h in train))
        return original(train, mode=mode)

    with monkeypatch.context() as m:
        m.setattr(encounter_splits, "fit_encounter_features", observer)
        model("sequence").fit_predict(s)
    folds = v._swap_symmetric_folds(s.A_ctx, 2, seed=17)
    # One full context-only map for diagnostics and support. No query tuple can enter.
    assert log.count(frozenset(range(n))) == 1
    tr_sets = []
    for k in range(2):
        rows = np.flatnonzero(folds != k)
        tr_sets.append(set(rows))
        assert frozenset(rows) in log
        inner = v._swap_symmetric_folds(
            s.A_ctx[rows], 2 if n == 88 else 3, seed=101 + k * 31
        )
        for j in np.unique(inner):
            assert frozenset(rows[inner != j]) in log
            if n == 138:
                assert frozenset(rows[inner == j]) in log
    assert all(any(set(item) <= tr for tr in tr_sets) for item in log[1:])
    assert min(map(len, log)) <= n // 6


def test_query_and_conditional_gap_when_no_manual_columns():
    s = study(n=144)
    x = np.arange(s.n_ctx) % 3 == 0
    a = np.where(x, 0, np.arange(s.n_ctx) % 2)
    p = model("bag").fit_predict(
        replace(
            s,
            A_ctx=a,
            histories_ctx=tuple(
                PatientHistory(encounters=()) if i else history(1) for i in x
            ),
            histories_q=(PatientHistory(encounters=()), history(1)) * 6,
        )
    )
    assert p.extra["point_estimate_withheld"]
    assert p.extra["encounters"]["folds"]
    assert p.extra["query_positivity_supported"] == [False, True] * 6


def test_discrete_empirical_support_retains_native_dtypes_and_unknowns():
    a = np.arange(120) % 2
    x = (np.int64(2**60) + a).reshape(-1, 1)
    y = np.column_stack(np.array([0.2, 0.3], dtype=np.float32))
    raw = (np.where(a, 1.0, np.nan)[:, None], np.array([[np.nan], [1.0]]))
    cols = list(v._support_columns(x, x[:2], raw))
    assert cols[0][1].dtype == np.int64 and cols[1][1].dtype == np.float64
    np.testing.assert_array_equal(v._direct_support_codes(*cols[0][1:])[1], [0, 1])
    np.testing.assert_array_equal(v._direct_support_codes(*cols[1][1:])[1], [1, 0])
    perturbed = np.nextafter(y, np.float32(0.0))
    one = next(v._support_columns(y.T, perturbed.T, raw))
    np.testing.assert_array_equal(v._direct_support_codes(*one[1:])[1], [0, 1])
