"""Stress inner widths, query isolation and evaluation-only failures."""

from dataclasses import replace

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as v
from oci.swarm_pipeline.neural_numeric import NeuralNumericMentionEncoder
from oci.swarm_pipeline.schema import (
    FactualStudy,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)


def _data():
    rng = np.random.default_rng(8179)
    n, q = 80, 16
    x = rng.normal(size=(n + q, 2))
    a = np.arange(n) % 2
    y = 0.5 * x[:n, 1] + a * rng.normal(size=n) + rng.normal(size=n)
    histories = tuple(
        PatientHistory(
            encounters=(PatientEncounter(-4, "clinic", (), (str(10000 + i),)),)
        )
        for i in range(n + q)
    )
    return FactualStudy(
        "example",
        "continuous",
        "multimodal",
        a,
        y,
        q,
        x[:n],
        x[n:],
        histories_ctx=histories[:n],
        histories_q=histories[n:],
    )


def test_nested_features_can_activate_when_outer_map_is_constant():
    s = _data()
    pred = v.UnifiedCausalPipelineV35(
        n_folds=5,
        n_fold_jobs=1,
        cf_trees=40,
        encounter_mode="bag",
        use_neural_text=False,
        use_neural_numeric=False,
    ).fit_predict(s, seed=0)
    assert pred.extra["encounters"]["inactive_reason"] == "no_variable_outer_features"
    for fold in pred.extra["fold_activity"]:
        assert fold["attached_widths"]["encounter"] == 0
        assert len(fold["inner_encounter_widths"]) == fold["inner_encounter_maps"]
        assert any(w["bag"] > 0 for w in fold["inner_encounter_widths"])


def test_singleton_and_parallel_with_manual_missingness_and_order():
    s = _data()

    def add(h, i):
        letters = ("C18.1", "J10") if i % 3 else ("J10", "C18.1")
        visits = tuple(
            PatientEncounter(day, "clinic", (code,), None)
            for day, code in zip((-12, -5), letters, strict=True)
        )
        return replace(h, encounters=visits)

    s = replace(
        s,
        histories_ctx=tuple(add(h, i) for i, h in enumerate(s.histories_ctx)),
        histories_q=tuple(add(h, i) for i, h in enumerate(s.histories_q)),
    )
    s.X_manual_ctx[::7, 0] = np.nan

    def fit(st, jobs):
        return v.UnifiedCausalPipelineV35(
            n_folds=2,
            n_fold_jobs=jobs,
            cf_trees=40,
            encounter_mode="sequence",
            use_neural_text=False,
            use_neural_numeric=False,
        ).fit_predict(st, seed=14)

    single = replace(
        s, n_q=1, X_manual_q=s.X_manual_q[:1], histories_q=s.histories_q[:1]
    )
    full = fit(s, 1)
    one = fit(single, 1)
    parallel = fit(s, 2)
    for p in (one, parallel):
        assert p.extra["encounters"]["folds"] == full.extra["encounters"]["folds"]
        assert not p.extra["point_estimate_withheld"]
        assert p.ate == pytest.approx(full.ate, rel=0, abs=1e-10)
        for k in ("mu0", "mu1", "cate", "propensity_q"):
            actual = getattr(p, k)
            np.testing.assert_allclose(
                actual, getattr(full, k)[: len(actual)], atol=1e-6, rtol=0
            )
        for k, a in full.extra["_oof_audit_arrays"].items():
            np.testing.assert_allclose(
                p.extra["_oof_audit_arrays"][k], a, atol=1e-10, rtol=0
            )


def test_query_numeric_failure_cannot_silently_remove_context_encoder():
    s = _data()

    def h(text):
        return PatientHistory(notes=(PatientNote(-5, "progress", text),))

    x = replace(
        s,
        histories_ctx=(h("pulse rate: 69"),) * s.n_ctx,
        histories_q=(h("glucose level: 76"),) * s.n_q,
    )
    calls = []

    def encode(templates):
        calls.append(templates)
        if len(calls) > 1:
            raise RuntimeError("deliberate scoring failure")
        return [np.ones((t.count("[MASK]"), 4), dtype=np.float32) for t in templates]

    enc = NeuralNumericMentionEncoder(
        use_global_cache=False, encode_fn=encode, encode_fn_id="public_failure"
    )
    with pytest.raises(RuntimeError, match="deliberate scoring failure"):
        enc.prepare_study_cache(x)
    assert len(calls) == 2


def test_evaluation_arrays_cannot_drop_a_candidate():
    x = np.ones(4)
    v._check_evaluation_predictions("test", x, None)
    for a, b in ((x, x * np.nan), (x * np.inf, x)):
        with pytest.raises(ValueError, match="Non-finite"):
            v._check_evaluation_predictions("test", a, b)
