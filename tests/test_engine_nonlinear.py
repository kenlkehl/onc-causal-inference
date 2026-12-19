"""Unit and invariance tests for NonlinearAdaptiveCausalPipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import (
    audit_estimator_source,
    probe_column_permutation_and_coding,
    probe_confounded_null_and_prognostic_pair,
    probe_continuous_affine_equivariance,
    probe_high_dim_noise_do_no_harm,
    probe_query_batch_independence,
    probe_treatment_swap_equivariance,
)
from benchmarks.swarm_bench_v1.schema import (
    FactualStudy,
    PatientHistory,
    PatientNote,
)
from oci.swarm_pipeline.engine_nonlinear import NonlinearAdaptiveCausalPipeline

ENGINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "oci"
    / "swarm_pipeline"
    / "engine_nonlinear.py"
)


def _make_toy_nonlinear_study(
    *,
    outcome_type: str = "continuous",
    n_ctx: int = 500,
    n_q: int = 200,
    p: int = 8,
    add_missing: bool = False,
    seed: int = 123,
) -> tuple[FactualStudy, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, p))
    X_q = rng.standard_normal((n_q, p))

    def prop_fn(X: np.ndarray) -> np.ndarray:
        return expit(0.7 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * (X[:, 0] * X[:, 1]))

    def mu0_fn(X: np.ndarray) -> np.ndarray:
        raw = 0.9 * np.sin(X[:, 0]) + 0.7 * (X[:, 1] > 0.2) - 0.5 * X[:, 2]
        return expit(raw - 0.4) if outcome_type == "binary" else raw

    def tau_fn(X: np.ndarray) -> np.ndarray:
        raw = 0.8 * (X[:, 2] > 0.0).astype(float) - 0.4 + 0.6 * X[:, 0] * X[:, 3]
        if outcome_type == "binary":
            p0 = mu0_fn(X)
            p1 = expit(np.log(np.clip(p0, 1e-4, 1 - 1e-4) / np.clip(1 - p0, 1e-4, 1 - 1e-4)) + raw)
            return p1 - p0
        return raw

    e_ctx = prop_fn(X_ctx)
    A_ctx = (rng.random(n_ctx) < e_ctx).astype(np.int64)
    m0_ctx = mu0_fn(X_ctx)
    t_ctx = tau_fn(X_ctx)
    m1_ctx = m0_ctx + t_ctx
    if outcome_type == "binary":
        p_obs = np.where(A_ctx == 1, m1_ctx, m0_ctx)
        Y_ctx = (rng.random(n_ctx) < np.clip(p_obs, 0.0, 1.0)).astype(np.float64)
    else:
        Y_ctx = np.where(A_ctx == 1, m1_ctx, m0_ctx) + rng.normal(0.0, 0.6, size=n_ctx)

    m0_q = mu0_fn(X_q)
    t_q = tau_fn(X_q)
    m1_q = m0_q + t_q

    if add_missing:
        X_ctx = X_ctx.copy()
        X_q = X_q.copy()
        X_ctx[rng.random(X_ctx.shape) < 0.08] = np.nan
        X_q[rng.random(X_q.shape) < 0.08] = np.nan

    study = FactualStudy(
        study_id=f"toy_{outcome_type}_{seed}",
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"f_{j}" for j in range(p)),
    )
    return study, m0_q, m1_q, t_q


def _make_toy_multimodal_study(n_ctx: int = 360, n_q: int = 100, seed: int = 77) -> FactualStudy:
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, 5))
    X_q = rng.standard_normal((n_q, 5))

    def build_histories(X: np.ndarray, r: np.random.Generator) -> tuple[PatientHistory, ...]:
        out: list[PatientHistory] = []
        for i in range(len(X)):
            latent = float(X[i, 0])
            slope = float(X[i, 1])
            notes = (
                PatientNote(
                    day=-90.0,
                    note_type="consult",
                    text="baseline stable exam no acute distress" if latent < 0 else "baseline high burden severe symptoms",
                ),
                PatientNote(
                    day=-7.0,
                    note_type="followup",
                    text="improving response without fatigue" if slope < 0 else "worsening progression with dyspnea",
                ),
            )
            labs = {
                "marker_a": (
                    (-90.0, float(10.0 + latent + r.normal(0, 0.3))),
                    (-30.0, float(10.0 + latent + 0.5 * slope + r.normal(0, 0.3))),
                    (-5.0, float(10.0 + latent + slope + r.normal(0, 0.3))),
                )
            }
            vitals = {"hr": ((-10.0, float(75.0 + 4.0 * latent)),)}
            out.append(PatientHistory(notes=notes, labs=labs, vitals=vitals, pros={}))
        return tuple(out)

    h_ctx = build_histories(X_ctx, rng)
    h_q = build_histories(X_q, rng)
    e = expit(0.6 * X_ctx[:, 0] - 0.5 * X_ctx[:, 1])
    A_ctx = (rng.random(n_ctx) < e).astype(np.int64)
    p0 = expit(-0.3 + 0.8 * X_ctx[:, 0] + 0.6 * X_ctx[:, 1])
    p1 = expit(0.1 + 0.8 * X_ctx[:, 0] + 0.6 * X_ctx[:, 1] + 0.8 * (X_ctx[:, 1] > 0))
    Y_ctx = (rng.random(n_ctx) < np.where(A_ctx == 1, p1, p0)).astype(np.float64)

    return FactualStudy(
        study_id="toy_multimodal",
        outcome_type="binary",
        modality="multimodal",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"z_{j}" for j in range(5)),
        histories_ctx=h_ctx,
        histories_q=h_q,
    )


def test_static_anti_cheating_audit() -> None:
    report = audit_estimator_source([ENGINE_PATH])
    assert report.passed, f"Static audit violations: {report.violations}"


def test_mandatory_invariance_probes() -> None:
    est = NonlinearAdaptiveCausalPipeline()
    r1 = probe_treatment_swap_equivariance(est, seed=0)
    assert r1.passed, f"Swap probe failed: {r1.details}"
    r2 = probe_continuous_affine_equivariance(est, seed=0)
    assert r2.passed, f"Affine probe failed: {r2.details}"
    r3 = probe_column_permutation_and_coding(est, seed=0)
    assert r3.passed, f"Perm/coding probe failed: {r3.details}"
    r4 = probe_query_batch_independence(est, seed=0)
    assert r4.passed, f"Query independence probe failed: {r4.details}"
    r5 = probe_confounded_null_and_prognostic_pair(est, seed=0)
    assert r5.passed, f"Confounded null / prognostic pair probe failed: {r5.details}"


def test_gate5_high_dim_noise_do_no_harm() -> None:
    est = NonlinearAdaptiveCausalPipeline()
    r6 = probe_high_dim_noise_do_no_harm(est, seed=0)
    assert r6.passed, f"Gate 5 Do-No-Harm failed: {r6.details}"


def test_nonlinear_continuous_and_binary_recovery_and_coherence() -> None:
    est = NonlinearAdaptiveCausalPipeline()
    for ot, n_ctx in (("continuous", 500), ("binary", 1000)):
        study, m0_q, m1_q, t_q = _make_toy_nonlinear_study(
            outcome_type=ot, n_ctx=n_ctx, n_q=200, add_missing=True, seed=101
        )
        pred = est.fit_predict(study, seed=0)
        pred.validate(study.n_q, study.outcome_type)
        # Exact arm-CATE coherence
        assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-10
        # Positive correlation on strong nonlinear threshold+interaction CATE
        corr = float(np.corrcoef(pred.cate, t_q)[0, 1]) if np.std(pred.cate) > 1e-8 else 0.0
        min_corr = 0.35 if ot == "continuous" else 0.20
        assert corr > min_corr, f"Low nonlinear CATE corr ({ot}): {corr:.3f} extra={pred.extra}"
        # Reasonable ATE accuracy
        assert abs(pred.ate - float(np.mean(t_q))) < 0.25


def test_multimodal_longitudinal_and_query_independence() -> None:
    est = NonlinearAdaptiveCausalPipeline()
    study = _make_toy_multimodal_study(n_ctx=300, n_q=80, seed=42)
    pred = est.fit_predict(study, seed=0)
    pred.validate(study.n_q, study.outcome_type)
    assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-10

    # Single-query subset must match first row identically (zero query-batch leakage!)
    study_1 = FactualStudy(
        study_id="toy_multimodal_q1",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=1,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=study.X_manual_q[:1] if study.X_manual_q is not None else None,
        manual_feature_names=study.manual_feature_names,
        histories_ctx=study.histories_ctx,
        histories_q=study.histories_q[:1] if study.histories_q is not None else None,
    )
    pred_1 = est.fit_predict(study_1, seed=0)
    assert abs(pred_1.mu0[0] - pred.mu0[0]) < 1e-6
    assert abs(pred_1.mu1[0] - pred.mu1[0]) < 1e-6
    assert abs(pred_1.cate[0] - pred.cate[0]) < 1e-6
