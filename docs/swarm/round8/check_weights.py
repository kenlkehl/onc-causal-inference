"""Auditable invented examples for weight_diagnostics.py."""

import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from weight_diagnostics import diagnostic, features, kernels, measures

from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory, PatientNote


def factorial():
    x, t, d = np.array(list(product((-1, 1), (-1, 1), range(4)))).T
    s = x * t
    a = (d < 2 + s).astype(float)
    e = 0.5 + 0.25 * s

    def patient(sign, word):
        codes = ("XY", "ZZ") if sign == 1 else ("ZZ", "XY")
        return PatientHistory(
            encounters=tuple(
                PatientEncounter(day, "clinic", (code,), ())
                for day, code in zip((-90, -1), codes, strict=True)
            ),
            notes=(PatientNote(-4, "note", "fast" if word > 0 else "stable"),),
        )

    entries = [patient(i, j) for i, j in zip(x, t, strict=True)]
    ks = kernels(entries)
    assert set(ks) == {"words", "recent", "recent_words"}
    for h in [a, 1 - a]:
        obs = measures(h, ks)
        assert np.isclose(obs["mass"], 0.5) and obs["ess"] == 8.0
        np.testing.assert_allclose(
            [obs["distances"][k] for k in ("words", "recent", "recent_words")],
            [0.0, 0.0, 0.5],
            atol=1e-7,
        )
        ideal = measures(h / np.where(a == 1, e, 1 - e), ks)
        np.testing.assert_allclose(list(ideal["distances"].values()), 0.0, atol=1e-7)

    blank = PatientHistory()
    empty = PatientHistory(encounters=())
    assert not kernels([blank, blank])
    assert np.array_equal(features(blank)[0][:2], [1, 0])
    assert np.array_equal(features(empty)[0][:2], [0, 1])
    assert set(kernels([empty, blank])) == {"capture"}
    encounter = PatientHistory(encounters=(PatientEncounter(-1, None, (), None),))
    np.testing.assert_array_equal(features(encounter)[0][-5:], [1, 0, 1, 1, 0])

    study = SimpleNamespace(A_ctx=a, Y_ctx=s, outcome_type="continuous")
    truth = SimpleNamespace(
        metadata={"true_y0_ctx": s, "true_y1_ctx": s, "identifiable": True},
        ate_pop=0.0,
        outcome_scale=1.0,
    )
    oof = {
        "e_oof": e,
        "mu0_oof": np.zeros_like(a),
        "mu1_oof": np.zeros_like(a),
        "alpha0_oof": a * 0 + 2,
        "alpha1_oof": a * 0 + 2,
    }
    extra = {
        "point_estimate_withheld": False,
        "abstained": False,
        "eta_clip": 0.015,
        "riesz_balance_residual_arm0": 0.0,
        "riesz_balance_residual_arm1": 0.0,
        "riesz_ess_arm0": 8.0,
        "riesz_ess_arm1": 8.0,
        "_oof_audit_arrays": oof,
    }
    p = SimpleNamespace(extra=extra, ate=1.0)
    result = diagnostic(study, truth, p, ks)
    assert (
        result["status"] == "released"
        and result["residual_imbalance"] == 1.0
        and result["weighted_noise"] == result["nonlinear_remainder"] == 0
    )
    for arm in result["arms"]:
        np.testing.assert_allclose(
            arm["inverse"]["distances"]["recent_words"], 0.0, atol=1e-7
        )
        assert np.isclose(arm["target"]["distances"]["recent_words"], 0.5)
    # Context reference arrays may be in single precision even when stored
    # outcomes and estimates are double. Cast before taking the arm contrast.
    truth.metadata.update(
        true_y0_ctx=np.full(len(a), 0.1, dtype=np.float32),
        true_y1_ctx=np.full(len(a), 0.9, dtype=np.float32),
    )
    assert abs(diagnostic(study, truth, p, ks)["nonlinear_remainder"]) < 1e-10
    extra["riesz_ess_arm1"] = 9.0
    assert "missing" in diagnostic(study, truth, p, ks)
    extra["point_estimate_withheld"] = True
    assert diagnostic(study, truth, p, ks) == {"status": "withheld"}


def nearly_constant():
    # After centering, variance around 5e-9 and an exactly balanced arm.
    values = np.tile([0.7139, 0.714, 0.714, 0.7141], 200)
    h = np.tile([1.0, 0.0, 0.0, 1.0], 200)
    histories = [
        PatientHistory(
            encounters=(PatientEncounter(-30.0 * (1.0 / v - 1.0), "clinic"),)
        )
        for v in values
    ]
    ks = kernels(histories)
    np.testing.assert_allclose(
        ks["recent"],
        np.outer(values - values.mean(), values - values.mean()) / values.var(),
        atol=2e-10,
    )
    assert measures(h, ks)["distances"]["recent"] < 1.0e-7

    # Rare versus common columns must be centered in the same space.
    from weight_diagnostics import content

    values = np.random.default_rng(847).uniform(size=(40, 600))
    values[:22, 5:105] = 0.0
    rows = [{j: x for j, x in enumerate(row) if x} for row in values]
    centered = values - values.mean(axis=0)
    np.testing.assert_allclose(content(rows), centered @ centered.T, atol=1e-10)


def real_fit():
    """Use the same small public recording example as in preflight."""
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
    from scripts.swarm.round8_factual import SEED, SETTINGS
    from scripts.swarm.round8_preflight import study

    s = study("recording")
    mu = 0.8 * s.X_manual_ctx[:, 0] + 1.3 * np.array(
        [1 if h.encounters == () else -1 for h in s.histories_ctx]
    )
    t = SimpleNamespace(
        metadata={"true_y0_ctx": mu, "true_y1_ctx": mu, "identifiable": True},
        ate_pop=0.0,
        outcome_scale=1.0,
    )
    p = UnifiedCausalPipelineV35(**SETTINGS["presence"]).fit_predict(s, seed=SEED)
    result = diagnostic(s, t, p, kernels(s.histories_ctx))
    assert abs(result["nonlinear_remainder"]) < 1e-10 and len(result["arms"]) == 2
    print(
        "Recording identity and mass checks passed",
        p.digest(s.input_digest(), "presence"),
    )


if __name__ == "__main__":
    factorial()
    nearly_constant()
    print("Artificial interaction and missingness checks passed")
    if sys.argv[1:] == ["--fit"]:
        real_fit()
