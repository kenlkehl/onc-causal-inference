"""Exercise the actual nested sparse candidates with public factual histories."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


def _fixture():
    rng = np.random.default_rng(12355)
    n = 216
    x = rng.normal(size=(n + 6, 5))
    a = rng.integers(0, 2, n).astype(np.int8)
    y = 0.6 * x[:n, 1] + np.sign(x[:n, 3]) * x[:n, 0] * (a - 0.5) + rng.normal(size=n)

    def record(i, t):
        direction = "east" if t > 0 else "west"
        return PatientHistory(
            notes=(
                PatientNote(
                    -7.0, "history", f"{direction} group {i % 3}. appointment."
                ),
            )
        )

    h = tuple(record(i, t) for i, t in enumerate(x[:, 3]))
    return FactualStudy(
        "demo",
        "continuous",
        "multimodal",
        a,
        y,
        6,
        x[:n],
        x[n:],
        histories_ctx=h[:n],
        histories_q=h[n:],
    )


def _job(study):
    estimator = u.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        use_phrase_adjustment=True,
        use_sparse_effect=True,
        use_sparse_prior=True,
        use_sparse_propensity=True,
        use_joint_support=True,
        use_residual_midpoint=True,
    )

    class Stop(Exception):
        pass

    with (
        patch.object(u, "_execute_outer_fold_universes", side_effect=Stop) as run,
        pytest.raises(Stop),
    ):
        estimator.fit_predict(study, seed=0)
    return run.call_args.args[0][0]


def _capture(job, folds):
    saved = {}
    original = u._fit_cate_experts_set

    def inner(*args, **kwargs):
        result = original(*args, **kwargs)
        label = kwargs["stage_label"]
        if "_in0_" in label:
            assert kwargs["sparse_view"] is not None
            tr, va, q = kwargs["sparse_view"]
            assert len(tr) == len(args[3]) and len(va) == args[1].n_rows and q is None
            saved[label] = (
                tr,
                va,
                *args[14:18],
                *[result[m][0] for m in ("sparse_score_r", "sparse_prior_r")],
            )
        return result

    with patch.object(u, "_fit_cate_experts_set", side_effect=inner):
        fit = u._fit_outer_fold_universe(**{**job, "in_folds_override": folds})
    assert "sparse_prior_r" in fit.cate_weights and "sparse_score_r" in fit.cate_weights
    assert fit.phrase_basis["width"] > 0
    assert any("_sub" in label for label in saved)
    return fit, saved


@pytest.mark.parametrize("k", [2, 3, 5])
def test_effect_folds_cannot_see_holdout_labels_or_query_batch(k):
    study = _fixture()
    job = _job(study)
    a = job["A_tr_int"]
    folds = u._swap_symmetric_folds(a, k, 117)
    base, held = _capture(job, folds)
    # Preserve partitions. Change outcomes and treatment in the held-out
    # inner fold, including the overall effect size and numeric scale.
    altered = dict(
        job,
        A_tr_int=np.where(folds == 0, 1 - a, a),
        Y_tr_raw=job["Y_tr_raw"] + 1234.5 * (folds == 0),
    )
    _, second = _capture(altered, folds)
    assert held.keys() == second.keys()
    for label in held:
        for before, after in zip(held[label], second[label], strict=True):
            np.testing.assert_array_equal(before, after, err_msg=label)
    single = replace(
        study,
        n_q=1,
        X_manual_q=study.X_manual_q[[0]],
        histories_q=study.histories_q[:1],
    )
    variant, _ = _capture(_job(single), folds)
    for key in ("e_va", "mu0_va", "mu1_va", "alpha0_va", "alpha1_va", "delta_va"):
        np.testing.assert_array_equal(
            getattr(base, key), getattr(variant, key), err_msg=key
        )
    for channel in (
        "prop_weights",
        "cate_weights",
        "outcome_arm0_weights",
        "outcome_arm1_weights",
    ):
        assert getattr(base, channel) == getattr(variant, channel)
    for channel in ("sparse_score_r", "sparse_prior_r"):
        np.testing.assert_array_equal(
            base.cate_experts_va[channel], variant.cate_experts_va[channel]
        )
        np.testing.assert_allclose(
            base.cate_experts_q[channel][0],
            variant.cate_experts_q[channel][0],
            rtol=1e-10,
            atol=1e-10,
        )
    for alpha in base.deployed_q:
        for left, right in zip(
            base.deployed_q[alpha], variant.deployed_q[alpha], strict=True
        ):
            np.testing.assert_allclose(left[0], right[0], rtol=1e-8, atol=1e-8)
