"""The V3.5 gate needs an actual patient contrast within at least one fold."""

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u


def test_refitted_direction_must_survive_training_attenuation_and_stacking():
    x = np.linspace(-1, 1, 300)
    inner = {"fit": x, "anti": -x}

    def active(g, weights):
        return u._has_refitted_direction_v35(x, g, weights, inner)

    assert not active(0, {"fit": 1.0})
    assert not active(1, {"null_anchor": 1.0, "fit": 0.0})
    assert not active(1, {"fit": 0.5, "anti": 0.5})
    assert not active(1, {"fit": 1e-12, "null_anchor": 1.0 - 1e-12})
    assert active(1, {"fit": 0.25, "null_anchor": 0.75})
    assert not u._has_refitted_direction_v35(np.zeros_like(x), 1, {"fit": 1.0}, inner)


def _choose(folds, offsets, outcome, flip):
    a = np.arange(400) % 2
    signs = 1.0 - 2.0 * flip
    scale = 1.0 if outcome == "continuous" else 0.5
    baseline = np.repeat([-0.1, 0.1], 200)
    start = 0.5 + np.zeros_like(a)

    def arms(t):
        return start - signs * scale * t / 2, start + signs * scale * t / 2

    deployed = {0.0: arms(baseline), 1.0: arms(baseline + offsets)}
    y = start + (a - 0.5) * scale * (baseline + offsets)
    if outcome == "binary":
        y = (y > 0.5).astype(float)
    return u._select_deployed_rule_oof(
        (0.0, 1.0),
        deployed,
        1 - a if flip else a,
        y,
        outcome_type=outcome,
        z_margin=1.65,
        require_candidate_accepted=True,
        e_oof=np.full(400, 0.5),
        require_orthogonal_rloss=True,
        unweighted_orth_rloss=True,
        oof_folds=folds,
    )


@pytest.mark.parametrize("outcome", ["binary", "continuous", "rmst"])
@pytest.mark.parametrize("flip", [False, True])
def test_different_offsets_in_different_folds_are_not_patient_variation(outcome, flip):
    f = np.repeat(np.arange(4), 100)
    d = np.repeat([-0.6, 0.5, -0.3, 0.4], 100)
    # Pooled factual and orthogonal losses both appear to improve.
    assert _choose(None, d, outcome, flip)[0] == 1.0
    alpha, diag = _choose(f, d, outcome, flip)
    assert alpha == 0.0
    assert diag["alpha_scores"]["1.0"]["skip_reason"] == "fold_offsets_only"
    # Keep the same treatment balance but mix directions within each fold.
    z = np.tile(np.repeat([-0.6, 0.5, -0.3, 0.4], 2), 50)
    assert _choose(f, z, outcome, flip)[0] == 1.0


@pytest.mark.parametrize("bad", [np.ones(398, dtype=int), np.arange(400, dtype=float)])
def test_reject_malformed_oof_fold_labels(bad):
    with pytest.raises(ValueError, match="validation fold"):
        _choose(bad, np.zeros(400), "continuous", False)
