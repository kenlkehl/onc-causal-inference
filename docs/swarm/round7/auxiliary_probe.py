"""Public label perturbation probe for the pre-lock V3.5 review snapshot.

Run from the project root with PYTHONPATH=. and single-threaded BLAS.
Use the synthetic fixture from tests/test_phrase_adjustment.py inline so
this probe requires no test runner, external encoder or study generator.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


class _Stop(Exception):
    pass


def first_job():
    rng = np.random.default_rng(852)
    n = 180
    x = rng.normal(size=(n + 8, 4))
    a = rng.integers(0, 2, n).astype(np.int8)
    y = 0.4 * x[:n, 0] + rng.normal(size=n)
    histories = tuple(
        PatientHistory(notes=(PatientNote(-1.0, "record", "north" if t > 0 else "south"),))
        for t in x[:, 2]
    )
    study = FactualStudy(
        "fixture", "continuous", "multimodal", a, y, 8, x[:n], x[n:],
        histories_ctx=histories[:n], histories_q=histories[n:],
    )
    model = u.UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False,
        use_phrase_adjustment=True,
    )
    with patch.object(u, "_execute_outer_fold_universes", side_effect=_Stop) as call:
        try:
            model.fit_predict(study, seed=0)
        except _Stop:
            pass
    job = call.call_args.args[0][0]
    job["in_folds_override"] = u._swap_symmetric_folds(job["A_tr_int"], 3, 101)
    return job


def capture(job):
    """Compare the same patients in two roles. Fit all original nuisance heads."""
    folds = job["in_folds_override"]
    designated = folds == 1
    train = folds != 0
    auxiliary = designated[train]
    loc, sc = u._robust_continuous_scale(job["Y_tr_raw"][train])
    tmle = u._tmle_arm_exact
    riesz = u.fit_calibrated_riesz_sl_arm
    platt = u._fit_inner_platt_gate
    out = {}

    def track_riesz(*args, **kwargs):
        result = riesz(*args, **kwargs)
        arm = 0 if "held_alpha1" in out else 1
        out[f"held_alpha{arm}"] = result[1][designated].copy()
        return result

    def track_platt(p, y, split, eta, **kwargs):
        if len(p) == len(folds):
            out["platt_training_input"] = p[designated].copy()
        return platt(p, y, split, eta, **kwargs)

    def track_tmle(y, a, mu, e, **kwargs):
        if len(y) == len(folds):
            arm = 0 if "held_mu1" in out else 1
            out[f"held_mu{arm}"] = mu[designated].copy()
            if arm:
                out["held_e"] = e[designated].copy()
        else:
            # First inner expert trains on folds 1 and 2, withholding fold 0.
            # Undo outcome standardization independently for each fit.
            np.testing.assert_allclose(y * sc + loc, job["Y_tr_raw"][train], atol=1e-10)
            if "aux_mu1" in out:
                out["aux_mu0"] = mu[auxiliary] * sc + loc
                raise _Stop
            out["aux_mu1"] = mu[auxiliary] * sc + loc
            out["aux_e"] = e[auxiliary].copy()
        return tmle(y, a, mu, e, **kwargs)

    with patch.multiple(
        u, _tmle_arm_exact=track_tmle, fit_calibrated_riesz_sl_arm=track_riesz,
        _fit_inner_platt_gate=track_platt,
    ):
        try:
            u._fit_outer_fold_universe(**job)
        except _Stop:
            pass
    assert {"held_e", "held_mu0", "held_mu1", "aux_e", "aux_mu0", "aux_mu1"} <= out.keys()
    return out


def main():
    job = first_job()
    changed = job["in_folds_override"] == 1
    base = capture(job)
    a = job["A_tr_int"]
    variants = {
        "shift_outcome": {"Y_tr_raw": job["Y_tr_raw"] + 12 * changed},
        "flip_assignment": {"A_tr_int": np.where(changed, 1 - a, a)},
    }
    report = {"unified_v3_sha256": hashlib.sha256(Path(u.__file__).read_bytes()).hexdigest()}
    for name, edit in variants.items():
        other = capture({**job, **edit})
        assert base.keys() == other.keys()
        report[name] = {k: float(np.max(np.abs(base[k] - other[k]))) for k in base}
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
