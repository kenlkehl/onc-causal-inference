"""Audit the synthetic worker contract without opening a new suite."""

import json
from dataclasses import replace

import numpy as np
import pytest

from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
)
from scripts.swarm import round4_factual as w
from scripts.swarm import round4_trial as run


def _study():
    h = PatientHistory(
        notes=(PatientNote(-1.0, "consult", "sample."),), labs={"level": ((-1.0, 3.1),)}
    )
    return FactualStudy(
        "hidden-label",
        "rmst",
        "multimodal",
        np.array([0, 1]),
        np.array([1.0, 4.0]),
        1,
        X_manual_ctx=np.array([[1.0], [np.nan]]),
        X_manual_q=np.array([[3.0]]),
        manual_feature_names=("private_feature",),
        histories_ctx=(h, h),
        histories_q=(h,),
        event_time_ctx=np.array([1.0, 5.0]),
        event_indicator_ctx=np.array([1, 0]),
        rmst_horizon=4.0,
    )


def test_round_trip(tmp_path):
    s = _study()
    f = tmp_path / "in.npz"
    w.export_input(s, f)
    x = w.load_input(f)
    assert x.input_digest() == w.stripped(s).input_digest()
    assert x.study_id != s.study_id and x.manual_feature_names != s.manual_feature_names
    assert np.isnan(x.X_manual_ctx[1, 0]) and x.event_time_ctx[1] == 5.0
    assert x.histories_ctx == s.histories_ctx
    assert (
        x.input_digest()
        == w.stripped(
            replace(s, study_id="different", manual_feature_names=("new",))
        ).input_digest()
    )
    with pytest.raises(FileExistsError):
        w.export_input(s, f)


@pytest.mark.parametrize("abstain", [True, False])
def test_prediction_binds_method_and_input(tmp_path, abstain):
    s = w.stripped(_study())
    f = tmp_path / "out.npz"
    vals = np.full(1, np.nan if abstain else 0.0)
    z = float(vals[0])
    p = CausalPrediction(
        vals,
        vals,
        vals,
        z,
        z,
        z,
        z,
        extra={
            "abstained": abstain,
            "point_estimate_withheld": abstain,
            "abstention_reason": "insufficient_conditional_followup_support"
            if abstain
            else None,
            "identification_bounds": {"manski_ate_bound": [-4.0, 4.0]}
            if abstain
            else None,
            "_oof_audit_arrays": {"e_oof": np.array([0.2, 0.4])},
        },
    )
    w.write_prediction(f, s, "baseline", p, 3.0)
    q, t = w.read_prediction(f, s, "baseline")
    np.testing.assert_equal(q.extra["_oof_audit_arrays"]["e_oof"], [0.2, 0.4])
    assert t == 3 and q.digest(s.study_id, "baseline") == p.digest(
        s.study_id, "baseline"
    )
    with pytest.raises(ValueError, match="bound"):
        w.read_prediction(f, s, "centered")
    with pytest.raises(ValueError, match="bound"):
        w.read_prediction(f, replace(s, A_ctx=1 - s.A_ctx), "baseline")


def test_no_cherry_picking(tmp_path):
    seal = {"roster": [{"key": str(i)} for i in range(16)]}
    d = tmp_path / "predictions"
    d.mkdir()
    jobs = []
    for key, method in run.roster(seal):
        (d / run.name(key, method)).write_bytes(b"fixture")
        jobs.append({"key": key, "method": method, "status": 0})
    run.new_file(tmp_path / "jobs.json", jobs)
    run.new_file(tmp_path / "attempt.json", {})
    index = {
        "seal": "one",
        "files": run.inventory(d, seal),
        "attempt": w.sha(tmp_path / "attempt.json"),
        "jobs": w.sha(tmp_path / "jobs.json"),
    }
    path = tmp_path / "frozen.json"
    run.new_file(path, index)
    checksum = w.sha(path)
    run.verify_inventory(tmp_path, seal, "one", checksum)
    file = d / run.name("0", "centered")
    file.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed"):
        run.verify_inventory(tmp_path, seal, "one", checksum)
    file.unlink()
    with pytest.raises(ValueError, match="Missing"):
        run.verify_inventory(tmp_path, seal, "one", checksum)
    path.write_text(json.dumps({}))
    with pytest.raises(ValueError, match="index"):
        run.verify_inventory(tmp_path, seal, "one", checksum)


def test_release_and_undefined_correlation():
    from types import SimpleNamespace

    y = SimpleNamespace(cate_q=np.array([0.0, 1.0, 2.0]))
    p = SimpleNamespace(
        extra={}, cate=np.ones(3), ate=0.0, ate_ci_low=-1.0, ate_ci_high=1.0
    )
    row = {"abstained": True}
    run.audit_release(row, p, y)
    assert row["advisory_only"] and not row["point_estimate_withheld"]
    assert row["returned_interval"] == [-1.0, 1.0]
    row["abstained"] = False
    run.audit_release(row, p, y)
    assert row["ite_r"] is None and row["ite_spearman"] is None
    p.cate = y.cate_q[::-1] * 1.0e-8
    run.audit_release(row, p, y)
    assert row["ite_spearman"] == pytest.approx(-1.0)
    p.extra["point_estimate_withheld"] = True
    with pytest.raises(ValueError, match="Inconsistent"):
        run.audit_release(row, p, y)
