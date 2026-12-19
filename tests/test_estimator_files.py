"""Input guardrails, paired checks and serialization at the research boundary."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from oci.estimator_lab import information
from oci.estimator_lab.adaptive import NAMES
from scripts.estimator_lab import confirm, confirm_models, external
from scripts.estimator_lab.predict import prepare, study
from scripts.estimator_lab.shrink import apply_scale


def test_command_line_trial(tmp_path):
    c = tmp_path / "patients.jsonl"
    q = tmp_path / "new.jsonl"
    out = tmp_path / "results.json"
    r = np.random.default_rng(12391)
    x = r.normal(size=(180, 3))
    a = r.integers(0, 2, size=len(x))
    y = r.integers(0, 2, size=len(x))
    c.write_text(
        "".join(
            json.dumps({"id": f"r{i}", "x": x[i].tolist(), "y": int(y[i]), "treatment": int(a[i])})
            + "\n"
            for i in range(len(x))
        )
    )
    v = {"id": "example", "x": [0.0, None, 2.0]}
    q.write_text(json.dumps(v) + "\n")
    p = tmp_path / "regression.npz"
    np.savez_compressed(
        p,
        format="arm_mixer_v2",
        names=NAMES,
        count=1,
        center=np.zeros(120),
        sd=np.ones(120),
        layers0=1,
        W0_0=np.zeros((120, 4 * len(NAMES))),
        b0_0=np.zeros(4 * len(NAMES)),
    )
    (tmp_path / "model.json").write_text(
        json.dumps(
            {"version": 1, "regression": p.name, "sha256": {p.name: confirm_models.digest(p)}}
        )
    )
    args = SimpleNamespace(
        model=tmp_path,
        context=c,
        query=q,
        out=out,
        endpoint="binary",
        horizon=None,
        embedded=0,
        device="cpu",
        language_model=None,
    )
    study(args)
    obj = json.loads(out.read_text())
    mu = obj["patients"][0]
    assert mu["id"] == "example" and obj["ate"] == mu["cate"] == mu["mu1"] - mu["mu0"]
    assert out.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        study(args)
    for invalid in [
        {**v, "treatment": 1},
        {**v, "y": 0},
        {**v, "id": "r10"},
        {**v, "true_effect": 0.0},
    ]:
        q.write_text(json.dumps(invalid) + "\n")
        with pytest.raises(ValueError):
            prepare(c, q, "binary")


def test_endpoint_specific_evidence_without_a_change_to_mean():
    x = np.zeros((3, 120))
    x[:, :3] = np.eye(3)
    x[:, 7] = np.log(63.0)
    x[:, 4] = np.log(500.0)
    x[:, 76:90] = 0.13
    q = information.attenuation(x, [1.0, 0.0, 0.0], residual=True)
    assert q[0, 5] < 0.1
    assert (q[1:] == 1.0).all()
    x[:, 84] = 0.90
    q = information.attenuation(x, [1.0, 0.0, 0.0], residual=True)
    assert q[0, 5] > 0.90
    with pytest.raises(ValueError):
        apply_scale({"format": "arm_mixer_v2", "shrinkage": "soft4"}, [1.0, 0.0, 0.0])


def test_scorer_does_not_disclose_hidden_state():
    ex = next(external.studies(-1, small=True, q=32))

    def witness(s):
        assert s is ex.study and not hasattr(s, "target") and not hasattr(s, "labels")
        assert s.n == len(s.a) == len(s.y)
        return {"example": np.zeros((len(s.query), 2))}

    result = confirm.evaluate(witness, ex)
    assert result["scored"] and len(result["sha"]) == 64
    blocks = confirm.expected_blocks("external", "transformer")
    assert len(blocks) == 36 and all(external.setup(i)[0] <= 5000 for i in blocks)
    assert len(confirm.expected_blocks("chart", "study")) == 6
    assert "oci/estimator_lab/network.py" in confirm.implementation()


def test_overlap_penalty_uses_only_observed_arm_information():
    z = np.zeros((4, 120))
    z[:, 0] = 1.0
    z[:, 4] = np.log(64.0)
    z[:, 6] = [0.5, 0.05, 0.5, 0.5]
    z[:, 7] = np.log(512.0 * z[:, 6])
    z[:, 16] = [0.0, 0.0, 0.81, -0.20]
    z[:, 76:90] = 0.20
    original = information.attenuation(z, 1.0)
    value = information.attenuation(z, 1.0, overlap=True)
    np.testing.assert_allclose(value[[0, 3]], 1.0)
    assert np.all(value >= original)
    assert 0.0 < value[1, 4] < 1.0
    # .05 * .95 is .19 times the randomized variance at .5.
    assert value[1, 4] == pytest.approx(value[2, 4])
    for i in range(len(z)):
        np.testing.assert_allclose(information.attenuation(z[i], 1.0, overlap=True), value[i])
