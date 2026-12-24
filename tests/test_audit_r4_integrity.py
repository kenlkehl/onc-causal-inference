"""Retired Round 4 checks. No estimator is run against a retired study."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from docs.swarm.round4 import integrity, summarize
from scripts.swarm import round4_trial as trial

EVIDENCE = trial.ROOT / "docs/swarm/round4"


def test_retirement_precedes_revision_validation_or_filesystem_access(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(trial, "PLAN", tmp_path / "plan.md")
    dest = tmp_path / "results"
    inputs = tmp_path / "inputs"
    for revision in ("0" * 40, integrity.REVISION):
        with pytest.raises(RuntimeError, match="retired"):
            trial.prepare(dest, inputs, revision)
    with pytest.raises(RuntimeError, match="retired"):
        trial.launch(dest, inputs, integrity.SEAL, jobs=1)
    with pytest.raises(RuntimeError, match="retired"):
        trial.score(dest, integrity.SEAL, integrity.FROZEN, verify=False)
    assert not list(tmp_path.iterdir())


def test_current_verifier_accepts_published_evidence_and_pins_replay_inputs():
    trial.score(EVIDENCE, integrity.SEAL, integrity.FROZEN, verify=True)
    with pytest.raises(ValueError, match="seal"):
        trial.score(EVIDENCE, "0" * 64, integrity.FROZEN, verify=True)
    with pytest.raises(ValueError, match="index"):
        trial.score(EVIDENCE, integrity.SEAL, "0" * 64, verify=True)
    assert {
        "pyproject.toml",
        "tests/test_round4_trial.py",
        "docs/swarm/round4/protocol.md",
        "docs/swarm/round4/summarize.py",
        "docs/swarm/round4/public_probes.py",
    }.issubset(trial.code_inventory())


@pytest.mark.parametrize(
    "filename",
    [
        "seal.json",
        "scores.json",
        "summary.json",
        "draws.csv",
        "pilot.csv",
        "corrected.csv",
        "probes/probe_5.json",
        "protocol.md",
        "public_probes.py",
    ],
)
def test_verifier_rejects_changes_to_published_evidence(tmp_path, filename):
    copy = shutil.copytree(EVIDENCE, tmp_path / "copy")
    path = copy / filename
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        trial.score(copy, integrity.SEAL, integrity.FROZEN, verify=True)
    with pytest.raises(ValueError):
        summarize.main(copy, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_extra_probe_and_identical_symlink_are_not_published_files(tmp_path):
    copy = shutil.copytree(EVIDENCE, tmp_path / "copy")
    probe = copy / "probes/probe_1.json"
    extra = probe.with_name("probe_6.json")
    shutil.copyfile(probe, extra)
    with pytest.raises(ValueError, match="probes"):
        integrity.verify_evidence(copy)
    extra.unlink()
    probe.unlink()
    probe.symlink_to(EVIDENCE / "probes/probe_1.json")
    with pytest.raises(ValueError, match="regular file"):
        integrity.verify_evidence(copy)


@pytest.mark.parametrize("kind", ["pilot", "corrected"])
@pytest.mark.parametrize(
    "key",
    [
        "ate_ci_low",
        "ate_ci_high",
        "ate_cov_pop",
        "prop_r2",
        "empirical_remainder",
        "artifact.sha256",
        "artifact.prediction_sha256",
        "artifact.file",
    ],
)
def test_direct_development_rejects_tampered_record(tmp_path, kind, key):
    folder = shutil.copytree(EVIDENCE / kind, tmp_path / kind)
    path = folder / "baseline_r4_01.json"
    data = json.loads(path.read_text())
    if key.startswith("artifact."):
        data["artifact"][key.split(".")[1]] = (
            "../escape.npz" if key.endswith("file") else "0" * 64
        )
    else:
        data[key] += 1
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match=kind):
        summarize.development(folder, [path.stem])


@pytest.mark.parametrize("kind", ["pilot", "corrected"])
def test_oof_array_tamper_preserves_prediction_digest_but_invalidates_publication(
    tmp_path, kind
):
    from scripts.swarm.run_sealed_eval import verify_prediction_artifact

    folder = shutil.copytree(EVIDENCE / kind, tmp_path / kind)
    row = json.loads((folder / "baseline_r4_01.json").read_text())
    artifact = folder / row["artifact"]["file"]
    with np.load(artifact, allow_pickle=False) as z:
        data = dict(z)
    data["alpha1_oof"][0] += 1
    np.savez_compressed(artifact, **data)
    assert verify_prediction_artifact(artifact, row["prediction_sha256"])
    with pytest.raises(ValueError, match=kind):
        summarize.development(folder, ["baseline_r4_01"])


def test_development_propagates_rmst_horizon_and_explicit_config(tmp_path, monkeypatch):
    from scripts.swarm import round4_dev as dev

    study = SimpleNamespace(
        n_q=1,
        outcome_type="rmst",
        rmst_horizon=3.5,
        study_id="example",
        input_digest=lambda: "example",
    )
    truth = SimpleNamespace(metadata={"split": "dev"})
    law = SimpleNamespace(law_id="r5_03_example", sample_draw=lambda i: (study, truth))
    monkeypatch.setattr(dev.r5, "_get_cached_r5_law", lambda _id, _split: law)
    from oci.swarm_pipeline.schema import CausalPrediction

    def build(**kwargs):
        assert kwargs == {
            **trial.CONFIG,
            "use_centered_tensor": False,
            "use_mkl_signed_interactions": False,
        }
        pred = CausalPrediction([0.0], [4.0], [4.0], 4.0, 1.0)
        return SimpleNamespace(fit_predict=lambda _study, seed: pred)

    monkeypatch.setattr(dev, "UnifiedCausalPipelineV35", build)
    with pytest.raises(ValueError, match="RMST"):
        dev.run("r5_03", "baseline", tmp_path)
    assert not list(tmp_path.iterdir())


def test_legacy_archived_verifier_and_new_guard():
    """Opt in using the clean verify.md export and the historical text model."""
    if not os.environ.get("OCI_ROUND4_ARCHIVE"):
        pytest.skip("Set OCI_ROUND4_ARCHIVE to a clean 82949bab source export")
    archive = Path(os.environ["OCI_ROUND4_ARCHIVE"]).resolve()
    trial.score(EVIDENCE, integrity.SEAL, integrity.FROZEN, True, archive=archive)
    env = dict(
        os.environ,
        PYTHONPATH=str(archive),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
    )
    run = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.swarm.round4_trial",
            "verify",
            str(EVIDENCE),
            "--seal",
            integrity.SEAL,
            "--frozen",
            integrity.FROZEN,
        ],
        cwd=archive,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert integrity.FILES["scores.json"] in run.stdout
