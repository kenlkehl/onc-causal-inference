"""Guard the estimator path and the general launcher without opening new laws."""

import json

import pytest

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from scripts.swarm import run_sealed_eval as legacy


@pytest.mark.parametrize(
    "snippet",
    [
        "from benchmarks.swarm_bench_v1 import adversarial_healthcare_r8_dgps as sim",
        "import benchmarks.swarm_bench_v1.adversarial_healthcare_r8_dgps as sim",
        "importlib.import_module('adversarial_healthcare_r8_dgps')",
        "get_adversarial_healthcare_r8_sealed_eval_laws()",
        "x.compute_r8_sealed_eval_manifest()",
        "from x import R8_SEALED_LEXICON as lex",
        "getattr(x, 'R8_SEALED_FOO')",
        "getattr(x, 'compute_r8_sealed_eval_manifest')",
        "x.R8_SEALED_TERMS",
        "open('adv_r8_sealed/file')",
    ],
)
def test_evidence_not_in_estimator(tmp_path, snippet):
    path = tmp_path / "learner.py"
    path.write_text(snippet)
    assert not audit_estimator_source([path]).passed


def test_refuse_general_launch_and_forged_merge(tmp_path):
    suite = "adv_r8_sealed"
    assert suite not in legacy.ACTIVE_FRESH_SEALED_SUITES
    with pytest.raises(SystemExit, match="permanently retired"):
        legacy.main(["--suite", suite, "--confirm-frozen-clean-head"])
    with pytest.raises(RuntimeError, match="permanently retired"):
        legacy.run_laws_shard(suite, [])
    for forged in [{"suite": suite}, {"records": [{"suite": suite}]}]:
        shard = tmp_path / "forged.json"
        shard.write_text(json.dumps({"blind_sealed_status": "ACTIVE", **forged}))
        with pytest.raises(ValueError, match="retired"):
            legacy.merge_sealed_shards([shard], tmp_path / "merged.json")


def test_same_guard_for_explicit_regression_and_aliased_launch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(legacy, "capture_code_provenance", lambda: {})

    suite = "adv_r8_sealed"
    law = SimpleNamespace(sample_draw=lambda d: (None, SimpleNamespace(tier=suite)))
    for label in (suite, "fiction"):
        with pytest.raises(RuntimeError, match="retired"):
            legacy.run_laws_shard(label, [law], allow_retired_regression_only=True)
    shard = tmp_path / "x.json"
    shard.write_text(
        json.dumps(
            {"suite": suite, "blind_sealed_status": "RETIRED_CONSUMED_NOT_BLIND"}
        )
    )
    with pytest.raises(ValueError, match="retired"):
        legacy.merge_sealed_shards(
            [shard], tmp_path / "out", allow_retired_regression_only=True
        )


def test_complete_clean_worker():
    from scripts.swarm.round8_evidence import WORKER_PATHS
    from scripts.swarm.round8_factual import ROOT

    scan = audit_estimator_source([ROOT / f for f in sorted(WORKER_PATHS)])
    assert scan.passed and len(scan.files_checked) == len(WORKER_PATHS)
