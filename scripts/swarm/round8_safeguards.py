"""Public regression evidence for categorical support, isolation and activity."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from scripts.swarm.round8_evidence import dump
from scripts.swarm.round8_factual import ROOT, fingerprint, require, sha
from scripts.swarm.round8_probes import source_id

PANELS = {
    "tests/test_round7_support_revision.py": 11,
    "tests/test_round8_encounter_wire.py": 45,
    "tests/test_round8_encounter_features.py": 17,
    "tests/test_round8_external_encounters.py": 114,
    "tests/test_round8_pipeline.py": 9,
    "tests/test_round8_guard.py": 13,
    "tests/test_round8_isolation.py": 4,
    "tests/test_round8_safety.py": 4,
    "tests/test_round8_wide_screen.py": 16,
    "tests/test_round8_trial.py": 9,
}
EXTRA = [
    "tests/test_round7_repairs.py",
    "scripts/swarm/round4_factual.py",
    "scripts/swarm/eval_external_oci_cohorts.py",
    "scripts/swarm/round8_safeguards.py",
    "scripts/swarm/run_sealed_eval.py",
    "scripts/swarm/round7_score.py",
    "scripts/swarm/round7_evidence.py",
    "scripts/swarm/round8_evidence.py",
    "scripts/swarm/round8_score.py",
    "scripts/swarm/round8_trial.py",
]


def binding():
    return fingerprint(
        {"probes": source_id(), "files": {k: sha(ROOT / k) for k in (*PANELS, *EXTRA)}}
    )


class Results:
    def __init__(self):
        self.roster = []
        self.outcome = {}

    def pytest_collection_finish(self, session):
        self.roster = [item.nodeid for item in session.items]

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or not report.passed:
            self.outcome[report.nodeid] = report.outcome


def validate_safeguards(data):
    ids = data["roster"]
    observations = data["results"]
    require(
        data["source"] == binding()
        and type(ids) is list
        and fingerprint(ids)
        == "20ff9737f8b9550c691ee21f16c078847552dc5b61526e1c960d13b045b3a7c7"
        and len(ids) == len(set(ids))
        and set(ids) == set(observations)
        and all(v in ("failed", "passed", "skipped") for v in observations.values())
        and Counter(k.partition("::")[0] for k in ids) == PANELS,
        "Incomplete or stale safeguard checks",
    )
    for needle in (
        "test_jitter_does_not_erase_interior_followup",
        "test_real_maps_only_see_corresponding_training_histories",
        "test_context_off_unknown_queries_and_reuse",
        "test_mode_prefixes_match_exactly_and_presence_cannot_read_coded_content",
    ):
        require(
            any(key.partition("::")[2].startswith(needle) for key in ids),
            "Missing safeguard",
        )
    require(
        type(data["pytest_exit"]) is int and data["pytest_exit"] in (0, 1),
        "Interrupted regression",
    )
    passed = data["pytest_exit"] == 0 and all(
        value == "passed" for value in observations.values()
    )
    require(data["passed"] is passed, "Changed additional checks decision")
    return data


def run(path):
    import pytest

    require(
        Path.cwd().resolve() == ROOT
        and os.getenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD") == "1",
        "Wrong test environment",
    )
    before = binding()
    plugin = Results()
    result = int(
        pytest.main(
            ["-q", "-p", "no:cacheprovider", "--tb=short", *PANELS], plugins=[plugin]
        )
    )
    summary = {
        "source": before,
        "roster": plugin.roster,
        "results": plugin.outcome,
        "pytest_exit": result,
        "passed": result == 0 and all(v == "passed" for v in plugin.outcome.values()),
    }
    dump(path, validate_safeguards(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication", type=Path)
    run(parser.parse_args().publication)
