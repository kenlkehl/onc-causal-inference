"""Release checks must surface failed diagnostics and reject altered job labels."""

import json
import shutil
from pathlib import Path

import pytest

from scripts.swarm import post_round4_probes as probes

PUBLISHED = Path(__file__).resolve().parents[1] / "docs/swarm/round4_response/probes"


def test_unfavorable_noise_results_reach_release_gate():
    # This assertion tests the gate on one historical set of known failures.
    # A separate invocation of 'check' is required for actual release decisions.
    with pytest.raises(SystemExit, match="noise_0.*noise_4"):
        probes.check(PUBLISHED)


@pytest.mark.parametrize("alter", ["omit", "condition", "reuse", "passed", "ratio"])
def test_noise_check_rejects_invalid_or_incomplete_results(tmp_path, alter):
    out = shutil.copytree(PUBLISHED, tmp_path / "results")
    path = out / "noise_2.json"
    data = json.loads(path.read_bytes())
    entry = data["details"]["per_seed"][0]
    if alter == "omit":
        path.unlink()
    else:
        if alter == "condition":
            data["config"]["n_fold_jobs"] = 5
        elif alter == "reuse":
            entry["study_seed"] = 61
        elif alter == "passed":
            data["passed"] = entry["passed"] = True
        else:
            entry["pehe_degradation_ratio"] = 1.0
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        probes.check(out)
