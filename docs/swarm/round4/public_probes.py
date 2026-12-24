"""Public invariance and falsification probes for the frozen experimental estimator."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from benchmarks.swarm_bench_v1 import anti_cheating as checks
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
from scripts.swarm.round4_trial import CONFIG, SEED, new_file

PROBES = {
    1: checks.probe_treatment_swap_equivariance,
    2: checks.probe_continuous_affine_equivariance,
    3: checks.probe_column_permutation_and_coding,
    4: checks.probe_query_batch_independence,
    5: checks.probe_confounded_null_and_prognostic_pair,
}


def run(index, out):
    config = {
        **CONFIG,
        "use_centered_tensor": True,
        "n_fold_jobs": 5 if index == 5 else 1,
    }
    estimator = UnifiedCausalPipelineV35(**config)
    result = PROBES[index](estimator, seed=SEED)
    new_file(
        out / f"probe_{index}.json", dict(seed=SEED, config=config, **asdict(result))
    )
    print(index, result.name, result.passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=int, choices=PROBES)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.probe, args.out)
