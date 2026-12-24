"""Run one or all public verification checks after the Round 4 audit.

Each job writes a separate JSON for a single predetermined condition. Use
'check' to require a complete inventory and return a nonzero exit code on
any failure, including the five high-dimensional noise comparisons.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from benchmarks.swarm_bench_v1 import anti_cheating as tests
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
from scripts.swarm.round4_factual import CONFIG, canonical

PROBES = {
    "swap": tests.probe_treatment_swap_equivariance,
    "affine": tests.probe_continuous_affine_equivariance,
    "coding": tests.probe_column_permutation_and_coding,
    "batch": tests.probe_query_batch_independence,
    "null": tests.probe_confounded_null_and_prognostic_pair,
    "text": tests.probe_text_note_order_and_boilerplate_invariance,
    "small": tests.probe_small_n_stability,
    "rmst": tests.probe_rmst_swap_and_horizon_equivariance,
}
JOBS = (*PROBES, "text_centered", *(f"noise_{s}" for s in range(5)))


def settings(job):
    return {
        **CONFIG,
        "use_centered_tensor": job == "text_centered",
        "use_mkl_signed_interactions": job == "text_centered",
    }


def run(job, out):
    estimator = UnifiedCausalPipelineV35(**settings(job))
    if job.startswith("noise_"):
        result = tests.probe_high_dim_noise_do_no_harm_multiseed(
            estimator, seeds=[int(job[-1])], vary_study_seed=True
        )
    else:
        result = PROBES[job.removesuffix("_centered")](estimator, seed=0)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{job}.json").open("x") as fp:
        fp.write(
            json.dumps(
                json.loads(
                    canonical({"job": job, "config": settings(job), **asdict(result)})
                ),
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(job, result.passed, flush=True)


def read_jobs(out):
    if {p.name for p in out.glob("*.json")} != {f"{job}.json" for job in JOBS}:
        raise ValueError("Incomplete or unexpected probe inventory")
    for job in JOBS:
        data = json.loads((out / f"{job}.json").read_text())
        if data["job"] != job or data["config"] != settings(job):
            raise ValueError(f"Wrong condition for {job}")
        if job.startswith("noise_"):
            seed = int(job[-1])
            d = data["details"]
            (r,) = d["per_seed"]
            ratio = r["pehe_noisy"] / max(r["pehe_clean"], 1e-6)
            passed = ratio <= 1.25 and r["ate_err_noisy"] <= max(
                3.5 * r["eif_se_n"], 1.5 * r["ate_err_clean"] + 0.08
            )
            if (
                (d["seeds"], r["seed"], r["study_seed"], d["p_noise_added"])
                != ([seed], seed, 61 + seed, 200)
                or not math.isclose(ratio, r["pehe_degradation_ratio"], rel_tol=1e-12)
                or passed is not r["passed"]
                or passed is not data["passed"]
            ):
                raise ValueError(f"Wrong noise result for {job}")
        yield data


def check(out):
    failed = [d["job"] for d in read_jobs(out) if d["passed"] is not True]
    if failed:
        raise SystemExit(f"Release checks failed for {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=(*JOBS, "all", "check"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.job == "all":
        for selected in JOBS:
            run(selected, args.out)
    if args.job in ("all", "check"):
        check(args.out)
    else:
        run(args.job, args.out)
