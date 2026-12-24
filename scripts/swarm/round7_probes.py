"""Public non-sealed acceptance checks. Every failure counts in the decision."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

from scripts.swarm.round7_evidence import dump
from scripts.swarm.round7_factual import (
    METHODS,
    ROOT,
    SETTINGS,
    canonical,
    fingerprint,
    require,
    sha,
)

NAMES = {
    "swap": "treatment_swap_equivariance",
    "affine": "continuous_affine_equivariance",
    "coding": "column_permutation_and_coding_invariance",
    "batch": "query_batch_independence",
    "null": "confounded_null_and_prognostic_pair_falsification",
    "text": "text_note_order_and_boilerplate_invariance",
    "small": "small_n_stability",
    "rmst": "rmst_swap_and_horizon_equivariance",
    **{f"noise_{j}": "high_dim_noise_do_no_harm_multiseed" for j in range(5)},
}
JOBS = [f"{m}.{k}" for m in METHODS for k in NAMES]


def source_id():
    paths = sorted((ROOT / "oci").rglob("*.py")) + [
        ROOT / "scripts/swarm/round7_factual.py",
        Path(__file__).resolve(),
        *[
            ROOT / "benchmarks/swarm_bench_v1" / p
            for p in ("anti_cheating.py", "dgp_core.py", "schema.py")
        ],
    ]
    return fingerprint({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})


def run(job, out):
    from benchmarks.swarm_bench_v1 import anti_cheating as tests
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    m, k = job.split(".")
    functions = {
        "swap": tests.probe_treatment_swap_equivariance,
        "affine": tests.probe_continuous_affine_equivariance,
        "coding": tests.probe_column_permutation_and_coding,
        "batch": tests.probe_query_batch_independence,
        "null": tests.probe_confounded_null_and_prognostic_pair,
        "text": tests.probe_text_note_order_and_boilerplate_invariance,
        "small": tests.probe_small_n_stability,
        "rmst": tests.probe_rmst_swap_and_horizon_equivariance,
    }
    before = source_id()
    estimator = UnifiedCausalPipelineV35(**SETTINGS[m])
    if k.startswith("noise_"):
        test = tests.probe_high_dim_noise_do_no_harm_multiseed(
            estimator, seeds=[int(k[-1])], vary_study_seed=True
        )
    else:
        test = functions[k](estimator, seed=0)
    require(before == source_id(), "Changed source during probe")
    record = {
        "job": job,
        "settings": SETTINGS[m],
        "source": before,
        **dataclasses.asdict(test),
    }
    dump(out / (job + ".json"), json.loads(canonical(record)))
    print(job, test.passed, flush=True)


def verdict(k, d):
    if k.startswith("noise_"):
        i = int(k[-1])
        (r,) = d["per_seed"]
        require(
            (
                d["p_signal"],
                d["p_noise_added"],
                d["seeds"],
                d["vary_study_seed"],
                r["seed"],
                r["study_seed"],
            )
            == (8, 200, [i], True, i, 61 + i),
            "Wrong noise draw",
        )
        ratio = r["pehe_noisy"] / max(r["pehe_clean"], 1e-6)
        require(
            math.isclose(ratio, r["pehe_degradation_ratio"], rel_tol=1e-12),
            "Wrong ratio",
        )
        ok = ratio <= 1.25 and r["ate_err_noisy"] <= max(
            3.5 * r["eif_se_n"], 1.5 * r["ate_err_clean"] + 0.08
        )
        require(
            ok is r["passed"] and int(ok) == d["n_seeds_passed"], "Wrong noise decision"
        )
        return ok
    if k == "text":
        require(d["tol"] == 0.05, "Changed text threshold")
        return d["note_order_max_err"] <= 1e-4 and d["boilerplate_shift"] <= 0.05
    if k == "rmst":
        require(d["tol"] == 2e-3, "Changed survival threshold")
        return max(d["swap_norm_err"], d["horizon_scale_norm_err"]) <= 2e-3
    if k == "small":
        return all(
            d[outcome]["coh"] < 1e-8
            and d[outcome]["ate_err"] <= max(4.5 * d[outcome]["eif_se_n"], limit)
            for outcome, limit in (("binary", 0.25), ("continuous", 1.2))
        )
    if k == "null":
        gap = abs(d["conf_null_pos"]["ate"] - d["conf_null_rev"]["ate"])
        require(math.isclose(gap, d["conf_reversal_gap"]), "Wrong allocation reversal")
        return gap <= 0.075 and all(
            abs(d[name]["ate"]) <= max(3.2 * d[name]["eif_se_n"], 0.065)
            and d[name]["false_het_sd"] <= 0.06
            for name in ("rct_null", "conf_null_pos", "conf_null_rev", "prog_pair_null")
        )
    label = "max_err" if k in ("coding", "batch") else "max_norm_err"
    tol = {"swap": 1e-3, "affine": 2e-3, "coding": 2e-3, "batch": 1e-6}[k]
    require(
        d["tol"] == tol
        and d[label] == max(d["by_outcome" if k == "swap" else "components"].values()),
        "Bad maximum",
    )
    return d[label] <= tol


def validate_public(data):
    require(
        canonical(data["settings"]) == canonical(SETTINGS)
        and data["source"] == source_id(),
        "Public results differ from this estimator",
    )
    records = data["results"]
    require([r["job"] for r in records] == JOBS, "Public roster mismatch")
    summary = {m: {"failed": [], "all_passed": True} for m in METHODS}
    for r in records:
        m, k = r["job"].split(".")
        require(
            r["name"] == NAMES[k]
            and canonical(r["settings"]) == canonical(SETTINGS[m])
            and r["source"] == data["source"],
            "Wrong public configuration",
        )
        require(r["passed"] is verdict(k, r["details"]), "Changed check decision")
        if not r["passed"]:
            summary[m]["failed"].append(k)
            summary[m]["all_passed"] = False
    return summary


def collect(out, publication):
    require(
        {p.name for p in out.iterdir()} == {job + ".json" for job in JOBS},
        "Unexpected public records",
    )
    data = {
        "source": source_id(),
        "settings": SETTINGS,
        "results": [json.loads((out / (j + ".json")).read_bytes()) for j in JOBS],
    }
    print(validate_public(data))
    dump(publication, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=(*JOBS, "list", "collect"))
    p.add_argument("out", type=Path)
    p.add_argument("--publication", type=Path)
    a = p.parse_args()
    if a.job == "collect":
        require(a.publication is not None, "Supply --publication")
        collect(a.out, a.publication)
    elif a.job == "list":
        print(*JOBS, sep="\n")
    else:
        run(a.job, a.out)
