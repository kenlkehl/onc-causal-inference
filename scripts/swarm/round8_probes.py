"""Public non-sealed acceptance checks. Every failure counts in the decision."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np

from scripts.swarm.round7_probes import NAMES
from scripts.swarm.round7_probes import verdict as original_verdict
from scripts.swarm.round8_evidence import activation_check, dump, encoder, software
from scripts.swarm.round8_factual import (
    ENV,
    METHODS,
    ROOT,
    SETTINGS,
    canonical,
    fingerprint,
    require,
    sha,
)

JOBS = [f"{m}.{k}" for m in METHODS for k in NAMES]


def source_id():
    paths = sorted((ROOT / "oci").rglob("*.py")) + [
        ROOT / "scripts/swarm/round7_factual.py",
        ROOT / "scripts/swarm/round8_factual.py",
        ROOT / "scripts/swarm/round7_probes.py",
        ROOT / "scripts/swarm/round7_evidence.py",
        ROOT / "scripts/swarm/round8_evidence.py",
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
    require(
        all(os.getenv(name) == value for name, value in ENV.items()),
        "Wrong public probe environment",
    )
    runtime = fingerprint(software())
    estimator = UnifiedCausalPipelineV35(**SETTINGS[m])
    activations = []
    if k == "text":
        model = encoder()
        fit = estimator.fit_predict

        def checked(study, *, seed):
            pred = fit(study, seed=seed)
            activation_check(study, pred, model)
            require(
                pred.extra["neural_text_active"], "Public text probe lost its encoder"
            )
            activations.append(pred.extra["neural_weights_sha256"])
            return pred

        estimator.fit_predict = checked
    if k.startswith("noise_"):
        test = tests.probe_high_dim_noise_do_no_harm_multiseed(
            estimator, seeds=[int(k[-1])], vary_study_seed=True
        )
    else:
        test = functions[k](estimator, seed=0)
    require(before == source_id(), "Changed source during probe")
    record = {
        "job": job,
        "runtime": runtime,
        "text": activations,
        "settings": SETTINGS[m],
        "source": before,
        **dataclasses.asdict(test),
    }
    dump(out / (job + ".json"), json.loads(canonical(record)))
    print(job, test.passed, flush=True)


def verdict(k, d):
    def nonnegative(r, *keys):
        require(
            all(
                type(r[j]) in (float, int) and np.isfinite(r[j]) and r[j] >= 0
                for j in keys
            ),
            "Invalid absolute public metric",
        )

    if k.startswith("noise_"):
        (r,) = d["per_seed"]
        nonnegative(
            r,
            "ate_err_clean",
            "ate_err_noisy",
            "eif_se_n",
            "pehe_clean",
            "pehe_noisy",
            "pehe_degradation_ratio",
        )
        require(
            r["eif_se_n"] > 0
            and d["n_seeds"] == 1
            and d["median_pehe_degradation_ratio"] == r["pehe_degradation_ratio"]
            and r["pehe_delta"] == r["pehe_noisy"] - r["pehe_clean"]
            and r["ate_err_delta"] == r["ate_err_noisy"] - r["ate_err_clean"],
            "Wrong public noise summary",
        )
    if k == "text":
        nonnegative(d, "note_order_max_err", "boilerplate_shift")
    if k == "rmst":
        nonnegative(d, "swap_norm_err", "horizon_scale_norm_err")
    if k == "small":
        for name in ("binary", "continuous"):
            nonnegative(d[name], "coh", "ate_err", "eif_se_n")
    if k == "null":
        for name in ("rct_null", "conf_null_pos", "conf_null_rev", "prog_pair_null"):
            nonnegative(d[name], "false_het_sd", "eif_se_n")
            require(np.isfinite(d[name]["ate"]), "Invalid public null effect")
    return original_verdict(k, d)


def validate_public(data, lock=None):
    if lock is not None:
        require(
            data["runtime"] == fingerprint(lock["software"])
            and data["model"] == lock["encoder"]["text"],
            "Different public and evaluation environments",
        )
    require(
        canonical(data["settings"]) == canonical(SETTINGS)
        and data["source"] == source_id(),
        "Public results differ from this estimator",
    )
    panels = {
        "swap": ("by_outcome", {"binary", "continuous"}),
        "affine": ("components", {"mu0", "mu1", "ate", "cate", "ate_se"}),
        "coding": ("components", {"mu0", "mu1", "ate", "cate"}),
        "batch": ("components", {"mu0", "mu1", "cate"}),
    }
    for record in data["results"]:
        k = record["job"].split(".")[-1]
        if k in panels:
            label, keys = panels[k]
            parts = record["details"][label]
            require(
                set(parts) == keys
                and all(
                    type(v) in (float, int) and np.isfinite(v) and v >= 0
                    for v in parts.values()
                ),
                "Incomplete or invalid public components",
            )
    records = data["results"]
    require([r["job"] for r in records] == JOBS, "Public roster mismatch")
    summary = {m: {"failed": [], "all_passed": True} for m in METHODS}
    for r in records:
        m, k = r["job"].split(".")
        require(
            r["runtime"] == data["runtime"]
            and r["text"] == ([data["model"]] * 3 if k == "text" else [])
            and r["name"] == NAMES[k]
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
        "runtime": fingerprint(software()),
        "model": encoder()["text"],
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
