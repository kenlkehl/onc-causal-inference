"""Round 7 regression selections without instantiating old sealed suites.

Run from a clean checkout. Legacy compatibility tests read earlier code with
git show. The SPLADE test uses an existing optional checkpoint. This runner
does not require the new private generator to be present.
"""

from __future__ import annotations

import argparse
import ast
import csv
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# test_round7_public_legacy_coverage.py retains their separable live checks.
# The ten excluded V35 functions combine regression tests with historical
# roster or manifest calculations, unsupported development draws or mergers.
EXCLUDE = {
    "unified_v35": (
        "test_v35_audit_2026_12_21_rmst_exhaustion_positivity_scale_bounds_post_horizon_and_slash",
        "test_eval_harness_astra_2026_12_22_roster_completeness_and_provenance",
        "test_v35_astra_dd3ae76a_d22_3_encoder_invariant_rmst_support_and_worst_stratum",
        "test_eval_harness_astra_dd3ae76a_d22_6_strict_merge_and_effective_config",
        "test_v35_astra_4915faa0_f49_2_rmst_late_horizon_materiality_and_r4_controls",
        "test_eval_harness_astra_4915faa0_f49_5_check14_bypasses_and_r4_provenance",
        "test_v35_astra_4915faa0_f49_3_non_mil_small_n_m2_stage6_isolation_and_rmst_extra",
        "test_v35_astra_0b017be1_a0b3_a0b4_a0b6_explicit_zero_weights_merge_checks_and_sealed_driver",
        "test_v35_round3_r5_sealed_driver_guards_and_frozen_text_controls",
        "test_v35_astra60_a60_4_sealed_merger_integrity_and_tamper_rejection",
    ),
    # The archived verifier regenerates an earlier oracle to replay scores.
    "audit_r4_integrity": ("test_legacy_archived_verifier_and_new_guard",),
}
INCLUDE = {
    "swarm_bench_v1": (
        "test_zero_query_batch_leakage_in_dgp_core",
        "test_exact_oracle_formulas_match_monte_carlo",
        "test_static_ast_audit_passes_clean_and_catches_leaks",
        "test_invariance_probes_pass_clean_baselines",
        "test_invariance_probes_catch_all_five_cheating_patterns",
        "test_extended_probes_and_tier2b_ast_protection",
    )
}
GROUPS = {
    "earlier": (
        "unified_v2",
        "unified_v21",
        "unified_v3",
        "unified_v31",
        "unified_v32",
        "unified_v33",
        "unified_v34",
    ),
    "shared": (
        "neural_text",
        "neural_numeric",
        "neural_mil",
        "clinical_splade",
        "swarm_bench_v1",
        "swarm_featurizer",
        "swarm_featurizer_v2",
        "swarm_support_r4",
    ),
    "previous": (
        "round4_tensor",
        "round4_trial",
        "round4_probe_gate",
        "audit_r4_integrity",
        "audit_r4_support",
        "audit_r4_rmst",
    ),
    "v35": ("unified_v35",),
    "verification": ("verify_round7",),
    "new": tuple(
        sorted(
            f.stem[5:]
            for f in Path("tests").glob("test_*.py")
            if f.stem.startswith(
                (
                    "test_round7_",
                    "test_phrase_",
                    "test_sparse_",
                    "test_followup_support",
                    "test_joint_support",
                )
            )
        )
    ),
}


def tags(key):
    p = Path("tests") / f"test_{key}.py"
    if key not in EXCLUDE and key not in INCLUDE:
        return [str(p)]
    members = [
        f.name
        for f in ast.parse(p.read_bytes()).body
        if isinstance(f, ast.FunctionDef) and f.name.startswith("test_")
    ]
    selected = INCLUDE.get(key, members)
    omit = EXCLUDE.get(key, ())
    if not (set(selected) | set(omit)) <= set(members):
        raise ValueError(f"Inspect changed test names for {p}")
    return [f"{p}::{f}" for f in selected if f not in omit]


def run(key, out):
    out.mkdir(parents=True, exist_ok=True)
    xml = out / (key + ".xml")
    args = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        f"--junitxml={xml}",
        *tags(key),
    ]
    env = dict(
        os.environ,
        PYTHONPATH=os.getcwd(),
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    with (out / (key + ".log")).open("xb") as f:
        return subprocess.run(
            args, stdout=f, stderr=subprocess.STDOUT, env=env, check=False
        ).returncode


def results(out):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("file", "cases", "passed", "skipped", "failed", "errors"))
    seen = set()
    bad = False
    for names in GROUPS.values():
        for key in names:
            root = ET.parse(out / (key + ".xml")).getroot()
            cases = list(root.iter("testcase"))
            for case in cases:
                uid = (case.get("classname"), case.get("name"))
                if uid in seen:
                    raise ValueError(f"Repeated test {uid}")
                seen.add(uid)
            counts = [
                sum(c.find(kind) is not None for c in cases)
                for kind in ("skipped", "failure", "error")
            ]
            writer.writerow(
                (f"tests/test_{key}.py", len(cases), len(cases) - sum(counts), *counts)
            )
            bad |= not cases or any(counts[1:])
    return int(bad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    roster = [name for names in GROUPS.values() for name in names]
    parser.add_argument("key", choices=(*roster, "list", "results"))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    if a.key == "list":
        for key in roster:
            tags(key)
            print(key)
    elif a.key == "results":
        sys.exit(results(a.out))
    else:
        sys.exit(run(a.key, a.out))
