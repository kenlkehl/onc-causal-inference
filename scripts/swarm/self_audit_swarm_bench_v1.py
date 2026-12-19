#!/usr/bin/env python3
"""Self-audit and Tier-1 fast_dev baseline benchmark report for swarm_bench_v1."""
from __future__ import annotations

import time

import numpy as np

from benchmarks.swarm_bench_v1 import (
    AIPWConstantBaseline,
    ArmMeanBaseline,
    CrossFitDRRidgeBaseline,
    build_tier1_study,
    evaluate_estimator,
    format_markdown_report,
    verify_tier2_manifest,
)
from benchmarks.swarm_bench_v1.dgp_core import (
    build_frozen_arms_and_propensity,
    build_symmetric_table_spec,
    sample_symmetric_table,
)
from benchmarks.swarm_bench_v1.oracles import exact_counterfactual_auroc
from benchmarks.swarm_bench_v1.tier1_dev import StudySpec
from benchmarks.swarm_bench_v1 import tier2_locked


def main() -> None:
    manifest = verify_tier2_manifest()
    print(
        f"Tier 2 Manifest OK: n_studies={manifest['n_studies']}, "
        f"sha256={manifest['tier2_locked_sha256']}"
    )

    # 1. Exact query-batch leakage audit
    rng_law = np.random.default_rng(1234)
    tspec = build_symmetric_table_spec(24, rng_law, with_proxy_clusters=True, heavy_tails=True)
    X_ref, _ = sample_symmetric_table(tspec, 8000, np.random.default_rng(1235), apply_missing=False)
    eval_fn = build_frozen_arms_and_propensity(
        lambda X: X[:, 0] - 0.8 * X[:, 1],
        lambda X: 0.9 * X[:, 0] + 0.7 * X[:, 2],
        lambda X: 0.8 * X[:, 3] - 0.6 * X[:, 4],
        X_ref,
        outcome_type="binary",
        target_treat_rate=0.45,
        prop_strength=1.1,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.35,
        base_strength=1.1,
        ate_shift=0.1,
        cate_sd_target=0.6,
        placement=0.5,
        sign=1.0,
    )
    X_q, _ = sample_symmetric_table(
        tspec, 128, np.random.default_rng(1236), apply_missing=False, guard_min_obs=False
    )
    X_q_shift = X_q.copy()
    X_q_shift[1:] = X_q_shift[1:] + 5.0
    ev1, evs = eval_fn(X_q[:1]), eval_fn(X_q_shift)
    max_q_leak = max(float(abs(ev1[k][0] - evs[k][0])) for k in ("prop", "mu0", "mu1", "cate"))
    print(f"Query-Batch Leakage Audit: max_abs_diff = {max_q_leak:.1e}")

    # 2. Covariate-only shortcut audit across 60 wide studies (30 Tier 1 + 30 Tier 2)
    s_corr, s_miss, s_var, labels = [], [], [], []
    for i in range(30):
        for tag, spec in (
            ("t1", StudySpec(f"a1_{i}", "T1_sparse_wide_bin", 5000 + i, 500, 100, {"p": 48})),
            ("t2", StudySpec(f"a2_{i}", "T2_rff_rational", 6000 + i, 500, 100, {"p": 48})),
        ):
            study, truth = (
                build_tier1_study(spec) if tag == "t1" else tier2_locked.build_tier2_study(spec)
            )
            assert study.X_manual_ctx is not None
            X = study.X_manual_ctx
            p = X.shape[1]
            active = set(truth.active_manual_cols)
            miss = np.mean(~np.isfinite(X), axis=0)
            Xi = X.copy()
            for j in range(p):
                v = Xi[np.isfinite(Xi[:, j]), j]
                Xi[~np.isfinite(Xi[:, j]), j] = float(np.median(v)) if len(v) else 0.0
            var = np.var(Xi, axis=0)
            sd = np.std(Xi, axis=0)
            Xz = (Xi - np.mean(Xi, axis=0)) / np.where(sd > 1e-8, sd, 1.0)
            C = np.abs((Xz.T @ Xz) / len(Xz))
            np.fill_diagonal(C, 0.0)
            mc = np.max(C, axis=1)
            for j in range(p):
                s_corr.append(float(mc[j]))
                s_miss.append(float(miss[j]))
                s_var.append(float(var[j]))
                labels.append(1.0 if j in active else 0.0)
    y = np.array(labels)
    print(
        "Covariate-Only Shortcut AUROC (60 wide studies, p=48): "
        f"max|corr|={exact_counterfactual_auroc(np.array(s_corr), y):.4f}, "
        f"missingness={exact_counterfactual_auroc(np.array(s_miss), y):.4f}, "
        f"variance={exact_counterfactual_auroc(np.array(s_var), y):.4f}"
    )

    # 3. Tier 1 fast_dev baseline scorecards
    for est, do_probes in (
        (ArmMeanBaseline(), False),
        (AIPWConstantBaseline(), False),
        (CrossFitDRRidgeBaseline(), True),
    ):
        t0 = time.perf_counter()
        res = evaluate_estimator(
            est,
            tier="tier1_dev",
            profile="fast_dev",
            seed=0,
            run_probes=do_probes,
            record_ledger=False,
        )
        dt = time.perf_counter() - t0
        print()
        print(f"Wall time ({est.name}, probes={do_probes}): {dt:.2f}s")
        print(format_markdown_report(res))


if __name__ == "__main__":
    main()
