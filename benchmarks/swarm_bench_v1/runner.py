"""Official evaluation runner, prediction-freeze verifier, and Tier 2 ledger for swarm_bench_v1.

CLI usage:
    python -m benchmarks.swarm_bench_v1.runner \\
        --tier tier1_dev --profile fast_dev --method crossfit_dr_ridge --audit-probes

    python -m benchmarks.swarm_bench_v1.runner \\
        --tier tier1_dev --profile full_dev --estimator my_pkg.my_mod:MyEstimator \\
        --audit-source my_pkg/my_mod.py --audit-probes
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Sequence

from .anti_cheating import audit_estimator_source, run_invariance_probes
from .baselines import BASELINE_REGISTRY, get_baseline
from .metrics import aggregate_results, score_prediction
from .schema import CausalEstimator, CausalPrediction, OracleTruth
from .tier1_dev import StudySpec, build_tier1_study, get_tier1_specs

BENCH_DIR = Path(__file__).resolve().parent
TIER2_LOCKED_PATH = BENCH_DIR / "tier2_locked.py"
TIER2_MANIFEST_PATH = BENCH_DIR / "tier2_manifest.json"
TIER2B_LOCKED_PATH = BENCH_DIR / "tier2b_locked.py"
TIER2B_MANIFEST_PATH = BENCH_DIR / "tier2b_manifest.json"
TIER2C_LOCKED_PATH = BENCH_DIR / "tier2c_locked.py"
TIER2C_MANIFEST_PATH = BENCH_DIR / "tier2c_manifest.json"
DEFAULT_LEDGER_PATH = BENCH_DIR / "eval_ledger.jsonl"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_tier2_manifest(manifest_path: Path = TIER2_MANIFEST_PATH) -> dict[str, Any]:
    """Generate and write SHA-256 lock manifest for tier2_locked.py."""
    from . import tier2_locked

    specs = tier2_locked.get_tier2_specs()
    manifest = {
        "schema_version": "swarm_bench_v1",
        "tier": "tier2_locked",
        "tier2_locked_sha256": _sha256_file(TIER2_LOCKED_PATH),
        "n_studies": len(specs),
        "study_ids": [s.study_id for s in specs],
        "regimes": sorted({s.regime for s in specs}),
        "specs": [
            {
                "study_id": s.study_id,
                "regime": s.regime,
                "seed": s.seed,
                "n_ctx": s.n_ctx,
                "n_q": s.n_q,
                "params": dict(s.params),
            }
            for s in specs
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def generate_tier2b_manifest(manifest_path: Path = TIER2B_MANIFEST_PATH) -> dict[str, Any]:
    """Generate and write SHA-256 lock manifest for tier2b_locked.py."""
    from . import tier2b_locked

    specs = tier2b_locked.get_tier2b_specs()
    manifest = {
        "schema_version": "swarm_bench_v1",
        "tier": "tier2b_locked",
        "tier2b_locked_sha256": _sha256_file(TIER2B_LOCKED_PATH),
        "n_studies": len(specs),
        "study_ids": [s.study_id for s in specs],
        "regimes": sorted({s.regime for s in specs}),
        "specs": [
            {
                "study_id": s.study_id,
                "regime": s.regime,
                "seed": s.seed,
                "n_ctx": s.n_ctx,
                "n_q": s.n_q,
                "params": dict(s.params),
            }
            for s in specs
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_tier2b_manifest(manifest_path: Path = TIER2B_MANIFEST_PATH) -> dict[str, Any]:
    """Verify tier2b_locked.py SHA-256 and spec list against committed tier2b_manifest.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Tier 2B manifest missing: {manifest_path}. Run generate_tier2b_manifest() first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(TIER2B_LOCKED_PATH)
    expected_sha = manifest.get("tier2b_locked_sha256")
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Tier 2B integrity failure! tier2b_locked.py SHA-256 {actual_sha} != manifest {expected_sha}"
        )
    from . import tier2b_locked

    specs = tier2b_locked.get_tier2b_specs()
    actual_ids = [s.study_id for s in specs]
    if actual_ids != manifest.get("study_ids"):
        raise RuntimeError("Tier 2B study_ids diverge from committed tier2b_manifest.json!")
    return manifest


def verify_tier2_manifest(manifest_path: Path = TIER2_MANIFEST_PATH) -> dict[str, Any]:
    """Verify tier2_locked.py SHA-256 and spec list against committed tier2_manifest.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Tier 2 manifest missing: {manifest_path}. Run generate_tier2_manifest() first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(TIER2_LOCKED_PATH)
    expected_sha = manifest.get("tier2_locked_sha256")
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Tier 2 integrity failure! tier2_locked.py SHA-256 {actual_sha} != manifest {expected_sha}"
        )
    from . import tier2_locked

    specs = tier2_locked.get_tier2_specs()
    actual_ids = [s.study_id for s in specs]
    if actual_ids != manifest.get("study_ids"):
        raise RuntimeError("Tier 2 study_ids diverge from committed tier2_manifest.json!")
    return manifest


def generate_tier2c_manifest(manifest_path: Path = TIER2C_MANIFEST_PATH) -> dict[str, Any]:
    """Generate and write SHA-256 lock manifest for tier2c_locked.py."""
    from . import tier2c_locked

    specs = tier2c_locked.get_tier2c_specs()
    manifest = {
        "schema_version": "swarm_bench_v1",
        "tier": "tier2c_locked",
        "tier2c_locked_sha256": _sha256_file(TIER2C_LOCKED_PATH),
        "n_studies": len(specs),
        "study_ids": [s.study_id for s in specs],
        "regimes": sorted({s.regime for s in specs}),
        "specs": [
            {
                "study_id": s.study_id,
                "regime": s.regime,
                "seed": s.seed,
                "n_ctx": s.n_ctx,
                "n_q": s.n_q,
                "params": dict(s.params),
            }
            for s in specs
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_tier2c_manifest(manifest_path: Path = TIER2C_MANIFEST_PATH) -> dict[str, Any]:
    """Verify tier2c_locked.py SHA-256 and spec list against committed tier2c_manifest.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Tier 2C manifest missing: {manifest_path}. Run generate_tier2c_manifest() first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(TIER2C_LOCKED_PATH)
    expected_sha = manifest.get("tier2c_locked_sha256")
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Tier 2C integrity failure! tier2c_locked.py SHA-256 {actual_sha} != manifest {expected_sha}"
        )
    from . import tier2c_locked

    specs = tier2c_locked.get_tier2c_specs()
    actual_ids = [s.study_id for s in specs]
    if actual_ids != manifest.get("study_ids"):
        raise RuntimeError("Tier 2C study_ids diverge from committed tier2c_manifest.json!")
    return manifest


def _git_info() -> tuple[str, bool]:
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=str(BENCH_DIR), stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(BENCH_DIR), stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
        return sha, dirty
    except Exception:
        return "unknown", True


def _load_tier_specs_and_builder(
    tier: str, profile: str, *, verify_tier2: bool = True
) -> tuple[list[StudySpec], Any, dict[str, Any] | None]:
    if tier == "tier1_dev":
        return get_tier1_specs(profile), build_tier1_study, None
    if tier == "tier2_locked":
        manifest = verify_tier2_manifest() if verify_tier2 else None
        from . import tier2_locked

        return tier2_locked.get_tier2_specs(), tier2_locked.build_tier2_study, manifest
    if tier == "tier2b_locked":
        manifest = verify_tier2b_manifest() if verify_tier2 else None
        from . import tier2b_locked

        return tier2b_locked.get_tier2b_specs(), tier2b_locked.build_tier2b_study, manifest
    if tier == "tier2c_locked":
        manifest = verify_tier2c_manifest() if verify_tier2 else None
        from . import tier2c_locked

        return tier2c_locked.get_tier2c_specs(), tier2c_locked.build_tier2c_study, manifest
    raise ValueError(
        f"Unknown tier {tier!r}. Expected 'tier1_dev', 'tier2_locked', 'tier2b_locked', or 'tier2c_locked'."
    )


def evaluate_estimator(
    estimator: CausalEstimator,
    *,
    tier: str = "tier1_dev",
    profile: str = "fast_dev",
    seed: int = 0,
    verify_tier2: bool = True,
    run_probes: bool = False,
    audit_source_paths: Sequence[str | Path] | None = None,
    record_ledger: bool | None = None,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    study_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run factual-only evaluation with strict prediction freeze before oracle scoring."""
    t_start = time.perf_counter()

    static_audit: dict[str, Any] | None = None
    if audit_source_paths:
        rep = audit_estimator_source(audit_source_paths)
        static_audit = {
            "passed": rep.passed,
            "files_checked": rep.files_checked,
            "violations": rep.violations,
        }
        if not rep.passed:
            raise RuntimeError(
                f"Static anti-cheating source audit FAILED with {len(rep.violations)} violation(s): "
                f"{rep.violations[:3]}"
            )

    probe_summary: dict[str, Any] | None = None
    if run_probes:
        probe_summary = run_invariance_probes(estimator, seed=seed).summary_dict()

    specs, builder, manifest = _load_tier_specs_and_builder(
        tier, profile, verify_tier2=verify_tier2
    )
    if study_ids is not None:
        keep = set(study_ids)
        specs = [s for s in specs if s.study_id in keep]
        if not specs:
            raise ValueError(f"No studies matched study_ids={sorted(keep)}")

    # --- STAGE 1: Generate factual studies, run estimator, and FREEZE predictions + SHA-256 ---
    # OracleTruth objects are quarantined until ALL predictions are frozen and digested.
    frozen_predictions: list[tuple[str, CausalPrediction, str, float]] = []
    quarantined_truths: list[OracleTruth] = []
    combined_hash = hashlib.sha256()

    for spec in specs:
        study, truth = builder(spec)
        study.validate()
        quarantined_truths.append(truth)

        t0 = time.perf_counter()
        pred = estimator.fit_predict(study, seed=seed)
        dt = time.perf_counter() - t0
        pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
        digest = pred.digest(study.study_id, estimator.name)
        combined_hash.update(f"{study.study_id}:{digest}\n".encode())
        frozen_predictions.append((study.study_id, pred, digest, dt))

    combined_digest = combined_hash.hexdigest()

    # --- STAGE 2: Score frozen predictions against quarantined OracleTruth ---
    study_rows: list[dict[str, Any]] = []
    for (sid, pred, digest, dt), truth in zip(frozen_predictions, quarantined_truths, strict=True):
        assert sid == truth.study_id
        # Verify immutability since freeze
        if pred.digest(sid, estimator.name) != digest:
            raise RuntimeError(f"Prediction mutated after freeze on study {sid}!")
        row = score_prediction(pred, truth, method_name=estimator.name, prediction_digest=digest)
        row["runtime_sec"] = float(dt)
        study_rows.append(row)

    summary = aggregate_results(study_rows)
    total_runtime = float(time.perf_counter() - t_start)

    locked_sha = None
    if manifest is not None:
        locked_sha = (
            manifest.get("tier2_locked_sha256")
            or manifest.get("tier2b_locked_sha256")
            or manifest.get("tier2c_locked_sha256")
        )

    result: dict[str, Any] = {
        "schema_version": "swarm_bench_v1",
        "method": estimator.name,
        "tier": tier,
        "profile": profile if tier == "tier1_dev" else "locked_all",
        "seed": seed,
        "n_studies": len(study_rows),
        "total_runtime_sec": total_runtime,
        "combined_predictions_sha256": combined_digest,
        "tier2_locked_sha256": locked_sha,
        "static_audit": static_audit,
        "invariance_probes": probe_summary,
        "summary": summary,
        "per_study": study_rows,
    }

    should_log = (
        tier in ("tier2_locked", "tier2b_locked", "tier2c_locked")
    ) if record_ledger is None else bool(record_ledger)
    if should_log:
        git_sha, git_dirty = _git_info()
        m_sum = summary.get(estimator.name, {}).get("overall", {})
        ledger_entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "method": estimator.name,
            "tier": tier,
            "profile": result["profile"],
            "seed": seed,
            "git_commit": git_sha,
            "git_dirty": git_dirty,
            "tier2_locked_sha256": result["tier2_locked_sha256"],
            "combined_predictions_sha256": combined_digest,
            "n_studies": len(study_rows),
            "total_runtime_sec": round(total_runtime, 3),
            "probes_passed": None if probe_summary is None else probe_summary["passed"],
            "summary": m_sum,
        }
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ledger_entry, sort_keys=True) + "\n")

    return result


def format_markdown_report(result: dict[str, Any]) -> str:
    """Concise multi-target scorecard table for terminal or markdown reports."""
    method = result["method"]
    s = result["summary"].get(method, {}).get("overall", {})
    lines = [
        f"### swarm_bench_v1 Scorecard — `{method}` ({result['tier']} / {result['profile']}, n_studies={result['n_studies']}, {result['total_runtime_sec']:.2f}s)",
        f"- Prediction Freeze SHA-256: `{result['combined_predictions_sha256'][:16]}...`",
    ]
    if result.get("invariance_probes") is not None:
        pr = result["invariance_probes"]
        status = "PASS" if pr["passed"] else "FAIL"
        bad = [k for k, v in pr["probes"].items() if v["mandatory"] and not v["passed"]]
        dnh = pr["probes"].get("high_dim_noise_do_no_harm")
        dnh_str = (
            f" | Gate5 Do-No-Harm PEHE ratio={dnh['details']['pehe_degradation_ratio']:.2f}x"
            if dnh
            else ""
        )
        lines.append(
            f"- Anti-Cheating Mandatory Probes: **{status}**"
            + (f" (failed: {bad})" if bad else "")
            + dnh_str
        )

    def _f(key: str, fmt: str = ".4f") -> str:
        val = s.get(key, float("nan"))
        if val is None or (isinstance(val, float) and val != val):
            return "n/a"
        return format(val, fmt)

    ci = s.get("pooled_het_skill_ci95")
    ci_str = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if isinstance(ci, list) and len(ci) == 2 else ""

    lines.extend(
        [
            "",
            "| Target | Key Metric | Value |",
            "|---|---|---:|",
            f"| **ATE** | Normalized RMSE (pop) | {_f('ate_rmse_norm')} |",
            f"| **ATE** | EIF Efficiency Ratio (EIF SE / RMSE, 1.0=opt) | {_f('ate_eif_efficiency_ratio', '.3f')} |",
            f"| **ATE** | 95% CI Coverage (pop) | {_f('ate_ci_coverage_pop', '.1%')} |",
            f"| **ATE** | SE Calibration Ratio (rep SE / emp SD) | {_f('ate_se_calibration_ratio', '.3f')} |",
            f"| **ATE** | Standardized z-RMS (1.0=cal) / Rep:EIF SE med (p10) | {_f('ate_z_rms', '.3f')} / {_f('ate_rep_to_eif_se_median', '.3f')} ({_f('ate_rep_to_eif_se_p10', '.3f')}) |",
            f"| **CATE** | Pooled Het Skill (95% CI) | {_f('pooled_het_skill', '.3f')}{ci_str} |",
            f"| **CATE** | Mean CATE R^2 / Mean Spearman | {_f('mean_cate_r2', '.3f')} / {_f('mean_spearman', '.3f')} |",
            f"| **CATE** | Oracle Qini / AUTOC Ratio | {_f('mean_qini_ratio', '.3f')} / {_f('mean_autoc_ratio', '.3f')} |",
            f"| **CATE** | Pooled CATE Cal Slope / Null False-Het SD | {_f('pooled_cate_cal_slope', '.3f')} / {_f('null_false_het_sd_norm_rms', '.4f')} |",
            f"| **Arms (Bin)** | Mean Excess Brier / Excess KL | {_f('binary_excess_brier_mean')} / {_f('binary_excess_kl_mean')} |",
            f"| **Arms (Bin)** | Counterfactual AUROC Ratio / Logit Cal Slope | {_f('binary_auroc_ratio_mean', '.3f')} / {_f('binary_slope_logit_mean', '.3f')} |",
            f"| **Arms (Cont)** | Counterfactual R^2 Ratio | {_f('continuous_r2_ratio_mean', '.3f')} |",
            *(
                [
                    f"| **Arms (RMST)** | Counterfactual R^2 Ratio / Norm RMSE | {_f('rmst_r2_ratio_mean', '.3f')} / {_f('rmst_rmse_norm_rms', '.4f')} |"
                ]
                if "rmst_r2_ratio_mean" in s
                else []
            ),
            f"| **Arms (All)** | Arm CF Norm ECE / Marginal Norm ECE | {_f('arm_ece_mean_norm', '.4f')} / {_f('arm_ece_marginal_norm', '.4f')} |",
            f"| **Coherence** | Max |mu1-mu0-cate| / Mean |mean(cate)-ate| | {_f('coherence_arm_cate_max', '.2e')} / {_f('coherence_ate_cate_mean', '.4f')} |",
        ]
    )
    return "\n".join(lines)


def _load_estimator_from_spec(spec_str: str) -> CausalEstimator:
    if ":" not in spec_str:
        raise ValueError(f"--estimator must be 'module.path:ClassName', got {spec_str!r}")
    mod_name, cls_name = spec_str.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, cls_name)
    return obj() if callable(obj) else obj


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run swarm_bench_v1 causal evaluation.")
    parser.add_argument(
        "--tier",
        choices=("tier1_dev", "tier2_locked", "tier2b_locked", "tier2c_locked"),
        default="tier1_dev",
    )
    parser.add_argument("--profile", choices=("fast_dev", "full_dev", "rmst_dev"), default="fast_dev")
    parser.add_argument(
        "--method",
        choices=sorted(BASELINE_REGISTRY.keys()),
        default=None,
        help="Built-in reference baseline name.",
    )
    parser.add_argument(
        "--estimator",
        default=None,
        help="Import spec 'module.path:ClassName' for custom CausalEstimator.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--audit-probes", action="store_true", help="Run mandatory invariance/falsification probes.")
    parser.add_argument(
        "--audit-source",
        nargs="*",
        default=None,
        help="Paths to Python files/dirs for AST anti-cheating scan.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON output.")
    parser.add_argument("--no-ledger", action="store_true", help="Disable eval_ledger.jsonl logging.")
    parser.add_argument(
        "--generate-tier2-manifest",
        action="store_true",
        help="Admin: regenerate tier2_manifest.json from tier2_locked.py and exit.",
    )
    parser.add_argument(
        "--generate-tier2b-manifest",
        action="store_true",
        help="Admin: regenerate tier2b_manifest.json from tier2b_locked.py and exit.",
    )
    parser.add_argument(
        "--generate-tier2c-manifest",
        action="store_true",
        help="Admin: regenerate tier2c_manifest.json from tier2c_locked.py and exit.",
    )
    args = parser.parse_args(argv)

    if args.generate_tier2_manifest:
        m = generate_tier2_manifest()
        print(
            f"Generated {TIER2_MANIFEST_PATH}: n_studies={m['n_studies']}, "
            f"sha256={m['tier2_locked_sha256']}"
        )
        return 0
    if args.generate_tier2b_manifest:
        m = generate_tier2b_manifest()
        print(
            f"Generated {TIER2B_MANIFEST_PATH}: n_studies={m['n_studies']}, "
            f"sha256={m['tier2b_locked_sha256']}"
        )
        return 0
    if args.generate_tier2c_manifest:
        m = generate_tier2c_manifest()
        print(
            f"Generated {TIER2C_MANIFEST_PATH}: n_studies={m['n_studies']}, "
            f"sha256={m['tier2c_locked_sha256']}"
        )
        return 0

    if args.estimator is not None:
        est = _load_estimator_from_spec(args.estimator)
    else:
        est = get_baseline(args.method or "crossfit_dr_ridge")

    res = evaluate_estimator(
        est,
        tier=args.tier,
        profile=args.profile,
        seed=args.seed,
        run_probes=args.audit_probes,
        audit_source_paths=args.audit_source,
        record_ledger=False if args.no_ledger else None,
    )
    print(format_markdown_report(res))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
