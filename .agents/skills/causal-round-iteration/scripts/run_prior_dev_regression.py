#!/usr/bin/env python3
"""Read-only backward-regression evaluator across ALL prior rounds' `*_dev` suites.

STRICT SECURITY GUARDRAIL:
  Unconditionally REFUSES any suite or loader whose name contains `"sealed"`,
  `"heldout_sealed"`, `"tier2"`, `"locked"`, or appears in
  `RETIRED_CONSUMED_SEALED_SUITES` (`scripts/swarm/run_sealed_eval.py`).

Intended usage (Milestone 3 Pre-Freeze Diagnostic Pass):
  Run ONCE on the frozen candidate vs prior champion vs `V35_BASE` across all
  prior rounds' `*_dev` suites (excluding the active round's `adv_rN_dev`).
  Produces per-suite and per-law JSON + naive-reader Markdown summary tables
  using unambiguous `−X.X% error` / `+X.X% error` wording and flagging any
  regression worse than `--regression-threshold` (default 5%) for explicit
  human review.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

# Pin native threads before importing numpy/scipy/sklearn/torch/lightgbm.
for _env_k, _env_v in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("BLIS_NUM_THREADS", "1"),
    ("NUMBA_NUM_THREADS", "1"),
    ("RAYON_NUM_THREADS", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
    ("HF_HUB_OFFLINE", "1"),
    ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
    ("PYTHONDONTWRITEBYTECODE", "1"),
):
    os.environ.setdefault(_env_k, _env_v)

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import datetime as dt
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import time
import traceback
from typing import Any, Mapping, Sequence

FORBIDDEN_SUITE_TOKENS: tuple[str, ...] = (
    "sealed",
    "heldout_sealed",
    "tier2",
    "locked",
)

# Canonical ordering for known rounds; unknown future `adv_r<K>_dev` sort numerically after.
_ROUND_ORDER_RE = re.compile(r"^adv_r(\d+)_dev$")
_DEV_LOADER_RE = re.compile(r"^get_adversarial_healthcare(?:_(.+))?_dev_laws$")


class SealedSuiteSecurityError(RuntimeError):
    """Raised immediately whenever a sealed or retired suite is requested or discovered."""


@dataclass(frozen=True)
class DevSuiteDescriptor:
    suite_name: str
    module_path: str
    loader_function: str
    source_file: str
    estimated_law_count: int
    estimated_default_draws: int
    law_ids_preview: tuple[str, ...] = ()


def _default_repo_root() -> Path:
    """Resolve repo root from this script's `.agents/skills/.../scripts/` location."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "benchmarks/swarm_bench_v1").is_dir() and (parent / "oci/swarm_pipeline").is_dir():
            return parent
    return Path.cwd().resolve()


def load_retired_sealed_suites(repo: Path) -> frozenset[str]:
    """Read RETIRED_CONSUMED_SEALED_SUITES via AST from scripts/swarm/run_sealed_eval.py."""
    retired: set[str] = {"adv_r9_prose_sealed"}
    candidates = [
        repo / "scripts/swarm/run_sealed_eval.py",
        repo / "benchmarks/swarm_bench_v1/anti_cheating.py",
        repo / "benchmarks/anti_cheating.py",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            name = None
            val = None
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name = node.target.id
                val = node.value
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                val = node.value
            if name not in ("RETIRED_CONSUMED_SEALED_SUITES", "RETIRED_SEALED_SUITES") or val is None:
                continue
            raw = val
            if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id in ("frozenset", "set", "tuple", "list"):
                if not val.args:
                    continue
                raw = val.args[0]
            try:
                lit = ast.literal_eval(raw)
                if isinstance(lit, (set, frozenset, list, tuple)):
                    retired.update(str(x) for x in lit)
            except Exception:
                continue
    return frozenset(retired)


def assert_suite_allowed(
    suite_name: str,
    retired_suites: frozenset[str],
    *,
    loader_function: str | None = None,
) -> None:
    """Fail-closed security firewall: unconditionally refuse any sealed or retired suite."""
    low = suite_name.strip().lower()
    if low in {r.lower() for r in retired_suites}:
        raise SealedSuiteSecurityError(
            f"SECURITY BLOCK: Refusing retired sealed suite {suite_name!r} "
            f"(listed in RETIRED_CONSUMED_SEALED_SUITES)."
        )
    for tok in FORBIDDEN_SUITE_TOKENS:
        if tok in low:
            raise SealedSuiteSecurityError(
                f"SECURITY BLOCK: Refusing suite {suite_name!r} containing forbidden token {tok!r}. "
                f"This script executes strictly `*_dev` suites ONLY."
            )
    if not low.endswith("_dev"):
        raise SealedSuiteSecurityError(
            f"SECURITY BLOCK: Refusing suite {suite_name!r} — only explicit `*_dev` suites are permitted."
        )
    if loader_function is not None:
        fn_low = loader_function.strip().lower()
        for tok in FORBIDDEN_SUITE_TOKENS:
            if tok in fn_low:
                raise SealedSuiteSecurityError(
                    f"SECURITY BLOCK: Refusing loader {loader_function!r} containing forbidden token {tok!r}."
                )
        if "dev" not in fn_low:
            raise SealedSuiteSecurityError(
                f"SECURITY BLOCK: Refusing non-dev loader function {loader_function!r}."
            )


def _suite_sort_key(suite_name: str) -> tuple[int, int, str]:
    if suite_name == "adv_power_dev":
        return (0, 25, suite_name)  # chronologically between R2 and R3
    m = _ROUND_ORDER_RE.match(suite_name)
    if m:
        return (0, int(m.group(1)) * 10, suite_name)
    return (1, 0, suite_name)


def _canonical_suite_name(loader_fn: str) -> str:
    m = _DEV_LOADER_RE.match(loader_fn)
    if m:
        tag = m.group(1)
        if not tag:
            return "adv_r1_dev"
        return f"adv_{tag}_dev"
    base = re.sub(r"^get_", "", loader_fn)
    base = re.sub(r"_laws$", "", base)
    return base if base.endswith("_dev") else f"{base}_dev"


def _estimate_laws_and_draws_via_ast(tree: ast.Module, loader_fn: str) -> tuple[int, int, tuple[str, ...]]:
    """Fast zero-import AST estimate of law count and default draws for a dev loader."""
    law_ids: list[str] = []
    default_draws = 4

    for node in tree.body:
        name = None
        val = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            val = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            val = node.value
        if name is None or val is None:
            continue
        if name.endswith("_LAW_IDS"):
            try:
                lit = ast.literal_eval(val)
                if isinstance(lit, (tuple, list)) and lit and all(isinstance(x, str) for x in lit):
                    law_ids = list(lit)
            except Exception:
                pass
        elif name == "_DEV_DRAWS":
            # e.g., tuple(range(4))
            if (
                isinstance(val, ast.Call)
                and isinstance(val.func, ast.Name)
                and val.func.id == "tuple"
                and val.args
                and isinstance(val.args[0], ast.Call)
                and isinstance(val.args[0].func, ast.Name)
                and val.args[0].func.id == "range"
                and val.args[0].args
            ):
                try:
                    default_draws = int(ast.literal_eval(val.args[0].args[0]))
                except Exception:
                    pass
            else:
                try:
                    lit = ast.literal_eval(val)
                    if isinstance(lit, (tuple, list)):
                        default_draws = len(lit)
                except Exception:
                    pass

    # Inspect `default_reps=<int>` on RepeatedDrawLaw calls when _DEV_DRAWS is absent.
    found_dev_draws = any(
        (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "_DEV_DRAWS")
        or (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_DEV_DRAWS")
        for n in tree.body
    )
    if not found_dev_draws:
        rep_vals: list[int] = []
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Call):
                for kw in sub.keywords:
                    if kw.arg == "default_reps":
                        try:
                            val_int = int(ast.literal_eval(kw.value))
                            if val_int > 0:
                                rep_vals.append(val_int)
                        except Exception:
                            pass
        if rep_vals:
            default_draws = rep_vals[0]

    if law_ids:
        return len(law_ids), default_draws, tuple(law_ids[:5])

    # Fallback for R9/R10+ style `_build_laws(split)` constructing *Law(...) dataclasses.
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_build_laws":
            law_calls = [
                c
                for c in ast.walk(node)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Name)
                and c.func.id.endswith("Law")
            ]
            if law_calls:
                return len(law_calls), default_draws, ()

    # Final fallback: count RepeatedDrawLaw calls inside loader_fn
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == loader_fn:
            calls = [
                c
                for c in ast.walk(node)
                if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Name)
                and c.func.id.endswith("Law")
            ]
            if calls:
                return len(calls), default_draws, ()

    return 0, default_draws, ()


def discover_dev_suites(repo: Path, retired_suites: frozenset[str]) -> tuple[list[DevSuiteDescriptor], list[str]]:
    """Dynamically discover all `*_dev` suites in `benchmarks/swarm_bench_v1/` via AST."""
    bench_dir = repo / "benchmarks/swarm_bench_v1"
    if not bench_dir.is_dir():
        raise FileNotFoundError(f"Benchmark directory not found: {bench_dir}")

    discovered: list[DevSuiteDescriptor] = []
    blocked_sealed_loaders: list[str] = []

    for py_file in sorted(bench_dir.glob("*.py")):
        if any(tok in py_file.name.lower() for tok in FORBIDDEN_SUITE_TOKENS):
            blocked_sealed_loaders.append(py_file.name)
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            fn = node.name
            fn_low = fn.lower()
            if any(tok in fn_low for tok in FORBIDDEN_SUITE_TOKENS) and ("law" in fn_low or "spec" in fn_low):
                blocked_sealed_loaders.append(f"{py_file.name}::{fn}")
                continue
            if fn.startswith("get_") and fn.endswith("_dev_laws"):
                suite_name = _canonical_suite_name(fn)
                assert_suite_allowed(suite_name, retired_suites, loader_function=fn)
                n_laws, n_draws, preview = _estimate_laws_and_draws_via_ast(tree, fn)
                discovered.append(
                    DevSuiteDescriptor(
                        suite_name=suite_name,
                        module_path=f"benchmarks.swarm_bench_v1.{py_file.stem}",
                        loader_function=fn,
                        source_file=str(py_file.relative_to(repo)),
                        estimated_law_count=n_laws,
                        estimated_default_draws=n_draws,
                        law_ids_preview=preview,
                    )
                )

    discovered.sort(key=lambda d: _suite_sort_key(d.suite_name))
    return discovered, sorted(blocked_sealed_loaders)


def _resolve_law_draws(law: Any, max_draws: int | None) -> tuple[int, ...]:
    if hasattr(law, "draws"):
        raw = law.draws() if callable(law.draws) else law.draws
        draws = tuple(int(i) for i in raw)
    elif hasattr(law, "default_reps"):
        draws = tuple(range(int(law.default_reps)))
    else:
        draws = (0, 1, 2, 3)
    if max_draws is not None:
        draws = draws[: max(1, int(max_draws))]
    return draws


def _build_estimator(model_name: str, *, n_fold_jobs: int, neural_device: str) -> Any:
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    kw: dict[str, Any] = {"n_fold_jobs": int(n_fold_jobs), "neural_device": str(neural_device)}
    norm = model_name.strip()
    if norm.lower() in ("v35_base", "base", "default"):
        return UnifiedCausalPipelineV35(**kw)
    if hasattr(UnifiedCausalPipelineV35, norm) and callable(getattr(UnifiedCausalPipelineV35, norm)):
        return getattr(UnifiedCausalPipelineV35, norm)(**kw)
    raise ValueError(
        f"Unknown model preset {model_name!r}; expected 'V35_BASE' or a UnifiedCausalPipelineV35 classmethod "
        f"(e.g., 'round9_unified', 'round10_unified')."
    )


def _run_single_job(job: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint for one (suite, law_idx, draw_idx, model) evaluation."""
    if job["neural_device"] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    repo = Path(job["repo"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    retired = frozenset(job["retired_suites"])
    assert_suite_allowed(job["suite_name"], retired, loader_function=job["loader_function"])

    job_file = Path(job["job_file"])
    if job_file.is_file():
        try:
            cached = json.loads(job_file.read_text(encoding="utf-8"))
            if cached.get("status") in ("scored", "abstained"):
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    try:
        mod = __import__(job["module_path"], fromlist=[job["loader_function"]])
        laws = list(getattr(mod, job["loader_function"])())
        law = laws[int(job["law_idx"])]
        study, truth = law.sample_draw(int(job["draw_idx"]))

        est = _build_estimator(
            job["model"],
            n_fold_jobs=int(job["n_fold_jobs"]),
            neural_device=str(job["neural_device"]),
        )
        pred = est.fit_predict(study, seed=int(job["seed"]))

        from benchmarks.swarm_bench_v1.metrics import score_prediction

        row = score_prediction(pred, truth, method_name=str(job["model"]))
        scale = float(getattr(truth, "outcome_scale", 1.0) or 1.0)
        if not math.isfinite(scale) or scale <= 1e-12:
            scale = 1.0

        withheld = bool(row.get("point_estimate_withheld", False))
        ate_abs_err = float(row.get("ate_abs_err_pop", float("nan")))
        record: dict[str, Any] = {
            "suite_name": job["suite_name"],
            "law_id": str(getattr(law, "law_id", f"law_{job['law_idx']}")),
            "draw_idx": int(job["draw_idx"]),
            "model": str(job["model"]),
            "status": "abstained" if withheld else "scored",
            "point_estimate_withheld": withheld,
            "outcome_type": str(getattr(truth, "outcome_type", "")),
            "modality": str(getattr(truth, "modality", "")),
            "is_null_cate": bool(row.get("null_cate", getattr(truth, "is_null_cate", False))),
            "ate_feasible": bool(truth.metadata.get("ate_feasible", truth.metadata.get("identifiable", True)))
            if isinstance(getattr(truth, "metadata", None), Mapping)
            else True,
            "ate_abs_err_norm": (ate_abs_err / scale) if math.isfinite(ate_abs_err) else None,
            "pehe_norm": _finite_or_none(row.get("pehe_norm")),
            "cov95_pop_ate": _finite_or_none(row.get("cov95_pop_ate")),
            "arm_rmse_norm": _finite_or_none(row.get("arm_rmse_norm")),
            "arm_ece_norm": _finite_or_none(row.get("arm_ece_marginal_norm")),
            "cate_cal_slope": _finite_or_none(row.get("cate_cal_slope")),
            "wall_sec": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        record = {
            "suite_name": job["suite_name"],
            "law_id": str(job["law_id"]),
            "draw_idx": int(job["draw_idx"]),
            "model": str(job["model"]),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback_tail": traceback.format_exc().splitlines()[-6:],
            "wall_sec": round(time.perf_counter() - t0, 3),
        }

    job_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = job_file.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_path.replace(job_file)
    return record


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _mean_or_none(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return (sum(clean) / len(clean)) if clean else None


def _summarize_group(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n_total = len(records)
    n_errors = sum(1 for r in records if r.get("status") == "error")
    n_abstained = sum(1 for r in records if r.get("point_estimate_withheld"))
    released = [r for r in records if r.get("status") == "scored" and not r.get("point_estimate_withheld")]
    powered_cate = [r for r in released if not r.get("is_null_cate")]
    return {
        "n_jobs": n_total,
        "n_released": len(released),
        "n_abstained": n_abstained,
        "n_errors": n_errors,
        "abstain_rate": (n_abstained / n_total) if n_total else None,
        "ate_mae_norm": _mean_or_none([r.get("ate_abs_err_norm") for r in released]),
        "pehe_norm": _mean_or_none([r.get("pehe_norm") for r in powered_cate]),
        "cov95_pop_ate": _mean_or_none([r.get("cov95_pop_ate") for r in released]),
        "arm_rmse_norm": _mean_or_none([r.get("arm_rmse_norm") for r in released]),
        "arm_ece_norm": _mean_or_none([r.get("arm_ece_norm") for r in released]),
        "cate_cal_slope": _mean_or_none([r.get("cate_cal_slope") for r in powered_cate]),
    }


def _fmt_err_delta(cand: float | None, ref: float | None) -> tuple[float | None, str]:
    """Compute unambiguous error-direction delta: negative = lower error (better)."""
    if cand is None or ref is None:
        return None, "N/A"
    denom = max(abs(ref), 1e-6)
    rel = (cand - ref) / denom
    sign = "+" if rel > 0 else "−"
    return rel, f"{sign}{abs(rel) * 100.0:.1f}% error"


def _evaluate_regressions(
    cand_stats: Mapping[str, Any],
    ref_stats: Mapping[str, Any],
    *,
    scope: str,
    ref_model: str,
    threshold: float,
) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    for metric_key, label in (
        ("ate_mae_norm", "Scaled ATE MAE"),
        ("pehe_norm", "Scaled PEHE"),
        ("arm_rmse_norm", "Scaled Arm RMSE"),
        ("arm_ece_norm", "Scaled Arm ECE"),
    ):
        rel, text = _fmt_err_delta(cand_stats.get(metric_key), ref_stats.get(metric_key))
        if rel is not None and rel > threshold:
            flags.append(
                {
                    "scope": scope,
                    "reference": ref_model,
                    "metric": metric_key,
                    "label": label,
                    "candidate_val": cand_stats.get(metric_key),
                    "reference_val": ref_stats.get(metric_key),
                    "rel_change": rel,
                    "formatted": text,
                }
            )
    c_cov = cand_stats.get("cov95_pop_ate")
    r_cov = ref_stats.get("cov95_pop_ate")
    if c_cov is not None and r_cov is not None and (r_cov - c_cov) > threshold and c_cov < 0.90:
        flags.append(
            {
                "scope": scope,
                "reference": ref_model,
                "metric": "cov95_pop_ate",
                "label": "95% CI Coverage",
                "candidate_val": c_cov,
                "reference_val": r_cov,
                "abs_drop": r_cov - c_cov,
                "formatted": f"−{(r_cov - c_cov) * 100.0:.1f} pp coverage",
            }
        )
    c_slope = cand_stats.get("cate_cal_slope")
    r_slope = ref_stats.get("cate_cal_slope")
    if c_slope is not None and r_slope is not None:
        c_dev = abs(c_slope - 1.0)
        r_dev = abs(r_slope - 1.0)
        if (c_dev - r_dev) > threshold and not (0.80 <= c_slope <= 1.20):
            flags.append(
                {
                    "scope": scope,
                    "reference": ref_model,
                    "metric": "cate_cal_slope",
                    "label": "CATE Calibration Slope |slope - 1|",
                    "candidate_val": c_slope,
                    "reference_val": r_slope,
                    "abs_worsening": c_dev - r_dev,
                    "formatted": f"+{(c_dev - r_dev):.3f} |slope−1| error",
                }
            )
    return flags


def _fmt_num(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "—"


def _render_markdown_dashboard(summary: Mapping[str, Any]) -> str:
    cand = summary["candidate_model"]
    refs = summary["reference_models"]
    thr_pct = summary["regression_threshold"] * 100.0
    flags = summary["flagged_regressions"]

    lines: list[str] = [
        "# Historical Prior-Dev Backward-Regression Dashboard",
        "",
        f"- **Generated (UTC):** `{summary['generated_utc']}`",
        f"- **Candidate Preset:** `{cand}`",
        f"- **Reference Baselines:** {', '.join(f'`{r}`' for r in refs) or 'None'}",
        f"- **Suites Evaluated (`*_dev` ONLY):** {len(summary['suites'])} (`{', '.join(summary['suites'])}`)",
        f"- **Sealed Suites Executed:** **`0`** (hard-blocked `{summary['security']['retired_sealed_blocked_count']}` retired sealed suites)",
        f"- **Regression Review Threshold:** `>{thr_pct:.1f}%` relative error increase (or coverage/calibration drop >`{thr_pct:.1f}` pp)",
        "",
    ]

    if flags:
        lines.extend(
            [
                f"> **⚠️ HUMAN REVIEW REQUIRED:** Detected **`{len(flags)}`** metric regression(s) exceeding `{thr_pct:.1f}%` across prior-round development suites. Review each flagged item below before approving pre-freeze unsealing.",
                "",
                "## Flagged Regressions (>Threshold)",
                "",
                "| Scope | Metric | Reference | Ref Value | Candidate Value | Delta |",
                "|---|---|---|---:|---:|---|",
            ]
        )
        for fl in flags:
            lines.append(
                f"| `{fl['scope']}` | {fl['label']} | `{fl['reference']}` | "
                f"{_fmt_num(fl['reference_val'])} | {_fmt_num(fl['candidate_val'])} | **{fl['formatted']}** |"
            )
        lines.append("")
    else:
        lines.extend(
            [
                f"> **PASS (0 Flags > {thr_pct:.1f}%):** No prior-round development suite or law regressed worse than `{thr_pct:.1f}%` on ATE MAE, PEHE, Arm RMSE, Arm ECE, coverage, or calibration slope.",
                "",
            ]
        )

    lines.extend(["## Suite-Level Summary (Unambiguous Error Direction)", ""])
    for ref in refs:
        lines.extend(
            [
                f"### `{cand}` vs `{ref}`",
                "",
                "| Suite | Released | ATE MAE (↓) | Δ ATE | PEHE (↓) | Δ PEHE | Arm RMSE (↓) | Δ Arm RMSE | 95% Cov |",
                "|---|---:|---:|---|---:|---|---:|---|---:|",
            ]
        )
        for sname in summary["suites"]:
            c_st = summary["by_suite"][sname][cand]
            r_st = summary["by_suite"][sname][ref]
            _, d_ate = _fmt_err_delta(c_st.get("ate_mae_norm"), r_st.get("ate_mae_norm"))
            _, d_pehe = _fmt_err_delta(c_st.get("pehe_norm"), r_st.get("pehe_norm"))
            _, d_arm = _fmt_err_delta(c_st.get("arm_rmse_norm"), r_st.get("arm_rmse_norm"))
            lines.append(
                f"| `{sname}` | {c_st['n_released']}/{c_st['n_jobs']} | "
                f"{_fmt_num(c_st['ate_mae_norm'])} | {d_ate} | "
                f"{_fmt_num(c_st['pehe_norm'])} | {d_pehe} | "
                f"{_fmt_num(c_st['arm_rmse_norm'])} | {d_arm} | "
                f"{_fmt_num(c_st['cov95_pop_ate'], 3)} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only backward-regression runner across prior rounds' *_dev suites (hard-blocks ALL sealed suites)."
    )
    parser.add_argument("--repo", type=Path, default=None, help="Repository root (default: auto-detected)")
    parser.add_argument("--list-suites", action="store_true", help="Fast dry-run listing all discovered *_dev suites and confirming 0 sealed suites")
    parser.add_argument("--suites", type=str, default="all", help="Comma-separated *_dev suite names or 'all' (default: all)")
    parser.add_argument("--exclude-suites", type=str, default="", help="Comma-separated *_dev suite names to exclude (e.g., active round's adv_r10_dev)")
    parser.add_argument("--models", type=str, default="V35_BASE,round9_unified", help="Comma-separated estimator presets")
    parser.add_argument("--candidate", type=str, default=None, help="Candidate preset name (default: last entry in --models)")
    parser.add_argument("--max-draws", type=int, default=None, help="Optional cap on draws per law (smoke testing)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent study workers (forces n_fold_jobs=1 when >1)")
    parser.add_argument("--neural-device", choices=("cpu", "cuda"), default="cpu", help="TinyOncBERT device (default: cpu)")
    parser.add_argument("--seed", type=int, default=0, help="Estimator random seed (default: 0)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for checkpoints, summary.json, and summary.md")
    parser.add_argument("--regression-threshold", type=float, default=0.05, help="Relative worsening flag threshold (default: 0.05 = 5%%)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output (for --list-suites)")
    args = parser.parse_args(argv)

    repo = (args.repo or _default_repo_root()).resolve()
    retired_suites = load_retired_sealed_suites(repo)
    discovered, blocked_loaders = discover_dev_suites(repo, retired_suites)
    by_name = {d.suite_name: d for d in discovered}

    excluded = {s.strip() for s in args.exclude_suites.split(",") if s.strip()}

    # Validate user-requested --suites IMMEDIATELY against the sealed-suite firewall.
    if args.suites.strip().lower() == "all":
        selected = [d for d in discovered if d.suite_name not in excluded]
    else:
        req_names = [s.strip() for s in args.suites.split(",") if s.strip()]
        selected = []
        for sname in req_names:
            try:
                assert_suite_allowed(sname, retired_suites)
            except SealedSuiteSecurityError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            if sname not in by_name:
                print(
                    f"ERROR: Unknown *_dev suite {sname!r}. Available: {sorted(by_name)}",
                    file=sys.stderr,
                )
                return 1
            if sname not in excluded:
                selected.append(by_name[sname])

    # Double-check every selected descriptor passes firewall.
    for desc in selected:
        assert_suite_allowed(desc.suite_name, retired_suites, loader_function=desc.loader_function)

    if args.list_suites:
        listing = {
            "repo": str(repo),
            "sealed_suites_permitted": 0,
            "retired_sealed_suites_blocked": sorted(retired_suites),
            "sealed_loaders_blocked": blocked_loaders,
            "excluded_dev_suites": sorted(excluded),
            "discovered_dev_suites_count": len(selected),
            "total_estimated_laws": sum(d.estimated_law_count for d in selected),
            "suites": [asdict(d) for d in selected],
        }
        if args.json:
            print(json.dumps(listing, indent=2))
        else:
            print(f"Prior-Dev Backward Regression Suite Discovery — {repo}")
            print("-" * 78)
            print(
                f"SECURITY FIREWALL: 0 sealed suites permitted | "
                f"{len(retired_suites)} retired suites & {len(blocked_loaders)} sealed loaders hard-blocked"
            )
            if excluded:
                print(f"Excluded *_dev suites: {', '.join(sorted(excluded))}")
            print("-" * 78)
            print(f"{'Suite':<16} {'Laws':>5} {'Draws':>6}  {'Loader Function':<44}")
            for d in selected:
                print(f"{d.suite_name:<16} {d.estimated_law_count:>5} {d.estimated_default_draws:>6}  {d.loader_function}")
            print("-" * 78)
            print(
                f"TOTAL: {len(selected)} *_dev suites | "
                f"{sum(d.estimated_law_count for d in selected)} estimated laws | 0 sealed suites"
            )
        return 0

    if args.out_dir is None:
        print("ERROR: --out-dir is required when executing evaluations (or pass --list-suites).", file=sys.stderr)
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        print("ERROR: --models must specify at least one estimator preset.", file=sys.stderr)
        return 1
    candidate_model = args.candidate.strip() if args.candidate else models[-1]
    if candidate_model not in models:
        print(f"ERROR: --candidate {candidate_model!r} must be listed in --models ({models}).", file=sys.stderr)
        return 1
    reference_models = [m for m in models if m != candidate_model]

    out_dir = args.out_dir.resolve()
    jobs_dir = out_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    n_workers = max(1, int(args.workers))
    n_fold_jobs = 1 if n_workers > 1 else 5

    # Enumerate concrete jobs strictly from allowed *_dev suites.
    job_specs: list[dict[str, Any]] = []
    for desc in selected:
        assert_suite_allowed(desc.suite_name, retired_suites, loader_function=desc.loader_function)
        mod = __import__(desc.module_path, fromlist=[desc.loader_function])
        laws = list(getattr(mod, desc.loader_function)())
        for law_idx, law in enumerate(laws):
            law_id = str(getattr(law, "law_id", f"law_{law_idx}"))
            for draw_idx in _resolve_law_draws(law, args.max_draws):
                for model in models:
                    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
                    job_file = jobs_dir / f"{desc.suite_name}__{law_id}__d{draw_idx}__{safe_model}.json"
                    job_specs.append(
                        {
                            "repo": str(repo),
                            "suite_name": desc.suite_name,
                            "module_path": desc.module_path,
                            "loader_function": desc.loader_function,
                            "law_idx": law_idx,
                            "law_id": law_id,
                            "draw_idx": draw_idx,
                            "model": model,
                            "seed": int(args.seed),
                            "n_fold_jobs": n_fold_jobs,
                            "neural_device": args.neural_device,
                            "retired_suites": sorted(retired_suites),
                            "job_file": str(job_file),
                        }
                    )

    print(
        f"Running {len(job_specs)} read-only *_dev jobs across {len(selected)} suites, "
        f"{len(models)} models, workers={n_workers}, n_fold_jobs={n_fold_jobs} (0 sealed suites).",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    if n_workers == 1:
        for idx, job in enumerate(job_specs, 1):
            rec = _run_single_job(job)
            records.append(rec)
            if idx % 10 == 0 or idx == len(job_specs):
                print(f"  completed {idx}/{len(job_specs)} ({rec['suite_name']}/{rec['law_id']} [{rec['status']}])", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            futs = [pool.submit(_run_single_job, job) for job in job_specs]
            for idx, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                records.append(rec)
                if idx % 10 == 0 or idx == len(job_specs):
                    print(f"  completed {idx}/{len(job_specs)} ({rec['suite_name']}/{rec['law_id']} [{rec['status']}])", flush=True)

    suite_names = [d.suite_name for d in selected]
    by_suite: dict[str, dict[str, Any]] = {}
    by_law: dict[str, dict[str, Any]] = {}
    flagged: list[dict[str, Any]] = []

    for sname in suite_names:
        s_recs = [r for r in records if r["suite_name"] == sname]
        by_suite[sname] = {m: _summarize_group([r for r in s_recs if r["model"] == m]) for m in models}
        for ref in reference_models:
            flagged.extend(
                _evaluate_regressions(
                    by_suite[sname][candidate_model],
                    by_suite[sname][ref],
                    scope=f"suite:{sname}",
                    ref_model=ref,
                    threshold=args.regression_threshold,
                )
            )
        law_ids = sorted({r["law_id"] for r in s_recs})
        for lid in law_ids:
            l_recs = [r for r in s_recs if r["law_id"] == lid]
            key = f"{sname}/{lid}"
            by_law[key] = {m: _summarize_group([r for r in l_recs if r["model"] == m]) for m in models}
            for ref in reference_models:
                flagged.extend(
                    _evaluate_regressions(
                        by_law[key][candidate_model],
                        by_law[key][ref],
                        scope=f"law:{key}",
                        ref_model=ref,
                        threshold=args.regression_threshold,
                    )
                )

    summary = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo": str(repo),
        "suites": suite_names,
        "models": models,
        "candidate_model": candidate_model,
        "reference_models": reference_models,
        "regression_threshold": float(args.regression_threshold),
        "security": {
            "sealed_suites_executed": 0,
            "retired_sealed_blocked_count": len(retired_suites),
            "sealed_loaders_blocked_count": len(blocked_loaders),
        },
        "total_jobs": len(records),
        "total_errors": sum(1 for r in records if r.get("status") == "error"),
        "flagged_regressions_count": len(flagged),
        "flagged_regressions": flagged,
        "by_suite": by_suite,
        "by_law": by_law,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_text = _render_markdown_dashboard(summary)
    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")

    print(f"Wrote {out_dir / 'summary.json'} and {out_dir / 'summary.md'} (flags={len(flagged)}, errors={summary['total_errors']})")
    return 1 if summary["total_errors"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
