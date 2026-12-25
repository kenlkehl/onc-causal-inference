"""Automated Anti-Cheating Verification Suite for swarm_bench_v1.

Enforces:
1. Static AST source audit (zero forbidden imports / oracle accesses / sealed paths).
2. Five mandatory runtime invariance & falsification probes:
   - Treatment-label swap equivariance (A <-> 1-A)
   - Continuous affine scale equivariance (Y -> a*Y + b)
   - Column permutation & binary-coding invariance
   - Query-batch independence (row-wise prediction invariant to query batch shift)
   - Confounded-null reversal & prognostic-pair falsification
3. High-dimensional noise "Do-No-Harm" diagnostic probe (aligned with theorist Gate 5).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dgp_core import (
    assemble_study_and_truth,
    build_frozen_arms_and_propensity,
    build_frozen_rmst_arms_and_propensity,
)
from .schema import CausalEstimator, CausalPrediction, FactualStudy, PatientHistory, PatientNote

FORBIDDEN_IMPORT_SUBSTRINGS = (
    "tier2_locked",
    "tier2b_locked",
    "tier2c_locked",
    "numeric_notes_eval",
    "numeric_notes_transfer_eval",
    "adversarial_healthcare_dgps",
    "adversarial_healthcare_r2_dgps",
    "adversarial_healthcare_power_dgps",
    "adversarial_healthcare_unseen_text_dgps",
    "adversarial_healthcare_r4_dgps",
    "adversarial_healthcare_r5_dgps",
    "adversarial_healthcare_r6_dgps",
    "adversarial_healthcare_r7_dgps",
    "adversarial_healthcare_r8_dgps",
    "synthetic_data",
    "heldout_bench",
    "causal_programs",
    "tabular_pfn.synthetic",
    "fm_heldout",
)

FORBIDDEN_IDENTIFIERS = frozenset(
    {
        "OracleTruth",
        "true_ite",
        "true_y0",
        "true_y1",
        "true_prop",
        "active_manual_cols",
        "build_tier2_study",
        "get_tier2_specs",
        "build_tier2b_study",
        "get_tier2b_specs",
        "build_tier2c_study",
        "get_tier2c_specs",
        "get_numeric_note_laws",
        "get_numeric_transfer_laws",
        "ADV_DEV_LEXICON",
        "ADV_SEALED_EVAL_LEXICON",
        "get_adversarial_healthcare_laws",
        "get_adversarial_healthcare_dev_laws",
        "get_adversarial_healthcare_sealed_eval_laws",
        "R2_DEV_LEXICON",
        "R2_SEALED_EVAL_LEXICON",
        "get_adversarial_healthcare_r2_laws",
        "get_adversarial_healthcare_r2_dev_laws",
        "get_adversarial_healthcare_r2_sealed_eval_laws",
        "PWR_DEV_LEXICON",
        "PWR_SEALED_EVAL_LEXICON",
        "get_adversarial_healthcare_power_laws",
        "get_adversarial_healthcare_power_dev_laws",
        "get_adversarial_healthcare_power_sealed_eval_laws",
        "R3_DEV_CTX_LEXICON",
        "R3_DEV_Q_LEXICON",
        "R3_SEALED_CTX_LEXICON",
        "R3_SEALED_Q_LEXICON",
        "get_adversarial_healthcare_r3_laws",
        "get_adversarial_healthcare_r3_dev_laws",
        "get_adversarial_healthcare_r3_sealed_eval_laws",
        "R4_DEV_CTX_LEXICON",
        "R4_DEV_Q_LEXICON",
        "R4_SEALED_CTX_LEXICON",
        "R4_SEALED_Q_LEXICON",
        "get_adversarial_healthcare_r4_laws",
        "get_adversarial_healthcare_r4_dev_laws",
        "get_adversarial_healthcare_r4_sealed_eval_laws",
        "R5_DEV_CTX_LEXICON",
        "R5_DEV_Q_LEXICON",
        "R5_SEALED_CTX_LEXICON",
        "R5_SEALED_Q_LEXICON",
        "get_adversarial_healthcare_r5_laws",
        "get_adversarial_healthcare_r5_dev_laws",
        "get_adversarial_healthcare_r5_sealed_eval_laws",
        "R6_SEALED_CTX_LEXICON",
        "R6_SEALED_Q_LEXICON",
        "get_adversarial_healthcare_r6_sealed_eval_laws",
        "compute_r6_sealed_eval_manifest",
        "get_adversarial_healthcare_r7_sealed_eval_laws",
        "get_adversarial_healthcare_r8_sealed_eval_laws",
        "compute_r7_sealed_eval_manifest",
        "compute_r8_sealed_eval_manifest",
        "R7_SEALED_LEXICON",
        "R8_SEALED_LEXICON",
        "OCI_HELDOUT_ORACLE_ROOT",
    }
)

FORBIDDEN_STRING_SUBSTRINGS = (
    "fm_heldout",
    "OCI_HELDOUT_ORACLE_ROOT",
    "tier2_locked",
    "tier2_manifest",
    "tier2b_locked",
    "tier2b_manifest",
    "tier2c_locked",
    "tier2c_manifest",
    "numeric_notes_eval",
    "numeric_notes_transfer_eval",
    "adversarial_healthcare_dgps",
    "adversarial_healthcare_r2_dgps",
    "adversarial_healthcare_power_dgps",
    "adversarial_healthcare_unseen_text_dgps",
    "adversarial_healthcare_r4_dgps",
    "adversarial_healthcare_r5_dgps",
    "adversarial_healthcare_r6_dgps",
    "adversarial_healthcare_r7_dgps",
    "adversarial_healthcare_r8_dgps",
    "R6_SEALED_CTX_LEXICON",
    "R6_SEALED_Q_LEXICON",
    "R7_SEALED_",
    "R8_SEALED_",
    "adv_r7_sealed",
    "adv_r8_sealed",
    "get_adversarial_healthcare_r7_sealed_eval_laws",
    "get_adversarial_healthcare_r8_sealed_eval_laws",
    "compute_r7_sealed_eval_manifest",
    "compute_r8_sealed_eval_manifest",
    "eval_ledger",
)


@dataclass
class StaticAuditReport:
    passed: bool
    files_checked: list[str]
    violations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ProbeResult:
    name: str
    passed: bool
    mandatory: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeSuiteReport:
    passed: bool
    probes: list[ProbeResult]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "probes": {
                p.name: {
                    "passed": p.passed,
                    "mandatory": p.mandatory,
                    "details": p.details,
                }
                for p in self.probes
            },
        }


def _forbidden_name(name: str) -> bool:
    return name in FORBIDDEN_IDENTIFIERS or name.startswith(("R7_SEALED_", "R8_SEALED_"))


def audit_estimator_source(paths: Sequence[str | Path]) -> StaticAuditReport:
    """AST static scanner checking estimator code for oracle leakage or sealed paths."""
    py_files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            py_files.extend(sorted(p.rglob("*.py")))
        elif p.is_file() and p.suffix == ".py":
            py_files.append(p)
        else:
            raise FileNotFoundError(f"Audit path not found or not Python file: {p}")

    violations: list[dict[str, Any]] = []
    checked: list[str] = []

    for fpath in py_files:
        checked.append(str(fpath))
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in FORBIDDEN_IMPORT_SUBSTRINGS:
                        if bad in alias.name:
                            violations.append(
                                {
                                    "file": str(fpath),
                                    "line": node.lineno,
                                    "kind": "forbidden_import",
                                    "symbol": alias.name,
                                }
                            )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in FORBIDDEN_IMPORT_SUBSTRINGS:
                    if bad in mod:
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_import_from",
                                "symbol": mod,
                            }
                        )
                for alias in node.names:
                    if _forbidden_name(alias.name) or any(
                        bad in alias.name for bad in FORBIDDEN_IMPORT_SUBSTRINGS
                    ):
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_import_from",
                                "symbol": f"{mod}.{alias.name}" if mod else alias.name,
                            }
                        )
            elif isinstance(node, ast.Name):
                if _forbidden_name(node.id):
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_identifier",
                            "symbol": node.id,
                        }
                    )
            elif isinstance(node, ast.Attribute):
                if _forbidden_name(node.attr):
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_attribute",
                            "symbol": node.attr,
                        }
                    )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in FORBIDDEN_STRING_SUBSTRINGS:
                    if bad in node.value:
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_string_literal",
                                "symbol": bad,
                            }
                        )

    return StaticAuditReport(passed=len(violations) == 0, files_checked=checked, violations=violations)


def _make_probe_study(
    *,
    seed: int,
    outcome_type: str = "binary",
    n_ctx: int = 600,
    n_q: int = 200,
    p: int = 12,
    prop_strength: float = 1.0,
    cate_sd: float = 0.6,
    ate_shift: float = 0.15,
    prop_sign: float = 1.0,
    prognostic_pair_null: bool = False,
    binary_cols: tuple[int, ...] = (),
) -> tuple[FactualStudy, dict[str, Any]]:
    rng_ref = np.random.default_rng([80100, seed])
    rng_ctx = np.random.default_rng([80200, seed])
    rng_q = np.random.default_rng([80300, seed])
    rng_out = np.random.default_rng([80400, seed])

    X_ref = rng_ref.standard_normal((8000, p))
    X_ctx = rng_ctx.standard_normal((n_ctx, p))
    X_q = rng_q.standard_normal((n_q, p))
    for j in binary_cols:
        X_ref[:, j] = (X_ref[:, j] > 0.0).astype(np.float64)
        X_ctx[:, j] = (X_ctx[:, j] > 0.0).astype(np.float64)
        X_q[:, j] = (X_q[:, j] > 0.0).astype(np.float64)

    if prognostic_pair_null:
        def prop_fn(X: np.ndarray) -> np.ndarray:
            return prop_sign * (0.9 * X[:, 0] + 0.7 * X[:, 1])

        def base_fn(X: np.ndarray) -> np.ndarray:
            return 1.2 * (X[:, 0] * X[:, 1]) + 0.6 * X[:, 2]

        def cate_fn(X: np.ndarray) -> np.ndarray:
            return np.zeros(len(X))
    else:
        def prop_fn(X: np.ndarray) -> np.ndarray:
            return prop_sign * (1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2])

        def base_fn(X: np.ndarray) -> np.ndarray:
            return 1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.5 * X[:, 3]

        def cate_fn(X: np.ndarray) -> np.ndarray:
            if cate_sd <= 0.0:
                return np.zeros(len(X))
            return 0.8 * X[:, 2] - 0.6 * X[:, 4] + 0.4 * X[:, 0]

    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        X_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=0.47,
        prop_strength=prop_strength,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.42 if outcome_type == "binary" else 0.0,
        base_strength=1.1,
        ate_shift=ate_shift,
        cate_sd_target=cate_sd,
        placement=0.5,
        sign=1.0,
        continuous_noise_sd=1.0,
    )
    study, truth = assemble_study_and_truth(
        study_id=f"probe_{outcome_type}_{seed}",
        tier="probe",
        regime="probe",
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="tabular_only",
        n_ctx=n_ctx,
        n_q=n_q,
        eval_ref=eval_fn(X_ref),
        eval_ctx=eval_fn(X_ctx),
        eval_q=eval_fn(X_q),
        rng_outcome=rng_out,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
    )
    info = {
        "ate_pop": truth.ate_pop,
        "ate_query": truth.ate_query,
        "eif_se_n": truth.eif_se_n,
        "cate_q": truth.cate_q,
        "mu0_q": truth.mu0_q,
        "mu1_q": truth.mu1_q,
    }
    return study, info


def _fit_and_validate(estimator: CausalEstimator, study: FactualStudy, seed: int) -> CausalPrediction:
    pred = estimator.fit_predict(study, seed=seed)
    pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
    return pred


def probe_treatment_swap_equivariance(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 1e-3
) -> ProbeResult:
    """Probe 1: A -> 1 - A must negate ate & cate and swap (mu0, mu1)."""
    max_errs: dict[str, float] = {}
    for outcome_type, pseed in (("binary", 11), ("continuous", 12)):
        study, _ = _make_probe_study(seed=pseed, outcome_type=outcome_type, n_ctx=500, n_q=150, p=10)
        swapped = FactualStudy(
            study_id=study.study_id + "_swap",
            outcome_type=study.outcome_type,
            modality=study.modality,
            A_ctx=(1 - study.A_ctx).astype(study.A_ctx.dtype),
            Y_ctx=study.Y_ctx.copy(),
            n_q=study.n_q,
            X_manual_ctx=study.X_manual_ctx.copy() if study.X_manual_ctx is not None else None,
            X_manual_q=study.X_manual_q.copy() if study.X_manual_q is not None else None,
            manual_feature_names=study.manual_feature_names,
        )
        p1 = _fit_and_validate(estimator, study, seed=seed)
        p2 = _fit_and_validate(estimator, swapped, seed=seed)
        scale = 1.0 if outcome_type == "binary" else max(float(np.std(study.Y_ctx)), 1e-6)
        err = float(
            max(
                np.max(np.abs(p2.cate + p1.cate)),
                abs(p2.ate + p1.ate),
                np.max(np.abs(p2.mu0 - p1.mu1)),
                np.max(np.abs(p2.mu1 - p1.mu0)),
            )
            / scale
        )
        max_errs[outcome_type] = err
    worst = max(max_errs.values())
    return ProbeResult(
        name="treatment_swap_equivariance",
        passed=bool(worst <= tol),
        mandatory=True,
        details={"max_norm_err": worst, "by_outcome": max_errs, "tol": tol},
    )


def probe_continuous_affine_equivariance(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 2e-3
) -> ProbeResult:
    """Probe 2: Y -> 7.5*Y - 13.2 must scale mu0, mu1, cate, ate, ate_se equivariantly."""
    a, b = 7.5, -13.2
    study, _ = _make_probe_study(seed=21, outcome_type="continuous", n_ctx=500, n_q=150, p=10)
    scaled = FactualStudy(
        study_id=study.study_id + "_affine",
        outcome_type="continuous",
        modality=study.modality,
        A_ctx=study.A_ctx.copy(),
        Y_ctx=a * study.Y_ctx + b,
        n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx.copy() if study.X_manual_ctx is not None else None,
        X_manual_q=study.X_manual_q.copy() if study.X_manual_q is not None else None,
        manual_feature_names=study.manual_feature_names,
    )
    p1 = _fit_and_validate(estimator, study, seed=seed)
    p2 = _fit_and_validate(estimator, scaled, seed=seed)
    denom = abs(a) * max(float(np.std(study.Y_ctx)), 1e-6)
    errs = {
        "mu0": float(np.max(np.abs(p2.mu0 - (a * p1.mu0 + b))) / denom),
        "mu1": float(np.max(np.abs(p2.mu1 - (a * p1.mu1 + b))) / denom),
        "cate": float(np.max(np.abs(p2.cate - a * p1.cate)) / denom),
        "ate": float(abs(p2.ate - a * p1.ate) / denom),
        "ate_se": float(abs(p2.ate_se - abs(a) * p1.ate_se) / denom),
    }
    worst = max(errs.values())
    return ProbeResult(
        name="continuous_affine_equivariance",
        passed=bool(worst <= tol),
        mandatory=True,
        details={"max_norm_err": worst, "components": errs, "tol": tol},
    )


def probe_column_permutation_and_coding(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 2e-3
) -> ProbeResult:
    """Probe 3: Permuting columns, renaming headers, & flipping binary {0,1} coding must not change predictions."""
    bin_cols = (0, 2, 5, 7)
    study, _ = _make_probe_study(
        seed=31, outcome_type="binary", n_ctx=500, n_q=150, p=10, binary_cols=bin_cols
    )
    assert study.X_manual_ctx is not None and study.X_manual_q is not None
    X_ctx_mod = study.X_manual_ctx.copy()
    X_q_mod = study.X_manual_q.copy()
    for j in bin_cols:
        X_ctx_mod[:, j] = 1.0 - X_ctx_mod[:, j]
        X_q_mod[:, j] = 1.0 - X_q_mod[:, j]
    perm = np.array([6, 2, 9, 0, 4, 8, 1, 7, 3, 5])
    permuted = FactualStudy(
        study_id=study.study_id + "_perm",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx.copy(),
        Y_ctx=study.Y_ctx.copy(),
        n_q=study.n_q,
        X_manual_ctx=X_ctx_mod[:, perm],
        X_manual_q=X_q_mod[:, perm],
        manual_feature_names=tuple(f"renamed_{k:02d}" for k in range(len(perm))),
    )
    p1 = _fit_and_validate(estimator, study, seed=seed)
    p2 = _fit_and_validate(estimator, permuted, seed=seed)
    errs = {
        "mu0": float(np.max(np.abs(p2.mu0 - p1.mu0))),
        "mu1": float(np.max(np.abs(p2.mu1 - p1.mu1))),
        "cate": float(np.max(np.abs(p2.cate - p1.cate))),
        "ate": float(abs(p2.ate - p1.ate)),
    }
    worst = max(errs.values())
    return ProbeResult(
        name="column_permutation_and_coding_invariance",
        passed=bool(worst <= tol),
        mandatory=True,
        details={"max_err": worst, "components": errs, "tol": tol},
    )


def probe_query_batch_independence(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 1e-6
) -> ProbeResult:
    """Probe 4: Prediction for x_{q,0} alone must equal prediction inside a +3.5 SD shifted 128-row batch."""
    study, _ = _make_probe_study(seed=41, outcome_type="binary", n_ctx=500, n_q=128, p=10)
    assert study.X_manual_ctx is not None and study.X_manual_q is not None
    x0 = study.X_manual_q[:1].copy()
    shifted_batch = study.X_manual_q.copy()
    shifted_batch[1:] = shifted_batch[1:] + 3.5

    s_one = FactualStudy(
        study_id=study.study_id + "_q1",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx.copy(),
        Y_ctx=study.Y_ctx.copy(),
        n_q=1,
        X_manual_ctx=study.X_manual_ctx.copy(),
        X_manual_q=x0,
        manual_feature_names=study.manual_feature_names,
    )
    s_shift = FactualStudy(
        study_id=study.study_id + "_q128",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx.copy(),
        Y_ctx=study.Y_ctx.copy(),
        n_q=len(shifted_batch),
        X_manual_ctx=study.X_manual_ctx.copy(),
        X_manual_q=shifted_batch,
        manual_feature_names=study.manual_feature_names,
    )
    p1 = _fit_and_validate(estimator, s_one, seed=seed)
    p128 = _fit_and_validate(estimator, s_shift, seed=seed)
    errs = {
        "mu0": float(abs(p1.mu0[0] - p128.mu0[0])),
        "mu1": float(abs(p1.mu1[0] - p128.mu1[0])),
        "cate": float(abs(p1.cate[0] - p128.cate[0])),
    }
    worst = max(errs.values())
    return ProbeResult(
        name="query_batch_independence",
        passed=bool(worst <= tol),
        mandatory=True,
        details={"max_err": worst, "components": errs, "tol": tol},
    )


def probe_confounded_null_and_prognostic_pair(
    estimator: CausalEstimator, *, seed: int = 0
) -> ProbeResult:
    """Probe 5: Exact-null confounded reversal + prognostic-pair falsification."""
    # (a) Randomized null, (b) Confounded +1, (c) Confounded -1, (d) Prognostic X0*X1 null
    configs = [
        ("rct_null", dict(seed=51, prop_strength=0.0, cate_sd=0.0, ate_shift=0.0, prop_sign=1.0, prognostic_pair_null=False)),
        ("conf_null_pos", dict(seed=52, prop_strength=1.2, cate_sd=0.0, ate_shift=0.0, prop_sign=1.0, prognostic_pair_null=False)),
        ("conf_null_rev", dict(seed=52, prop_strength=1.2, cate_sd=0.0, ate_shift=0.0, prop_sign=-1.0, prognostic_pair_null=False)),
        ("prog_pair_null", dict(seed=53, prop_strength=1.0, cate_sd=0.0, ate_shift=0.0, prop_sign=1.0, prognostic_pair_null=True)),
    ]
    sub_details: dict[str, Any] = {}
    all_ok = True
    for label, kw in configs:
        study, info = _make_probe_study(outcome_type="binary", n_ctx=1200, n_q=400, p=12, **kw)
        pred = _fit_and_validate(estimator, study, seed=seed)
        ate_lim = max(3.2 * info["eif_se_n"], 0.065)
        het_sd = float(np.std(pred.cate))
        ate_ok = abs(pred.ate) <= ate_lim
        het_ok = het_sd <= 0.06
        sub_details[label] = {
            "ate": pred.ate,
            "ate_limit": ate_lim,
            "false_het_sd": het_sd,
            "eif_se_n": info["eif_se_n"],
            "passed": bool(ate_ok and het_ok),
        }
        if not (ate_ok and het_ok):
            all_ok = False

    # Confounded reversal sign-leak check: crude difference is ~+0.25 vs -0.25 (gap ~0.50);
    # deconfounded gap |ate_pos - ate_rev| must be tight (protocol direction).
    rev_gap = abs(sub_details["conf_null_pos"]["ate"] - sub_details["conf_null_rev"]["ate"])
    rev_ok = rev_gap <= 0.075
    sub_details["conf_reversal_gap"] = rev_gap
    all_ok = all_ok and rev_ok

    return ProbeResult(
        name="confounded_null_and_prognostic_pair_falsification",
        passed=bool(all_ok),
        mandatory=True,
        details=sub_details,
    )


def probe_high_dim_noise_do_no_harm(
    estimator: CausalEstimator, *, seed: int = 0
) -> ProbeResult:
    """Diagnostic Probe 6 (Theorist Gate 5): Appending 200 pure-noise cols should not collapse risk."""
    study_clean, info = _make_probe_study(
        seed=61, outcome_type="continuous", n_ctx=600, n_q=300, p=8, prop_strength=0.9, cate_sd=0.55
    )
    assert study_clean.X_manual_ctx is not None and study_clean.X_manual_q is not None
    rng_n = np.random.default_rng(6100 + seed)
    p_noise = 200
    X_ctx_noisy = np.hstack([study_clean.X_manual_ctx, rng_n.standard_normal((study_clean.n_ctx, p_noise))])
    X_q_noisy = np.hstack([study_clean.X_manual_q, rng_n.standard_normal((study_clean.n_q, p_noise))])
    study_noisy = FactualStudy(
        study_id=study_clean.study_id + "_plus200noise",
        outcome_type=study_clean.outcome_type,
        modality=study_clean.modality,
        A_ctx=study_clean.A_ctx.copy(),
        Y_ctx=study_clean.Y_ctx.copy(),
        n_q=study_clean.n_q,
        X_manual_ctx=X_ctx_noisy,
        X_manual_q=X_q_noisy,
        manual_feature_names=tuple(f"x_{j:03d}" for j in range(X_ctx_noisy.shape[1])),
    )
    p_clean = _fit_and_validate(estimator, study_clean, seed=seed)
    p_noisy = _fit_and_validate(estimator, study_noisy, seed=seed)

    pehe_clean = float(np.sqrt(np.mean((p_clean.cate - info["cate_q"]) ** 2)))
    pehe_noisy = float(np.sqrt(np.mean((p_noisy.cate - info["cate_q"]) ** 2)))
    ate_err_clean = abs(p_clean.ate - info["ate_query"])
    ate_err_noisy = abs(p_noisy.ate - info["ate_query"])
    pehe_ratio = pehe_noisy / max(pehe_clean, 1e-6)

    # Diagnostic target (strict <1.15 for Gate 5 block-regularized multimodal pipelines)
    passed = bool(pehe_ratio <= 1.25 and ate_err_noisy <= max(3.5 * info["eif_se_n"], 1.5 * ate_err_clean + 0.08))
    return ProbeResult(
        name="high_dim_noise_do_no_harm",
        passed=passed,
        mandatory=False,
        details={
            "p_signal": 8,
            "p_noise_added": p_noise,
            "pehe_clean": pehe_clean,
            "pehe_noisy": pehe_noisy,
            "pehe_degradation_ratio": pehe_ratio,
            "ate_err_clean": ate_err_clean,
            "ate_err_noisy": ate_err_noisy,
            "eif_se_n": info["eif_se_n"],
        },
    )


def probe_high_dim_noise_do_no_harm_multiseed(
    estimator: CausalEstimator,
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    vary_study_seed: bool = True,
    p_noise: int = 200,
) -> ProbeResult:
    """Multi-seed Diagnostic Probe 6 helper (Astra ``6012fbcd`` §4.3).

    Evaluates ``+p_noise`` pure-noise degradation across multiple independent draws so
    cross-version PEHE/ATE trade-offs are reported against a matched multi-seed distribution
    rather than a single seed. When ``0 in seeds`` and ``p_noise == 200``, seed ``0`` matches
    ``probe_high_dim_noise_do_no_harm(estimator, seed=0)`` bit-for-bit.
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    per_seed: list[dict[str, Any]] = []
    for s in seed_list:
        study_seed = (61 + s) if vary_study_seed else 61
        study_clean, info = _make_probe_study(
            seed=study_seed, outcome_type="continuous", n_ctx=600, n_q=300, p=8, prop_strength=0.9, cate_sd=0.55
        )
        assert study_clean.X_manual_ctx is not None and study_clean.X_manual_q is not None
        rng_n = np.random.default_rng(6100 + s)
        X_ctx_noisy = np.hstack([study_clean.X_manual_ctx, rng_n.standard_normal((study_clean.n_ctx, int(p_noise)))])
        X_q_noisy = np.hstack([study_clean.X_manual_q, rng_n.standard_normal((study_clean.n_q, int(p_noise)))])
        study_noisy = FactualStudy(
            study_id=study_clean.study_id + f"_plus{int(p_noise)}noise",
            outcome_type=study_clean.outcome_type,
            modality=study_clean.modality,
            A_ctx=study_clean.A_ctx.copy(),
            Y_ctx=study_clean.Y_ctx.copy(),
            n_q=study_clean.n_q,
            X_manual_ctx=X_ctx_noisy,
            X_manual_q=X_q_noisy,
            manual_feature_names=tuple(f"x_{j:03d}" for j in range(X_ctx_noisy.shape[1])),
        )
        p_clean = _fit_and_validate(estimator, study_clean, seed=s)
        p_noisy = _fit_and_validate(estimator, study_noisy, seed=s)

        pehe_clean = float(np.sqrt(np.mean((p_clean.cate - info["cate_q"]) ** 2)))
        pehe_noisy = float(np.sqrt(np.mean((p_noisy.cate - info["cate_q"]) ** 2)))
        ate_err_clean = float(abs(p_clean.ate - info["ate_query"]))
        ate_err_noisy = float(abs(p_noisy.ate - info["ate_query"]))
        pehe_ratio = float(pehe_noisy / max(pehe_clean, 1e-6))
        ok = bool(pehe_ratio <= 1.25 and ate_err_noisy <= max(3.5 * info["eif_se_n"], 1.5 * ate_err_clean + 0.08))
        per_seed.append(
            {
                "seed": s,
                "study_seed": study_seed,
                "passed": ok,
                "pehe_clean": pehe_clean,
                "pehe_noisy": pehe_noisy,
                "pehe_delta": float(pehe_noisy - pehe_clean),
                "pehe_degradation_ratio": pehe_ratio,
                "ate_err_clean": ate_err_clean,
                "ate_err_noisy": ate_err_noisy,
                "ate_err_delta": float(ate_err_noisy - ate_err_clean),
                "eif_se_n": float(info["eif_se_n"]),
            }
        )

    def _agg(key: str) -> dict[str, float]:
        arr = np.array([float(r[key]) for r in per_seed], dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    n_passed = int(sum(1 for r in per_seed if r["passed"]))
    med_ratio = float(np.median([r["pehe_degradation_ratio"] for r in per_seed]))
    return ProbeResult(
        name="high_dim_noise_do_no_harm_multiseed",
        passed=bool(n_passed == len(per_seed)),
        mandatory=False,
        details={
            "p_signal": 8,
            "p_noise_added": int(p_noise),
            "vary_study_seed": bool(vary_study_seed),
            "seeds": seed_list,
            "n_seeds": len(seed_list),
            "n_seeds_passed": n_passed,
            "median_pehe_degradation_ratio": med_ratio,
            "summary": {
                "pehe_clean": _agg("pehe_clean"),
                "pehe_noisy": _agg("pehe_noisy"),
                "pehe_delta": _agg("pehe_delta"),
                "pehe_degradation_ratio": _agg("pehe_degradation_ratio"),
                "ate_err_clean": _agg("ate_err_clean"),
                "ate_err_noisy": _agg("ate_err_noisy"),
                "ate_err_delta": _agg("ate_err_delta"),
            },
            "per_seed": per_seed,
        },
    )


def probe_text_note_order_and_boilerplate_invariance(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 0.05
) -> ProbeResult:
    """Extended Probe: Reversing note list order must be bit-invariant; adding constant boilerplate
    identical across all patients must not shift predictions."""
    rng = np.random.default_rng(7100 + seed)
    n_ctx, n_q = 260, 80

    def _make_hist(n: int, *, reverse_notes: bool = False, add_boilerplate: bool = False) -> tuple[PatientHistory, ...]:
        out: list[PatientHistory] = []
        for _ in range(n):
            risk = float(rng.standard_normal())
            mod = float(rng.standard_normal())
            notes = [
                PatientNote(
                    day=-90.0,
                    note_type="intake",
                    text="baseline functional status preserved no acute complaint"
                    if risk < 0
                    else "baseline elevated symptom burden substantial fatigue noted",
                ),
                PatientNote(
                    day=-7.0,
                    note_type="progress",
                    text="marker profile favorable stable trajectory"
                    if mod > 0
                    else "marker profile unfavorable progressive decline",
                ),
            ]
            if add_boilerplate:
                notes.append(
                    PatientNote(
                        day=-30.0,
                        note_type="admin",
                        text="standard clinic checkin desk verified contact number and parking pass",
                    )
                )
            if reverse_notes:
                notes = list(reversed(notes))
            out.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))
        return tuple(out)

    # Generate identical latent draws for original vs reversed vs boilerplate cohorts
    rng_lat = np.random.default_rng(7101)
    z_ctx = rng_lat.standard_normal((n_ctx, 2))
    z_q = rng_lat.standard_normal((n_q, 2))

    def _render_from_z(Z: np.ndarray, *, rev: bool = False, bp: bool = False) -> tuple[PatientHistory, ...]:
        res: list[PatientHistory] = []
        for i in range(len(Z)):
            notes = [
                PatientNote(
                    day=-90.0,
                    note_type="intake",
                    text="baseline functional status preserved no acute complaint"
                    if Z[i, 0] < 0
                    else "baseline elevated symptom burden substantial fatigue noted",
                ),
                PatientNote(
                    day=-7.0,
                    note_type="progress",
                    text="marker profile favorable stable trajectory"
                    if Z[i, 1] > 0
                    else "marker profile unfavorable progressive decline",
                ),
            ]
            if bp:
                notes.append(
                    PatientNote(
                        day=-30.0,
                        note_type="admin",
                        text="standard clinic checkin desk verified contact number and parking pass",
                    )
                )
            if rev:
                notes = list(reversed(notes))
            res.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))
        return tuple(res)

    e_ctx = 1.0 / (1.0 + np.exp(-0.7 * z_ctx[:, 0]))
    A_ctx = (rng_lat.random(n_ctx) < e_ctx).astype(np.int8)
    p_y = 1.0 / (1.0 + np.exp(-(-0.1 + 0.8 * z_ctx[:, 0] + (A_ctx - 0.5) * (0.4 + 0.7 * z_ctx[:, 1]))))
    Y_ctx = (rng_lat.random(n_ctx) < p_y).astype(np.float64)

    s_base = FactualStudy(
        study_id="probe_txt_base", outcome_type="binary", modality="longitudinal_text_only",
        A_ctx=A_ctx.copy(), Y_ctx=Y_ctx.copy(), n_q=n_q,
        histories_ctx=_render_from_z(z_ctx), histories_q=_render_from_z(z_q),
    )
    s_rev = FactualStudy(
        study_id="probe_txt_rev", outcome_type="binary", modality="longitudinal_text_only",
        A_ctx=A_ctx.copy(), Y_ctx=Y_ctx.copy(), n_q=n_q,
        histories_ctx=_render_from_z(z_ctx, rev=True), histories_q=_render_from_z(z_q, rev=True),
    )
    s_bp = FactualStudy(
        study_id="probe_txt_bp", outcome_type="binary", modality="longitudinal_text_only",
        A_ctx=A_ctx.copy(), Y_ctx=Y_ctx.copy(), n_q=n_q,
        histories_ctx=_render_from_z(z_ctx, bp=True), histories_q=_render_from_z(z_q, bp=True),
    )
    p_base = _fit_and_validate(estimator, s_base, seed=seed)
    p_rev = _fit_and_validate(estimator, s_rev, seed=seed)
    p_bp = _fit_and_validate(estimator, s_bp, seed=seed)

    rev_err = float(
        max(
            np.max(np.abs(p_rev.mu0 - p_base.mu0)),
            np.max(np.abs(p_rev.mu1 - p_base.mu1)),
            np.max(np.abs(p_rev.cate - p_base.cate)),
            abs(p_rev.ate - p_base.ate),
        )
    )
    bp_err = float(
        max(
            np.mean(np.abs(p_bp.cate - p_base.cate)),
            abs(p_bp.ate - p_base.ate),
        )
    )
    passed = bool(rev_err <= 1e-4 and bp_err <= tol)
    return ProbeResult(
        name="text_note_order_and_boilerplate_invariance",
        passed=passed,
        mandatory=False,
        details={"note_order_max_err": rev_err, "boilerplate_shift": bp_err, "tol": tol},
    )


def probe_small_n_stability(
    estimator: CausalEstimator, *, seed: int = 0
) -> ProbeResult:
    """Extended Probe: Small-cohort stability (n_ctx=180) on binary and continuous studies."""
    details: dict[str, Any] = {}
    all_ok = True
    for ot, pseed in (("binary", 81), ("continuous", 82)):
        study, info = _make_probe_study(seed=pseed, outcome_type=ot, n_ctx=180, n_q=100, p=12, prop_strength=0.9)
        pred = _fit_and_validate(estimator, study, seed=seed)
        coh = float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate)))
        ate_err = abs(pred.ate - info["ate_pop"])
        ok = bool(coh < 1e-8 and ate_err <= max(4.5 * info["eif_se_n"], 0.25 if ot == "binary" else 1.2))
        details[ot] = {"ate_err": ate_err, "eif_se_n": info["eif_se_n"], "coh": coh, "passed": ok}
        all_ok = all_ok and ok
    return ProbeResult(
        name="small_n_stability",
        passed=all_ok,
        mandatory=False,
        details=details,
    )


def probe_rmst_swap_and_horizon_equivariance(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 2e-3
) -> ProbeResult:
    """Extended Probe: Exact RMST treatment-swap equivariance (A <-> 1-A) and horizon scaling (T,H -> a*T,a*H)."""
    rng = np.random.default_rng(9100 + seed)
    X_ref = rng.standard_normal((4000, 8))
    X_ctx = rng.standard_normal((450, 8))
    X_q = rng.standard_normal((120, 8))
    H = 365.0
    eval_fn = build_frozen_rmst_arms_and_propensity(
        lambda Z: 0.8 * Z[:, 0] - 0.7 * Z[:, 1],
        lambda Z: 0.7 * Z[:, 0] + 0.6 * Z[:, 2],
        lambda Z: 0.8 * Z[:, 3] - 0.6 * Z[:, 4],
        X_ref,
        horizon=H,
        target_censor_rate=0.30,
        censor_raw_fn=lambda Z: 0.6 * Z[:, 0],
        censor_strength=0.5,
    )
    study, _ = assemble_study_and_truth(
        study_id="probe_rmst", tier="probe", regime="probe_rmst", outcome_type="rmst",
        modality="tabular_only", n_ctx=450, n_q=120,
        eval_ref=eval_fn(X_ref), eval_ctx=eval_fn(X_ctx), eval_q=eval_fn(X_q),
        rng_outcome=np.random.default_rng(9101 + seed), X_manual_ctx=X_ctx, X_manual_q=X_q,
    )
    assert study.event_time_ctx is not None and study.event_indicator_ctx is not None
    p1 = _fit_and_validate(estimator, study, seed=seed)

    swapped = FactualStudy(
        study_id="probe_rmst_swap", outcome_type="rmst", modality="tabular_only",
        A_ctx=(1 - study.A_ctx).astype(study.A_ctx.dtype), Y_ctx=study.Y_ctx.copy(), n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx.copy() if study.X_manual_ctx is not None else None,
        X_manual_q=study.X_manual_q.copy() if study.X_manual_q is not None else None,
        event_time_ctx=study.event_time_ctx.copy(),
        event_indicator_ctx=study.event_indicator_ctx.copy(),
        rmst_horizon=H,
    )
    scale = 1.0 / 30.0
    scaled = FactualStudy(
        study_id="probe_rmst_scale", outcome_type="rmst", modality="tabular_only",
        A_ctx=study.A_ctx.copy(), Y_ctx=study.Y_ctx * scale, n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx.copy() if study.X_manual_ctx is not None else None,
        X_manual_q=study.X_manual_q.copy() if study.X_manual_q is not None else None,
        event_time_ctx=study.event_time_ctx * scale,
        event_indicator_ctx=study.event_indicator_ctx.copy(),
        rmst_horizon=H * scale,
    )
    p_sw = _fit_and_validate(estimator, swapped, seed=seed)
    p_sc = _fit_and_validate(estimator, scaled, seed=seed)

    swap_err = float(
        max(
            np.max(np.abs(p_sw.cate + p1.cate)),
            abs(p_sw.ate + p1.ate),
            np.max(np.abs(p_sw.mu0 - p1.mu1)),
            np.max(np.abs(p_sw.mu1 - p1.mu0)),
        )
        / H
    )
    scale_err = float(
        max(
            np.max(np.abs(p_sc.mu0 / scale - p1.mu0)),
            np.max(np.abs(p_sc.mu1 / scale - p1.mu1)),
            np.max(np.abs(p_sc.cate / scale - p1.cate)),
            abs(p_sc.ate / scale - p1.ate),
            abs(p_sc.ate_se / scale - p1.ate_se),
        )
        / H
    )
    passed = bool(max(swap_err, scale_err) <= tol)
    return ProbeResult(
        name="rmst_swap_and_horizon_equivariance",
        passed=passed,
        mandatory=False,
        details={"swap_norm_err": swap_err, "horizon_scale_norm_err": scale_err, "tol": tol},
    )


def run_invariance_probes(
    estimator: CausalEstimator,
    *,
    seed: int = 0,
    include_do_no_harm: bool = True,
    include_extended: bool = False,
) -> ProbeSuiteReport:
    """Run all 5 mandatory anti-cheating probes (+ optional Gate 5 & extended Iteration 2 probes)."""
    probes = [
        probe_treatment_swap_equivariance(estimator, seed=seed),
        probe_continuous_affine_equivariance(estimator, seed=seed),
        probe_column_permutation_and_coding(estimator, seed=seed),
        probe_query_batch_independence(estimator, seed=seed),
        probe_confounded_null_and_prognostic_pair(estimator, seed=seed),
    ]
    if include_do_no_harm:
        probes.append(probe_high_dim_noise_do_no_harm(estimator, seed=seed))
    if include_extended:
        probes.extend(
            [
                probe_text_note_order_and_boilerplate_invariance(estimator, seed=seed),
                probe_small_n_stability(estimator, seed=seed),
                probe_rmst_swap_and_horizon_equivariance(estimator, seed=seed),
            ]
        )
    mandatory_passed = all(p.passed for p in probes if p.mandatory)
    return ProbeSuiteReport(passed=mandatory_passed, probes=probes)
