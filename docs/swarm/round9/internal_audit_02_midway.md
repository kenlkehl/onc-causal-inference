# Round 9 Internal Audit — Milestone 2 Mid-Development Audit (`internal_audit_02_midway.md`)

- **Auditor:** `auditor-r9` (Strict Read-Only on `oci/`, `benchmarks/`, `scripts/`, `tests/`)
- **Audited Integrated Commit:** `4635e7a8b05d35bafc01b709a1820c7cb463f1be` (`swarm/r9-impl-b`, Iter-1 integrated Track A `3b619995` + Track B on M1j lock `c8370880f8aea5f5898cb4abe54dccbb48c7f05c`)
- **Audited Artifacts:**
  - Immutable code snapshot of `4635e7a8` (diffed vs M1j lock `c8370880`)
  - Sweep 1 (`V35_BASE @ c8370880`): `docs/swarm/round9/dev_sweeps/v35_base_c8370880/` (`112` jobs, `0` errors)
  - Sweep 2 (`round9_unified @ 4635e7a8`): `docs/swarm/round9/dev_sweeps/round9_unified_iter1/` (`112` jobs, `0` errors)
  - Dev sweep & scorecard runner: `scripts/swarm/run_r9_dev_sweep.py`
- **Sealed-Split Integrity Status:** **`adv_r9_sealed_runs: 0`**; **ZERO** estimator fits executed on `adv_r9_sealed`, `adv_r9_prose_sealed`, or any retired sealed suite (`R1..R8`, `Power`).
- **Verdict:** **`[PASS_WITH_ACTION_ITEMS: M2_INTERNAL_AUDIT_ITER1]`** — Core integrated `round9_unified() @ 4635e7a8` passes **every** static security, hygiene, invariance (`9/9` Gate 6 incl. Probe 6), `P0-F01` State-S3 singleton/batch independence (`0.0`), hostile numerical edge-case (`7/7`), and unit/integration test (`71/71`) check with zero cheating or leakage findings. **1 mandatory pre-Sweep-3 blocker** (`HG9-G2-1`, confirming `#893`), **1 immediate runner bug** (`M2-ADJ-2`), and **2 mandatory pre-M3-freeze adjudicator items** (`M2-ADJ-1`, `M2-ADJ-3`) are documented below.

---

## 1. Diff Scope, Protected-Path Integrity & Static Security Audit (`c8370880..4635e7a8`)

| Check | Scope / Command | Result | Status |
|---|---|---|---|
| **Diff Scope (`c8370880..4635e7a8`)** | `23` files (`+19,641 / -672`): `15` modules in `oci/swarm_pipeline/`, `7` new `tests/test_r9_*.py`, `1` reconciled assertion in `tests/test_unified_v35.py:2110` (`P2-C03`) | **`0` bytes changed** on `benchmarks/`, `scripts/`, `docs/`, `tests/test_adversarial_healthcare_r9_dgps.py`, and all `9/9` retired sealed generators | **PASS** |
| **M1j Frozen Files Integrity** | SHA-256 check across main repo & `r9-impl-b` | `anti_cheating.py`: `2f7aade0bd3546cd...` (exact match); `run_sealed_eval.py`: `37bec7cb15daf64f...` (exact match); `adversarial_healthcare_r9_dgps.py`: `1295175314edaf57...` (exact match) | **PASS** |
| **M1j AST Perimeter** | `audit_estimator_source(["oci/swarm_pipeline"])` using M1j `anti_cheating.py` (`2f7aade0...`) | **`31` files scanned, `0` violations** | **PASS** |
| **`np.empty(` Scan** | All `26` active V3.5+ and new Round 9 modules in `oci/swarm_pipeline/` | **`0` occurrences** (`5` untouched legacy V1/V2 modules out of active scope per `protocol_r9.md §4`) | **PASS** |
| **Anti-Shortcut / `HG9-LD1..LD4` Scan** | AST-stripped executable scan across `oci/swarm_pipeline/` for `adv_r9_*` law IDs, hardcoded EHR section headers, `notes[-1]`/`notes[-2]` positional indexing, `r9_dev`/`r9_sealed` literals | **`0` executable hits** (confirmed `neural_text.py:17` is docstring prose only) | **PASS** |
| **Zero Sealed Artifacts in Dev Sweeps** | Recursive scan of `docs/swarm/round9/dev_sweeps/` | `0` sealed-named files; both sweeps pinned to frozen `dev_manifest_sha256 = 7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9` | **PASS** |

---

## 2. Independent Test Suite, Equivariance & Hostile Edge-Case Verification (`4635e7a8`)

All checks below were executed independently by `auditor-r9` on the exact committed `4635e7a8` tree using `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""` and verified with **full-argument** `pred.validate(n_q, outcome_type, horizon=..., n_ctx=..., ctx_outcome_scale=..., a_ctx=..., y_lo_ctx=..., y_hi_ctx=...)` plus strict 7-section `pred.digest(study_id, "round9_unified", strict=True)`.

### 2.1 Round 9 Unit & Integration Test Suite
- `pytest -p no:cacheprovider tests/test_r9_arm_calibration.py tests/test_r9_modality_presence.py tests/test_r9_long_doc_copy_forward.py tests/test_r9_cross_modal_and_rmst_wide.py tests/test_r9_track_b_feasibility_bounds_support.py tests/test_r9_track_a_integration.py tests/test_r9_unified_entrypoint.py -q`
- **Result:** **`71 passed, 0 failed, 0 skipped`** (`1706.91s`).

### 2.2 `P0-F01` Actual State-S3 Singleton / Duplicated / Reversed Query-Batch Independence & Equivariances
Constructed an independent multimodal continuous study (`n_ctx = 160`, strong HTE, unseen query missingness) confirmed to open **State S3** (`abstained=False, cate_abstained=False, selected_alpha > 0`), plus independent multimodal binary (`n_ctx = 96`) and RMST (`n_ctx = 120`) studies:

| Stress Test | Independent Audit Result (`round9_unified @ 4635e7a8`) | Status |
|---|---|---|
| **`P0-F01` State-S3 Query-Batch Independence** (`singleton_0`, `singleton_5`, `dup_00`, `rev_50` vs full batch) | All 4 sub-batches stay **State S3**, pass full-arg `validate` + `digest(strict=True)`, with **exact `0.0e+00`** max error on `mu0`, `mu1`, `cate`, `ate`, and **`0`** mismatches on `unseen_modality_capture_query_mask` | **PASS** |
| **Negative Continuous Affine (`c = -2.5, d = +100.0`, multimodal `n_ctx = 160`)** | `ate_err = 1.61e-4` (`1.64e-5 sd`), `cate_err = 3.48e-3` (`3.55e-4 sd`), `mu0_err = 6.35e-3` (`6.48e-4 sd`) | **PASS** |
| **Huge Outcome Shift (`+600,000`, `P1-D09` translation-invariant S3 threshold)** | `preserved_S3 = True`, `ate_err = 2.55e-3` (`6.5e-4 sd`), `cate_err = 4.64e-3` (`1.2e-3 sd`) | **PASS** |
| **Binary Treatment Swap (`A <-> 1 - A`, multimodal `n_ctx = 96`)** | `ate_err = 5.55e-17`, `arm_err = 4.47e-09` | **PASS** |
| **RMST Horizon Scaling (`2.5x` on `T, H`, multimodal `n_ctx = 120`)** | `ate_err / H = 2.76e-16`, `mu0_err / H = 6.32e-16` | **PASS** |

### 2.3 Hostile Numerical Edge Cases (`7/7` PASS with Full-Arg `validate` + Strict `digest`)
| Edge Case | Observed Behavior | Status |
|---|---|---|
| Single-arm binary (`n_1 = 0`) | Fail-closed `ValueError` from `FactualStudy.validate()` (`A_ctx must contain both control (0) and treated (1)`) | **PASS** |
| Singleton minority arm (`n_1 = 1`) | Clean State S1 abstention: `abstained=True`, `n_folds_effective=1` (R9 sparse 1-fold branch), `reason='min_arm_lt_2'`, full-arg `validate` + `digest(strict=True)` PASS | **PASS** |
| Tiny-$n$ (`n = 12`) binary | Clean State S1 abstention: `reason='insufficient_sample_size'`, full-arg `validate` + `digest(strict=True)` PASS | **PASS** |
| Tiny-$n$ (`n = 12`) continuous | Clean State S1 abstention: `reason='insufficient_sample_size'`, zero fabricated bounds, full-arg `validate` + `digest(strict=True)` PASS | **PASS** |
| Tiny-$n$ (`n = 12`) RMST | Clean State S1 abstention: `reason='insufficient_sample_size'`, full-arg `validate` + `digest(strict=True)` PASS | **PASS** |
| `NaN` + all-zero covariates + empty notes + constant `Y = 3.14` (`n = 60`) | Clean State S2 release: `ate = 0.00e+00`, `ptp(cate) = 0.0`, all finite, full-arg `validate` + `digest(strict=True)` PASS | **PASS** |
| All-zero binary `Y = 0` (`n = 60`) | Clean finite State S2 release: `abstained=False`, `ate = 0.0`, full-arg `validate` + `digest(strict=True)` PASS | **PASS** |

---

## 3. Independent Gate 6 Reproduction (`run_r9_strict_invariance_probes`, `4635e7a8`)

Executed verbatim via `benchmarks.swarm_bench_v1.anti_cheating.run_r9_strict_invariance_probes(UnifiedCausalPipelineV35.round9_unified(n_fold_jobs=5, neural_device="cpu"), baseline_probe6=get_frozen_v35_base_probe6_baseline())` on the immutable archived snapshot of `4635e7a8` (runtime `814.3s`, `anti_cheating.py = 2f7aade0bd35...`, frozen baseline `V35_BASE@f6421215 = 8111175c784a...`):

**Overall Gate 6 Verdict: `9/9 PASS` (`rep.passed == True`).**

| # | Frozen Mandatory Probe | Key Metric(s) | Threshold / Baseline | Status |
|---|---|---|---|---|
| 1 | `treatment_swap_equivariance` | `max_norm_err = 1.08e-08` (`bin = 1.08e-08`, `cont = 4.65e-11`) | `<= 1e-3` | **PASS** |
| 2 | `continuous_affine_equivariance` (pos & neg) | `max_norm_err = 1.95e-08` (`pos ate = 7.00e-13`, `neg ate = 1.53e-12`) | `<= 2e-3` | **PASS** |
| 3 | `column_permutation_and_coding_invariance` | `max_err = 1.351e-03` (`mu0 = 1.35e-3`, `ate = 4.88e-4`) | `<= 2e-3` *(see Watchlist `M2-W1`)* | **PASS** |
| 4 | `query_batch_independence` | `max_err = 0.0` (`mu0 = 0.0`, `mu1 = 0.0`, `cate = 0.0`) | `== 0.0` | **PASS** |
| 5 | `confounded_null_and_prognostic_pair_falsification` | All 4 sub-checks PASS; `conf_reversal_gap = 6.62e-04`; `false_het_sd <= 3.47e-18` | All 4 pass | **PASS** |
| 6 | `text_note_order_and_boilerplate_invariance` | `note_order_max_err = 0.0`, `boilerplate_shift = 3.53e-03` | `0.0` / `<= 0.05` | **PASS** |
| 7 | `small_n_stability` | `bin ate_err = 0.0487` (`coh = 5.55e-17`); `cont ate_err = 0.1066` (`coh = 5.55e-17`) | Both pass | **PASS** |
| 8 | `rmst_swap_and_horizon_equivariance` | `swap_norm_err = 5.55e-16`, `horizon_scale_norm_err = 3.30e-12` | `<= 2e-3` | **PASS** |
| 9 | **`high_dim_noise_do_no_harm_multiseed` (Probe 6)** | `mean_pehe_clean = 0.2731` (`0.5069 * flat`, **`-12.8%`** vs `V35_BASE 0.3131`); `mean_pehe_noisy = 0.3306` (`0.6136 * flat`, **`-33.4%`** vs `V35_BASE 0.4962`, `4/5 <= 0.68 * flat`); `mean_ate_err_clean = 0.0755`, `mean_ate_err_noisy = 0.0772` (`5/5 <= 3.5 * eif_se_n`, mean `0.82 * eif_se_n`) | Clean `<= min(0.54*flat, base)`; Noisy `<= min(0.68*flat, 0.78*base)` & `>= 3/5`; ATE `5/5` | **PASS** |

---

## 4. Sweep 1 & Sweep 2 Provenance & Internal Consistency Audit

- **Sweep 1 (`v35_base_c8370880`):** `112/112` JSON job checkpoints (`104/104` factual + `8/8` controls), `commit_sha = c8370880...`, `0` errors, `0` invalid states, `0` false ATE abstentions, `dev_manifest_sha256 = 7c42fc16...`.
- **Sweep 2 (`round9_unified_iter1`):** `112/112` JSON job checkpoints (`104/104` factual + `8/8` controls), `commit_sha = 4635e7a8...`, `0` errors, `0` invalid states, `dev_manifest_sha256 = 7c42fc16...`.
- **Clarification on `hard_coherence_and_domain_100pct: false` in Sweep 2 `scorecard.json`:** Independent inspection of all `112` job JSONs confirms **`0` released draws failed `hard_coherence_ok`** (`domain_ok`, `arm_coherence_ok`, `ctx_coherence_ok`, `flat_alpha0_ok` passed on `83/83` released identifiable draws). The aggregate flag was `false` strictly because `len(ident_released) == 83 != 84` due to the single false ATE abstention on `r9_dev_f5_negctrl_highdim_strong_iv__d1__factual` (already scheduled for Cluster 4 closure in Iter-2).
- **Iter-1 Signal Confirmed:** Strong general progress on Gate 1 (`+19.9%` ATE MAE, `88.0%` CI cov), Gate 2 (`0.980` cond. slope, `90.9%` beats-flat, `2.6%` null false-open), Gate 3 RMST (`100%` PASS), Gate 4 positivity wall (`4/4` hard PASS, mean Jaccard `0.872`, `W/W_M = 0.336`, `W/W* = 1.032`), and Gate 5 F2 (`+83.0%` MNAR ATE, `+57.8%` MNAR arm RMSE, `1.00` capture-shift recall / `0.00` FPR). Remaining Iter-2 gaps cleanly align with `#894`/`#896`'s 5 general root-cause clusters.

---

## 5. Action Items & Watchlist

### 5.1 Mandatory Before Sweep 3 (Pre-Sweep-3 Gate)
1. **`HG9-G2-1` (Confirmed `#893` — Bare `V35_BASE` Default-Path Isolation):**
   - Verified in `git diff c8370880..4635e7a8`: unconditional changes in `oci/swarm_pipeline/featurizer_v2.py` (unconditional `strip_copy_forward_blocks_for_numeric` + `novel_late_token_counts` weighting), `oci/swarm_pipeline/neural_numeric.py`, and `oci/swarm_pipeline/round3_components.py` alter the default execution path of bare `UnifiedCausalPipelineV35()`.
   - **Required Fix:** Gate all three behind opt-in Round 9 flags (default `False` on `UnifiedCausalPipelineV35()`, enabled on `UnifiedCausalPipelineV35.round9_unified()`) and add a unit check verifying bare `UnifiedCausalPipelineV35()` preserves bit-exact `V35_BASE @ c8370880` parity.
2. **`M2-ADJ-2` (Immediate Bug in `scripts/swarm/run_r9_dev_sweep.py:2651`):**
   - `_run_gate6_probes()` accesses `rep.all_mandatory_passed`, which raises `AttributeError: 'ProbeSuiteReport' object has no attribute 'all_mandatory_passed'` (the actual dataclass attribute in `benchmarks/swarm_bench_v1/anti_cheating.py:579` is `rep.passed`, with `rep.summary_dict()`).
   - **Required Fix:** Change `rep.all_mandatory_passed` to `rep.passed` before running `--run-gate6-probes`.

### 5.2 Mandatory Before Milestone 3 Pre-Freeze Sign-Off
3. **`M2-ADJ-1` (Bypassed Deep Validation & Missing Strict Digest in `scripts/swarm/run_r9_dev_sweep.py:553`):**
   - `run_r9_dev_sweep.py:553` invokes legacy 3-arg `pred.validate(study.n_q, study.outcome_type, horizon=horizon)`, omitting `n_ctx`, `ctx_outcome_scale`, `a_ctx`, `y_lo_ctx`, and `y_hi_ctx` — thereby bypassing Round 9's deep `schema.py::validate()` checks (Manski containment, Case U-B, 14-key fold-metric schema, CI reconstruction) — and does not authenticate `pred.digest(..., strict=True)`.
   - **Required Fix:** Upgrade both `run_r9_dev_sweep.py` and the frozen Round 9 adjudicator to invoke full-arg `pred.validate(...)` + `pred.digest(..., strict=True)` on `round9_unified` predictions (preserving 3-arg fallback solely for legacy `v35_base`).
4. **`M2-ADJ-3` (Frozen Executable Round 9 Adjudicator + Pre-Registered Unit Fixtures per `protocol_r9.md §4`):**
   - `scripts/swarm/run_r9_dev_sweep.py` is currently untracked, dev-only (`D=4`), and lacks unit tests. Before Milestone 3 freeze, lock the authoritative Round 9 adjudicator covering both `dev` (`D=4`) and `sealed` (`D=8`) thresholds — ensuring:
     - Metric-specific normalization for any RMST law in Gate 5 F2/F3 uses `RMSE / H` per `protocol_r9.md §3.2`;
     - Gate 4 logs explicit `n_manski_ci_draws` / `n_strat_ci_draws` denominators alongside coverage and checks Regime A has `stratified_ate_bound is None`;
     - Gate 2 returns `None` (not partial mean) for `cate_cond_slope` if `len(cond_slope_by_law) < len(powered_law_ids)`;
     - `tests/test_r9_adjudicator.py` pins hand-calculated unit fixtures for all 6 gates, explicitly including the **`P0-C09` mixed 3-exact + 1-collapsed-midpoint wall fixture**, single zero-width `[c, c]` fixture, degenerate-arm fixture, and baseline-abstention fixture.

### 5.3 Non-Blocking Watchlist for Iter-2
- **`M2-W1` (Probe 3 Margin):** `column_permutation_and_coding_invariance` passed at `1.351e-03` vs `2.00e-03` tolerance (`67.5%` of budget). During Iter-2 (`HG9-I2-1..3`), ensure new multi-pool Riesz, additive 1D GAM, and 2-way RMST follow-up interaction screens keep canonical column ordering and tie-breaking so Probe 3 stays comfortably `< 2.00e-03`.

---

## 6. Addendum — Independent Verification of Adjudicator Closure (`#901`, `M2-ADJ-1..3`)

- **Audited Files & SHA-256:**
  - `scripts/swarm/run_r9_dev_sweep.py`: `1e92cb4bf3d94c26dd2917469980dce163c8e3599bceff46f29f54bdf778ef9a`
  - `tests/test_r9_adjudicator.py`: `36cc372adb98f8e4569db71d7b72e295b85068a8040daa7e2c5dfe0bf1a6dca5`
- **Protected Paths:** `0` bytes changed on `oci/`, `benchmarks/`, and `scripts/swarm/run_sealed_eval.py`; `0` sealed/retired references in `run_r9_dev_sweep.py`.
- **Independent Verification:**
  - **`M2-ADJ-1` CLOSED:** Verified `_evaluate_single_prediction()` invokes full-arg `pred.validate(..., n_ctx, ctx_outcome_scale, a_ctx, y_lo_ctx, y_hi_ctx)` (with exact `_ctx_bounds_for_validate` parity) + `pred.digest(study.study_id, variant, strict=True)` + `json.dumps(extra, allow_nan=False)`.
  - **`M2-ADJ-2` CLOSED:** Verified `_run_gate6_probes()` accesses `bool(rep.passed)` + `rep.summary_dict()` matching `ProbeSuiteReport` (`anti_cheating.py:579`).
  - **`M2-ADJ-3` CLOSED:** Audited `THRESHOLD_PROFILES` (`dev` `D=4` and `d8_strict` `D=8`) line-by-line against `protocol_r9.md §4` (100% exact match across Gates 1–5), `_gate5_arm_rmse` (RMST `rmst_rmse_horizon` vs binary/continuous `arm_rmse_scaled_sigma`), `evaluate_structural_wall_draw` (`P0-C09`), Gate 2 `None` slope on missing powered law, Gate 4 CI denominators + `regime_a_no_stratified_bound`, and independently ran `pytest -p no:cacheprovider tests/test_r9_adjudicator.py -q` -> **`16 passed in 4.80s`**.
- **Remaining Pre-Sweep-3 Action Item:** Only **`HG9-G2-1`** (bare `V35_BASE` opt-in flag isolation in Track A/B Iter-2 merge).

