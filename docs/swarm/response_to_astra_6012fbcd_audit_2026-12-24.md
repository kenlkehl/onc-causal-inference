# Technical Response & Remediation Record — Independent Audit of `UnifiedCausalPipelineV35` (`6012fbcd`)

**Audit Addressed:** `docs/swarm/independent_unified_pipeline_6012fbcd_audit_2026-12-24.md` (external Astra audit of `6012fbcd` / `1e9b8a84`)  
**Base Commit:** `6012fbcd73ba32b230bd276169ffde6fa9ae2554` (branch `swarm/bounds-and-hillclimb`)  
**Verification Artifact:** `docs/swarm/results_astra_6012fbcd_audit_verification.json` (strict RFC-8259 JSON, programmatic `capture_code_provenance()`)  
**Watchdog & Theorist Governance:** `docs/swarm/honesty_guard_log.md` (Entry 33 `[VETO]` tracker `A60-1`–`A60-11`), `docs/swarm/theory_notes_r3.md` (Memo #5 errata & mathematical blueprints)  
**Pipeline Status:** **In development** — zero promotion claims; all six consumed sealed suites (`R1`, `R2`, `Power`, `R3`, `R4`, `R5`) are permanently retired (`ACTIVE_FRESH_SEALED_SUITES = frozenset()`); zero estimator runs were executed on any retired `sealed_eval` split; all 11 locked retired-manifest files remain bit-exact untouched.

---

## 1. Executive Remediation Matrix (`A60-1` – `A60-11`)

Every finding in the Astra `6012fbcd` audit was independently reproduced before remediation and resolved below.

| ID | Audit § / Check | Severity | Owner | Resolution Summary | Verification Evidence |
|---|---|---|---|---|---|
| **A60-1** | §2.1 / Checks 6 & 7 | **P0 Blocker** | `dev-r3` | Moved caller-prespecified RMST strata audit **before** outer `L4463` (`n_cens_arm < 6`) and inner `L4469` (`< 6`) guards in `oci/swarm_pipeline/unified_v3.py`. Audits every declared `(stratum, arm)` across 5 regimes (`arm_absent_in_stratum`, `complete_mortality_identified`, `structural_followup_exhaustion`, `unassessed_small_cell_followup_exhaustion`, `unassessed_small_cell_reached_h`), propagating `unassessed_small_cell_warning`, honest observed `max_supported_horizon_by_arm`, per-query `followup_unsupported_query_mask`, and disjoint target-row `union_tail_by_row`. | Check 6 (`n_t in {0,1,5,6}`): `4/4` abstained, `16/16` query flags, `max_h_arm1 = 0.0 / 200.75d`, `warn = True` for `< 6` / `False` for `6`. Check 7 (`40×{5,6}`): `2/2` abstained, `10/10` query flags. Heavy early deaths (`16d + 4c`): abstained + `warn=True`. Positive controls (`complete_mortality_identified`, `small_cell_reached_h`): `0` FP. (`test_v35_astra60_a60_1_prespecified_rmst_small_cells_and_early_deaths`) |
| **A60-2** | §3.2 / Check 10 | **P0 Blocker** | `dev-r3` | Refactored `fit_calibrated_riesz_sl_arm` in `oci/swarm_pipeline/round3_components.py` around `_fit_and_predict_split` + `_swap_symmetric_two_fold_split` so `alpha_tr_in[iva]` is fitted strictly via a self-contained nested `itr = (in_folds != m)`-only sub-fit anchored to `I_m`-free `e_arm_mj_by_fold[m]` (reusing `in_folds[itr]` when `K >= 3` and deterministic swap-symmetric 2-fold splits when `K == 2`). | Check 10 verbatim: max abs diff on `alpha_tr_in[f == 0]` under inner-fold `A` flip = **`0.000e+00`** across **all `M_in in {2, 3, 5}`**, with exact `A <-> 1-A` mirror symmetry (`< 1e-12`). (`test_v35_astra60_a60_2_riesz_inner_fold_isolation_verbatim`) |
| **A60-3** | §3.1 / Checks 8 & 9 | **P0 Claim Fix** | `dev-r3` | Adopted Watchdog-approved **Option A** (retain cross-fitted `tr`-fold Shortreed-Ertefaie cadence weighting & MIL propensity stack to preserve cadence-IV variance protection; remove all false "zero `Y_tr`/MIL contact" claims in `round3_components.py`, `unified_v3.py`, and `theory_notes_r3.md`). Documented exact isolation contract: direct balancing basis `Phi(X)` is `(X, A)`-only; outer validation `(Y_va, A_va)` isolation and inner-fold `(Y_iva, A_iva)` isolation are exact `0.0`. | Checks 8 & 9 verbatim: outer `Y_va` intervention max diff = **`0.0`** (both cadence and toy MIL); `Y_tr` intervention with `exclude_cadence=True` = **`0.0`**; `Y_tr` intervention with `exclude_cadence=False` = `10.321 > 0` (`x_tr` diff = `0.0`), explicitly testing the honest Option A contract. (`test_v35_astra60_a60_3_riesz_anchor_holdout_and_cadence_contract`) |
| **A60-4** | §5 & §4.5 / Check 14 | **P0 Harness** | `dev-r3` | Permanently retired `adv_r5_sealed` (`ACTIVE_FRESH_SEALED_SUITES = frozenset()`, all 6 suites blocked). Hardened `merge_sealed_shards` in `scripts/swarm/run_sealed_eval.py`: exact 1-to-1 `records <-> prediction_artifacts` bijection, unique filenames, `.npz` digest/metadata/scalar cross-check, algebraic `prop_r2 <= prop_r^2 + 1e-6`, strict read-only suite oracle score rescore (`oracle_rescore_verified=True`, refusing unknown/missing `(law_id, draw_idx)` or mismatched `study_id`), mandatory `frozen_text_controls` on note-bearing studies, enforced & preserved `blind_sealed_status`, canonical roster `status="complete"` vs `"custom_subset"`, and extended `.npz` OOF arrays + `audit_diagnostics_json`. | Real `parts_r5_sealed_1e9b8a84/` + 48 `.npz` merge: `status="complete"`, `48/48` verified, `oracle_rescore_verified=True`. **10/10 tamper mutations REJECTED (`ValueError`)**: `retired_without_flag`, `wrong_pehe`, `wrong_config`, `wrong_prop_r2`, `wrong_pred_sha`, `wrong_input_digest`, `wrong_law_id`, `duplicate`, `missing_artifact`, `empty_controls`. (`test_v35_astra60_a60_4_sealed_merger_integrity_and_tamper_rejection`) |
| **A60-5** | §2.2 & §1.2 | **P1 Calibration** | `dev-r3` | Replaced asymptotic normal-deviance tail in `round3_components.py` with exact Poisson upper tail `_poisson_upper_tail_p` (`sp_stats.poisson.sf(n_c - 1, e_max)`). Corrected Stage 2b & Stage 2c multiplicity counts to exact 2-arm + 2-start counts (`m_b1 = 240`, `m_b2_lrt = 528`, `m_b2_comp = 288`, `m_tot = 288`) and explicitly labeled Stage 2b/2c & `oof_prop_quantile_hi/lo` as `bonferroni_adjusted_cross_fitted_screening_heuristic`. | Exact Poisson tail diff vs `scipy.stats.poisson.sf` = `0.0`. Multi-mechanism 40-seed calibration: **`0/320 (0.0%)` FP** across 8 positive controls; `100%` TP on clean `0.55*H`/`0.70*H` walls, `87.5%` at `3%` leak, `20.0%` at `10%` leak (Table §2). GPU `dev` spot-check disclosed candidly (§2). (`test_v35_astra60_a60_5_exact_poisson_tail_and_2arm_multiplicity`) |
| **A60-6** | §4.4 Memory | **P1 Scalability** | `dev-r3` | Rewrote `compute_set_rbf_gram_cross` in `oci/swarm_pipeline/round3_components.py` with sparse CSR `P_tr`, in-place `O(N)` partition median, blockwise `B=512` patient-chunked evaluation (bit-exact `<= 4096`, `1.11e-16` vs dense), and explicit deterministic permutation-invariant training-only sentence Nyström (`L=1536` landmarks, zero silent fallback, `sentence_nystrom_active=True` in `pred.extra` & `.npz`) for `m_tr > 4096`. | `m_tr = 5,000`: **`74.65 MB`** peak, `1.54s`, PSD (`eig_min = +2.49e-3`), `qb_diff = 0.0`. `m_tr = 50,000`: **`106.11 MB`** peak (`< 128 MB` vs `> 40 GB` OOM before), `6.80s`, PSD (`eig_min = +5.68e-5`), `qb_diff = 0.0`. (`test_v35_astra60_a60_6_memory_bounded_sentence_set_nystrom`) |
| **A60-7** | §3.3 Diagnostics | **P1 Diagnostics** | `dev-r3` | Computed exact outer-OOF within-arm realized Kish ESS (`riesz_ess_arm0 <= n0`, `riesz_ess_arm1 <= n1`), balance residuals (`riesz_balance_residual_arm0/1`), probability coherence (`riesz_sum_inv_median_dev`, `riesz_sum_inv_max_dev`), exact `nu_ipw`, explicitly labeled `ess_ate_harmonic_diag` / `ess_ate_note`, and RFC-8259 JSON-safe `_oof_audit_arrays` (`e_oof`, `alpha0_oof`, `alpha1_oof`, `mu0_oof`, `mu1_oof`) exported to `.npz` in `run_sealed_eval.py`. | Verified `riesz_ess_arm0 = 64.79/69`, `riesz_ess_arm1 = 60.06/63`, `bal0 = +0.0356`, `bal1 = -0.0604`, `coh_med = 0.0202`, `nu_ipw = 124.84`, strict RFC-8259 `json.dumps(p.extra, allow_nan=False)`, and `.npz` round-trip. (`test_v35_astra60_a60_7_riesz_within_arm_ess_and_diagnostics`) |
| **A60-8** | §1.4 & §4.3 | **P1 Report Errata** | `dev-r3` & `theorist-r3` | Corrected all 6 factual/framing errata in `docs/swarm/final_r5_sealed_eval_report_1e9b8a84.md` (`e_mkl_tensor` range `0.0600–0.5927`, context-only wording + `53/55` wall counts on `r5_03`/`r5_05`, `r5_07` conservative shrinkage vs null FP, `r5_02` `"0/2 covered (both missed)"`, cross-version Probe 6 trade-off vs `d9ddc083`, explicit raw vs full-note vs partial-note incremental text-control columns) and added Memo #5 errata in `docs/swarm/theory_notes_r3.md` scoring Prediction `M3-B` as FAILED on `r5_02`. | Cross-checked line-by-line against `results_r5_sealed_eval_1e9b8a84.json` and `summarize_frozen_text_controls` (`raw_all 0.3540/0.3532`, `raw_full_note 0.0101/0.0040`, `delta_partial +0.0070/+0.0042`). |
| **A60-9** | §4.1 / Check 11 | **P2 Future R6+ Gate** | `adversary-r3` | Kept retired `R5 v1` (`895f2ef0...`) 100% untouched (errata logged in `final_r5_sealed_eval_report_1e9b8a84.md`). Added standalone `benchmarks/swarm_bench_v1/assertion_lexical_controls.py` (`evaluate_template_assertion_word_transfer`, `audit_site_lexicon_assertion_disjointness`) and `tests/test_assertion_lexical_controls.py` reproducing retired `R5 v1` assertion-word reuse (`AUROC 0.911–0.997`) and gating future `R6+` lexicons. | `@honesty-r3` approved (`#664`); `55/55` pytest PASS across `test_assertion_lexical_controls.py`, `test_adversarial_healthcare_r5_dgps.py`, `test_tokenizer_surface_controls.py`. |
| **A60-10** | §4.2 / Check 4 | **P2 Future R6+ Rule** | `dev-r3` & `theorist-r3` | Kept retired `R5 v1` untouched; documented `r5_07`/`r5_08` 2-decimal CRP rounding oracle discrepancy (`<= 0.000615` prop, `<= 0.006306` `mu0`, `<= 0.003895` CATE) candidly in `final_r5_sealed_eval_report_1e9b8a84.md` and established the post-rounded chart-observable oracle rule for `R6+` in `theory_notes_r3.md` Memo #5. | Verified all 6 retired manifests bit-exact untouched (`r5_manifest_sha256 = 895f2ef0...`). |
| **A60-11** | §4.3 / Check 13 | **P2 Diagnostic** | `adversary-r3` & `dev-r3` | Added `probe_high_dim_noise_do_no_harm_multiseed` in `benchmarks/swarm_bench_v1/anti_cheating.py` and executed 5-seed evaluation on default `UnifiedCausalPipelineV35` (§3 below), complementing Entry 33 `A60-8` / `A60-11`. | `seeds=0..4` (`vary_study_seed=False`): `pehe_degradation_ratio` median `1.4760`, mean `1.6390` (`sd 0.3200`, range `1.4197–2.1823`), `0/5` pass `<= 1.25` — candidly disclosed in §3. |

---

## 2. Multi-Mechanism RMST Stage 2c Calibration (`A60-5`) & Honest `dev` Delta

Replacing the normal-deviance tail with exact `scipy.stats.poisson.sf(n_c - 1, e_max)` and correcting multiplicity to exact 2-arm + 2-start counts (`m_b1 = 240`, `m_b2_lrt = 528`, `m_b2_comp = 288`, `m_tot = 288`) yields the following empirical calibration across 12 mechanisms (`40` independent seeds per regime; from `results_astra_6012fbcd_audit_verification.json`):

| Mechanism Class | Regime (`H = 365d`, `40` seeds each) | Triggers | Rate |
|---|---|---:|---:|
| Positive Control (FP) | Smooth Weibull `k = 1.5, G(H-) = 0.15, S(H) = 0.50` | `0 / 40` | `0.0%` |
| Positive Control (FP) | Smooth Weibull `k = 3.4, G(H-) = 0.10, S(H) = 0.25` | `0 / 40` | `0.0%` |
| Positive Control (FP) | Smooth Weibull `k = 3.4, G(H-) = 0.10, S(H) = 0.70` | `0 / 40` | `0.0%` |
| Positive Control (FP) | Smooth Weibull `k = 4.0, G(H-) = 0.10, S(H) = 0.25` | `0 / 40` | `0.0%` |
| Positive Control (FP) | Smooth Weibull `k = 4.0, G(H-) = 0.10, S(H) = 0.70` | `0 / 40` | `0.0%` |
| Positive Control (FP) | Staggered uniform accrual (`C ~ U[0.15H, 1.15H]`) | `0 / 40` | `0.0%` |
| Positive Control (FP) | Rounded monthly censoring grid (30-day ties) | `0 / 40` | `0.0%` |
| Positive Control (FP) | Heavy early deaths (`80%` `< 0.45H`) + smooth tail | `0 / 40` | `0.0%` |
| **Total Positive Controls** | **Combined across all 8 smooth/non-wall mechanisms** | **`0 / 320`** | **`0.0%`** |
| Structural Wall (TP) | Clean administrative wall at `0.55 H` (`0%` leak) | `40 / 40` | `100.0%` |
| Structural Wall (TP) | Clean administrative wall at `0.70 H` (`0%` leak) | `40 / 40` | `100.0%` |
| Structural Wall (TP) | Noisy wall at `0.70 H` (`3%` uncensored leak) | `35 / 40` | `87.5%` |
| Structural Wall (TP) | Noisy wall at `0.70 H` (`10%` uncensored leak) | `8 / 40` | `20.0%` |

**Candid GPU `dev`-Only Spot-Check (`split="dev"` ONLY; zero `sealed_eval` runs; zero tuning on retired `R5`):**
- `r4_04_rmst_late_horizon_followup_trap` (`dev`, `d0/d1`): **`2/2` withheld** (`lrt_hits = 8, 9`), unchanged.
- `r4_05_rmst_late_censoring_positive_control` (`dev`, `d0/d1`): **`0/2` FP** (`lrt_hits = 0`), `riesz_ess_arm0/1 = 411.5/377.3` (`d0`), `463.8/412.6` (`d1`), `sentence_nystrom_active = False`.
- `r5_04_heavy_censoring_rmst_pos_ctrl` (`dev`, `d0/d1`): **`0/2` FP** (`lrt_hits = 0`), `2/2` Pop CI covered, `riesz_ess_arm0/1 = 316.9/359.6` (`d0`), `393.6/343.8` (`d1`), `sentence_nystrom_active = False`.
- `r5_03_ool_target_mass_rmst_trap` (`dev`, `d0/d1`): Under the corrected exact Poisson tail + 2-arm multiplicity (`m_b1 = 240` vs prior undercounted `m_tot = 144`), `r5_03 d0` (`dev`)—which previously crossed marginally at `p_bonf = 5.8e-4`—now stays below the conservative `0.001` screen (`0/2` withheld on `r5_03 dev`, releasing `ate = 3.66 / 3.06` vs true `3.36`, `2/2` CI covered). **No retuning on retired `R5` was performed**; this sensitivity trade-off is disclosed transparently as the honest cost of eliminating the `m_tot = 144` undercount while holding `0/320` FP across smooth/staggered/rounded censoring mechanisms.

---

## 3. Full Invariance Suite & Multi-Seed Probe 6 Disclosure (`A60-11`)

Evaluated on default `UnifiedCausalPipelineV35(n_folds=5, n_fold_jobs=5, use_neural_text=False, use_neural_numeric=True)` (`results_astra_6012fbcd_audit_verification.json`):

### 3.1 Mandatory (`5/5` PASS) & Extended (`3/3` PASS) Invariance Probes
- `treatment_swap_equivariance` (mandatory): **PASS** (`max_norm_err = 1.19e-8`, tol `1e-3`)
- `continuous_affine_equivariance` (mandatory): **PASS** (`max_norm_err = 1.92e-8`, tol `2e-3`)
- `column_permutation_and_coding_invariance` (mandatory): **PASS** (`max_err = 0.001115`, tol `0.002`)
- `query_batch_independence` (mandatory): **PASS** (`max_err = 3.68e-10`, `cate = 0.0`, tol `1e-6`)
- `confounded_null_and_prognostic_pair_falsification` (mandatory): **PASS** (`false_het_sd = 0.0` / `3.47e-18`)
- `text_note_order_and_boilerplate_invariance` (extended): **PASS** (`note_order_max_err = 0.0`, `boilerplate_shift = 0.00385`, tol `0.05`)
- `small_n_stability` (extended): **PASS** (`coh <= 1.94e-16`)
- `rmst_swap_and_horizon_equivariance` (extended): **PASS** (`swap = 1.87e-15`, `horizon_scale = 1.95e-14`, tol `0.002`)

### 3.2 Multi-Seed Probe 6 (`high_dim_noise_do_no_harm_multiseed`, `p_signal = 8`, `p_noise = 200`, `vary_study_seed = False`)
- **Non-mandatory bar (`ratio <= 1.25`):** `0 / 5` seeds pass (genuine CATE noise-degradation limitation; NOT a pure denominator artifact, consistent with Astra §4.3 and Memo #5 erratum #2).
- **Per-seed results (`seeds 0..4`):**
  - `seed = 0`: `pehe_clean = 0.2580`, `pehe_noisy = 0.3722`, `ratio = 1.4425`, `ate_err_clean = 0.0447`, `ate_err_noisy = 0.0519`
  - `seed = 1`: `pehe_clean = 0.2282`, `pehe_noisy = 0.3368`, `ratio = 1.4760`, `ate_err_clean = 0.0252`, `ate_err_noisy = 0.0256`
  - `seed = 2`: `pehe_clean = 0.2215`, `pehe_noisy = 0.4833`, `ratio = 2.1823`, `ate_err_clean = 0.0340`, `ate_err_noisy = 0.0629`
  - `seed = 3`: `pehe_clean = 0.2400`, `pehe_noisy = 0.3407`, `ratio = 1.4197`, `ate_err_clean = 0.0214`, `ate_err_noisy = 0.0419`
  - `seed = 4`: `pehe_clean = 0.2155`, `pehe_noisy = 0.3609`, `ratio = 1.6747`, `ate_err_clean = 0.0289`, `ate_err_noisy = 0.0818`
- **5-seed aggregate:** `pehe_degradation_ratio` median **`1.4760`**, mean **`1.6390`** (`sd = 0.3200`, min `1.4197`, max `2.1823`); `ate_err_noisy` median **`0.0519`** (`mean = 0.0528`).

---

## 4. Standing Quality Bars, Provenance & Open Limitations

- **Static AST & Purity:** `audit_estimator_source(['oci/swarm_pipeline'])` = **`0` violations**; **`0`** `np.empty(` across all 6 active V3.5 modules (`unified_v3.py`, `round3_components.py`, `neural_text.py`, `neural_mil.py`, `neural_numeric.py`, `schema.py`); **`0`** `benchmarks` imports in `oci/`; `0` clinical keywords.
- **Retired Benchmark Immutability:** All 6 consumed sealed manifests (`r1 = 1997abde...`, `r2 = 0e91b86f...`, `power = 267f8f4a...`, `r3 = b55421c0...`, `r4 = c8e19a70...`, `r5 = 895f2ef0...`) remain bit-exact untouched, and `run_sealed_eval.py --dry-run-plan` confirms `active_fresh_sealed_suites = []` with all 6 retired suites refused unless `--allow-retired-regression-only` is explicitly set.
- **Open Scientific Limitations (Deferred to Future Round Against an Untouched `R6` Suite):**
  1. Zero-marginal cross-modal confounding (`r5_02` class) remains unsolved at `n ~ 1000` with frozen TinyOncBERT (`M3-B` failed quantitatively; cross-modal Riesz balancing basis `K_S * K_T` belongs in a future round evaluated against an untouched `R6` benchmark).
  2. High-dimensional CATE noise sensitivity on Probe 6 (`median ratio = 1.476`, `0/5` passing `<= 1.25`) remains an open engineering target.
  3. Stage 2c and `oof_prop_quantile_hi/lo` are Bonferroni-adjusted cross-fitted screening heuristics with conservative sensitivity under `>= 10%` uncensored wall leakage (`20%` TP at `10%` leak) rather than exact selection-adjusted finite-sample FWER tests.
  4. `UnifiedCausalPipelineV35` remains **in development** with `use_neural_mil=False` default and Target 3 OFF.
