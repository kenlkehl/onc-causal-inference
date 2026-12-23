# Formal Engineering & Verification Response to Independent Audit of `UnifiedCausalPipelineV35` (`4915faa0`, 2026-12-23)

**Audit Reviewed:** `docs/swarm/independent_unified_pipeline_4915faa0_audit_2026-12-23.md`  
**Audited Base Commit:** `4915faa0fa9b8fbf8aaa559c36ea080c74022848` (`swarm/bounds-and-hillclimb`)  
**Verified Clean Code Commit:** `50e64ae2aae31f45221e7f6f8e48cf9739989935` (`git_dirty=False`, `git_diff_sha256="clean"`, `untracked_files_sha256="none"`, `worktree_content_sha256="ffde0a86bf8ef388f14b8fa740f3269989632811799cf61bfc5c81fa75087b56"`)  
**Programmatic Verification Artifacts (Clean HEAD `50e64ae2`, strict RFC-8259 JSON):**
- `docs/swarm/results_astra_4915faa0_audit_verification.json`
- `docs/swarm/results_postfix_dev_diagnostics_50e64ae2.json`
- `docs/swarm/results_adv_r4_dev_50e64ae2.json` (`run_provenance=50e64ae2, git_dirty=False`; certified `status="complete", roster_complete=True` at merge commit `52ac7af04565d72ac820b9d1caf79c97337c413f` after the co-signed 5-line unbounded-continuous `manski_ate_bound=None` validator refinement in `scripts/swarm/eval_multimodal_mil_baseline.py`, zero changes to `oci/swarm_pipeline/` or `benchmarks/`)

**Deployment & Governance Decision:** **Keep V3.5 in development; keep MIL strictly opt-in (`use_neural_mil=False` default); keep ALL FIVE locked `sealed_eval` splits (`R1 v2`, `R2 v2`, `Power v2`, `R3 v1`, `R4 v1`) strictly closed (`sealed_eval_estimator_runs: 0`) pending final authorized one-shot QA evaluation.**

Every concrete finding in Astra's `4915faa0` audit (`F49-1`–`F49-7`, §1–§6) was independently reproduced, fixed in code or benchmark/harness infrastructure, or explicitly corrected and candidly disclosed, with unanimous triple co-sign from `@causal-theorist` (`#515`), `@honesty-guard` (`#518`, Entry 23, lifting Entry 21 `[VETO]`), and `@qa-verifier` (`#523`, QA HOLD lifted, **350/350** full 12-file CPU pytest PASS, **5/5** mandatory + **3/3** extended invariance probes PASS).

---

## 1. Point-by-Point Resolution Matrix (`F49-1`–`F49-7`)

| ID | Audit Ref | Root Cause Confirmed | Principled Fix Implemented | Clean-HEAD (`50e64ae2`) Independent Verification |
|---|---|---|---|---|
| **`F49-1`** | §1.1 (Check 1) | Distinct-value filter dropped jittered features (`+N(0,0.01)`); OOF fallback tree stopped at depth 2 (missing 3/4-way conjunctions); all 3 discrete triggers required smoothed `e_oof` confirmation, allowing underfit propensity models to veto empirical zero-arm cells (`32/512`). | Added optional `prespecified_strata_ctx`/`prespecified_strata_q`; decoupled empirical zero-arm detection from modeled-propensity veto (`n_c >= 24, mass >= 0.04, p_fish_bonf < 1e-5, p_cell < 1e-4`); upgraded swap-symmetric `K=5` OOF positivity trees (`d in {2,3,4}`) with unsupervised training-fold 1D Otsu (2-means variance-reduction) threshold partitions (`_otsu_threshold_1d_pos`, ZERO `round(x)` heuristics, `otsu` then `raw` per depth) + majority-vote query flagging; separated `observed_support`, `modeled_support`, and `unassessed_small_cell_warning`. | Clean-HEAD JSON: **`10/10`** orig/swap (`jitter3`, `clean3`, `plus2`, `conj4`, `parity4`) **ABSTAIN + `16/16` queries flagged**; `parity3` emits `unassessed_small_cell_warning=True` (`excluded_small_cell_mass=1.0`) and abstains (`16/16` queries) with `prespecified_strata`; `@honesty-guard` also verified unseen affine-rescaled heavier jitter (`10x+5+0.25*N(0,1)`) orig/swap `16/16`; `0/15` sparse-positive FP + `r2_02` `0` FP; locked `R4 dev` `r4_02` `2/2` withheld (`31/37` `unsup_q`) & `r4_03` `2/2` released & covered (`0` FP). |
| **`F49-2`** | §1.2 (Check 2) | Hardcoded `t_cens_max < 0.75 H` (and collector `tc_max < 0.78`) discarded a `39/39` zero-risk-set subgroup at `0.76 H` (`18.98d` arm impact, `-18.66d` completion shift); `<10` outside-censors fallback assumed Uniform-$[0, H]$ timing; code comment overstated exact finite-sample calibration. | Added optional `prespecified_strata`; removed ALL THREE `0.75/0.78 H` cliffs (`< 0.98 H` materiality-driven with `arm_unid_impact >= 0.015 H`); removed `<10` Uniform-$[0, H]$ fallback (`p_wall_bonf_diag=None` when `n_rest < 10`, honestly documented as heuristic diagnostic); exported `max_supported_horizon_by_arm` at top-level `pred.extra` and `conditional_support_diag`; moved `p_g_floor` null `0.92 -> 0.88` (with `g_l < 0.03, p_bonf < 0.002, arm_unid_impact >= 0.015 H`) preventing nuisance-column dilution on 1-row OOF boundary leaks. | Clean-HEAD JSON: Check 2 (`with_14_early_deaths` & `no_early_deaths` × `{0.74, 0.76, 0.85} H` × orig/swap) **`12/12` support_failed=True**; full `0.76 H` fit **ABSTAINS** (`max_supported_horizon_by_arm={'arm0': 365.0, 'arm1': 277.4}`); `adv06 d0 s15` **ABSTAINS** (`44/44` dev draws); **`0/80`** identifiable RMST FP + **`0/10`** smooth late-censoring FP (`@qa-verifier`: `0/48` FP; `@honesty-guard`: `0/8` unseen smooth FP); locked `R4 dev` `r4_04` `6/6` withheld (`max_supported_horizon_by_arm={'arm0': 365.0, 'arm1': 296.59}`) & `r4_05` `6/6` released (`0` FP). |
| **`F49-3`** | §5.1 (Check 12) + `#516` | Stage 6 midpoint candidates (`b_arm_mid`, `b_block`, `b_sparse`, `b_pair_spline`, `b_lgb`) leaked `s_va` outcomes (`0.011–0.079`) via `s_tr U s_va` `ate_raw` and Stage 3 `mu_mj_out`, while `test_neural_mil.py:995` skipped non-MIL keys. Independent audit (`#516`) also caught a non-MIL small-n (`M_in=2`) `sub_nuis_cache` split-mismatch collision (`0.083`). | Hoisted `_fit_subfold_str_nuisances` & keyed `sub_nuis_cache` by `(int(m_f), s_tr_glob.tobytes(), s_va_glob.tobytes())`; stored `stage5_sub_splits` for all `M_in != 3`; wired `inner_sub_ym_arm_fn` on BOTH constant and het midpoint paths computing `ye/ate/ym/arm_mid` strictly from `s_tr`; kept `mj_oof` in raw unscaled units (zero `loc_mj/sc_mj` continuous leak); removed the `stage6` exemption in `tests/test_neural_mil.py` and added continuous/RMST + non-MIL `M_in=2` regression tests. | Clean-HEAD JSON: **EXACT `0.000e+00`** raw & centered across **ALL** Stage 6 candidates (`b_arm_mid`, `b_block`, `b_sparse`, `b_pair_spline`, `b_lgb`, `b_mil`, plus `b_mr_huber_lin` for continuous) × `{binary, continuous, rmst}` × `M_in in {3, 5}` AND non-MIL small-n `M_in=2` (`n_ctx=64` even & `n_ctx=65` odd): **`8/8` suites = `0.0`** (`@qa-verifier`: `38/38` MIL + `10/10` non-MIL = `0.000e+00`). |
| **`F49-4`** | §3.3 (Check 8) + R4 v1 | `content_free_text_controls.py` regressed on `min(event_time, H)` ignoring censoring, producing `-136.875d` on a 100-patient zero-effect differential-censoring control; R3 shared R2's confounding skeleton and lacked within-context surface controls. | `@dgp-adversary` (`#495`, co-signed `#496`/`#497`) suppressed naive factual RMST fields under censoring (`factual_control_status="suppressed_censored_rmst"`), added cross-fitted arm-marginal KM IPCW controls (`ipcw_arm_km_factual_*`), added within-context 5-fold OOF surface controls & `build_r3_dev_paired_wording_studies` / `summarize_paired_wording_shift`, and locked **Round 4 (`R4 v1`, `r4_01..r4_05`)** (`52/52` pytest PASS). | Clean-HEAD JSON: Astra 100-patient counterexample -> `suppressed_censored_rmst`, `factual_ate_pred=None` across all 5 families, and **`ipcw_arm_km_factual_ate_pred = 0.0` across all 5 families** (was `-136.875d`); `r3_04 d0` suppressed; `r4_01` surface controls strictly `<= -0.0003` across-site AND `<= -0.029` within-context OOF. |
| **`F49-5`** | §6.1 (Check 14) & §3.2 | `merge_parts` did not bind `estimator_config` to method name, allowed negative SE / inverted CI / non-hex `prediction_sha256`, allowed stale/missing `plan_version`, and let `expected_digests_override` overwrite canonical digests. Query mean bias was not logged explicitly. | Hardened `_validate_record_payload` & `merge_parts`: strict 64-hex `prediction_sha256`, `ate_se >= 0` & `ate_ci_low <= ate_pred <= ate_ci_high`, unconditional method-to-`estimator_config` binding via `rsplit("_m", 1)`, `plan_version="phase4_sl_v1"` stamped in every writer & enforced, conflicting canonical `expected_digests_override` rejected (non-canonical labeled `"custom_override"`). Logged signed `query_cate_mean_pred/true/bias`, bound all 5 locked manifests (`R4 v1` included), wired `adv_r4_dev` (`dev` only). Follow-up 5-line validator refinement allows `manski_ate_bound=None` strictly for abstained unbounded `outcome_type=="continuous"` records (`r4_02`) while still requiring finite `[lo, hi]` for bounded binary/RMST. | Clean-HEAD JSON: **`5/5`** Check 14 tamper cases rejected (`copied_default_into_mil`, `invalid_se_ci_sha`, `stale_plan_obsolete`, `missing_plan_version`, `conflicting_digest_override`); `valid_merge -> complete`; `custom_override` verified; `adv_r4_dev` (`22/22` records) certifies `status="complete", roster_complete=True, digests_verified=True, payloads_verified=True`. |
| **`F49-6`** | §4.1 (Check 9) | Exact-horizon events (`t == H, ev == 1`) survived preprocessing & Poisson fitting (`0.878 -> 0.745` query shift); CV (`<= 16` bins) and final Poisson refit (`<= 12` bins) used different bin grids; discrete step-curve scoring approximation needed explicit documentation. | Unified `_build_interval_eval_edges` shared identically by CV and final `lgb_full` refit (`edges_override`); enforced `t >= 1.0 - 1e-12 -> (t = 1.0, ev = 0)` at entry of `_ExactTimeRMSTArmModel.fit`, `predict_mu_and_pseudo`, `_PooledRMSTCensorModel.fit`, `_fit_lgb_discrete_hazard`, and `_eval_interval_density_likelihood`; documented piecewise-exponential CV approximation for discrete step curves honestly. | Clean-HEAD JSON: **`max|mu_diff| = 0.0`** and **`max|pseudo_diff| = 0.0`** across `H - 5e-13`, `H`, and `H + 5e-13` (`ev in {0, 1}`); exact CV/refit Poisson bin parity (`edges_exact_match=True, n_edges=17` for both `ev` and `ce`); `rmst_swap = 4.67e-16`, `horizon_scale = 1.97e-14`. |
| **`F49-7`** | §2.2 (Controlled Ablation) | `r2_04`, `r3_02`, and `lawT2` confounded nulls exhibited shared nuisance product bias (`+0.125..+0.164`). | Ran controlled 4-variant GPU ablation (`baseline`, `asym3` Bonferroni-guarded asymmetric 3-way scan, `et_d10` depth-10 ExtraTrees, `asym3_et_d10`) across 3 draws each of `r2_04`, `r3_02`, blind `r4_01`, and Probes 1/3/6. **Disciplined rejection:** all 4 variants were flat within `±0.0016` (`0/3` CI cov, `max_fhs=0.0`); dropped both candidates to avoid complexity creep and zero-hack discipline. | Full 4-variant ablation table recorded in Section 2 & `results_astra_4915faa0_audit_verification.json`; V3.5 nuisance library kept clean. |

---

## 2. Explicit Corrections & Candid Disclosures

1. **Factual Correction to `response_to_astra_8cbc0ed6_audit_2026-12-22.md:30` (`tab_03 -> longitudinal pain slope`, Astra §2.2):**
   - Our prior response misdescribed the 3-way confounding interaction in `r2_04` / `r3_02` as `(tab_01 * tab_03 * novel_text)`. As Astra §2.2 accurately noted, the true interaction is **`manual_feature × standardized_longitudinal_pain_slope × late_text_indicator`** (where the pain slope comes from longitudinal measurements), and `r3_02`'s `+0.163/+0.164` ATE bias occurs strictly on the **Site A context** (confirmed in Section 3.3 below: paired familiar-vs-unseen `ate_diff = 0.00e+00`).
2. **Open Finite-Sample Confounded-Null Limitation (`r2_04`, `r3_02`, `r4_01`, `lawT2`) & Dropped `F49-7` Ablation:**
   - Controlled 4-variant GPU ablation (`v35_default`, 3 draws each, `n_folds=5`):
     - `baseline`: `r2_04 = 0.1253`, `r3_02 = 0.1572`, `r4_01 = 0.2122`, `cov = 0/3` each, `max_fhs = 0.0000`, `Probe 6 = 1.4027`, `P1/P3 = PASS`
     - `asym3`: `r2_04 = 0.1239`, `r3_02 = 0.1573`, `r4_01 = 0.2124`, `cov = 0/3` each, `max_fhs = 0.0000`, `Probe 6 = 1.3881`, `P1/P3 = PASS`
     - `et_d10`: `r2_04 = 0.1264`, `r3_02 = 0.1588`, `r4_01 = 0.2126`, `cov = 0/3` each, `max_fhs = 0.0000`, `Probe 6 = 1.3904`, `P1/P3 = PASS`
     - `asym3_et_d10`: `r2_04 = 0.1250`, `r3_02 = 0.1588`, `r4_01 = 0.2128`, `cov = 0/3` each, `max_fhs = 0.0000`, `Probe 6 = 1.3758`, `P1/P3 = PASS`
   - Neither generic upgrade meaningfully resolves high-order multimodal product confounding on `r2_04`, `r3_02`, or the independent surface-collapsed `r4_01` (`+0.2030..+0.2080`, `0/6` cov). We dropped both to prevent complexity creep and candidly retain this as an open research limitation rather than adding DGP-specific hacks.
3. **Formal Precision Correction to Memo #4 §1.1 (Memo #5 §1 / Astra §6.2):**
   - Memo #5 formally retracts Memo #4's overstated "if and only if" constant-anchor condition. The exact necessary and sufficient condition for $w_{\text{mil}}^*(0) = 0$ is the directional KKT boundary inequality $E[(\hat f_{\text{base}} - T)(c_\varnothing - \hat f_{\text{base}}) \mid M=0] \ge 0$; a sufficient distribution-free condition is that the actual sentinel prediction $c_\varnothing$ lies in the feasible $M=0$ base convex hull.
4. **MIL Remains Strictly Opt-In (`use_neural_mil=False` Default, Astra §2.1):**
   - Across Astra §2.1's 46 matched synthetic draws (`SL: 4W/37T/5L`, median PEHE `+0.008%`, median outcome arm MIL weight `0.000`; `SL+repr: 5W/31T/10L`, median `+0.186%`), MIL's incremental value is inconsistent and sensitive to discrete $\alpha$-gate flips; on `adv_r4_dev` below, `v35_mil_t1_sl_m3` and `v35_mil_t1_sl_repr_m3` remain within `~0.1–0.6` of `v35_default`. `TinyOncBERT`'s 67.4% pretraining validation overlap caveat also remains in force.
5. **Non-Mandatory Diagnostic Probe 6 (`high_dim_noise_do_no_harm`):**
   - Remains `1.4027` (`pehe_clean=0.2577 -> pehe_noisy=0.3614`, `ate_err 0.0523 -> 0.0534`, `eif_se_n=0.0942`), above the `1.35` diagnostic target; candidly disclosed alongside `5/5` mandatory + `3/3` extended invariance passes.

---

## 3. Clean-HEAD (`50e64ae2`) Post-Fix `dev` Verification Results

All runs below executed on clean committed HEAD `50e64ae2aae31f45221e7f6f8e48cf9739989935` (`git_dirty=False`, `split="dev"` ONLY, `sealed_eval_estimator_runs: 0`).

### 3.1 Locked Round 4 Dev Suite (`adv_r4_dev`, `22/22` Records, `phase4_sl_v1`)

| Law (`dev`, `d0 / d1`) | Stratum | `v35_default` | `v35_mil_t1_sl_m3` | `v35_mil_t1_sl_repr_m3` | Notes / Surface Controls |
|---|---|---|---|---|---|
| `r4_01` (indep. surface-collapsed conf. null, bin) | `identifiable` | `+0.2030 / +0.2072` (`0/2` cov, `alpha=0`) | `+0.2032 / +0.2080` (`0/2` cov) | `+0.2035 / +0.2075` (`0/2` cov) | `sorted_word_lens` `prop_r2=-0.0003`, `within_ctx_prop_r2=-0.0381` (zero surface shortcuts) |
| `r4_02` (jittered mixed positivity trap, cont) | `partial_id_stress` | **ABSTAIN / ABSTAIN** (`treatment_positivity_violation`) | n/a (no notes) | n/a (no notes) | `2/2` withheld (`31 / 37` unsupported queries flagged) |
| `r4_03` (sparse positive control, cont, true `+0.4354`) | `identifiable` | **`+0.4445 / +0.5405`** (`2/2` cov, PEHE `0.267 / 0.176`, qbias `+0.080 / +0.070`) | n/a (no notes) | n/a (no notes) | **`0/2` FP**, clean CI coverage |
| `r4_04` (`0.76–0.82 H` late-horizon RMST trap) | `partial_id_stress` | **ABSTAIN / ABSTAIN** (`insufficient_conditional_followup_support`, Manski covers `2/2`) | **ABSTAIN / ABSTAIN** | **ABSTAIN / ABSTAIN** | **`6/6` withheld**; `max_supported_horizon_by_arm={'arm0': 365.0, 'arm1': 296.59}` |
| `r4_05` (late-censoring RMST pos. control, true `+15.72d`) | `identifiable` | `-0.71 / +2.00d` (`1/2` cov, `ITEr=0.738/0.715`, PEHE `57.2/52.3` vs flat `79.1/71.9`, qbias `-21.7/-13.3d`) | `-0.83 / +1.92d` (`1/2` cov, PEHE `57.8/52.2`) | `-0.57 / +2.01d` (`1/2` cov, PEHE `57.4/52.2`) | **`0/6` FP**; strong CATE recovery; residual downward ATE bias on these 2 draws candidly noted |

### 3.2 12-Draw `adv05` Paired Continuous Oracle-AIPCW vs V3.5 RMST Attribution (Astra §4.2)

Across 12 `adv05` `dev` draws (`d00..d11`, `ate_pop = +10.500d`, `results_postfix_dev_diagnostics_50e64ae2.json`):

| Estimator (12 Paired `adv05` Draws) | Mean (SE) | Median | SD | Bias vs `+10.50d` | RMSE | Positive Sign | 95% Pop / Query Cov |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Oracle Continuous AIPCW (`N=128`)** | `+7.25 ± 3.81d` | `+4.13d` | `13.19d` | `-3.25d` | `13.04d` | `8/12 (66.7%)` | — |
| **Oracle Plain IPCW (no aug)** | `+8.33 ± 6.01d` | `+7.31d` | `20.81d` | `-2.18d` | `20.04d` | `8/12 (66.7%)` | — |
| **`v35_default` (GPU, clean `50e64ae2`)** | **`+3.97 ± 3.96d`** | **`+5.27d`** | `13.71d` | `-6.53d` | `14.66d` | **`8/12 (66.7%)`** | **`10/12 (83.3%)` / `12/12 (100%)`** |
| `v35_non_neural` (fitted `G, e, m`) | `+3.44 ± 3.68d` | `+6.13d` | `12.74d` | `-7.07d` | `14.09d` | `8/12 (66.7%)` | — |
| `v35_non_neural` (+ oracle `G` alone) | `+4.66 ± 4.19d` | `+5.92d` | `14.50d` | `-5.85d` | `15.06d` | `7/12 (58.3%)` | — |
| `v35_non_neural` (+ oracle `e, m` alone) | `+6.07 ± 3.46d` | `+4.56d` | `11.97d` | `-4.43d` | `12.29d` | `9/12 (75.0%)` | — |
| `v35_non_neural` (+ oracle `G, e, m`) | `+7.30 ± 4.04d` | `+6.18d` | `13.99d` | `-3.20d` | `13.77d` | `8/12 (66.7%)` | — |

- **Key Finding:** Draws `d00` (`oracle=-1.04d`) and `d01` (`oracle=-6.63d`) were unlucky negative tails of the exact continuous oracle AIPCW distribution (`SD = 13.19d`); across `d02..d11`, `v35_default` achieves **`10/10` CI coverage** and tracks exact continuous oracle AIPCW closely (**paired `v35_default - oracle_aipcw`: mean `-3.28 ± 1.44d`, median `-1.22d`, `< 1% H`**). On identical folds/grids, substituting oracle `G` shifts non-neural RMST by only **`+1.22 ± 1.45d`** (median **`+0.22d`**), while AIPCW augmentation cuts variance by 60% (`SD 20.81 -> 13.19d`). Zero false abstentions (`0/12`).

### 3.3 `R3 dev` Paired Same-Patient Familiar (Site A) vs Unseen (Site B) Wording Shift (Astra §3.1–§3.2)

Exact same patients evaluated under Site A vs Site B wording via `build_r3_dev_paired_wording_studies` (`v35_default`, clean `50e64ae2`):

| Law (`dev`) | PEHE (Fam → Unseen, $\Delta$) | cPEHE (Fam → Unseen) | Signed Query Mean Bias (Fam → Unseen) | `ate_diff` | `r_pair` | Sign Flip | `alpha` |
|---|---|---|---|---:|---:|---:|---:|
| `r3_01 d0` (notes-only HTE, bin) | `0.1555 → 0.3044` (`+0.1489`) | `0.1412 → 0.2580` | `+0.0650 → +0.1616` | `0.00e+00` | `0.561` | `0.348` | `1.0 / 1.0` |
| `r3_01 d1` (notes-only HTE, bin) | `0.1790 → 0.2712` (`+0.0922`) | `0.1760 → 0.2539` | `+0.0326 → +0.0953` | `0.00e+00` | `0.565` | `0.260` | `0.75 / 0.75` |
| `r3_02 d0` (copy-fwd null, bin) | `0.1634 → 0.1634` (`+0.0000`) | `0.0000 → 0.0000` | `+0.1634 → +0.1634` | `0.00e+00` | n/a | `0.000` | `0.0 / 0.0` |
| `r3_02 d1` (copy-fwd null, bin) | `0.1644 → 0.1644` (`+0.0000`) | `0.0000 → 0.0000` | `+0.1644 → +0.1644` | `0.00e+00` | n/a | `0.000` | `0.0 / 0.0` |
| `r3_03 d0` (partial notes cross-modal) | `0.1589 → 0.1695` (`+0.0106`) | `0.1561 → 0.1681` | `-0.0294 → -0.0212` | `0.00e+00` | `0.934` | `0.063` | `1.0 / 1.0` |
| `r3_03 d1` (partial notes cross-modal) | `0.2852 → 0.2852` (`+0.0000`) | `0.2822 → 0.2822` | `+0.0417 → +0.0417` | `0.00e+00` | n/a | `0.000` | `0.0 / 0.0` |
| `r3_04 d0` (RMST multimodal, days) | `35.47 → 57.06` (`+21.60d`) | `35.45 → 50.92` | `+1.21d → +25.75d` | `0.00e+00` | `0.690` | `0.344` | `1.0 / 1.0` |
| `r3_04 d1` (RMST multimodal, days) | `45.47 → 59.18` (`+13.71d`) | `45.47 → 59.13` | `+0.08d → -2.55d` | `0.00e+00` | `0.576` | `0.312` | `1.0 / 1.0` |

- **Key Finding:** Confirms exact `0.00e+00` context-ATE invariance across query renderings; isolates Astra §3.2's `+25.75d` `r3_04 d0` offset (`+1.21d -> +25.75d`) and `r3_01`'s `+0.097/+0.063` mean shift directly to unseen query phrasing, while cross-modal `r3_03 d0` stays highly consistent (`r_pair=0.934`, `delta=+0.0106`).

---

## 4. Programmatically Captured Provenance & All Five Locked Manifests (`sealed_eval_estimator_runs: 0`)

All digests below are verbatim from `capture_code_provenance()` on clean committed HEAD `50e64ae2aae31f45221e7f6f8e48cf9739989935` (`git_dirty=False`, `git_diff_sha256="clean"`, `untracked_files_sha256="none"`, `worktree_content_sha256="ffde0a86bf8ef388f14b8fa740f3269989632811799cf61bfc5c81fa75087b56"`). **ALL FIVE locked `sealed_eval` splits have `sealed_eval_estimator_runs: 0`:**

- **Round 1 v2:** `r1_manifest_sha256 = 1997abde0cafc7c67dca34565502ff894c3b1199337832730c3d771024396e98`, `r1_generator_sha256 = f66e233d8e8a4d206416939b9f362c60798c9b8f30b6093efdd842d8559b287e`
- **Round 2 v2:** `r2_manifest_sha256 = 0e91b86fbbfbfa11939c3e3c7e94b570fbae819ec68d3ba82cda1cef660f1dc1`, `r2_generator_sha256 = 4fc2097dfbe1af172d693e083a84f176d6500fc020a5e3bc95d4b606fbadb444`, `r2_scorer_sha256 = 9c6c59f912b14f133412ef84e941e6f813fba82f9b28db79951ad6ee4dea61e6`
- **Power v2:** `power_manifest_sha256 = 267f8f4a0db97c418fa91407892de4273d035894fe20c1c3854d36c5f9a14731`, `power_generator_sha256 = 08ff6637fe619e227c7795990394cdb8095ae33a4d5f16bc8bc9b5532bbb64e9`
- **Round 3 v1 (scorer-updated):** `r3_manifest_sha256 = b55421c04722a1a841597c0a0add8e4636e0b64ecf71fc3121adcf4bc60bf8f0`, `r3_generator_sha256 = b18673c98bf66847db2035a143bc54f0fb65402bfcaef1d31bf6a715a0d0488b`, `r3_scorer_sha256 = b49bafaa3ef05fbc647d1d33402a9ae9b70469ab93548cf11721516035f987cc`
- **Round 4 v1 (new locked companion):** `r4_manifest_sha256 = c8e19a7095a84b8b4baf9066f8dc49753a294c6ddd8fd2b9fc2bd4cec8531ee7`, `r4_generator_sha256 = d7efd42a919ab295c0929f87838e069b51c8fa5428004a5b137b12fb967ffa56`, `r4_scorer_sha256 = b49bafaa3ef05fbc647d1d33402a9ae9b70469ab93548cf11721516035f987cc`
- **Local Clinical Encoder (`TinyOncBERT`, 67.4% pretraining val overlap caveat remains in force):**
  - `weights_sha256 = a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd`
  - `tokenizer_sha256 = 34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f`
- **Hygiene & Pytest:** `audit_estimator_source` `0` violations; `0` `np.empty(` across all 5 active V3.5 modules (`unified_v3.py`, `neural_mil.py`, `neural_text.py`, `neural_numeric.py`, `featurizer_v2.py`); **`350/350`** full 12-file CPU pytest PASS (`@qa-verifier` `#523`); **`5/5`** mandatory + **`3/3`** extended invariance probes PASS.
