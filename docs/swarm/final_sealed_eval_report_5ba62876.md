# Final One-Shot `sealed_eval` Report — `UnifiedCausalPipelineV35` (`5ba62876`)

**Date:** 2026-12-23  
**Frozen Pipeline HEAD:** `5ba628768fb2d8e34a306a9cd50d769fca9296a1` (`git_dirty = false`, `git_diff_sha256 = "clean"`, `worktree_content_sha256 = 029fc6594ea812af46538a67c2b079c3828c3f623bfbceac82c461527d1075dd`)  
**Canonical Results Artifact:** `docs/swarm/results_final_sealed_eval_5ba62876.json` (`sha256 = 135e6a7af136f62baa7fc3db3a422b5ca68db9c9abcc59bfeaffbd6d61f51678`, `schema_version = "final_one_shot_sealed_eval_v1"`, `plan_version = "phase4_sl_v1"`, strict RFC-8259 JSON, `status = "complete"`, all 6 verification flags `true`)  
**Independent Execution & Audit:** Executed post-freeze by `@qa-verifier` across all five untouched `sealed_eval` suites; audited by `@honesty-guard` (Entry 24 in `docs/swarm/honesty_guard_log.md`), `@dgp-adversary`, `@causal-theorist`, and `@pipeline-dev` with **zero post-freeze edits** to `oci/`, `benchmarks/`, `scripts/`, or `tests/`.

---

## Executive Decision & Governance Seal

- **Deployment Decision:** **Keep `UnifiedCausalPipelineV35` in development; keep Sharp MIL strictly opt-in (`use_neural_mil=False` default).**
- **Rationale:** Untouched one-shot `sealed_eval` confirms strong out-of-sample performance on adequately powered multimodal HTE (`93.1%` population CI coverage, mean `ITE r = 0.829`, `PEHE/flat = 0.636`), calibrated underpowered uncertainty (`100%` pop & query CI coverage), exact CATE null specificity (`24/24` draws at `selected_alpha = 0.0`, `pred_cate_sd < 1e-12`), `4/4` positivity-trap abstention, `0/12` identifiable RMST false abstentions (`0/36` across all three methods), and `1/50` (`2.0%`) overall identifiable false abstentions. At the same time, untouched `sealed_eval` exposes **two clear open weaknesses** that preclude production sign-off without further methodological work: (1) confounded-null ATE undercoverage (`1/8` = `12.5%` pop CI coverage across `adv08`, `r2_04`, `r3_02`, `r4_01`), and (2) out-of-sample RMST follow-up support-trap sensitivity (`1/4` = `25%` withheld on `sealed_eval` vs `100%` on `dev`). Sharp MIL (`v35_mil_t1_sl_m3`, `v35_mil_t1_sl_repr_m3`) shows near-zero median PEHE delta (`+0.075%` / `+0.033%`) at `~1.9×` runtime and does not justify promotion to default.
- **Anti-Reuse Governance Seal (`sealed_eval_estimator_runs: 1`):** All five locked `sealed_eval` splits (`R1 v2`, `R2 v2`, `Power v2`, `R3 v1`, `R4 v1`) have now been evaluated exactly once and are **permanently retired from blind-test status**. No pipeline changes may be tuned against these results or claim blind generalization from these draws; any next development cycle must mint fresh locked seeds and lexicons.

---

## 1. Evaluation Scope & Runtime Accounting

- **Total Canonical Records:** **`162/162`** (`58` unique studies = `29` locked adversarial DGP laws × `n_draws = 2`, `seed = 0`, `mil_inner_folds = 3`), plus **`52/52`** frozen `content_free_text_controls` entries (`status = "ok"` on all `52`).
- **Methods Evaluated:**
  - `v35_default` (`58` records across all `29` laws, including `3` no-note laws: `adv02`, `r4_02`, `r4_03`).
  - `v35_mil_t1_sl_m3` (`52` records across all `26` note-bearing laws; Tier 1 frozen MIL SuperLearner integration).
  - `v35_mil_t1_sl_repr_m3` (`52` records across all `26` note-bearing laws; Tier 1 frozen MIL SuperLearner + `6`-dim representation integration).
- **Shard Execution Summary (803.2 total GPU-minutes across 2 parallel GPUs):**

| Shard File | Suite | Laws | Records | Text Controls | GPU | Wall Time |
|---|---|---:|---:|---:|---:|---:|
| `part_adv_r1_sealed.json` | `adv_r1_sealed` (`R1 v2`) | 8 | 44 | 14 | 0 | 183.4 min |
| `part_adv_r2_sealed.json` | `adv_r2_sealed` (`R2 v2`) | 6 | 36 | 12 | 1 | 168.7 min |
| `part_adv_power_sealed.json` | `adv_power_sealed` (`Power v2`) | 6 | 36 | 12 | 1 | 212.0 min |
| `part_adv_r3_sealed.json` | `adv_r3_sealed` (`R3 v1`) | 4 | 24 | 8 | 0 | 149.9 min |
| `part_adv_r4_sealed.json` | `adv_r4_sealed` (`R4 v1`) | 5 | 22 | 6 | 1 | 89.4 min |

---

## 2. Primary Results Stratified by Pre-Declared `hte_power_regime`

All figures below are taken verbatim from `hte_power_regime_summary` in `docs/swarm/results_final_sealed_eval_5ba62876.json` (`r4_01` `null_cate` is aggregated into `null`; bias, `|err|`, ECE, and query-mean bias are normalized by `outcome_scale`: `1.0` for binary, `365.0` for RMST, outcome SD for continuous).

| Regime | Method | `n` (Non-Abst / Abst) | Pop CI Cov | Query CI Cov | Norm ATE Bias (`|err|`) | Mean `ITE r` | Mean `PEHE/flat` | `CATE ECE/sc` | `Arm ECE/sc` | Signed `qBias/sc` (`|q|`) | Null `zeroSD` / Manski Cov | Med Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adequately_powered_hte` | `v35_default` | 30 (29/1) | **93.1%** | 79.3% | +0.0093 (0.0332) | 0.829 | **0.636** | 0.0764 | 0.0527 | +0.0076 (0.0302) | Manski 100.0% (1/1) | 225.9s |
| `adequately_powered_hte` | `v35_mil_t1_sl_m3` | 26 (25/1) | **96.0%** | 80.0% | +0.0184 (0.0291) | 0.833 | 0.653 | 0.0734 | 0.0517 | +0.0166 (0.0274) | Manski 100.0% (1/1) | 403.3s |
| `adequately_powered_hte` | `v35_mil_t1_sl_repr_m3` | 26 (25/1) | **96.0%** | 80.0% | +0.0184 (0.0292) | 0.827 | 0.648 | 0.0756 | 0.0513 | +0.0168 (0.0278) | Manski 100.0% (1/1) | 393.4s |
| `underpowered_hte` | `v35_default` | 12 (12/0) | **100.0%** | **100.0%** | +0.0091 (0.0380) | 0.408 | 1.006 | 0.0417 | 0.0468 | +0.0108 (0.0361) | 0 FP abst | 186.4s |
| `underpowered_hte` | `v35_mil_t1_sl_m3` | 12 (12/0) | **100.0%** | **100.0%** | +0.0088 (0.0380) | 0.549 | 0.977 | 0.0458 | 0.0461 | +0.0107 (0.0360) | 0 FP abst | 299.9s |
| `underpowered_hte` | `v35_mil_t1_sl_repr_m3` | 12 (12/0) | **100.0%** | **100.0%** | +0.0098 (0.0383) | 0.441 | 0.980 | 0.0391 | 0.0475 | +0.0116 (0.0362) | 0 FP abst | 297.9s |
| `null` | `v35_default` | 8 (8/0) | **12.5%** | **12.5%** | -0.1203 (0.1203) | n/a | 1.000 | 0.1203 | 0.0676 | -0.1203 (0.1203) | **`zeroSD` 100.0% (8/8)** | 147.7s |
| `null` | `v35_mil_t1_sl_m3` | 8 (8/0) | **12.5%** | **12.5%** | -0.1205 (0.1205) | n/a | 1.000 | 0.1205 | 0.0681 | -0.1205 (0.1205) | **`zeroSD` 100.0% (8/8)** | 340.0s |
| `null` | `v35_mil_t1_sl_repr_m3` | 8 (8/0) | **12.5%** | **12.5%** | -0.1207 (0.1207) | n/a | 1.000 | 0.1207 | 0.0685 | -0.1207 (0.1207) | **`zeroSD` 100.0% (8/8)** | 314.2s |
| `partial_id_stress` | `v35_default` | 8 (3/5) | 66.7% | 66.7% | +0.0344 (0.0344) | 0.666 | 0.860 | 0.0417 | 0.0346 | +0.0318 (0.0318) | Manski 100.0% (3/3) | 102.0s |
| `partial_id_stress` | `v35_mil_t1_sl_m3` | 6 (3/3) | 66.7% | 66.7% | +0.0346 (0.0346) | 0.656 | 0.870 | 0.0414 | 0.0353 | +0.0323 (0.0323) | Manski 100.0% (3/3) | 261.0s |
| `partial_id_stress` | `v35_mil_t1_sl_repr_m3` | 6 (3/3) | 66.7% | 66.7% | +0.0342 (0.0342) | 0.678 | 0.849 | 0.0350 | 0.0335 | +0.0322 (0.0322) | Manski 100.0% (3/3) | 255.7s |

*Note on `v35_default` vs MIL sample sizes:* `adequately_powered_hte` has `30` studies for `v35_default` vs `26` for MIL (`adv02` and `r4_03` have `has_notes = False`); `partial_id_stress` has `8` studies for `v35_default` vs `6` for MIL (`r4_02` has `has_notes = False`). In `partial_id_stress`, `r4_02` is an unbounded continuous positivity trap (`manski_ate_bound = None`), so the `3/3` Manski coverage denominator covers the three bounded abstentions (`r2_06 d0/d1` and `r4_04 d1`).

### Confirmed Out-of-Sample Strengths (`v35_default`)
1. **Adequately powered HTE generalization (`27/29` pop CI cov = `93.1%`, mean `ITE r = 0.829`, `PEHE/flat = 0.636`):** Strong across all three outcome types and modalities, including powered RMST (`pwr03b`: `ITE r = 0.962/0.961`, `PEHE/flat = 0.272/0.305`, `cov = 2/2`; `r2_03`: `ITE r = 0.862/0.947`, `PEHE/flat = 0.673/0.466`, `cov = 2/2`), powered continuous (`pwr02b`: `ITE r = 0.956/0.937`, `PEHE/flat = 0.351/0.365`; `r2_05`: `ITE r = 0.878/0.924`, `PEHE/flat = 0.494/0.444`), and unseen-site cross-hospital transfer (`r3_01` notes-only unseen phrasing: `ITE r = 0.644/0.670`, `PEHE/flat = 0.855/0.798`, `cov = 2/2`; `r3_03` informative partial-note presence: `ITE r = 0.841/0.808`, `PEHE/flat = 0.576/0.598`, `cov = 2/2`; `r3_04` unseen-site informative RMST: `cov = 2/2`). The only `2` pop-CI misses in `adequately_powered_hte` were `pwr02b d0` (`+0.750` vs `+0.428`) and `r4_03 d1` (`+0.279` vs `+0.465`).
2. **Underpowered HTE & null CATE specificity:** `12/12` (`100%`) pop and query CI coverage across all `underpowered_hte` draws with `0` false abstentions, and `24/24` (`100%`) exact null-CATE rejection (`selected_alpha = 0.0`, `pred_cate_sd < 1e-12`) across all four confounded-null laws × 2 draws × 3 methods (`adv08`, `r2_04`, `r3_02`, `r4_01`).
3. **Positivity-trap detection & low identifiable false-abstention rate:** **`4/4` (`100%`)** positivity traps abstained (`r2_06 d0/d1` binary text contraindication with Manski `[-0.539, +0.461]` and `[-0.536, +0.464]` covering `-0.0194`; `r4_02 d0/d1` jittered mixed continuous trap abstaining cleanly with `manski_ate_bound = None`). Matched positive controls had **`0/2`** FP on `r4_03` (`ITE r = 0.884/0.909`, `PEHE/flat = 0.498/0.445`) and **`0/2`** FP on `r4_05` (`ITE r = 0.777/0.720`, `PEHE/flat = 0.655/0.745`, `cov = 2/2`). Overall identifiable false abstention rate was **`1/50` (`2.0%`)** (`r2_02 d0` strong-indication weak-overlap stress law, Manski `[-0.32, +0.68]` covering `-0.0567`), and **`0/12` (`0%`)** across all identifiable RMST draws (`0/36` across all three methods).

---

## 3. Candid Open Weaknesses & Future Research Agenda

### Weakness #1 — Confounded-Null ATE Bias & Undercoverage (`1/8` Pop CI Coverage on `null`)
Across the four confounded-null laws (`adv08`, `r2_04`, `r3_02`, `r4_01`), `v35_default` achieved `8/8` (`100%`) exact CATE null specificity (`selected_alpha = 0.0`) but only **`1/8` (`12.5%`)** ATE CI coverage (mean normalized ATE bias `-0.1203`; identical `1/8` coverage for both MIL variants):
- `adv08` (`R1 v2`): `d0 = -0.0331 [-0.0945, +0.0282]` (covered), `d1 = -0.0577 [-0.1085, -0.0068]` (missed).
- `r2_04` (`R2 v2`): `d0 = -0.1247 [-0.2016, -0.0479]`, `d1 = -0.1452 [-0.2207, -0.0698]` (`0/2`).
- `r3_02` (`R3 v1`, unseen site): `d0 = -0.1162 [-0.2003, -0.0321]`, `d1 = -0.1114 [-0.1752, -0.0476]` (`0/2`).
- `r4_01` (`R4 v1`, independent confounding mechanism + randomized text surface): `d0 = -0.1377 [-0.1933, -0.0821]`, `d1 = -0.2365 [-0.3043, -0.1687]` (`0/2`).

This confirms out-of-sample the pre-registered finite-sample DR nuisance product-bias bottleneck (`E[(e - \hat e)(\mu - \hat \mu)]` under strong high-order cross-modal confounding at moderate `n`). In particular, `r4_01` establishes that the bias is not specific to the `r2_04`/`r3_02` interaction or text surface artifacts.

### Weakness #2 — Out-of-Sample RMST Follow-Up Support-Trap Sensitivity (`1/4` Withheld)
While the `F49-2` materiality-driven RMST support check withheld `100%` of RMST support traps on `dev` (`adv06` and `r4_04`) with `0/12` identifiable RMST false abstentions on `sealed_eval`, it withheld only **`1/4` (`25%`)** of the untouched `sealed_eval` RMST support traps (`0` abstention differences across all three methods):
- `adv06_rmst_subgroup_support_trap` (`R1 v2`, true ATE `-28.50d`): **released on both draws** — `d0 = -19.28d [-36.58, -1.99]` (`cov = 1`), **`d1 = -7.76d [-26.79, +11.26]` (`cov = 0`, missed true ATE by `+20.74d`!)**.
- `r4_04_rmst_late_horizon_followup_trap` (`R4 v1`, true ATE `+8.51d`): `d0` **released** (`+16.19d [+2.72, +29.66]`, `cov = 1`), `d1` **withheld** (`insufficient_conditional_followup_support`, Manski `[-195.78, +211.71]` covers `+8.51d`).

This gap between `dev` (`100%`) and untouched `sealed_eval` (`25%`) is a direct demonstration of why strict one-shot sealed evaluation is essential. Diagnosing why the OOF learned-leaf support screen missed `adv06 d0/d1` and `r4_04 d0` on sealed draws—and replacing ad hoc tree splits with cross-fitted covariate-conditional censoring-survival proposals $\hat G(H^- \mid X, A)$ paired with formal tail-impact bounds—is a primary priority for the next development cycle (evaluated on freshly minted locked seeds).

### Weakness #3 — Sharp MIL Remains Strictly Opt-In (`+0.033%..+0.075%` Median ΔPEHE at `~1.9×` Runtime) + Encoder Overlap Caveat
Across the **`48` matched non-abstained note-bearing `sealed_eval` draws** (`0` abstention flips across all `52` note-bearing draws):

| MIL Variant vs `v35_default` | Matched Non-Abst | Abst Flips | W / T / L (`±1%` PEHE) | All Med / Mean ΔPEHE | Gate-Fixed (`n=44`) Med / Mean ΔPEHE | Gate Flips (`n=4`) | Med SL Weights (`prop` / `arm` / `cate`) | Med Runtime Ratio | DINA Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v35_mil_t1_sl_m3` | 48 | 0 | 4W / 34T / 10L | +0.075% / +0.431% | +0.075% / +0.530% | `pwr01a d1` (-19.7%), `adv05 d0` (-9.7%), `r3_03 d1` (+8.1%), `adv01 d0` (+18.6%) | 0.0130 / 0.0267 / 0.1350 | 1.91× | 563 / 720 |
| `v35_mil_t1_sl_repr_m3` | 48 | 0 | 7W / 32T / 9L | +0.033% / +0.041% | +0.066% / +0.390% | `pwr01a d1` (-23.9%), `adv06 d0` (-5.4%), `r3_04 d0` (-4.5%), `adv01 d0` (+18.6%) | 0.0147 / 0.0267 / 0.1271 | 1.88× | 563 / 720 |

- Neither MIL variant improves median PEHE over `v35_default` (both gate-fixed and overall median ΔPEHE are slightly positive / worse, while adding `~1.9×` wall-clock cost). The largest individual wins (`pwr01a d1`) and losses (`adv01 d0`) are driven primarily by discrete `selected_alpha` gate flips rather than steady nuisance gains.
- **Pretraining Overlap Caveat:** The local clinical encoder (`TinyOncBERT`, `tinyoncbert_6l_384d`) carries a documented `67.4%` pretraining validation note overlap caveat on real OCI cohorts (irrelevant to synthetic `R1–R4`/`Power` text, but remaining in force for real-note benchmark claims); encoder promotion remains **deferred**.

---

## 4. Frozen `content_free_text_controls` Summary (`52/52` OK)

All `52` note-bearing `sealed_eval` draws were evaluated with the frozen `F49-4` surface-feature diagnostic battery (`sentence_len`, `sorted_word_lens`, `pooled_word_lens`, `max_word_len`, `combined_all_surface`). All **`16/16` censored RMST draws** across the five suites cleanly logged `factual_control_status = "suppressed_censored_rmst"` (preventing the naive censored-time artifact fixed in `F49-4`).

| Suite | Entries (`ok`) | Censored RMST Suppressed | Across-Site (`ctx -> q`) Max `prop R²` | Across-Site (`ctx -> q`) Max `cate R²` | Within-Ctx 5-Fold OOF Max `prop R²` | Within-Ctx 5-Fold OOF Max `cate R²` | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| `adv_r1_sealed` (`R1 v2`) | 14 (14) | 4 | +0.4085 | +0.1844 | +0.3989 | +0.2137 | Repeated-template wording (familiar surface signal present) |
| `adv_r2_sealed` (`R2 v2`) | 12 (12) | 2 | +0.9792 | +0.9960 | +0.9781 | +0.9955 | Repeated-template wording (high surface predictability) |
| `adv_power_sealed` (`Power v2`) | 12 (12) | 4 | +0.5456 | +0.4665 | +0.5361 | +0.4375 | Repeated-template wording (moderate surface predictability) |
| `adv_r3_sealed` (`R3 v1`) | 8 (8) | 2 | +0.1934 | -0.0006 | +0.6840 | +0.7580 | Unseen Site B collapses cross-site CATE (`<= -0.0006`); within-Site-A surface structure remains |
| `adv_r4_sealed` (`R4 v1`) | 6 (6) | 4 | **-0.0034** | **+0.0016** | **-0.0021** | **-0.0002** | **Both within-ctx AND across-site surface shortcuts fully collapsed to chance** |

---

## 5. Complete Per-Law `sealed_eval` Table (`v35_default`, All 29 Locked Laws)

| Suite | Law ID | Type | Regime | Draw 0 (`v35_default`) | Draw 1 (`v35_default`) |
|---|---|---|---|---|---|
| `adv_r1_sealed` | `adv01_ehr_cadence_shift_multimodal_bin` | binary | `adequately_powered_hte` | `ate=+0.066` (true `+0.045`, cov 1/1, `r=0.704`, `P/F=0.843`) | `ate=+0.004` (true `+0.045`, cov 1/1, `r=0.718`, `P/F=0.758`) |
| `adv_r1_sealed` | `adv02_ehr_structured_mar_nomanual_cont` | continuous | `adequately_powered_hte` | `ate=-0.347` (true `-0.348`, cov 1/1, `r=0.696`, `P/F=0.798`) | `ate=-0.302` (true `-0.348`, cov 1/1, `r=0.729`, `P/F=0.702`) |
| `adv_r1_sealed` | `adv03_cross_modal_3way_interaction_bin` | binary | `underpowered_hte` | `ate=-0.055` (true `-0.021`, cov 1/1, `a=0.0`, `P/F=1.000`) | `ate=-0.041` (true `-0.021`, cov 1/1, `a=0.0`, `P/F=1.000`) |
| `adv_r1_sealed` | `adv04_copy_forward_late_onset_text_bin` | binary | `underpowered_hte` | `ate=-0.004` (true `-0.044`, cov 1/1, `a=0.0`, `P/F=1.000`) | `ate=+0.034` (true `-0.044`, cov 1/1, `a=0.0`, `P/F=1.000`) |
| `adv_r1_sealed` | `adv05_informative_censoring_rmst_multimodal` | rmst | `underpowered_hte` | `ate=-25.45` (true `-19.32`, cov 1/1, `a=0.0`, `P/F=1.000`) | `ate=-15.51` (true `-19.32`, cov 1/1, `r=0.659`, `P/F=0.780`) |
| `adv_r1_sealed` | `adv06_rmst_subgroup_support_trap` | rmst | `partial_id_stress` | **RELEASED**: `ate=-19.28` (true `-28.50`, cov 1/1, `r=0.631`) | **RELEASED**: `ate=-7.76` (true `-28.50`, **cov 0/0**, `r=0.700`) |
| `adv_r1_sealed` | `adv07_outlier_artifacts_nonlinear_thresholds_cont` | continuous | `adequately_powered_hte` | `ate=-0.255` (true `-0.214`, cov 1/1, `r=0.818`, `P/F=0.602`) | `ate=-0.176` (true `-0.214`, cov 1/1, `r=0.843`, `P/F=0.639`) |
| `adv_r1_sealed` | `adv08_messy_multimodal_true_null_bin` | binary | `null` | `ate=-0.033` (true `0`, cov 1/1, `a=0.0`, `sd<1e-16`) | `ate=-0.058` (true `0`, **cov 0/0**, `a=0.0`, `sd<1e-16`) |
| `adv_r2_sealed` | `r2_01_midhistory_crisis_recovery_text_bin` | binary | `adequately_powered_hte` | `ate=+0.104` (true `+0.025`, cov 1/0, `r=0.912`, `P/F=0.908`) | `ate=+0.012` (true `+0.025`, cov 1/1, `r=0.915`, `P/F=0.703`) |
| `adv_r2_sealed` | `r2_02_strong_indication_weak_overlap_bin` | binary | `adequately_powered_hte` | **ABST (FP)** positivity (`M=[-0.32,+0.68]` cov `-0.057`) | `ate=-0.024` (true `-0.057`, cov 1/1, `a=0.0`, `P/F=1.000`) |
| `adv_r2_sealed` | `r2_03_delayed_separation_nonlinear_rmst` | rmst | `adequately_powered_hte` | `ate=+3.15` (true `+2.64`, cov 1/1, `r=0.862`, `P/F=0.673`) | `ate=+3.02` (true `+2.64`, cov 1/1, `r=0.947`, `P/F=0.466`) |
| `adv_r2_sealed` | `r2_04_prognostic_3way_copyforward_null_bin` | binary | `null` | `ate=-0.125` (true `0`, **cov 0/0**, `a=0.0`, `sd<1e-16`) | `ate=-0.145` (true `0`, **cov 0/0**, `a=0.0`, `sd<1e-16`) |
| `adv_r2_sealed` | `r2_05_same_unit_prose_cross_modal_skew_cont` | continuous | `adequately_powered_hte` | `ate=+0.979` (true `+0.662`, cov 1/1, `r=0.878`, `P/F=0.494`) | `ate=+0.871` (true `+0.662`, cov 1/0, `r=0.924`, `P/F=0.444`) |
| `adv_r2_sealed` | `r2_06_text_contraindication_positivity_trap_bin` | binary | `partial_id_stress` | **ABST** positivity (`M=[-0.54,+0.46]` cov `-0.019`) | **ABST** positivity (`M=[-0.54,+0.46]` cov `-0.019`) |
| `adv_power_sealed` | `pwr01a_cross_modal_3way_bin_underpowered` | binary | `underpowered_hte` | `ate=+0.085` (true `+0.042`, cov 1/1, `a=0.0`, `P/F=1.000`) | `ate=+0.027` (true `+0.042`, cov 1/1, `r=0.157`, `P/F=1.288`) |
| `adv_power_sealed` | `pwr01b_cross_modal_3way_bin_powered` | binary | `adequately_powered_hte` | `ate=+0.048` (true `+0.062`, cov 1/0, `r=0.892`, `P/F=0.563`) | `ate=+0.075` (true `+0.062`, cov 1/1, `r=0.833`, `P/F=0.577`) |
| `adv_power_sealed` | `pwr02a_messy_notes_cont_underpowered` | continuous | `underpowered_hte` | `ate=+0.381` (true `+0.444`, cov 1/1, `a=0.0`, `P/F=1.000`) | `ate=+0.588` (true `+0.444`, cov 1/1, `a=0.0`, `P/F=1.000`) |
| `adv_power_sealed` | `pwr02b_messy_notes_cont_powered` | continuous | `adequately_powered_hte` | `ate=+0.750` (true `+0.428`, **cov 0/0**, `r=0.956`, `P/F=0.351`) | `ate=+0.427` (true `+0.428`, cov 1/1, `r=0.937`, `P/F=0.365`) |
| `adv_power_sealed` | `pwr03a_informative_rmst_underpowered` | rmst | `underpowered_hte` | `ate=+34.10` (true `+14.23`, cov 1/1, `a=0.0`, `P/F=1.000`) | `ate=-8.52` (true `+14.23`, cov 1/1, `a=0.0`, `P/F=1.000`) |
| `adv_power_sealed` | `pwr03b_informative_rmst_powered` | rmst | `adequately_powered_hte` | `ate=+13.87` (true `+13.80`, cov 1/1, `r=0.962`, `P/F=0.272`) | `ate=+10.17` (true `+13.80`, cov 1/1, `r=0.961`, `P/F=0.305`) |
| `adv_r3_sealed` | `r3_01_unseen_site_notes_only_hte_bin` | binary | `adequately_powered_hte` | `ate=-0.021` (true `-0.038`, cov 1/1, `r=0.644`, `P/F=0.855`) | `ate=-0.075` (true `-0.038`, cov 1/1, `r=0.670`, `P/F=0.798`) |
| `adv_r3_sealed` | `r3_02_unseen_site_copyforward_late_null_bin` | binary | `null` | `ate=-0.116` (true `0`, **cov 0/0**, `a=0.0`, `sd<1e-16`) | `ate=-0.111` (true `0`, **cov 0/0**, `a=0.0`, `sd=0.0`) |
| `adv_r3_sealed` | `r3_03_partial_notes_informative_presence_cross_modal_bin` | binary | `adequately_powered_hte` | `ate=-0.020` (true `-0.039`, cov 1/1, `r=0.841`, `P/F=0.576`) | `ate=-0.032` (true `-0.039`, cov 1/1, `r=0.808`, `P/F=0.598`) |
| `adv_r3_sealed` | `r3_04_unseen_site_informative_rmst_multimodal` | rmst | `adequately_powered_hte` | `ate=-10.88` (true `-10.02`, cov 1/1, `a=0.0`, `P/F=1.000`) | `ate=+3.03` (true `-10.02`, cov 1/0, `r=0.641`, `P/F=0.800`) |
| `adv_r4_sealed` | `r4_01_indep_confounded_null_rand_surface_bin` | binary | `null_cate` | `ate=-0.138` (true `0`, **cov 0/0**, `a=0.0`, `sd<1e-16`) | `ate=-0.237` (true `0`, **cov 0/0**, `a=0.0`, `sd<1e-16`) |
| `adv_r4_sealed` | `r4_02_positivity_jittered_mixed_trap_cont` | continuous | `partial_id_stress` | **ABST** positivity (`M=None`, unbounded cont.) | **ABST** positivity (`M=None`, unbounded cont.) |
| `adv_r4_sealed` | `r4_03_positivity_sparse_positive_control_cont` | continuous | `adequately_powered_hte` | `ate=+0.389` (true `+0.465`, cov 1/1, `r=0.884`, `P/F=0.498`) | `ate=+0.279` (true `+0.465`, **cov 0/0**, `r=0.909`, `P/F=0.445`) |
| `adv_r4_sealed` | `r4_04_rmst_late_horizon_followup_trap` | rmst | `partial_id_stress` | **RELEASED**: `ate=+16.19` (true `+8.51`, cov 1/1, `a=0.0`) | **ABST** follow-up (`M=[-195.8,+211.7]` cov `+8.51`) |
| `adv_r4_sealed` | `r4_05_rmst_late_censoring_positive_control` | rmst | `adequately_powered_hte` | `ate=+22.86` (true `+14.58`, cov 1/1, `r=0.777`, `P/F=0.655`) | `ate=+15.26` (true `+14.58`, cov 1/1, `r=0.720`, `P/F=0.745`) |

*Legend:* `cov X/Y` denotes `ate_cov_pop / ate_cov_query` (`1` = 95% CI covers target, `0` = misses).

---

## 6. Verbatim Cryptographic Provenance (`docs/swarm/results_final_sealed_eval_5ba62876.json`)

- **Artifact SHA-256:** `135e6a7af136f62baa7fc3db3a422b5ca68db9c9abcc59bfeaffbd6d61f51678`
- **Frozen Git HEAD:** `5ba628768fb2d8e34a306a9cd50d769fca9296a1` (`git_dirty = false`, `git_diff_sha256 = "clean"`, `untracked_files_sha256 = "none"`)
- **Worktree Content SHA-256:** `029fc6594ea812af46538a67c2b079c3828c3f623bfbceac82c461527d1075dd`
- **Locked Benchmark Manifests (`sealed_eval_estimator_runs: 1` each — permanently retired):**
  - `R1 v2`:
    - `r1_manifest_sha256`: `1997abde0cafc7c67dca34565502ff894c3b1199337832730c3d771024396e98`
    - `r1_generator_sha256`: `f66e233d8e8a4d206416939b9f362c60798c9b8f30b6093efdd842d8559b287e`
  - `R2 v2`:
    - `r2_manifest_sha256`: `0e91b86fbbfbfa11939c3e3c7e94b570fbae819ec68d3ba82cda1cef660f1dc1`
    - `r2_generator_sha256`: `4fc2097dfbe1af172d693e083a84f176d6500fc020a5e3bc95d4b606fbadb444`
    - `r2_scorer_sha256`: `9c6c59f912b14f133412ef84e941e6f813fba82f9b28db79951ad6ee4dea61e6`
  - `Power v2`:
    - `power_manifest_sha256`: `267f8f4a0db97c418fa91407892de4273d035894fe20c1c3854d36c5f9a14731`
    - `power_generator_sha256`: `08ff6637fe619e227c7795990394cdb8095ae33a4d5f16bc8bc9b5532bbb64e9`
  - `R3 v1` (scorer-updated by `F49-4`; generator unchanged):
    - `r3_manifest_sha256`: `b55421c04722a1a841597c0a0add8e4636e0b64ecf71fc3121adcf4bc60bf8f0`
    - `r3_generator_sha256`: `b18673c98bf66847db2035a143bc54f0fb65402bfcaef1d31bf6a715a0d0488b`
    - `r3_scorer_sha256`: `b49bafaa3ef05fbc647d1d33402a9ae9b70469ab93548cf11721516035f987cc`
  - `R4 v1`:
    - `r4_manifest_sha256`: `c8e19a7095a84b8b4baf9066f8dc49753a294c6ddd8fd2b9fc2bd4cec8531ee7`
    - `r4_generator_sha256`: `d7efd42a919ab295c0929f87838e069b51c8fa5428004a5b137b12fb967ffa56`
    - `r4_scorer_sha256`: `b49bafaa3ef05fbc647d1d33402a9ae9b70469ab93548cf11721516035f987cc`
- **Local Clinical Encoder (`TinyOncBERT`, `tinyoncbert_6l_384d`):**
  - `weights_sha256`: `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd`
  - `tokenizer_sha256`: `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f`

---

## 7. Errata Addendum (2026-12-23, Post-Astra `0b017be1` Audit)

The sealed evaluation artifact (`docs/swarm/results_final_sealed_eval_5ba62876.json`, `sha256 = 135e6a7af136f62baa7fc3db3a422b5ca68db9c9abcc59bfeaffbd6d61f51678`) and all five retired suites remain **unchanged** (`sealed_eval_estimator_runs = 1`, zero re-runs). The following exact clarifications and corrections are programmatically verified in `docs/swarm/results_astra_0b017be1_audit_verification.json` (`sha256 = 1d4d8978ff2d693710191a40ce53bf25b348291912559edf593333218f4e5b11`) at clean remediation HEAD `73f13941d6af1d0c7d1fdfe298c1eebf21693ee1`:

1. **Exact Compatible Bounds on Retired `r4_04` (§2.1):** Because `adversarial_healthcare_r4_dgps.py` reused a single uniform draw $u_c$ in decreasing $C_{\text{smooth}}(u_c)$ and increasing $C_{\text{wall}}(u_c)$, attainable censoring in the trapped subgroup terminates at their intersection (`293.96–297.54d`, median `294.64d`) rather than `0.82 H = 299.3d`. Exact compatible population ranges absent survival-tail assumptions are **`[-1.761, +9.016]` days** (`sealed_eval`, vs stored `[-1.106, +8.947]`) and **`[-1.813, +9.140]` days** (`dev`, vs stored `[-1.146, +9.071]`). On `r4_04 d0`, the released interval `[+2.72, +29.66]` excludes negative data-compatible contrasts (even the sign depends on extrapolation). For `adv06`, compatible ranges are **`[-37.874, -17.178]`** (`sealed_eval`, subgroup share `37.7%`) and **`[-18.659, -2.524]`** (`dev`, `20.1%`).
2. **`r4_02` Continuous Outcome Domain Clarification (§2.2):** Section 2/5 previously labeled `r4_02` "unbounded continuous." In the simulator, `r4_02` is bounded within `[-3.5, 5.5]` (`truth.metadata["outcome_domain_bounds"]`), but that domain is **withheld from the estimator**. Withholding a numeric Manski bound is therefore due to **continuous domain unknown to the estimator**, not absence of a finite simulator range (3 bounded abstentions + 2 continuous abstentions with no estimator-supplied domain).
3. **Overall Identifiable Coverage, Conditional Denominators & CATE Amplitude Shrinkage (§3.1–§3.2):**
   - Across all `49` released identifiable studies (`v35_default`), population CI coverage is **`40/49`** (`27/29` powered, `12/12` underpowered, `1/8` null) and query-mean CI coverage is **`36/49`**. On `null`, `24/24` rows represent `8` matched null studies (flat CATE `8/8`, yet `7/8` default ATE intervals exclude `0`).
   - Reported mean `ITE r` excludes constant predictions (`pred_cate_sd == 0`): exact `(defined / released)` denominators are **`27/29`** (`v35_default`), **`22/25`** (`v35_mil_t1_sl_m3`), **`23/25`** (`v35_mil_t1_sl_repr_m3`) on `adequately_powered_hte`, and only **`2/12`**, **`3/12`**, **`2/12`** on `underpowered_hte` (`10/12` default underpowered draws predict constant CATE).
   - High powered ranking coexists with substantial amplitude shrinkage: on `adequately_powered_hte` (`v35_default`, `n=29`), median `pred_cate_sd / true_cate_sd = 0.5771` (`13/29 < 0.50`) and median calibration slope among the `27` defined draws is `1.3095` (e.g., `r2_01 d0`: `ITE r = 0.912`, `pred_cate_sd = 0.0261` vs `true_cate_sd = 0.2164`, slope `7.55`, `cate_r2 = 0.042`).
4. **Matched Note-Bearing Comparisons & Unconditional MIL Weight Medians (§3.3):**
   - Strictly matching the `25` released note-bearing `adequately_powered_hte` studies yields **`24/25`** population hits across all three methods (`37/45` across all `45` matched note-bearing identifiable studies), with mean `PEHE/flat = 0.640` (`v35_default`) vs `0.653` (`v35_mil_t1_sl_m3`) vs `0.648` (`v35_mil_t1_sl_repr_m3`).
   - Because `5ba62876` omitted simplex coefficients `<= 1e-5`, Section 3's MIL weight medians conditioned on nonzero exports (`32/48` prop, `23/66` eligible arm stacks, `40/48` or `39/48` cate). Counting unreported terms in eligible stacks as `0.0` (excluding ineligible RMST outcome arms), exact **unconditional** medians are:
     - `v35_mil_t1_sl_m3`: `prop = 0.0069` (`32/48 > 0`), `arm = 0.0000` (`23/66 > 0`), `cate = 0.0962` (`40/48 > 0`).
     - `v35_mil_t1_sl_repr_m3`: `prop = 0.0071` (`32/48 > 0`), `arm = 0.0000` (`23/66 > 0`), `cate = 0.0933` (`39/48 > 0`).
5. **Surface-Control Scope (§4):** Section 4's collapse on `adv_r4_sealed` applies strictly to the five word-length/sentence-length surface families. As shown by Astra Check 7 and reproduced via `benchmarks/swarm_bench_v1/tokenizer_surface_controls.py` on `r4_01 dev` (`d0 -> d1`), weight-free/ID-free `(word_len, subtoken_pieces)` features from `TinyOncBERT`'s `tokenizer.json` recover familiar-site concepts at AUROC `0.9773 / 0.9339 / 0.8975` (collapsing to `0.5000` on unseen Site B).
6. **`adv05` Multi-Draw Prose & Concurrent Shard Wall-Time Accounting (§5.1, §5.3):**
   - In `docs/swarm/response_to_astra_4915faa0_audit_2026-12-23.md`, `-3.28 ± 1.44d` (SE of mean) is the paired `v35_default - oracle_AIPCW` difference across **all 12 draws** (`d0..11`); draws `2..11` alone give **`-1.65 ± 1.06d`**, and `oracle_G` substitution shifts non-neural estimates by mean `+1.22d` across a wide draw-level range of `[-6.11, +13.69d]`.
   - In Section 1's shard table, `803.22` minutes is the **sum of concurrent shard elapsed wall-minutes** (`333.21m` across shards on GPU 0 + `470.01m` across shards on GPU 1) running concurrently inside a **`221.15`-minute** calendar window (`11:45:24` EST freeze to `15:26:32` EST JSON completion) — NOT exclusive GPU-minutes.

