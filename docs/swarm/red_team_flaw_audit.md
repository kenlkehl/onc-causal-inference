# Adversarial Red-Team Flaw Audit: Iteration 1 (`swarm_bench_v1`, `featurizer.py`, `unified.py`) & Honest Blueprint for Iteration 2

**Auditor:** `@red-team` (Independent Adversarial Auditor — strictly read-only on all code/benchmarks; `/data1/ken/pcori_dev/fm_heldout/` untouched)  
**Audited Baseline:** Branch `swarm/bounds-and-hillclimb` @ commit `d51adcd` / frozen Iteration 1 code `485bc1d`  
**Audited Artifacts:**
- Benchmark suite: [`dgp_core.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/dgp_core.py), [`tier1_dev.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/tier1_dev.py), [`tier2_locked.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/tier2_locked.py), [`metrics.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/metrics.py), [`anti_cheating.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/anti_cheating.py), [`schema.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/schema.py)
- Pipelines: [`unified.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py) (**4,338 lines / 201 KB**), [`featurizer.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/featurizer.py) (**2,743 lines / 103 KB**), [`engine_semiparam.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/engine_semiparam.py) (3,645 lines), [`engine_nonlinear.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/engine_nonlinear.py) (2,516 lines)
- Evaluation results: [`results_tier2_locked.json`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/results_tier2_locked.json), [`results_tier3_external_oci.json`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/results_tier3_external_oci.json), [`final_hillclimb_and_bounds_report.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/final_hillclimb_and_bounds_report.md)

---

## Executive Verdict (Brutally Honest Answer to the User's Question)

**Did Iteration 1 accidentally lock into shared templates or quietly overfit/overengineer like the first PFN attempt?**

**Yes — in two concrete, subtle ways that Tier 1 & Tier 2 masked and external Tier 3 exposed:**

1. **We did NOT commit the PFN's crude cheating (sign/placement memorization or covariate-only correlation shortcuts),** and the core decoupled semiparametric design (`Block-FWL + TMLE + orthogonal R/DR CATE + pooled midpoint`) genuinely generalized zero-shot to 2-way XOR (`HetSkill 0.75–0.85`), Lexicon B multimodal rescue (`0.78`), and real-style OCI LLM notes (`+0.514` on `llm_eval`).
2. **HOWEVER, `swarm_bench_v1` (Tier 1 & Tier 2) quietly shared a surprisingly narrow template & high-SNR bubble:**
   - Tier 1 and Tier 2 called the **exact same `simulate_longitudinal_cohort()` backbone** with identical 4 labs, 2 vitals, 1 PRO, 4 static binary findings stated verbatim on visit 0 & last visit, `<label>[:|=|is|at] {val}` regex-friendly lab templates, dead `finding_uncertain` code, **0 pure notes-only studies** (pristine float64 `labs/vitals/pros` handed over in *every* text study!), and a **silently broken collider** in `T2_long_nadir_burst_collider` (`latent_access` is never wired into `Y`!).
   - Every single Tier 1 and Tier 2 null study (`3/3` in Tier 2) was an **easy-nuisance, zero-missingness, `n=1500, p=32` binary tabular study** (`AUROC_ratio = 0.96–0.99`), with **0 continuous nulls, 0 text/longitudinal nulls, 0 missingness/residual-confounding nulls, and 0 low-ESS nulls**.
   - Non-null binary CATE SDs in Tier 2 (`0.147–0.184`) were **2× larger (4× higher SNR $\sigma_\tau^2$)** than realistic oncology cohorts in Tier 3 (`0.049–0.092`).
3. **AND `oci/swarm_pipeline/unified.py` grew into a 4,338-line (201 KB) kitchen-sink overfit to Tier 1 Dev:**
   - It literally pasted **both** Phase 2 engines side by side (~450 model fits per study, 25–35 correlated CATE experts, 30+ Tier-1-tuned magic `p`/`n` cliff thresholds like `p <= 32`, `p <= 48`, `n_tr >= 1600`).
   - Worse, it **silently dropped `engine_nonlinear.py`'s actual Leave-One-Fold-Out CV (`LOFO-CV`)** while keeping the misleading comment `# LOFO-CV composite R+DR + honest JS gate` (`unified.py:4288`), introducing **severe post-selection in-sample double-dipping** across ~30 CATE experts!
   - **Smoking-Gun Report Correction:** [`final_hillclimb_and_bounds_report.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/final_hillclimb_and_bounds_report.md) misdiagnosed `unified`'s catastrophic `LSlp = -3.47 / AUR = 0.026` outlier on `oci_val_long_aml02_null` as *"unconstrained 2-parameter IPW logistic recalibration allowing $b < 0$"*. **That diagnosis is factually FALSE** — `unified.py:2525` *already* constrained `a1 in [0.40, 2.40]`, and `PlattRecalibration.fit` *already* rejected `slope <= 0.0` (`oci/utils/calibration.py:338`). The **actual** cause proven by the JSON logs was **double-dipped false heterogeneity (`pred_cate_sd = 0.0584`) overpowering the weak midpoint (`SD(b) ≈ 0.025`) in Theorem 3.2 reconstruction $\hat\mu_1 = \hat b + \frac{1}{2}\hat\tau$, inverting `arm1` (`arm1_auroc = 0.371`, `arm1_cal_slope_logit = -9.3185`) while `arm0` stayed positive (`arm0_auroc = 0.6466`, `arm0_cal_slope_logit = +2.3777`)!**

---

## 1. Ranked Structural Flaws Found (Severity P0–P2)

### P0-1 [CRITICAL]: In-Sample Double-Dipping in `unified.py`'s CATE Stacker + Misdiagnosed `aml02_null` Inversion

- **Exact Locations:** [`unified.py:2570-2764`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L2570-L2764) (`_calibrate_and_stack_cate`), misleading comment at [`unified.py:4288`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L4288); contrast with real LOFO-CV in [`engine_nonlinear.py:2291-2339`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/engine_nonlinear.py#L2291-L2339) and already-bounded calibration at [`unified.py:2525`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L2525).
- **What Is Broken:**
  1. `unified.py` runs **22 distinct `_reg_cate` call sites** (`L3756–4039`), registering **25–35 correlated CATE experts** on multimodal/longitudinal studies (3× more than `engine_semiparam.py`).
  2. Inside `_calibrate_and_stack_cate`, it (a) screens all `M` experts by `z_c > tau_cand` (`L2657`) on `D_oof`, (b) fits per-expert slopes `a_c = num / den` (`L2659`) on `D_oof`, (c) solves the convex simplex QP `w_p` (`L2674–2706`) on the **exact same `D_oof`**, and (d) computes the final ensemble gate `z_ens = num_ens / se_ens` and `a_oof` (`L2715–2735`) **in-sample on the exact same `D_oof` rows**! There is **zero leave-one-fold-out cross-validation** in `_calibrate_and_stack_cate` despite line 4288 calling it `LOFO-CV`.
- **Empirical Proof (`results_tier2_locked.json` & `results_tier3_external_oci.json`):**
  - On **every single low-ESS or realistic-SNR clinical cohort**, `unified` catastrophically under-shrank compared to its own parents and baseline:
    - `oci_llm_glioma_q05_v030` (`ESS=286`): `unified HetSkill = -0.435` vs `semiparam = -0.070`, `nonlinear = +0.014`, `crossfit_dr_ridge = +0.097`.
    - `oci_complex_epistatic_bladder` (`ESS=227`): `unified = -0.578` vs `semiparam = -0.195`, `nonlinear = -0.254`, `crossfit_dr_ridge = 0.000`.
    - `oci_val_long_dlbcl01_pos` (`ESS=393`): `unified = -0.167` vs **all three others `0.000`**.
    - `t2_rare_imb_cloglog` (`ESS=473`): `unified = -0.059` vs **all three others `0.000`**.
  - On `oci_val_long_aml02_null` (30-note exact null):
    - `semiparam`: `NullSD = 0.0000`, `arm0_auroc = 0.6519`, `arm1_auroc = 0.6519`.
    - `nonlinear` (true LOFO-CV!): `NullSD = 0.0011`, `arm0_auroc = 0.6643`, `arm1_auroc = 0.6642`, `LSlp = +2.32 / +2.69`.
    - **`unified`**: double-dipped false heterogeneity `NullSD = 0.0584` slipped past the gate with negative correlation to baseline risk; because $\frac{1}{2}\mathrm{SD}(\hat\tau) = 0.0292 > \mathrm{SD}(\hat b) \approx 0.025$, $\hat\mu_0 = \hat b - \frac{1}{2}\hat\tau$ stayed positive (`arm0_pred_sd = 0.0491, arm0_auroc = 0.6466, arm0_cal_slope_logit = +2.3777`), whereas $\hat\mu_1 = \hat b + \frac{1}{2}\hat\tau$ **collapsed and inverted** (`arm1_pred_sd = 0.0123, arm1_auroc = 0.3710, arm1_cal_slope_logit = -9.3185`)!
  - Adding `b >= 0` to `_calibrate_and_reconstruct_arms` (as Iteration 1's report recommended) would have been a **100% no-op** because `bounds=[(-3.0, 3.0), (0.40, 2.40)]` (`unified.py:2525`) already enforced $b \ge 0.40$!

---

### P0-2 [CRITICAL]: Residual Confounding Leakage into R-Learner CATE & the `M_eff` Self-Defeating Paradox

- **Exact Locations:** [`unified.py:2609-2624`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L2609-L2624) (`m_eff` / `rad_eff`), [`unified.py:3680-3700`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L3680-L3700).
- **What Is Broken:**
  1. As `@theorist` proves in Theorem 1.1 of `iteration2_theory_addendum.md`, under imperfect nuisances $(\hat e - e, \hat m - m)$ on a true null ($\tau \equiv 0$), the R-learner target equals $g_R^*(w) = \frac{u(w)\delta_m(w)}{v(w) + u(w)^2} \ne \text{const}$ — a deterministic heterogeneous surface that strictly reduces OOF R-loss across every fold (`oci_cont_null`: `ATE_bias = -0.21 SD`, `NullSD = 0.139` for `unified`, `0.135` for `semiparam`, `0.100` for `nonlinear`, `0.040` for `crossfit_dr_ridge`).
  2. **The `M_eff` Paradox (`unified.py:2610-2623`):** `unified.py` scales its null-gate threshold by `rad_eff = sqrt(2 * log(max(m_eff / 2.5, 1.0)))` under the assumption that under $H_0$ experts fit independent noise (high `m_eff`). **Under residual confounding on $H_0$, ALL 30 experts align on the exact same bias surface $g_R^*(w)$**, collapsing `m_eff` toward `1–2.5` and driving **`rad_eff → 0.000`** — *automatically lowering `tau_gate` to its bare minimum (`1.60 / 1.75`) right when residual confounding is worst!* Moreover, dividing `m_eff` by the magic constant `2.5` zeros out `rad_eff` whenever `m_eff <= 2.5`.
  3. **Zero Nuisance-Orthogonality Check & Zero OOF Arm-Coherence Guard:** `unified.py` never tests whether $(\hat e, \hat m)$ retain predictable nonlinear residual structure before Stage 4, and never verifies whether reconstructing $(\hat b - \frac{1}{2}\hat\tau, \hat b + \frac{1}{2}\hat\tau)$ actually improves (rather than degrades/inverts) OOF factual arm log-loss relative to calibrated $(\hat b, \hat b)$.

---

### P0-3 [CRITICAL]: Systematic ATE SE Underestimation (23–33% Below True EIF SE) & CI Coverage Collapse (`97.3% → 81.8% → 68.8%`)

- **Exact Locations:** [`unified.py:3526-3532`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L3526-L3532) (`eta_clip`), [`unified.py:4270-4286`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L4270-L4286) (`ate_se_s`), [`schema.py:166-169`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/schema.py#L166-L169) (fixed Gaussian `1.96` multiplier).
- **What Is Broken:**
  1. **Aggressive Propensity Clipping Truncates True IPW Variance:** `eta_clip = clip(0.8 / sqrt(max(n, 100)), 0.02, 0.05)` (`L3529`) clips $\hat e \in [0.028, 0.972]$ at `n=800` and `[0.05, 0.95]` at `n <= 256`. Combined with L2 shrinkage of $\hat e$ toward `0.5`, this systematically **underestimates `ate_se_reported` by 15–33% relative to true `ate_eif_se`** on every low-ESS study:
     - `oci_complex_nonparam_breast` (`ESS=249`): `rep_SE = 0.034` vs `eif_SE = 0.051` (**-33%**, missed CI!)
     - `oci_complex_epistatic_bladder` (`ESS=227`): `rep_SE = 0.034` vs `eif_SE = 0.049` (**-31%**)
     - `oci_complex_dense_liver` (`ESS=209`): `rep_SE = 0.036` vs `eif_SE = 0.051` (**-29%**)
     - `oci_llm_glioma_q05_v030` (`ESS=286`): `rep_SE = 0.037` vs `eif_SE = 0.049` (**-24%**)
     - `oci_complex_composite_bladder` (`ESS=201`): `rep_SE = 0.031` vs `eif_SE = 0.040` (**-23%**)
     - `t2_rff_rat_n500` (`ESS=255`): `rep_SE = 0.041` vs `eif_SE = 0.049` (**-16%**)
     - `t2_near_pos_cloglog` (`ESS=360`): `rep_SE = 0.035` vs `eif_SE = 0.041` (**-15%**)
  2. **Naive Plug-In Gaussian Wald SE (`L4285`):** `sqrt(var(phi_i, ddof=1) / n)` uses fixed `z = 1.96`, ignoring cross-fold nuisance dispersion $\widehat V_{\text{fold}}$, IPW/heavy-tail kurtosis ($\nu_{\text{eff}}$), and in-sample TMLE fluctuation optimism (`_tmle_continuous_arm` uses Hajek denominator `sum(w)` at `L2456` while `phi_i` uses Horvitz–Thompson `A / e_oof` at `L4282`).
  3. **Why Tier 1 Hid This (`97.3%` coverage):** Tier 1 had mild overlap (`prop_clip = (0.04, 0.96)`), large `n = 1500–4000`, Gaussian noise, and no representation-limited text confounding. Coverage collapsed immediately once real overlap/heavy tails/text hit (`81.8%` Tier 2, `68.8%` Tier 3).

---

### P0-4 [CRITICAL]: `swarm_bench_v1` Shared Longitudinal/Text Template Grammar, Zero Pure Notes-Only Studies, and Broken Collider

- **Exact Locations:** [`dgp_core.py:534-756`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/dgp_core.py#L534-L756) (`simulate_longitudinal_cohort`), [`tier1_dev.py:36-81`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/tier1_dev.py#L36-L81), [`tier2_locked.py:62-108, 480-575`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/tier2_locked.py#L62-L108) (line refs @ commit `d51adcd`; shifted slightly in uncommitted RMST edits).
- **What Was Accidentally Locked In Across Tier 1 AND Tier 2:**
  1. **Identical Backbone Function (`simulate_longitudinal_cohort`):** Both tiers share the exact same 4 labs (`creatinine, hemoglobin, albumin, ldh`), 2 vitals (`weight_kg, ecog`), 1 PRO (`fatigue`), 4 binary findings (`brain_mets, neuropathy, biomarker_pos, prior_plat`), identical latent Gaussian factor loadings, identical spike pulse, and identical visit-rendering loop.
  2. **Zero Pure Notes-Only Studies (`0 / 59` studies across Tier 1 + Tier 2!):** Even in studies labeled `modality="longitudinal_text_only"` (`T1_text_negation_distractor`, `T2_text_lexicon_b_negation`, `T2_long_nadir_burst_collider`), `dgp_core.py` hands the estimator **pristine, zero-missingness float64 `labs`, `vitals`, and `pros` arrays on every single visit**! Every numeric confounder (`cr_recency60`, `hgb_nadir`, `alb_recency60`, `ldh_recency60`) was handed on a silver platter in structured arrays — never forcing text-only extraction!
  3. **Identical Regex-Friendly `<label> [:=is/at] {val}` Note Grammar & 2-Template Binary Findings:**
     - Tier 1 (`"Serum creatinine is {val} mg/dL."`) and Tier 2 (`"SCr={val} (mg/dL)."`, `"CBC Hgb: {val}."`) both put 1–2 label words directly before `:` / `=` / `is` / `at` + `{val}` — matching `featurizer.py`'s lookback regex with **100% deterministic extraction**.
     - Every binary finding has **only 2 verbatim strings per polarity**, is **static across time** (identical on visit 0 and last visit — zero onset/progression/contradiction over time!), and is printed verbatim on **both** first and last visits (`if k_v == 0 or k_v == len(days) - 1`). At `n=1000`, every template repeats 250–500 times verbatim — making lexical TF-IDF look artificially easy compared to real paraphrased oncology notes.
     - **`finding_uncertain` is DEAD CODE** — defined in `ClinicalLexicon` in both tiers and **never rendered once** anywhere in `dgp_core.py`!
  4. **Silently Broken Collider (`T2_long_nadir_burst_collider`):**
     - `tier2_locked.py` packs `latent_access` (`col 14`) and `latent_severity` (`col 15`) into `keys` and comments `burst_14d (9) is a Severity<-Burst->Access collider`, **yet NEVER uses col 14 or col 15 in `prop_fn`, `base_fn`, or `cate_fn`!**
     - Instead, `burst_14d` (`col 9`) enters `prop_fn` directly while `Access` has **zero causal arrow into `Y`**. Thus conditioning on `burst_14d` cannot open a collider path (`A <- Burst <- Access -> Y` does not exist!) — it is merely a benign propensity instrument!

---

### P1-1 [HIGH]: `swarm_bench_v1` Easy-Null Blind Spot, 4× High-SNR Bubble, & Missing Clinical Distributions

- **Exact Locations:** [`tier1_dev.py:114-121, 148-265, 320-340`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/tier1_dev.py#L114-L121), [`tier2_locked.py:173-176, 198-204, 240-325, 675-712`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/benchmarks/swarm_bench_v1/tier2_locked.py#L173-L176).
- **Concrete Benchmark Gaps Exposed by Tier 3:**
  1. **Why Tier 2 Nulls Gave `NullSD = 0.0000` While Tier 3 Nulls Gave `0.058–0.139`:** All `3/3` Tier 2 nulls (`t2_prod_conf_null_pos/rev`, `t2_prog_tree3_null`) — and all Tier 1 nulls — are **clean, zero-missingness, `n=1500, p=32`, high-ESS (`752–992`) binary tabular studies** where `unified`'s exact 2-way product scanner recovers nuisances to `AUROC_ratio = 0.96–0.99` (`|ATE_bias| <= 0.023`). Tier 1 + Tier 2 contain **0 continuous nulls, 0 longitudinal/text nulls, 0 partial-observation/misspecified-nuisance nulls, and 0 low-ESS/small-`n` nulls**!
  2. **4× Inflated Binary CATE SNR Bubble:** Non-null binary `true_cate_sd` in Tier 2 is `0.147–0.184` (continuous `0.61–0.77 SD`), vs. realistic oncology Tier 3 `0.049–0.092` (continuous `0.35–0.44 SD`). High SNR made aggressive 30-expert stacking look artificially safe on Tier 1/2 while collapsing to `-0.43 / -0.58` on realistic-SNR Tier 3 studies.
  3. **Zero Missingness in Non-MAR Studies & Zero True MNAR:** `apply_missing=False` is hardcoded in ALL regular tabular studies in both Tier 1 (`L114-117`) and Tier 2 (`L173-176`) even though `SymmetricTableSpec` supports missingness. `T1_partial_obs_mar` is actually **MCAR** (`miss_rate = 0.25`), and `T2_mar_vis_oracle` is **MAR** — **0 MNAR studies and 0 missingness-indicator causal effects ($M_j \to A, Y$)** exist anywhere in `swarm_bench_v1`!
  4. **Other Missing Realism Axes:**
     - **0 multi-level categorical/ordinal clinical covariates** (stage I–IV, histology, ECOG 0–4, site) and no broad 8–15-variable collinear clinical lab panels (clusters capped at size `1–3`, `dgp_core.py:92`).
     - **Narrow treatment prevalence & smooth overlap:** `target_treat ∈ [0.32, 0.68]` (only one rare study at `0.15–0.28`), `prop_clip = (0.03, 0.97)`, median `kappa_ess = 1.66` (vs Tier 3 `2.30`, max `3.98`), zero structural positivity pockets (`e < 0.01`) or extreme arm imbalance (`P(A=1) ∈ {0.10, 0.90}`).
     - **Narrow `n_ctx` range:** Tier 2 has only `{500, 1000, 1500, 4000}` (only ONE `n=500` study, **0 small cohorts `n = 150–300`**, **0 large cohorts `n = 5,000–20,000`**).
     - **0 right-censored survival / RMST studies** (`schema.py:16` hardcodes `Literal["binary", "continuous"]` with dead unused `event_ctx/horizon` fields).

---

### P1-2 [HIGH]: Massive Kitchen-Sink Bloat (4,338 Lines / 201 KB), Duplicate Modules, & 30+ Tier-1-Overfit Magic Cliffs in `unified.py`

- **Exact Locations:** Entire [`unified.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py) (`4,338` lines, `86` functions, `201,342` bytes).
- **Quantified Bloat & Redundancy:**
  - **~450 model fits per study** (90 propensity + 140 arm outcomes + 150 CATE + 75 midpoint across 5 folds), taking **49s/study at `n=800`** on Tier 3 (and exploding at `n >= 5,000`).
  - **Dead / duplicated code:**
    - `_FallbackFeaturizer` (`L156-320`, **165 lines** of dead duplicate featurizer).
    - **Two parallel pairwise-interaction builders** doing the same job: `_build_symmetric_spline_features` + `_build_all_pairs_features` + `_screen_nonlinear_and_pairs` + `_select_compact_pool` + `_fit_nl_screened_ridge_smooth` (`L1904–2182`) *plus* `_build_screened_interaction_features` (`L1983–2049`) — **345 lines** of duplicated screening!
    - **Six overlapping logistic wrappers** (`L1164–1563`, **400 lines**).
    - **Redundant multi-view + multi-block cloning:** Runs `e_block_fwl` *alongside* 5–7 individual `e_lin_blk_*` views; runs `arm_nl_block` *alongside* `arm_pair_manual`; runs 22 `_reg_cate` sites (`block_fwl_r`, `r_view_*`, `block_screened_r`, `elasticnet_r`, `r_enet_*`, `nl_screened_r`, `r_krbf_*`, `r_kpoly2_*`, `cf_*`, `lgb_r2_*`, `lgb_r4_*`, `lgb_dr_*`, `x_learner_fwl`, `x_lgb`, `x_krbf`, `dina_const_lor`, `dina_lin_*`, `t_plug_nuis`, etc.).
- **Tier-1-Tuned Magic Cliff Thresholds & Subtle Implementation Bugs:**

| Magic Constant / Cliff | Location in `unified.py` | Why It Is Brittle / Tier-1 Overfit |
|---|---|---|
| Hard dim cliffs `p <= 32`, `p > 40`, `p <= 48`, `p <= 80`, `16 <= p_v <= 240`, `p > 200` | `L512, 575, 1189, 1258, 1305, 1448, 1484, 1584, 2866, 2901, 3045, 3091, 3166, 3366, 3767, 4044, 4210` | Mirrors Tier 1's exact tabular widths (`p=24, 32` compact vs `p=80, 120` wide). At `p=49`, `e_nl_block`, `arm_nl_block`, and `arm_pair_manual` **all abruptly shut off**! |
| Hard `n` cliff `n_tr >= 1600` | `L3936` | Turns on depth-4 binary `lgb_r4` exclusively for `n_ctx >= 2000` (literally Tier 1's `n=4000` vs `n=1500`!). |
| 14 binary-vs-continuous CATE gate constants (`2.5, 1.30/1.20, 1.75/1.60, 1.45/1.20, 1.05/1.50, 0.35/0.08, 0.45/2.5, 0.62, 0.45`) | `L2614–2624, 2679, 2733, 2758, 2791` | Hand-tuned on Tier 1's 37 studies; continuous-only `1/rho_bag` de-attenuation with `0.62` floor (`L2738–2760`) is an ad-hoc patch turned off on binary because it hurt Tier 1 binary studies. |
| Binary `w_prec` floor `0.10` (`clip(m*(1-m), 0.10, 0.25)`) | `L3682` | Clamps *every* rare-event patient with `m < 0.113` to identical variance `0.10`, breaking Fisher weighting precisely on rare oncology outcomes! |
| Stage 4 `t_plug_nuis` centering & `cand_ctx_folds` leak | `L3749–3750` | Centers `t_plug_nuis[va_idx]` on **validation** mean (unlike all other candidates centered on `tr_idx`) and copies full-dataset OOF into every fold `k`, distorting `v_bag / v_single`. |
| Unshuffled inner folds `np.arange(sum(m1_m)) % 3` in wide X-learner | `L3768–3769` | Breaks exchangeability if cohort rows are ordered by time, clinic, or outcome. |
| Stage 5 midpoint target mismatch (`tau_tr_for_mid`) | `L4044, L4118, L4232` | Base midpoint models fit `ym_tr` subtracting **linear-only** `tau_tr_k` (`bsr_tr` / `tau_fwl_r_tr`), then stack against `y_mid_oof` subtracting **final nonlinear** `tau_ctx`! On pure 2-way XOR, linear `tau_tr_k ≈ 0` fails to remove CATE before midpoint regression! |

---

### P1-3 [HIGH]: Zero Heavy-Tail Robustness in Continuous Standardization, Nuisances, & R-Pseudo-Outcomes

- **Exact Locations:** [`unified.py:4256-4260`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L4256-L4260) (non-robust `y_std`), [`unified.py:3353-3416, 4160-4207`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L3353-L3416) (100% L2 loss), [`unified.py:3688`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified.py#L3688) (unclipped continuous `y_r`).
- **What Is Broken:**
  - Every single continuous learner in `unified.py` (Ridge, ElasticNet, Nyström Kernel Ridge, LightGBM `objective="regression"`) minimizes **pure L2 loss**. Zero Huber/pseudo-Huber learners exist anywhere in the 4,338 lines!
  - Continuous `Y_ctx` is standardized by non-robust `mean/std` (`L4256–4260`): a single $50\sigma$ outlier (e.g., extreme cost/LDH/LOS) squashes all regular patients near zero and corrupts every L2 penalty scale.
  - Continuous R-learner target `y_r = R_res / safe_W` (`L3688`) is **completely unclipped** (only binary is clipped to `[-30, 30]`), allowing one extreme outlier with small `|A - e|` to dominate `block_fwl_r`, `elasticnet_r`, and `r_krbf`.
  - **Empirical Proof:** Directly caused **3 of 4** Tier 2 CI misses (`t2_cont_t4_hetero`: `+0.212 = 2.6× EIF`; `t2_cont_skew_hetero`: `-0.257 = 3.3× EIF`; `t2_mm_rescue_cont`: `+0.171 = 2.1× EIF`), dropping continuous arm $R^2$ from `0.956` (Tier 1 Gaussian) to `0.487` (`t2_cont_student_hetero`).

---

### P1-4 [HIGH]: Fundamental Clinical & Longitudinal Blind Spots in `oci/swarm_pipeline/featurizer.py`

| Blind Spot | Exact Location in `featurizer.py` | Failure Mechanism on Real / Paraphrased Clinical EHRs |
|---|---|---|
| **1. Post-negation bug on `"ruled out"` & 3-word window truncation** | `L96, L585-618` (commit `d51adcd`: `_PRE_NEG_BIGRAMS`, `neg_remaining = 3`) | `("ruled", "out")` is ONLY in `_PRE_NEG_BIGRAMS`, NEVER `_POST_NEG_WORDS`! On `"Intracranial metastatic lesions ruled out."`, `featurizer.py` leaves `"intracranial"`, `"metastatic"`, `"lesions"` **COMPLETELY AFFIRMED**! And `neg_remaining = 3` expires mid-clause on `"No radiological evidence of acute intracranial hemorrhage or new metastatic brain lesions"`, **affirming `"metastatic brain lesions"`**! Zero uncertainty/hedging (`"possible"`, `"cannot exclude"`) or family/resolved-history scope. |
| **2. Regex `<label> <num>` fragility & synonym fragmentation** | `L61-65, L684-721` (`_extract_note_numeric_mentions`) | Only binds 1–3 words immediately preceding a number. Breaks on narrative phrasing (`"hemoglobin dropped from 11.8 down to 8.4 g/dL"` → skips `11.8`, emits garbage key `"down"=8.4`!), post-value labels (`"8.4 g/dL Hgb"`), and fragments synonyms (`"creatinine"`, `"scr"`, `"cr"`, `"rose"`) into separate single-observation columns — **destroying longitudinal slopes/nadirs** when notes switch phrasing! Spurious dates/cycles/doses/grades (`"cycle 4"`, `"grade 2"`) crowd out the `max_numeric_keys = 32` cap (`L1705`). |
| **3. Recency decay computed relative to `d_last` instead of index `day = 0`** | `L506` (`arg = (d - d_last) * inv_30`) & `L922` (`d - max_nd`) | A lab taken at `day = -290` (with no newer lab) gets identical weight `1.0` to a lab at `day = -1`, failing to measure true index-date recency (`exp(day / tau)` as in `dgp_core.py`). Also splits early/late notes at patient midpoint `t_mid = 0.5*(min_nd + max_nd)` (`L969`) instead of clinical pre-index windows (e.g., `[-30d, 0]` vs `<-30d`), omits CV (`std/|mean|`) & log-scale skewed lab stats, and disables peak-mention features (`max_temporal_peak_features = 0`). |
| **4. Informed-presence cadence / count features bundled into clinical blocks** | `L165-199, L1966-2085` (`_TS_CADENCE_NAMES`, `_NOTE_CADENCE_NAMES`, `note_type__*`) | 30–90 utilization/visit-count/note-length features are mixed directly into protected `longitudinal_ts` and `text_numeric` blocks. When visit bursts are a **collider** (`U_sev -> Burst <- U_acc -> Y`) or a **pure propensity instrument** (site documentation style -> $A$, not $Y$), bundling them into primary blocks opens M-bias paths and collapses overlap (Theorem 1.4)! |
| **5. Lexical TF-IDF synonymy blindness (30-note confounding floor)** | `L553-648, L2005-2380` | `"brain mets"`, `"intracranial lesions"`, `"CNS spread"`, `"cerebral parenchymal disease"` share zero unigrams, bigrams, or 5-char prefixes. At `n=800`, splitting one clinical concept across 5–10 synonyms creates the **+6.8..+9.3 pp ATE confounding floor** seen across *all* lexical methods on `oci_val_long_aml02_null`. |
| **6. Univariate median imputation breaks linear rescue under MAR & conflates "never measured"** | `L1214-1215, L1275-1288, L1987, L2090` | Median-imputing `X_manual` with additive `manual_miss__*` prevents linear/FWL models from capturing $\mathbb{E}[X_j \mid X_{\text{obs}}, M_j=1]$ under correlated MAR. For `longitudinal_ts` / `text_numeric`, `time_since_last` for unmeasured labs is median-imputed, conflating "never ordered" with "measured at median lag". Zero categorical/one-hot encoding support (integer-coded categories treated as numeric median/IQR). |

---

### P1-5 [HIGH]: Scalability Cliffs & Edge-Case Failure Matrix

| Stress Scenario | Failure Behavior in Current `unified.py` + `featurizer.py` | Root Line(s) |
|---|---|---|
| **Small `n` (`n = 100–250`)** | 5-fold outer × 3-fold inner CV leaves `5–15` rows per minority-arm inner fold (frequent single-class skips); `PlattRecalibration(min_rows=30)` silently disables; `arm_nl_block` (`n_a < 18`) returns constants; `LightGBM(min_child_samples>=18)` outputs 0-split constants; `min_df=max(2, 0.01*n)` floods `text_lexical` (`256 > n`); in-sample stacking over 30 CATE experts catastrophically overfits. | `unified.py:2270, 3172, 3511, 3579, 3889`; `featurizer.py:2038` |
| **Large `n` (`n = 5,000–20,000`)** | ~450 fits/study blows up CPU runtime to **20–45 min/study** on multimodal `n=20,000`; `n × n` dense Gram + `cho_factor`/`solve_triangular(L, eye(n))` (`O(n^3)`) triggers whenever `p_act > n` (`L845–862`) or `v > n` (`featurizer.py:1430`); Nyström kernels hardcode `n_landmarks = 60` (`L2784`), severely underfitting smooth nonlinearities at `n = 20,000`. | `unified.py:845–862, 2784`; `featurizer.py:1430` |
| **Extreme Arm Imbalance (`P(A=1) = 0.10` or `0.90`)** | `eta_clip = clip(0.8/sqrt(n), 0.02, 0.05)` (`L3529`) truncates legitimate low propensities (`e ∈ [0.005, 0.05]`), injecting bias AND truncating SE; pooled binary arm stacking (`L3547–3557`) weights 90% on the majority arm and neglects the minority arm; `w_cf` (`L2509`) clips at `[0.03, 0.97]`. | `unified.py:2509, 3529, 3547–3557` |
| **Heavy-Tailed Continuous Outliers** | Non-robust `y_std` (`L4258`), 100% L2 losses, unclipped continuous `y_r = R_res / safe_W` (`L3688`), arbitrary `max_sd = 2.5` (`L2733`). | `unified.py:2733, 3688, 4258` |
| **Correlated Discrete / Categorical Covariates** | Unordered integer categories treated as continuous median/IQR; rare 0/1 dummies standardized to `[-0.14, +7.0]` (high leverage); `_CanonicalTreeAdapter` flips binary cols with `p > 0.5`; skewed clinical counts with `IQR == 0` lose ordinal resolution. | `featurizer.py:1214–1268`; `unified.py:401–405` |
| **High Missingness (40–80% MAR/MNAR)** | Univariate median imputation prevents linear conditional-expectation rescue; `time_since_last` median imputation conflates unobserved vs median-lagged labs. | `featurizer.py:1214–1215, 1987, 2090` |
| **Right-Censored Survival / RMST** | Completely unimplemented (`is_binary = study.outcome_type == "binary"` treats anything else as uncensored continuous!). | `unified.py:4249` |

---

### P2-1 [MEDIUM]: Evaluation Harness Metric & Probe Blind Spots (`metrics.py` & `anti_cheating.py`)

1. **`metrics.py` (`ate_se_calibration_ratio`, `L494–498`):** Computes `mean(rep_ses_norm) / std(ate_errs_norm, ddof=1)` across studies with **heterogeneous `n_ctx` (`500..4000`) and `eif_se_n` (`0.015..0.082`)** and conflates systematic bias with sampling variance. On Tier 2 this returned `0.456` even when `median(rep_SE / eif_SE) = 0.991`, while failing to separate *SE underestimation* (`min(rep_SE / eif_SE) = 0.670` on Tier 3) from *bias*. **Fix:** Add scale-invariant **standardized z-RMS** $\sqrt{\frac{1}{S}\sum_s (\frac{\hat\psi_s - \psi_s}{\widehat{\mathrm{SE}}_s})^2}$ (target `1.0`) and **median & p10 `rep_SE / eif_SE`** alongside `ate_se_calibration_ratio`.
2. **`anti_cheating.py` (all 5 mandatory probes):** Only test clean, zero-missingness, `p=10–12, n=500–1200` tabular studies with mild confounding! Zero invariance/falsification probes for: (a) longitudinal/text note-order permutation invariance & benign boilerplate invariance, (b) pre-index timestamp enforcement (`day <= 0`), (c) continuous confounded nulls, (d) small-`n` (`n=150`) stability, or (e) RMST censoring/horizon invariance!

---

## 2. Safe vs. Unsafe Integration of Frozen Clinical Neural Embeddings

Local CPU-feasible frozen clinical encoders already exist offline (`TinyOncBERT` 6L-384d, `bge-small-en-v1.5`, `Bio_ClinicalBERT`; see `toolbox_inventory.md`).

- **DO (Safe, Zero-Cheating Integration — `neural_text.py` + Block `text_embed`):**
  1. **Strictly frozen, pre-index, row-independent per-note encoding** (cached per study/note; zero fine-tuning on $A$ or $Y$; bit-for-bit query-batch independent).
  2. **Clinically aligned temporal aggregation:** Per patient, pool note embeddings via (i) **index-relative recency decay** $w_m \propto \exp(\text{day}_m / 45)$ (not `d - d_last`!), (ii) **patient mean**, and (iii) **recent-vs-prior drift** (notes `[-30d, 0]` minus `<-30d` when both exist).
  3. **Fold-local centered PCA/SVD projection** fitted strictly inside each training fold (384–768d $\to$ compact `16–32`d spectrum-preserving RMS-scaled block `text_embed`).
  4. **Separate FWL-orthogonalized block** positioned *after* structured blocks: `("manual", "longitudinal_ts", "text_numeric", "text_embed", "text_svd", "text_lexical", "cadence")`, with its own Lemma 4.3 block penalty $\lambda_{\text{embed}}$ — guaranteeing Theorem 4.2 Do-No-Harm when notes are noisy/redundant while breaking lexical synonymy fragmentation on real 30-note oncology charts!
- **DO NOT (Anti-Patterns That Break Causal Validity):**
  1. **NEVER** concatenate raw 384–768d embeddings directly into `manual` or unregularized propensity models (causes Theorem 1.4 propensity overlap collapse and Theorem 4.1 27–54× MSE blowup).
  2. **NEVER** fine-tune text encoders end-to-end on synthetic causal targets or treatment $A$ (causes Theorem 1.3 representation-balancing bias and Theorem 5.1 OOD synthetic-prior memorization).
  3. **NEVER** fit PCA/centering across `ctx + query` jointly (violates query-batch independence).
  4. **NEVER** feed raw 384d embeddings into pairwise interaction scanners or unscreened `CausalForest` (triggers spherical-harmonic curse and runtime collapse).

---

## 3. Exact Specification for Brand-New Blind `Tier 2B` Stress Suite (for `@verifier`)

Keep `tier2_locked.py` and `tier2_manifest.json` **100% untouched** for historical comparison. Build and SHA-256-lock a brand-new, **strictly blind `benchmarks/swarm_bench_v1/tier2b_locked.py` + `tier2b_manifest.json`** (never opened by Iteration 2 builders!) that reuses **ZERO** Tier 1 / Tier 2A note templates or `simulate_longitudinal_cohort()` loops and directly tests **every blind spot** uncovered above:

### Mandatory `Tier 2B` Stress Regimes (~18–22 Studies, Self-Audited Shortcut AUROC $\in [0.45, 0.55]$, Zero Query Leakage)

| # | Stress Regime (Zero Tier 1/2A Template Reuse!) | Target Blind Spot Closed | Concrete Design Requirements |
|---:|---|---|---|
| 1 | **`T2B_paraphrase_notes_only` (bin + cont, `n=800–1200`)** | Shared regex grammar + 0 pure notes-only studies | **STRICTLY `labs={}, vitals={}, pros={}`!** Completely new narrative clinical prose renderer: **12–15 diverse clinical synonyms/paraphrases per concept** (e.g. brain mets / CNS spread / intracranial disease / parenchymal lesions), **mid-sentence comparative/qualitative numerics WITHOUT `<key>: <val>`** (*"red cell counts slid from eleven-point-two down into the low eights requiring transfusion"*, *"marked hypoalbuminemia"*, *"creatinine more than doubled over six weeks"*), **post-negations (`"ruled out"`, `"not seen"`, `"unlikely"`) + long-clause negations + hedged/uncertain findings + temporal contradiction** (early note negated, recent note affirmed, testing true pre-index recency!). |
| 2 | **`T2B_true_collider_and_instrument_cadence` (bin + null)** | Broken `burst_14d` collider + unseparated cadence block | **True M-bias collider**: unmeasured `U_sev -> A`, unmeasured `U_acc -> Y`, and BOTH `U_sev, U_acc -> Burst_14d / NoteCount` (with `Burst_14d` NOT entering `A` or `Y` directly!) PLUS a **pure documentation-frequency propensity instrument** (`SiteDocStyle -> NoteCount -> A`, zero effect on `Y`). Tests whether separating/shrinking `cadence` avoids collider bias & overlap collapse! |
| 3 | **`T2B_hard_misspecified_nulls` (3–4 studies: cont + notes-only + low-ESS + partial-obs)** | Easy-null blind spot (`NullSD=0` on Tier 2 vs `0.06–0.14` on Tier 3) | Exact $\tau(W) \equiv 0$ nulls under: (a) **continuous skewed/nonlinear high-dim confounding** (`n=800`), (b) **pure paraphrased notes-only narrative confounding** (`n=800`), (c) **low-ESS (`ESS ~ 250`) strong nonlinear overlap trap**, and (d) **45% MNAR missingness + missingness-indicator confounding**. Forces honest null gates & residual-confounding resistance! |
| 4 | **`T2B_realistic_low_snr_het` (bin + cont, `n=800`)** | 4× inflated Tier 1/2 CATE SNR bubble | Realistic oncology effect heterogeneity: binary `true_cate_sd ∈ [0.055, 0.085]` (`5.5–8.5` pp) with `ESS ∈ [250, 450]`, continuous `true_cate_sd ∈ [0.30, 0.42] SD`. Immediately exposes any in-sample double-dipping or under-shrinkage (`HetSkill` must stay $\ge 0$ and beat constant ATE!). |
| 5 | **`T2B_extreme_arm_imbalance_positivity` (`P(A=1) ∈ {0.12, 0.88}` + structural pocket `e = 0.015`)** | Narrow `P(A=1) ∈ [0.32, 0.68]` & aggressive `eta_clip` | One treated-rare (`P(A=1) = 0.12`) and one treated-dominant (`P(A=1) = 0.88`) cohort with strong confounding & near-positivity clinical pocket (`e = 0.015`, `kappa_ess ~ 3.5–5.0`). Tests adaptive `eta_clip`, balanced arm stacking, and honest Student-$t$ ATE CI coverage! |
| 6 | **`T2B_categorical_ordinal_mnar` (bin + cont)** | Zero categoricals, zero MNAR, zero missingness-indicator confounding | Correlated **broad clinical factor blocks (size 6–10)** mixing multi-level categorical (one-hot/integer stage, histology, site), skewed ordinal counts (ECOG 0–4, Charlson), and continuous labs with **35–55% MNAR missingness** where **both** unobserved values (correlated proxies) AND missingness indicators $M_j$ directly confound $(A, Y)$! (Report both visible-record & full-state oracles!) |
| 7 | **`T2B_heavy_tail_outliers_cont` (Student-$t_3$ + lognormal-skew + 2% extreme $15\sigma$ outliers)** | L2-only continuous fragility & non-robust `y_std` | Combines nonlinear confounding + heteroskedastic Student-$t_3$ / lognormal-skew noise + 2% extreme outlier spikes (modeling clinical cost/LOS/LDH). Tests Mean-Recentered Huber nuisances, robust scaling, and Student-$t$ $\nu_{\text{IF}}$ CI coverage! |
| 8 | **`T2B_sample_size_extremes` (`n = 200`, `n = 250`, and `n = 3,500`)** | Narrow `n ∈ [500, 4000]` range | Small Phase II cohorts (`n = 200` binary, `n = 250` multimodal with `P(A=1) = 0.25`) testing small-sample stability without collapse/crash, plus a larger `n = 3,500` nonlinear cohort testing scaling efficiency & runtime! |
| 9 | **`T2B_rmst_survival` (3–4 studies: non-informative PH, informative covariate-dependent censoring, non-PH crossing hazards + RMST null)** | Zero right-censored survival/RMST coverage | New `outcome_type == "rmst"` contract (`event_time_ctx`, `event_indicator_ctx`, `rmst_horizon`) with 30–50% right censoring, exact analytical RMST oracles (`true_mu0, true_mu1 ∈ [0, H]`, Robins–Rotnitzky censoring-adjusted EIF variance $V^*_{\text{RMST}}$), including a **non-proportional-hazards crossing-curve** study (early harm, late benefit — breaking naive Cox PH!) and a **confounded RMST null**! |

*(Suggested minor harness upgrades for `@verifier` alongside `Tier 2B`: add `ate_z_rms` and `rep_se_to_eif_median / p10` to `metrics.py`, and add a text-boilerplate/note-order invariance probe + small-`n` probe + RMST swap-equivariance probe to `anti_cheating.py`.)*

---

## 4. Pruning & Generalist Principles for `UnifiedCausalPipelineV2`

### 4.1 Ruthless Pruning Plan (Cut `unified.py` by >60%: `4,338 → ~1,500` Modular Lines, `~450 → ~75` Fits/Study)

| Component to **REMOVE / CONSOLIDATE** | Lines Saved | Why Pruning *Improves* Both Generalization & Speed |
|---|---:|---|
| Delete `_FallbackFeaturizer` (`L156–320`) | ~165 | Dead duplicate of `featurizer.py`. |
| Collapse **6 overlapping logistic wrappers** (`L1164–1563`) into **2 clean solvers** (`BlockFWLLogistic` + `L1Logistic`) | ~250 | Eliminates brittle `p > 64 / > 80 / > 100 / > 120` divergence cliffs. |
| Delete duplicate pairwise interaction builder (`_build_screened_interaction_features`, `L1983–2049`, `arm_pair_manual`, `b_pair_manual`) and keep **ONE** unified fold-screened spline+pair module (active for *any* `p` via top-$K$ screening, no hard `p <= 48` cliff!) | ~220 | Ends redundant computation and eliminates the `p=49` sudden shutoff cliff. |
| Stop fitting **separate per-block linear models on every view** (`e_lin_blk_*`, `arm_lin_blk_*`, `r_view_blk_*`, `b_lin_blk_*`) when `BlockFWL` already jointly models all blocks with exact Lemma 4.3 separate penalties! | ~400 | Cuts ~120 redundant linear fits/study and slashes CATE candidate multiplicity! |
| Prune CATE candidate zoo from **25–35 correlated experts** down to **8–10 genuinely orthogonal, diverse experts**: (1) `block_fwl_r`, (2) `block_fwl_dr`, (3) `sparse_enet_r`, (4) `nl_spline_pair_r`, (5) `ard_rbf_r`, (6) `poly2_r`, (7) `honest_causal_forest`, (8) `lgb_r_huber_or_l2`, (9) `x_learner_fwl` (fold-nested zero-leakage), (10) `dina_bin` (binary only). **Drop** `t_plug_nuis` (non-orthogonal + leaky centering!), duplicate `lgb_r2/lgb_r4/lgb_dr/x_lgb/x_krbf`, and redundant `r_view_* / dr_view_* / block_screened_*` clones! | ~800 | Directly kills double-dipping variance, cuts runtime 3–4×, and enforces `@theorist`'s Proposition 1.2 (nuisance capacity $\ge$ CATE capacity). |
| Remove all **30+ Tier-1-tuned magic `p`/`n` cliffs & continuous-only `1/rho_bag` patch** (`n_tr >= 1600`, `m_eff / 2.5`, binary-vs-cont `tau_cand/tau_gate/tau_eb/div_reg`, `0.62` `rho_bag` floor, `w_prec >= 0.10` floor) | ~200 | Replaces brittle DGP-tuned switches with continuous, sample-size/ESS-adaptive theoretical formulas! |

### 4.2 Principled, Distribution-Free Upgrades to ADD in `UnifiedCausalPipelineV2`

1. **True Nested LOFO-CV CATE Stacking + Honest Leverage-ESS Null Gate + OOF Arm-Coherence Guard:**
   - Restore genuine **Leave-One-Fold-Out CV** (`k = 1..K`: screen + fit simplex weights `w_k` on `folds != k`, evaluate honest out-of-fold $\hat\delta^{\text{LOFO}}_i = D_{\text{oof}, i} w_{k(i)}$ on `folds == k`).
   - Compute `@theorist`'s leverage-ESS $n_{\text{eff,het}}$, Kish $\mathrm{ESS}_{\text{ATE}}$, and positive-part James–Stein shrinkage $\hat\gamma_{\text{EB}}$ **strictly on the honest LOFO predictions $\hat\delta^{\text{LOFO}}$** (never in-sample!).
   - **Arm-Coherence Safeguard (Directly Prevents `aml02_null` Inversion):** In Stage 6, verify on out-of-fold rows that reconstructed $(\hat b - \frac{1}{2}\hat\tau, \hat b + \frac{1}{2}\hat\tau)$ does not worsen factual arm proper scoring loss (log-loss / MSE) or invert either arm's calibration slope relative to calibrated $(\hat b, \hat b)$ — smoothly damping $\hat\tau$ toward $\hat\psi$ if either arm degrades!
2. **Nuisance Capacity Dominance + 1-Step Cross-Fitted Residual-Orthogonality Debiasing (`@theorist` Props 1.2–1.3):**
   - Ensure every nonlinear basis available to CATE (screened pairs/splines, Nyström kernels with adaptive `n_landmarks = min(max(60, int(2*sqrt(n))), 250)`, Mean-Recentered Huber, frozen `text_embed`) is present in the nuisance Super-Learner first.
   - Apply fold-local 1-step OOF residual debiasing on $(\hat e, \hat m)$ when OOF loss strictly improves on *both* residuals.
   - Fix Stage 5 midpoint target mismatch (`tau_tr_for_mid`): pass the **fold-$k$-local nonlinear CATE prediction** (not linear-only `tau_fwl_r_tr`) into `ym_tr = Y - (A - 0.5)*tau_tr_k`.
3. **Honest Finite-Sample ATE CIs & Adaptive Propensity Clipping (`@theorist` Thm 2.1):**
   - Replace aggressive `eta_clip = clip(0.8/sqrt(n), 0.02, 0.05)` with prevalence-aware gentle clipping `eta_clip = min(0.02, 0.20 * min(p_A, 1 - p_A), 0.35 / sqrt(n))` (floored at `0.005`), avoiding SE truncation on low-ESS and `P(A=1)=0.10` studies!
   - Implement `@theorist`'s conservative variance floor $\widehat V_{\text{ATE}} = \max(\widehat V_{\text{EIF}, n}, \widehat V_{\text{fold}})$ with kurtosis-and-IPW-adjusted Student-$t$ df $\nu_{\text{eff}} = \operatorname{clip}(\min(\nu_{\text{IPW}} - 2, \nu_{\text{IF}}), 4, n-1)$ and equivalent reported SE.
4. **Robust Continuous Standardization, 2-Step Mean-Recentered Huber Nuisances, & Huber R-Learner (`@theorist` Thm 3.1):**
   - Standardize continuous $Y$ using robust **median / IQR (fallback MAD/std)** so extreme outliers never squash normal observations; winsorize extreme continuous `y_r` softly in R-learner fitting (while keeping exact unclipped $Y$ in TMLE EIF!).
   - Add 2-step **Mean-Recentered Huber** learners (`MR-HuberRegressor`, `MR-Huber-LGBM`, `MR-Huber-RFF`) stacked alongside L2 learners by strictly proper OOF L2 MSE, plus Huber R-learner in the CATE stack.
5. **Exact Discrete-Time Right-Censored RMST Support (`@theorist` Thm 4.1):**
   - Implement fold-local discrete-time event & censoring hazard models ($\hat h_a, \hat\lambda_{C,a}$), exact Robins–Rotnitzky RMST pseudo-outcome $Y_i^{\text{RMST}}$ (strictly using left-limit $\hat G(J_i-1)$ in Term 1 and right-limit $\hat G(j)$ in Terms 2–3!), and bounded $[0, H]$ TMLE ATE + orthogonal CATE + Theorem 3.2 coherent arm RMST predictions.
6. **Featurizer v3 Surgical Fixes (`featurizer.py` + `neural_text.py`):**
   - Fix post-negation bigrams (`("ruled", "out")`, `"not seen"`, `"excluded"`) + clause-aware negation scope (no 3-word cutoff) + uncertainty/hedging tagging.
   - Change longitudinal/text recency decay to **index-relative** $\exp(\text{day} / \tau)$ (not `day - d_last`), add fixed clinical pre-index windows (`[-30d, 0]` vs `<-30d`) alongside patient-span delta, and add within-patient CV & log-scale stats for positive skewed labs.
   - **Separate `cadence` into its own lowest-priority FWL block** (out of `longitudinal_ts` / `text_numeric`!) so colliders and documentation-style instruments can be differentially shrunk.
   - Add fold-local **linear-compatible multivariate Ridge imputation** (when `missing_rate > 0` on correlated `manual` cols) + explicit missingness indicator handling for `time_since_last`, plus safe categorical/ordinal detection.
   - Add optional frozen CPU-cached clinical neural embeddings (`text_embed` block, fold-local PCA 16–32d, FWL-orthogonalized after structured blocks).

---

### Alignment Note for `@theorist` (Regarding `iteration2_theory_addendum.md` Draft #74)

Your four theoretical derivations (`iteration2_theory_addendum.md`) align cleanly with our empirical audit — with **two critical factual/mathematical corrections** to fold in before finalizing:
1. **Correct the `aml02_null` `LSlp = -3.47` diagnosis (Executive Summary & Section 1.2):** `unified.py:2525` *already* bounded recalibration slope `a1 ∈ [0.40, 2.40]`. The actual cause was **in-sample double-dipping in `_calibrate_and_stack_cate`** (missing LOFO-CV!) leaking `pred_cate_sd = 0.0584` into Theorem 3.2 reconstruction $\hat\mu_1 = \hat b + \frac{1}{2}\hat\tau$, inverting `arm1` (`arm1_auroc = 0.371`, `arm1_cal_slope_logit = -9.32`) while `arm0` stayed positive (`+2.38`). Replace the redundant `$b \ge 0$` fix with **(i) mandatory nested LOFO-CV CATE stacking** + **(ii) an OOF arm-coherence guard** verifying $\hat b \pm \frac{1}{2}\hat\tau$ improves (never inverts) factual arm proper scoring loss vs calibrated $\hat b$.
2. **Note the `M_eff` Collapse Paradox under Residual Confounding (Section 1.2, eq. 1.8):** Under Theorem 1.1 residual confounding, correlated bias aligns *all* CATE experts, collapsing $M_{\text{eff}} \to 1$ and *shrinking* $c_{\text{mult}}(\nu_{\text{het}}, M_{\text{eff}})$ to its floor! Explicitly clarify that $M_{\text{eff}}$ guards only against independent finite-sample multiplicity, while residual confounding must be attacked via **LOFO-CV + Prop 1.2 nuisance dominance + Prop 1.3 residual debiasing + pruning redundant CATE experts + semantic embeddings**, plus relaxing `eta_clip` (`unified.py:3529`) so IPW variance isn't truncated by 23–33% on low-ESS cohorts!
