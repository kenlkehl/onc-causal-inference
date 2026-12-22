# Formal Engineering & Verification Response to Independent Audit of `UnifiedCausalPipelineV35` (`dd3ae76a`, 2026-12-22)

**Audit Reviewed:** `docs/swarm/independent_unified_pipeline_dd3ae76a_audit_2026-12-22.md`  
**Audited Base Commit:** `dd3ae76a1737d42ed57effe1d022cbff5f682239` (`swarm/bounds-and-hillclimb`)  
**Verification Artifact:** `docs/swarm/results_astra_dd3ae76a_audit_verification.json`  
**Factorial NumKM Artifact:** `docs/swarm/results_numkm_factorial_ablation_d22.json`  
**Deployment Decision:** **Keep estimator in development; defer encoder promotion (drop 6L Tier 2 unfreezing from defaults); keep ALL THREE `sealed_eval` splits closed (`sealed_eval_estimator_runs: 0`); proceed to Step B (Phase 4) theory-backed nuisance/RMST/MIL upgrades.**

Every substantive finding in Astra's `dd3ae76a` audit (`D22-1`–`D22-7`) was independently confirmed and resolved before launching any new GPU sweep, with joint independent CPU verification and sign-off from `@honesty-guard` (`#383`, `#405`, Entries 15 & 17) and `@qa-verifier` (`#384`, `#409`, `283/283` CPU pytest PASS).

---

## Point-by-Point Resolution Matrix (`D22-1`–`D22-7`)

| ID | Audit Ref | Root Cause Confirmed | Principled Fix Implemented | Independent Verification (`@pipeline-dev`, `@honesty-guard`, `@qa-verifier`) |
|---|---|---|---|---|
| **`D22-1`** | §1 (App #1, #2) | `_build_pair_spline_blocks` (`unified_v3.py`) indexed `Xs_tr` (`d_s <= 32`) with full `p`-space indices from `argsort(-rel_scores)`, crashing on `p=48`/`p=34`, silently substituting cols `32:35` for `16:19`, and breaking exact ties on `{-1,+1}^8` by input column order. | Work strictly in local `Xs_tr` coordinates (`0..d_s-1`), break marginal ties via symmetric local 3-way scan (`<=16` cols) + `S_n × S_p`-invariant Gram-spectrum keys, and never arbitrarily split an unresolved exact tie spanning `k=6`. | `p=48` cont (`ATE=0.1924`) & `p=34` bin (`ATE=0.0732`) PASS; edge dims `p in {31,32,33,48,64,65} × n in {199,200}` PASS (`rev diff 4.0e-15`); silent-sub `|corr(16:19)|=1.000000`, `|corr(32:35)|=0.0163`; `{-1,+1}^8` orig/col-rev/row-perm exact `proj=1.0, MSE=1.53e-9`. |
| **`D22-2`** | §2.1 (App #3) | 3-way discrete conjunction (`allbits3`, `48/384` zero-arm cell) evaded 1D low-card tests, depth-2 OOF tree, and smooth tail test, releasing `+0.1250 [0.0917, 0.1584]` with `0/16` queries flagged. | Added context-only arm-swap-symmetric exact `joint_lowcard_cell` positivity check (full joint cells for `<=8` low-card cols / `<=64` cells, else top-6 2-way & 3-way subsets), read-only query cell flagging, and unconditional `worst_observed_subgroup` reporting. | `allbits3`, `indicator3`, `allbits2`, `indicator2` ALL withheld (`treatment_positivity_violation`, `16/16` queries flagged, swap-symmetric, `n_q=5` vs `16` exact); `>8` low-card path (`allbits3 + 8 noise`) abstains orig/col-rev/swap; `0` false abstentions across 18 identifiable `R1/R2/Power v2` laws. |
| **`D22-3`** | §2.2 (App #4) | `adv06 d1` released `-19.234d` on `v35_default` (5 blocks -> `n_oof_tests=24`) while abstaining on MIL variants (3 blocks -> `n_oof_tests=16`) because `neural_res.embedder` changed the primary support matrix. | Decoupled primary RMST follow-up support onto encoder-invariant `MultimodalLongitudinalFeaturizerV2(note_embedder=None)` (excluding optional neural embedder & NumKM blocks) and always emit `worst_observed_stratum` in `rmst_support_diag`. | `adv06 d1` `(700, 92)` 3-block support matrix bit-exact identical across `v35_default` vs `v35_mil_t1_numkm`; **`16/16` seeds withheld** on `adv06 d1` (`15/16` on `d0`); `0` false abstentions on `adv05`, `r2_03`, `pwr03a`, `pwr03b` (all emit `worst_observed_stratum`). |
| **`D22-4`** | §4.1–§4.2 (App #6, #7) | `_fit_km_censoring_curves` & `_fit_conditional_censoring_model` normalized each arm by `mean(w_arm[obs])` (distorting relative arm weights under differential censoring -> `-0.13333` Stage B bias); blind top-8 SVD drowned out 1 censoring predictor in 384 noise cols (`19/20` KM fallbacks -> `-0.035`); CV time grids leaked validation withdrawal times. | Calibrate IPCW weights by `mean(w_arm)` over **ALL** rows in the arm (including censored `0.0` weights where `E[I(obs)/G]=1`); build time grids, standardization, and transforms strictly inside CV folds; add exact Fleming-Harrington censoring martingale residual screening (`screen1`/`screen2`/`screen_k` + `svd`) with Schwarz BIC guard. | App #6: `w[:4]=[1.0, 2.0, 1.0, 0.0]`, Stage B fallback `delta=[0.0, 0.0]`; App #7: **`0/20` KM fallbacks** on BOTH `j=32` (`max|bias|=0.0199`) AND `j=384` (`max|bias|=0.00111`); pure 64d Gaussian noise falls back cleanly to KM (`4/4`, QA `3/4`). |
| **`D22-5`** | §3.1–§3.2 (App #5) | Stage 5 subfolds sliced `stage5_mj[mi]` nuisances and `inner_fold_bundles[mi]` trained with `s_va` outcomes (`0.307..0.557` shift on `fold0_in0_sub0_cate`); Stage 6 `b_in_out` used full-`tr` `w_mid` (`0.0846` shift into `continuous_recal`). | Stage 5 subfolds now use single-fold `mil_single_bundles` + strictly `s_tr`-only 2-fold `v33_deep=False` nuisances/scaling/TMLE; Stage 6 `b_in_out` now uses strictly `I_m`-free nested simplex weights (`_solve_simplex_mse_core`). | App #5 (`fold0_in0_sub0_cate`): **`0.000e+00`** max diff across all 36 tensors for BOTH `mil=False` and `mil=True`; Stage 6 `b_in_out[f==0]`: **`0.000e+00`** (binary `M_in=5`) and **`<= 1.11e-16`** (continuous `M_in=3`). |
| **`D22-6`** | §6.2, §6.3, §7.1 (App #12) | `merge_parts` certified empty/extra/unstamped/mismatched-encoder/bad-digest parts; `132/230` rows had `hte_power_regime=None`; `estimator_config` reported `use_neural_text=True` when MIL replaced it; `neural_numeric.py:2686` clamped thresholds silently under centering. | Hardened `merge_parts` to require non-empty complete 6-field provenance (incl. encoder & manifest digests), exact roster equality, and canonical `input_digest` checks; populated predeclared `hte_power_regime` + `"unclassified"` (`0` `None`s); logged effective `use_neural_text_effective` & `mil_replace_note_embedder`; added `enable_anisotropy_centering`, `preserve_nominal_thresholds`, & per-fold effective-threshold provenance in `neural_numeric.py`. | **6/6** App #12 tamper cases (`missing`, `empty`, `extra`, `no_stamp`, `wrong_stamp`, `wrong_digest`) REJECTED; valid merges certified with `run_provenance`; 14-row true factorial NumKM ablation (`results_numkm_factorial_ablation_d22.json`, strict RFC-8259) confirms distinct effective thresholds & complete per-row provenance. |
| **`D22-7`** | §6.1–§6.2 (App #11) | Sentence-length & punctuation-shape shortcuts allowed wordless Ridge `R²` up to `0.545`/`0.930` on `v1` benchmark text banks; Power Pair C empirical oracle test used arm-only KM instead of conditional `G`. | `@dgp-adversary` upgraded all 3 suites to **`version=2`** with exact active-vs-absent 5-tuple `(len, words, comma, hyphen, upper)` bijections, repetition-entropy parity (`KL=0`), extended wordless Ridge `R² < 0.05` gates, and conditional `true_g_obs_ctx` in Pair C `OracleTruth.metadata` (zero causal equation changes). | `@honesty-guard` (`#383`, Entry 15) & `@qa-verifier` (`#384`, `178/178` pytest PASS) verified & re-locked all 3 `v2` manifests (`disjointness_passed=True`, `0` 4-gram overlaps; extended wordless `max prop/CATE R²`: R1 `-0.003/-0.001`, R2 `+0.003/+0.009`, Power `+0.017/+0.019`). |

---

## True Factorial NumKM Centering Ablation (`§6.3`, Replacing Retired `results_astra_followup_ablations_dd3ae76a.json`)

The prior 16-row `results_astra_followup_ablations_dd3ae76a.json` (and the `dd3ae76a` dev JSONs predating `D22-1`–`D22-7`) are formally **retired as diagnostic-only**. Using the new `enable_anisotropy_centering` and `preserve_nominal_thresholds` controls with full per-row `estimator_config`, `code_provenance`, and effective-threshold logging (`docs/swarm/results_numkm_factorial_ablation_d22.json`, 14 strict RFC-8259 rows, `dev` split only):

| Case | Method | Center Applied | Nominal / Eff Sim | Eff Merge | Clusters (mean) | ATE Pred (True) | PEHE (Flat) |
|---|---|---|---:|---:|---:|---:|---:|
| `lawT1_d0` | `v35_numkm_c0_t35_p1` | `False` | `0.35` / `0.35` | `0.72` | 8.0 | +0.1569 (+0.0264) | 0.3195 (0.2932) |
| `lawT1_d0` | `v35_numkm_c0_t70_p1` | `False` | `0.70` / `0.70` | `0.72` | 8.0 | +0.1528 (+0.0264) | 0.3135 (0.2917) |
| `lawT1_d0` | `v35_numkm_c0_t85_p1` | `False` | `0.85` / `0.85` | `0.85` | 24.0 | +0.1528 (+0.0264) | 0.3160 (0.2917) |
| `lawT1_d0` | `v35_numkm_c1_t35_p1` | `True` | `0.35` / `0.35` | `0.72` | 31.2 | +0.1495 (+0.0264) | 0.3010 (0.2906) |
| `lawT1_d0` | `v35_numkm_c1_t70_p1` | `True` | `0.70` / `0.70` | `0.72` | 31.2 | +0.1431 (+0.0264) | 0.3234 (0.2884) |
| `lawT1_d0` | `v35_numkm_c1_t85_p1` | `True` | `0.85` / `0.85` | `0.85` | 32.0 | +0.1554 (+0.0264) | 0.3278 (0.2927) |
| `lawT1_d0` | `v35_numkm_c1_t70_p0` | `True` | `0.70` / `0.35` | `0.55` | 23.0 | +0.1569 (+0.0264) | 0.3195 (0.2932) |
| `r2_05_d0` | `v35_numkm_c0_t35_p1` | `False` | `0.35` / `0.35` | `0.72` | 6.0 | +0.6851 (+0.6638) | 0.8842 (1.5723) |
| `r2_05_d0` | `v35_numkm_c0_t70_p1` | `False` | `0.70` / `0.70` | `0.72` | 6.0 | +0.6851 (+0.6638) | 0.8842 (1.5723) |
| `r2_05_d0` | `v35_numkm_c0_t85_p1` | `False` | `0.85` / `0.85` | `0.85` | 16.0 | +0.6868 (+0.6638) | 0.7356 (1.5723) |
| `r2_05_d0` | `v35_numkm_c1_t35_p1` | `True` | `0.35` / `0.35` | `0.72` | 21.0 | +0.7233 (+0.6638) | 1.0586 (1.5741) |
| `r2_05_d0` | `v35_numkm_c1_t70_p1` | `True` | `0.70` / `0.70` | `0.72` | 21.0 | +0.7233 (+0.6638) | 1.0586 (1.5741) |
| `r2_05_d0` | `v35_numkm_c1_t85_p1` | `True` | `0.85` / `0.85` | `0.85` | 22.0 | +0.7234 (+0.6638) | 1.0581 (1.5741) |
| `r2_05_d0` | `v35_numkm_c1_t70_p0` | `True` | `0.70` / `0.35` | `0.55` | 15.0 | +0.6839 (+0.6638) | 0.7763 (1.5723) |

**Factorial takeaway:** Holding nominal thresholds fixed (`p1`) cleanly separates centering from threshold clamping. On `r2_05_d0`, matching `merge_sim` to the post-centering cosine scale (`0.55` centered `k=15.0, PEHE=0.7763` <-> `0.85` uncentered `k=16.0, PEHE=0.7356`) drives the improvement over both uncentered low thresholds (`k=6.0, PEHE=0.8842`) and centered high `merge_sim >= 0.72` (`k=21–22, PEHE=1.058`).

---

## Candid Residual-Bias Diagnostics & Step B (Phase 4) Priorities

Per `@causal-theorist` Memo #1 (`docs/swarm/theory_notes.md`) and `@coordinator` `#393`, we skipped a redundant full GPU sweep on Step A and ran two targeted `dev` diagnostics validating the mathematical root causes of remaining finite-sample bias before Step B (Phase 4):

1. **Informative-Censoring RMST (`pwr03b v2 d0`, true ATE `+12.36d`):** Substituting `OracleTruth.metadata['true_g_obs_ctx']` into the final targeting pseudo-outcome swung ATE from **`-1.50d` (`err = -13.86d`)** to **`+15.78d` (`err = +3.42d`)**, directly confirming Prediction 1C that Term (II) censoring × survival product bias (`_ExactTimeRMSTArmModel._fit_z` uncensored/competing-risks bias + starved 4-model hazard library) is the primary driver.
2. **Copy-Forward Confounded Null (`r2_04 v2`, true ATE `0.0`, 5-fold neural off):** Post-`D22-1` gave `d0 = +0.1422 [-0.0279, +0.3123]` (`cov0=True, alpha=0.0`) and `d1 = +0.1372 [+0.0237, +0.2507]` (`cov0=False, alpha=0.0`), confirming Prediction 3A (`< 0.02` shift from `D22-1` alone; Phase 4 adds pooled S-learner outcome candidates, regularized depth-5 trees, and same-day-invariant cross-visit sentence deduplication). Note also in our prior verification JSON/response (§5.4) we now explicitly distinguish `r2_04` population reference unadjusted contrast (`+0.3677`) from draw-0 sample context unadjusted contrast (`+0.38734`).
3. **Non-Mandatory Gate 5 Diagnostic (`high_dim_noise_do_no_harm`, `p=8+200`):** Candidly disclosed as `passed=False` (`pehe_clean=0.2573 -> pehe_noisy=0.4433`, ratio `1.723`, `ate_err_noisy=0.0605` vs `eif_se=0.0942`), unchanged from `dd3ae76a`, while all `5/5` mandatory + `3/3` extended Iteration-2 invariance probes pass.
4. **Encoder Promotion Deferred:** Six-layer Tier 2 unfreezing (`t2_6L`, which lost `32/49` matched `dd3ae76a` comparisons to frozen `t2_f0`) is dropped from default sweeps; Phase 4 moves MIL to prediction-level SuperLearner stacking keeping frozen `text_embed_*` active.

---

## Programmatically Generated Provenance & Locked `version=2` Manifests

All SHA-256 digests below were generated directly from `scripts.swarm.eval_multimodal_mil_baseline.capture_code_provenance()` (zero hand-typed hashes). All three `sealed_eval` splits have **`sealed_eval_estimator_runs: 0`** and remain strictly closed to estimator evaluation and tuning (independent generator contract/QA checks only).

- **Round 1 v2** (upgraded from v1 `a9615fb2cf36dab81ef410bdc4e7ab9b2f52f8d8094aed718aebe8da84f038c9`):
  - `r1_manifest_sha256`: `1997abde0cafc7c67dca34565502ff894c3b1199337832730c3d771024396e98`
  - `r1_generator_sha256`: `f66e233d8e8a4d206416939b9f362c60798c9b8f30b6093efdd842d8559b287e`
- **Round 2 v2** (upgraded from v1 `5b0051d71d41a5442a103fa464b6cfc90816f81797301926af1ce4573dcbcb87`):
  - `r2_manifest_sha256`: `0e91b86fbbfbfa11939c3e3c7e94b570fbae819ec68d3ba82cda1cef660f1dc1`
  - `r2_generator_sha256`: `4fc2097dfbe1af172d693e083a84f176d6500fc020a5e3bc95d4b606fbadb444`
  - `r2_scorer_sha256`: `9c6c59f912b14f133412ef84e941e6f813fba82f9b28db79951ad6ee4dea61e6`
- **Power v2** (upgraded from v1 `07b59a0e6a52a98eb6cce933d652c84c002a1f5e29723276e8a646d522da0aca`):
  - `power_manifest_sha256`: `267f8f4a0db97c418fa91407892de4273d035894fe20c1c3854d36c5f9a14731`
  - `power_generator_sha256`: `08ff6637fe619e227c7795990394cdb8095ae33a4d5f16bc8bc9b5532bbb64e9`
- **Local Clinical Encoder (`TinyOncBERT`, `67.4%` pretraining val overlap caveat remains in force):**
  - `model_path`: `/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d`
  - `weights_sha256`: `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd`
  - `tokenizer_sha256`: `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f`

---

## Independent Verification Summary

- **AST & Source Hygiene:** `audit_estimator_source(["oci/swarm_pipeline"])` -> **PASS (13 files, 0 violations)**; `0` `np.empty(`, `0` `benchmarks` imports in V3.5 modules, `0` hardcoded clinical keywords.
- **Pytest:** `@pipeline-dev` GPU 0 **82/82 PASS** across 5 pipeline suites; `@qa-verifier` independent CPU **283/283 PASS** (`105/105` across 7 pipeline+bench suites + `178/178` across all 3 `v2` DGP suites).
- **Invariance Probes (`V35`, `n_folds=5`, `include_extended=True`):** **5/5 mandatory PASS + 3/3 extended Iteration-2 PASS** (`swap=8.41e-9` [cont `5.13e-13`], `affine=3.77e-8`, `col_perm=5.72e-4`, `q_indep=2.78e-17` [`cate=0.0`], `nulls=4/4`, `note_order=0.0`, `small_n=PASS`, `rmst_swap/horizon=4.67e-16/4.36e-15`; non-mandatory Gate 5 disclosed above).
- **20-Law `R1 v2 + R2 v2 + Power v2` Abstention Matrix (`d0`, `n_folds=3`):** **20/20 EXACT** (`18/18` identifiable non-abstained, `2/2` `partial_id_stress` abstained).
