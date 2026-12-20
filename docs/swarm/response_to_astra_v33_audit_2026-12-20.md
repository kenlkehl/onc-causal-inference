# Formal Response to Astra's V3.3 Audit (`2026-12-20`) & `UnifiedCausalPipelineV34` Structural Fixes

**Date:** 2026-12-20  
**Branch:** `swarm/bounds-and-hillclimb` (worktree of `onc-causal-inference`)  
**Audited Report:** `docs/swarm/independent_unified_pipeline_v33_audit_2026-12-20.md`  
**Verification Artifact:** `docs/swarm/results_v34_audit_verification.json`  
**Preserved Legacy Classes:** `NestedSmallBaseline`, `UnifiedCausalPipelineV3`, `V3.1`, `V3.2` (bit-for-bit vs `e3bb9335`) and `UnifiedCausalPipelineV33` (verified bit-for-bit `max_diff == 0.0` vs `79ab6f45` across binary, continuous, and RMST).

---

## 1. Executive Summary & Point-by-Point Verdict

Astra's `2026-12-20` audit was exceptionally thorough and exposed genuine mathematical, algorithmic, parsing, concurrency, and framing defects in `V3.3` (`8e8021ce` / `a97487b3`). We reproduced every probe, implemented **all concrete code, schema, parser, benchmark, and concurrency fixes** in a new opt-in class **`UnifiedCausalPipelineV34`** (plus shared parser/schema/metrics/dispatch repairs), and candidly retract every framing overstatement Astra identified.

| Audit § | Finding | Verdict | Fix Location | Verified Result (`V3.3` -> `V3.4`) |
|---|---|---|---|---|
| **§2.1** | `G`-floor breaks AIPCW telescoping identity (`noevent_2` ATE `-0.501`); zero-event RMST SE collapses to `±1.97e-6` | **Confirmed & Fixed** | `unified_v3.py` (`_ExactTimeRMSTArmModel`, `_honest_tmle_ate_and_ci`) | Compatible `h_ce_eff = 1 - G_eff(t)/G_eff(t-)` restores exact `[1.0, 1.0]` telescoping; `noevent_2/4` abstain; `noevent_8/20/200` return exact `0.0` with Wilson RMST SE floor (`±0.0189` at `n=200`, covering `-0.005`). |
| **§2.2** | Marginal Manski bounds `[+0.46, +0.56]` fail under confounding; abstained predictions populate `ate`/`ate_se`/`ate_ci` with bound midpoints/half-widths | **Confirmed & Fixed** | `schema.py`, `metrics.py`, `unified_v3.py` (`_check_conditional_rmst_support_and_bounds`, `_abstain_insufficient_followup_v34`) | `confound` abstains with `NaN` withheld point estimates/arrays/SE/CI (`score_prediction` -> `status="abstained"`, `failed=False`) and quarantined covariate-standardized bounds **`[-0.05, +0.05]`**. |
| **§2.3** | Marginal support check misses conditional subgroup censoring collapse (`stratum` ATE `+0.350 [+0.316, +0.385]`) | **Confirmed & Fixed** | `unified_v3.py` (`_check_conditional_rmst_support_and_bounds`) | 2-fold cross-fitted per-arm subgroup censoring-KM check detects `stratum` -> abstains (`insufficient_conditional_followup_support`), withheld `NaN`, quarantined bounds **`[-0.05, +0.35]`**; `0/5` false abstentions on `law06_nonph_diff_censor_rmst`. |
| **§2.4** | Simultaneous event/censoring tie uses left-limit `S(u-)` instead of right-limit `S(u+)`; `t=0` excluded; `256` jump-time cap; internal survival CV breaks on unique continuous times | **Confirmed & Fixed** | `unified_v3.py` (`_ExactTimeRMSTArmModel`, `v34_exact_rmst=True`) | Right-limit `m+(u)` gives exact tie pseudo-outcomes `[0.2, 1.0, 1.0]` (`E=0.600000`); `t >= 0` included; `max_times = 100_000`; continuous-time integrated IPCW survival Brier CV with training-fold-only grids (`law06` PEHE `42.67 -> 41.31`, ATE err `12.78 -> 11.43`). |
| **§3.1** | Inner-fold CATE feedback leaks up to `0.8817` into 12/14 experts via pair-fit nuisances & full-`tr` scaling/TMLE | **Confirmed & Fixed** | `unified_v3.py` (`_fit_outer_fold_universe`, `v34_hardened=True`) | Strictly `I_j`-free nuisances, subset-local continuous scaling, subset-local TMLE & residuals passed to all 14 inner-CV CATE experts -> **exact `0.0`** on all `arg*` and all `14` `expert_*` across binary, continuous, AND RMST. |
| **§3.2** | Bounded projection discontinuity at `alpha = 1e-10` shifts midpoint and jumps away from constant-contrast baseline | **Confirmed & Fixed** | `unified_v3.py` (`project_midpoint_preserving_arms`) | Exact zero-mean symmetric feasibility box around constant-contrast baseline: continuous as `alpha -> 0+` (`<1e-9` at `1e-10`), exact midpoint invariance (`<1e-14`) across all `alpha`, exact box/moments, exact swap equivariance. |
| **§3.3** | Factual-loss gate falsely opens under misspecified prognosis (`1.2*g*h`); `51/500 (10.2%)` false opens on rare-binary constant effect | **Confirmed & Fixed** | `unified_v3.py` (`_select_deployed_rule_oof`, `require_orthogonal_rloss=True`) | Requires accepted `alpha > 0` to pass BOTH factual arm-loss AND propensity-orthogonalized outer-OOF R-loss: rejects misspecified-prognosis `1.2*g*h` (`alpha=0.0`); cuts 200-draw rare-binary false opens **13x** (`26/200 = 13.0% -> 2/200 = 1.0%`, `100%` coverage) and `law01/02/04/07b` null opens `3/20 -> 0/20`. |
| **§4.1–§4.2** | Overclaimed universal CSQ sample-size limit; Astra's rotated smooth-projection control reached `+0.279` at `n=1500` | **Confirmed & Retracted** | Framing corrected (§4 below) | Explicitly retract universal CSQ impossibility claim; acknowledge higher-order rotated interaction confounding remains an open learner-capacity gap. |
| **§4.3** | Coordinate-specific SMDs are not rotation-invariant; dense `n x n` MMD^2 allocates 3.2 GB at `n=20,000` | **Confirmed & Fixed** | `unified_v3.py` (`_compute_full_adjustment_balance_diagnostics`, `max_mmd_n=1500`) | Framing corrected (only Mahalanobis-whitened RBF-MMD² is rotation-invariant, not SMDs); `V3.4` caps RBF-MMD² at deterministic arm-stratified `max_mmd_n = 1500` (`~18 MB` peak) and logs `balance_mmd_n_used`. |
| **§5.1–§5.2** | Lexicon F had `1/15` ATE coverage and `0/2/8` vs flat; T3 improvement was confounded by deterministic unit canonicalization | **Confirmed & Retracted** | Clean 3-way T3 attribution run & reported (§5 below) | Directly confirmed on `V3.4`: `raw_off` (ATE `2.39`, PEHE `2.78`) -> `canonicalized_off` (ATE `1.00`, PEHE `2.02`) accounts for virtually the entire gain; `canonicalized_on` (ATE `1.01`, PEHE `2.04`, `cate_r=-0.038`) adds no unseen-phrasing CATE transfer over unit normalization alone. |
| **§5.3** | Legacy `same_unit_false_join_rate` rewarded 50 independent Gaussian noise columns (`0.03`) via index non-collision | **Confirmed & Fixed** | `numeric_notes_transfer_eval.py` (`evaluate_extraction_fidelity`) | Now requires out-of-sample recovery (`probe_r2_q >= 0.25`, `best_abs_r_q >= 0.30`, `diff_r2 >= 0.25`) AND distinct columns: 50 Gaussian noise columns now score **`1.00`** failure (`raw_index_collision_rate = 0.00` reported separately). |
| **§5.4** | Unit parser gaps (`K/ul`, `10⁹/L`, `10*3/uL`), `pg/mL`/`ng/mL` rounding to `0 g/dL`, `mEq/L == mmol/L`, `5 mg / mL` partial match, `3 x10^400/L` `OverflowError` | **Confirmed & Fixed** | `neural_numeric.py` (`PREPROCESSING_VERSION = "num_v3_si_2026_12_20"`) | All 6 platelet spellings give exact `0.0` end-to-end CATE delta and `0` reversals on real `TinyOncBERT`; precision-preserving formatting preserves `1/20/45 pg/mL` & `0.04 ng/mL`; `mEq/L` separated as `equiv_conc`; whole-unit slash lookahead fixes `5 mg / mL`; exponent overflow cleanly guarded. |
| **§6.1** | `exclude_cadence` left embedded `Pre-index day -90` and `Registry ID` inside note text (leaking `-90`/`-10` into numeric parser) | **Confirmed & Fixed** | `neural_numeric.py`, `unified_v3.py` (`_strip_embedded_cadence_text`) | Embedded day/date/visit/registry/MRN headers stripped before duplicate collapse under `V3.4` (`exclude_cadence=True`) and excluded from numeric mention parsing; scope framed honestly as a limited cadence/header ablation. |
| **§6.2** | "Zero regressions" overstated on 5-draw point estimates; `+200` noise test passed only by relaxing threshold (`2.035x` ratio vs `1.25x` anti-cheating criterion) | **Confirmed & Retracted** | Framing corrected (§6 below) | Retract "zero regressions" wording; acknowledge the `2.035x` `+200`-noise ratio fails the `1.25x` `anti_cheating.py` criterion and treat development draws strictly as development evidence, not independent validation. |
| **§6.3** | Continuous `outcome_scale` in `numeric_notes_transfer_eval.py` omitted `E[e(X)(1-e(X)) tau(X)^2]` | **Confirmed & Fixed** | `numeric_notes_transfer_eval.py` | Added exact `+ E[e(1-e) tau^2]` term; verified `< 4%` match against empirical factual `Y` SD across 12 draws of `lawT3`. |
| **§7** | `a97487b3` `ThreadPoolExecutor` fallback raced on PyTorch global RNG (`max_diff = 0.0897`, caller RNG mutated) and masked worker errors; silent `ResidualMLP` catches | **Confirmed & Fixed** | `unified_v3.py` (`_execute_outer_fold_universes`, `_fit_residual_mlp_model`) | Removed `ThreadPoolExecutor` completely; pool startup verified via `_worker_startup_probe` inside startup guard -> deterministic `"sequential_fallback"` (`0.0` diff, caller `torch.get_rng_state()` 100% preserved, logged in `fallbacks`), real worker exceptions propagate unmasked, and `ResidualMLP` failures log into `fallbacks`. |

---

## 2. Survival / RMST Support, Bounds & Exact AIPCW Verification (§2.1–§2.4)

### 2.1 Reproduction of Astra Appendix 1 (`V3.3` vs `V3.4`)

From `docs/swarm/results_v34_audit_verification.json` (`n = 200` per arm, `H = 1.0`, `seed = 0`):

| Case (True ATE = `0.0`) | `V3.3` Output | `V3.4` Output |
|---|---|---|
| `confound` (`X=1` censored `0.9`, `X=0` fail `0.1`, 80/20 arm split) | Abstained, but emitted `ate = +0.51`, `ci = [+0.46, +0.56]` (marginal Manski) | **Abstained** (`insufficient_followup_support`), `ate/se/ci/mu0/mu1/cate = NaN`, quarantined standardized bounds **`[-0.05, +0.05]`** |
| `noevent_2` (`2/200` reach `1.0`, `198/200` censored `0.2`) | Did not abstain; manufactured **`ate = -0.5010`**, `ci = [-0.6628, -0.3393]` | **Abstained** (`insufficient_followup_support`), `ate = NaN`, quarantined Manski bounds **`[-0.792, 0.000]`** |
| `noevent_4` (`4/200` reach `1.0`, `196/200` censored `0.2`) | Did not abstain; manufactured `ate = -0.0424`, `ci = [-0.1072, +0.0225]` | **Abstained** (`insufficient_followup_support`), `ate = NaN`, quarantined Manski bounds **`[-0.784, 0.000]`** |
| `noevent_8` (`8/200` reach `1.0`, `192/200` censored `0.2`) | `ate = 0.0`, collapsed `se = 1e-6`, `ci = [-2e-6, +2e-6]` | **`ate = 0.0`**, honest Wilson RMST floor `se = 0.1655`, `ci = [-0.3254, +0.3254]` |
| `noevent_20` (`20/200` reach `1.0`) | `ate = 0.0`, collapsed `se = 1e-6`, `ci = [-2e-6, +2e-6]` | **`ate = 0.0`**, Wilson RMST floor `se = 0.0822`, `ci = [-0.1616, +0.1616]` |
| `noevent_200` (`200/200` reach `1.0`) | `ate = 0.0`, collapsed `se = 1e-6`, `ci = [-2e-6, +2e-6]` | **`ate = 0.0`**, Wilson RMST floor `se = 0.0096`, `ci = [-0.0189, +0.0189]` (covers `-0.005`) |
| `stratum` (`X=1, A=1` all censored `0.2`; `X=1, A=0` fail `0.3`) | Did not abstain; biased **`ate = +0.3500`**, `ci = [+0.3155, +0.3846]` | **Abstained** (`insufficient_conditional_followup_support`), `ate = NaN`, quarantined standardized bounds **`[-0.05, +0.35]`** |

### 2.2 Exact Helper & Contract Checks (Appendix 2 & §2.4)

- **Compatible `G`-floor telescoping (`99%` censored at `0.2`, `eta_g = 0.03`, `0` events):** `V3.4` sets `h_ce_eff = 1.0 - G_eff[:, 1:] / G_eff[:, :-1]`, producing exact pseudo-outcomes `[1.0, 1.0]` for both censored and uncensored patients (vs `[0.333333, 0.333333]` in `V3.3`).
- **Simultaneous event/censoring tie at `0.2` (`h_ev = 0.5, h_ce = 0.5`):** Using right-limit post-event `m+(u | x) = E[min(T, 1) | T > u, x]` (`searchsorted(..., side="right")`), `V3.4` produces exact pseudo-outcomes `[0.2, 1.0, 1.0]` with weighted expectation **`0.600000000000`** (vs `[0.2, 0.6, 1.4]` and biased expectation `0.60` only by luck or `0.70` under unequal weights / non-exact `m`).
- **Boundary times & continuous-time CV:** `V3.4` includes exact `t = 0` events, raises `max_times` from `256` to `100_000`, and replaces discrete person-period held-out log-loss CV (which broke when held-out event times were absent from the training grid) with continuous-time integrated IPCW survival Brier CV using strictly training-fold grids. On `law06_nonph_diff_censor_rmst` (5 fresh draws, `+20000`), `V3.4` improved both mean PEHE (`42.67 -> 41.31` days) and mean ATE error (`12.78 -> 11.43` days) with `5/5` coverage and `0/5` false abstentions.
- **Withheld-abstention schema contract:** `CausalPrediction.validate()` and `score_prediction()` now cleanly validate and score withheld `NaN` abstentions (`status="abstained"`, `abstained=True`, `failed=False`, `NaN` point metrics), preventing bound midpoints or half-widths from ever leaking into `ate`, `ate_se`, or `ate_ci_*`.

---

## 3. Inner-Fold CATE Decoupling, Projection Continuity & Orthogonalized Gate (§3.1–§3.3)

### 3.1 Full 14-Expert Inner-Fold Decoupling (Astra Appendix 3)

In `V3.3`, Stage 2 and Stage 3 already constructed `I_j`-free single-fold predictions (`e_single`, `m_single`) to compute stacking weights, but Stage 5 still passed the outer-pair `e_in[itr], mu0_in[itr], mu1_in[itr]` and full-`tr` continuous scale/TMLE into `_fit_cate_experts_set`. In `V3.4`, Stage 2 & Stage 3 retain the strictly `I_j`-free out-of-fold nuisances on `tr \ I_j` (for binary, continuous, AND 3-fold/2-fold RMST), and Stage 5 runs subset-local continuous scaling, subset-local TMLE targeting, and subset-local orthogonal residuals strictly inside `tr \ I_j`.

Verified in `tests/test_unified_v34.py::test_v34_exact_zero_inner_and_outer_fold_cate_decoupling`:
- Perturbing held-out inner fold `I_0` outcomes produces **exact `0.0`** max difference on `inner_mu0`, `inner_mu1`, `inner_e`, all 7 training nuisance/residual arguments (`arg4, arg5, arg8, arg9, arg15, arg16, arg17`), AND **all 14 `expert_*` predictions** across **binary, continuous, AND RMST**.
- Perturbing held-out outer fold 0 produces **exact `0.0`** across every captured quantity including `mu0_va, mu1_va, e_va, delta_va`.

### 3.2 Midpoint-Preserving Bounded Projection & Orthogonalized R-Loss Gate

- **Projection continuity (§3.2):** `project_midpoint_preserving_arms` starts from the exact constant-contrast feasible baseline `(m0, m1)` and solves a 1D water-filling shift for `d` inside the per-point symmetric feasibility box `[-2*min(hi-m0, m1-lo), +2*min(m0-lo, hi-m1)]` with zero mean. On Astra Appendix 2 (`b = 0.5 + 0.45*h`, `psi0 = 0.3, psi1 = 0.5`, `alpha in {0, 1e-10, 1.0}`), the `alpha -> 0+` jump vanishes (`max_diff < 1e-9` at `1e-10`), the midpoint `0.5*(mu0 + mu1)` is invariant to `< 1e-14` across all `alpha`, exact arm moments and `[0, 1]` bounds hold, and treatment-swap equivariance is exact.
- **Misspecified-prognosis gate (§3.3):** Requiring accepted `alpha > 0` to pass both factual arm-loss AND propensity-orthogonalized outer-OOF R-loss (`((Y - m0_marg) - (A - e_oof)*d_tau)^2` vs `(Y - m0_marg)^2`) immediately rejects Astra's Appendix 2 counterexample (`Y = h, m = 0, tau = 1.2*alpha*g*h`, `orth_rloss_mean_diff > 0` for every `alpha > 0`, returning `selected_alpha = 0.0`).
- **Rare-binary constant-effect false openings (200-draw Monte Carlo, exact `run_v33_audit_eval.py` seeds `[90233, 0..199]`):**
  - `V3.3`: **`26/200 (13.0%)`** false openings (`coverage = 100%`, `16/16` all-zero coverage).
  - `V3.4`: **`2/200 (1.0%)`** false openings (`coverage = 100%`, `16/16` all-zero coverage) — a **13x reduction**.
- **Null/constant laws in 8-law repeated-draw sanity check (`+20000`, 5 draws each):** `V3.4` reduced false openings across the 4 null/constant laws (`law01`, `law02`, `law04`, `law07b`) from `3/20` (`V3.3`) to **`0/20`** (`V3.4`).
- **Framing correction:** We explicitly treat the outer-OOF deployed-rule gate as a **prediction-risk selection heuristic**, not a formal calibrated 5% hypothesis test of treatment-effect heterogeneity.

---

## 4. Confounding, Generalization & Balance Diagnostics (§4.1–§4.3)

- **Retraction of universal CSQ limit (§4.1–§4.2):** Astra's smooth-projection control achieved `+0.279` mean ATE error on both the unrotated and rotated 3-sign confounding nulls at `n = 1500` (vs `+0.99` for `V3.3`), disproving our earlier claim that the failure reflected a universal statistical/CSQ barrier at `n = 1500, p = 12`. We retract that claim. Learning unaligned higher-order parity/interaction confounders without coordinate-index scanning remains a genuine open learner-capacity gap in the current ensemble.
- **Scope of rotation invariance in balance diagnostics (§4.3):** We correct our earlier phrasing: only the Mahalanobis-whitened RBF-MMD² (`balance_rbf_mmd2`, `balance_rbf_mmd2_z`) is rotation-invariant; coordinate-specific SMDs (`balance_max_smd_all`, `balance_rms_smd_all`) are permutation-invariant only, and the diagnostic bundle is a descriptive full-context summary rather than a fold-specific adjustment audit.
- **Scalability fix (§4.3):** `V3.4` caps RBF-MMD² at a deterministic arm-stratified subsample `max_mmd_n = 1500` (`~18 MB` dense kernel matrix instead of `3.2 GB` at `n = 20,000`) and logs `balance_mmd_n_used`.

---

## 5. Text Representations, Unit Canonicalization & Extraction Fidelity (§5.1–§5.4)

### 5.1 Candid Attribution on Lexicon F (`T3` Draw 0)

Directly testing Astra's §5.1–§5.2 critique with a clean 3-way ablation on `V3.4` (`lawT3_transfer_overlap_cont_het`, draw 0, `n_folds = 3`, CPU `TinyOncBERT`):

| Configuration | ATE (Truth `0.30`) | Covered | PEHE | Flat PEHE | CATE `r` | `alpha` |
|---|---:|:---:|---:|---:|---:|---:|
| `raw_off` (raw notes, `use_neural_numeric=False`) | `2.3947` | No | `2.7824` | `2.7824` | `0.0000` | `0.0` |
| `canonicalized_off` (SI unit normalization ONLY, `use_neural_numeric=False`) | `0.9986` | No | `2.0230` | `1.9463` | `-0.0247` | `1.0` |
| `canonicalized_on` (SI unit normalization + `TinyOncBERT` NumKM) | `1.0059` | No | `2.0390` | `1.9490` | `-0.0384` | `1.0` |

**Conclusion (zero spin):** Astra was completely right. Virtually the entire T3 error reduction came from **deterministic SI unit canonicalization**, not from frozen `TinyOncBERT` mention clustering. On completely unseen query phrasings, frozen `TinyOncBERT` `[MASK]` cosine clustering achieves `mean_last_probe_r2_q = 0.3356` and `mean_same_unit_diff_probe_r2_q = -0.0028` (failing to separate same-unit pairs under template shift) and does **not** beat a flat constant CATE (`2.039` vs `1.949`). Earlier claims attributing T3 gains to neural clustering are retracted; zero-shot cross-template numeric concept transfer remains an open research problem.

### 5.2 Fixed Extraction Fidelity Metric (§5.3) & Unit Parser Hardening (§5.4)

- **§5.3 fix:** `evaluate_extraction_fidelity` now requires out-of-sample recovery (`probe_r2_q >= 0.25`, `best_abs_r_q >= 0.30`, `same_unit_diff_probe_r2_q >= 0.25`) AND distinct columns to credit a separated pair. Verified on `T3` draw 0: 50 independent Gaussian noise columns score `same_unit_raw_index_collision_rate = 0.00` (showing the old metric's flaw) and fixed **`same_unit_false_join_rate = 1.00`** (complete failure).
- **§5.4 fixes (`neural_numeric.py`, `PREPROCESSING_VERSION = "num_v3_si_2026_12_20"`):**
  - Case-insensitive `K/ul`, Unicode superscripts (`135 × 10⁹/L`), and asterisk powers (`135 10*3/uL`) all parse identically to `135000 /uL`. Verified end-to-end on Astra Appendix 7 with real `TinyOncBERT` (`tests/test_unified_v34.py::test_v34_appendix7_six_platelet_unit_spellings_end_to_end`): **all 6 platelet spellings give `delta < 1e-8`, `PEHE < 0.15`, and `0` sign reversals**.
  - Precision-preserving `_fmt_canonical_number` uses `:.8g` for small/large magnitudes so `1 pg/mL`, `20 pg/mL`, `45 pg/mL`, and `0.04 ng/mL` remain exact and distinct (never `0 g/dL`).
  - `mEq/L` is separated into `"equiv_conc"` (distinct from `"molar_conc"` `mmol/L`).
  - Whitespace-aware slash lookaheads `(?!(?:\s*/|\^))` plus `"mg/mL"` in `"mass_conc"` ensure `5 mg / mL` and `5 mg/mL` both parse as `0.5 g/dL` (`mass_conc`), never partial mass.
  - Exponent bounds (`abs(exp) > 30`) prevent `OverflowError` on malformed strings such as `3 x10^400/L`.

---

## 6. Cadence Policy, Development Benchmarks & Reproducibility (§6.1–§6.3)

- **Embedded header stripping (§6.1):** `V3.4` (`exclude_cadence=True`) strips embedded `Pre-index day -N`, `Day -N`, `Registry ID ...`, `MRN ...`, `Visit #...`, and calendar dates before collapsing consecutive identical notes, and `neural_numeric.py` excludes `Pre-index day -N` from clinical numeric mentions. We explicitly document `exclude_cadence` as a **limited cadence and administrative-header ablation**, not a general solution to causal adjustment-set selection or informative missingness/utilization confounding.
- **Benchmark framing & `+200` noise criterion (§6.2):** We retract the "zero regressions" phrasing from the 2026-12-19 response. Five-draw repeated-draw comparisons are development sanity evidence (not noninferiority proofs), and the `2.035x` PEHE ratio on the `+200` noise-column probe fails the original `1.25x` `anti_cheating.py` criterion (clearing only a looser absolute PEHE threshold).
- **8-Law `V3.4` vs `V3.3` Development Sanity Check (`draw_offset = +20000`, 5 draws each):**

| Law | `V3.3` Mean PEHE | `V3.4` Mean PEHE | `V3.3` Cov / Opens | `V3.4` Cov / Opens |
|---|---:|---:|:---:|:---:|
| `law01_randomized_null` | `0.0617` | `0.0617` | `5/5` / `0` | `5/5` / `0` |
| `law02_linear_conf_null` | `0.1390` | `0.1390` | `4/5` / `0` | `4/5` / `0` |
| `law04_rare_event_binary` | `0.0076` | `0.0076` | `5/5` / `2` | **`5/5` / `0`** |
| `law06_nonph_diff_censor_rmst` | `42.6702` | **`41.3093`** | `5/5` / `3` | **`5/5` / `3`** |
| `law07a_notes_only_het` | `0.1394` | **`0.1323`** | `5/5` / `2` | **`5/5` / `3`** |
| `law07b_notes_only_null` | `0.0256` | **`0.0236`** | `5/5` / `1` | **`5/5` / `0`** |
| `law08_bin_vis_mar_het` | `0.1330` | `0.1353` | `5/5` / `1` | `5/5` / `0` |
| `law08_cont_vis_mar_het` | `0.3047` | `0.3143` | `5/5` / `5` | `5/5` / `5` |

- **Continuous `outcome_scale` (§6.3):** Added `+ E[e(X)(1-e(X)) tau(X)^2]` to `numeric_notes_transfer_eval.py`.

---

## 7. Deterministic Outer-Fold Parallelism & Explicit Fallback Logging (§7)

In `unified_v3.py`, `ThreadPoolExecutor` has been removed completely. `_execute_outer_fold_universes` now probes spawned-worker startup with `_worker_startup_probe()` strictly inside a startup `try/except (OSError, PermissionError, RuntimeError)` guard:
1. If worker startup fails (e.g., restricted `/dev/shm` or simulated `OSError`), execution falls back strictly to `"sequential_fallback"` with **exact `0.0` diff** vs `n_fold_jobs = 1`, caller `torch.get_rng_state()` **100% preserved**, and the exact error logged in `extra["fallbacks"]`.
2. Once workers boot, `pool.map(...)` runs outside the startup guard so genuine fold-execution exceptions propagate unmodified and are never masked or retried under a different backend.
3. `_fit_residual_mlp_model` now logs import, non-finite, and training exceptions into `fallbacks` when `V3.4` passes the fold fallback list.

---

## 8. Verification Summary & Remaining Open Frontiers

- **Automated tests passing (`72/72`):**
  - `tests/test_neural_numeric.py` (`+1` comprehensive §5.4/§6.1 audit regression test)
  - `tests/test_numeric_notes_transfer_eval.py` (`+1` §5.3 Gaussian-noise control + §6.3 exact factual `Y` SD test)
  - `tests/test_unified_v34.py` (`11` test cases reproducing Astra Appendices 1, 2, 3 [bin/cont/rmst], 7, and 9, plus §2.4, §4.3, §6.1, AST/zero-`np.empty`/zero-`ThreadPoolExecutor`)
  - `tests/test_unified_v33.py`, `tests/test_repeated_draw_eval.py`, `tests/test_numeric_notes_eval.py`, `tests/test_swarm_bench_v1.py` (`48/48` passed, including exact bit-for-bit legacy preservation vs `e3bb9335`)
  - Direct git verification of `UnifiedCausalPipelineV33` vs `79ab6f45`: `max_diff == 0.0` on binary, continuous, and RMST.
- **Explicitly open research frontiers (not claimed solved):**
  1. Zero-shot numeric concept transfer across completely unseen clinical note phrasings (beyond deterministic SI unit canonicalization).
  2. High-order unaligned/rotated interaction confounding (`k >= 3` parity/XOR mechanisms) without coordinate-axis leakage.
  3. Multimodal `longitudinal_ts` vs `text_num_neural` deduplication (explicitly deferred by user direction).
  4. Independent held-out external evaluation under separate control.
