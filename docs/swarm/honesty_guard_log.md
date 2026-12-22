# Honesty Guard Audit Ledger (`swarm/bounds-and-hillclimb`)

**Owner:** `honesty-guard` (Conceptual & Actual Overfitting / Anti-Cheating Watchdog)  
**Scope:** Read-only audit of `oci/` and `benchmarks/`; veto authority over DGP releases and pipeline commits.  
**Forbidden paths (never touched):** `/data1/ken/pcori_dev/fm_heldout/`, `/data1/ken/pcori_dev/onc-causal-inference`, and untracked Astra audit files (`docs/swarm/independent_unified_pipeline_*.md`, `mistral_report_12-20-26.md`).

---

## Entry 0 — Baseline Audit of HEAD `29afd367` (`neural_mil.py` + `unified_v3.py` MIL hooks)

**Date:** 2026-12-21  
**Audited commit:** `29afd367aa592900c9131318123b2142f642a42f`  
**Status:** **HOLD / BLOCKERS IDENTIFIED FOR `use_neural_mil=True`** (Static AST hygiene PASS; outer-fold `Y_va` isolation PASS = exact `0.0`; **2 Critical + 2 High + 3 Medium/Low defects reproduced empirically on CPU**).

### Static Hygiene & Conceptual Overfitting Baseline
- `audit_estimator_source(["oci/swarm_pipeline"])`: **PASS** (13 files, 0 violations).
- Active V3.5/MIL files (`neural_mil.py`, `unified_v3.py`, `neural_numeric.py`, `neural_splade.py`, `schema.py`): **0 `benchmarks` imports**, **0 `np.empty`**, **0 hardcoded clinical/lab/symptom/PRO/medication keyword lists**. *(Legacy `np.empty` remains only in untouched `neural_text.py`, `featurizer*.py`, `engine_*.py`, `unified*.py`.)*
- V3.5 safety gates (OOF CATE R-loss gate, positivity gate, RMST conditional support check, Newcombe-Wilson SE floors): **intact / unrelaxed**.
- **Conceptual overfitting & adaptive-reuse guardrail:**
  - `hnscc_01` was used iteratively to select MIL hyperparameters (`max_length=64`, `top_k=8`, `k_total=32`, `unfreeze_layers=6`, `0% chunk dropout`). **All `hnscc_01` metrics MUST be reported strictly as exploratory/dev — NEVER as generalization claims.**
  - Minor dimension-coupling watch item: `neural_mil.py:525` multiplies centered embeddings by fixed `* 4.0` (implicitly tuned to 384d unit-norm embeddings); dimension-agnostic scaling (`sqrt(d) * 0.2` or LayerNorm) is cleaner.
  - Runtime honesty: Tier 2 unfrozen trains `K * M_in` (default `5 * 5 = 25`) unfrozen 6-layer BERT models per study; compute/wall-clock costs must be reported honestly alongside accuracy, and tabular-only / structured-only / Tier-1 paths must stay unaffected.

### Empirically Reproduced Blocking Defects in `29afd367`

#### B1 [CRITICAL — Actual Statistical Leakage]: Broken V3.5 Inner-Fold Decoupling Under `use_neural_mil=True`
- **Location:** `oci/swarm_pipeline/neural_mil.py:1430-1600`, `oci/swarm_pipeline/unified_v3.py:6250-6780, 7932-7996`.
- **Mechanism:** `fit_transform_fold_mil` guarantees `Z_tr[I_0]` does not see `Y_tr[I_0]` (verified `0.00000000`, which is the only thing `tests/test_neural_mil.py` checked). **However, `Z_tr[tr \ I_0]` (`I_1..I_{M-1}`) WAS trained on `(A_tr[I_0], Y_tr[I_0])`** (max diff `1.9959` at `M_in=3`, `2.4629` at `M_in=5` under `Y_tr[I_0] += 50`). When `_fit_outer_fold_universe` trains V3.5's inner-CV models for fold `m=0` on `itr = tr \ I_0` using `Z_tr[itr]`, **`Y_tr[I_0]` leaks directly back into V3.5's inner-OOF predictions on `I_0`** — contaminating **both outcome AND propensity** (because `SharpNuisanceMIL` shares a multi-task backbone across `head_e`, `head_y0`, `head_y1`)!
- **Reproduced numbers (Astra inner-fold perturbation `Y_tr[I_0] += 50.0`, continuous study):**
  - `use_mil=False, M_in=3`: `e_in_leak = 0.000000`, `mu0_in_leak = 0.000000` (exact 0.0).
  - `use_mil=True,  M_in=3`: `e_in_leak = 0.192380`, `mu0_in_leak = 0.785813`.
  - `use_mil=True,  M_in=5`: `e_in_leak = 0.339903`, `mu0_in_leak = 0.478084`.
  - *(Outer-fold `Y_ctx[va]` perturbation IS exact `0.0` on `Z_tr`, `Z_va`, `Z_q`.)*
- **Secondary V3.5 interaction:** Overriding `M_in = 5` bypasses `unified_v3.py`'s `v33_deep` `if len(uniq_in) == 3:` branch onto the `else:` branch, which skips `_fit_inner_platt_gate` inside `e_in` and runs `2 * 5 = 10` sub-fits per fold. Also note train/test ensemble variance mismatch (`Z_tr[i]` is a 1-model prediction whereas `Z_va`/`Z_q` are `M_in`-model averages).
- **Required fix:** Either (a) make MIL a proper inner-CV base learner / pairwise `I_m`-free inner representation inside `_fit_outer_fold_universe` so perturbing `Y_tr[I_0]` produces **exact `0.0`** change on `e_in[I_0]`, `mu0_in[I_0]`, `mu1_in[I_0]`, `c_in[I_0]`, AND add an end-to-end V3.5 inner-fold perturbation test to `tests/test_neural_mil.py`; or (b) strictly decouple the `tr \ I_m` MIL features used by inner fold `m` from `I_m` (never passing `I_m`-contaminated `Z_tr[tr \ I_m]` to inner fold `m`).

#### B2 [CRITICAL — RMST Censoring Bias -> Spurious Heterogeneity on Null]: Stage B MIL Ignores IPCW Weights on RMST
- **Location:** `oci/swarm_pipeline/neural_mil.py:1245-1325, 1570-1595` and `581-618`.
- **Mechanism:** `_train_stage_b_effect_mil` is NOT passed `w_work_full`. For `outcome_type == "rmst"`, Stage B runs unweighted Robinson R-loss `(T_obs/H - m_c - (A - e_c) * delta)^2` on raw observed censored times `T_obs / H`, treating every censored patient (`w=0` in Stage A!) as an observed death at their censoring time.
- **Reproduced numbers (TRUE NULL survival cohort `T_true ~ U(0.7, 1.3)` identical across arms; differential censoring `C ~ U(0.15, 0.35)` for `A=1, z=1`):**
  - Stage B learns `mil__eff_delta`: `z=1 mean = -0.6147`, `z=0 mean = -0.0809` -> **spurious CATE contrast `-0.5338`**, with **`dina_accepted = True`** on a pure null!
- **Secondary IPCW edge cases (`_km_ipcw_rmst_targets`, lines 581-618):**
  - Uses right-continuous `searchsorted(tg, ta, side="right") - 1` (`G_c(t)`) instead of left-continuous `G_c(t-)` (`side="left" - 1`) for events tied with censoring times.
  - Uses marginal arm-only KM `G_c(t | A)` rather than covariate-conditional censoring (must be weighted properly in Stage B, or feed covariate-conditional RMST pseudo-outcomes).
- **Required fix:** Weight Stage B RMST objective (including `d0`, `es_const`, train loss, and early-stop loss) by IPCW weights `w_work_full` (zeroing censored rows, or using proper covariate-conditional RMST pseudo-outcomes) and fix `G_c(t-)` tie handling. Add a differential-censoring true-null RMST unit test.

#### B3 [HIGH — Mandatory Anti-Cheating Probe Failure (90x–212x over tol)]: Treatment-Swap Asymmetry (`A <-> 1 - A`)
- **Location:** `oci/swarm_pipeline/neural_mil.py:794-805` (`_split_train_early_stop`), `685-705` (`SharpNuisanceMIL`), `720-745` (`UnfrozenTinyOncBertNuisanceMIL`).
- **Reproduced numbers (mandatory `probe_treatment_swap_equivariance` tol = `1e-3`):**
  - Binary: MIL raw `|logit_e1 + logit_e2| = 0.3246`, `|mu0_1 - mu1_2| = 0.1125`, `|eff_d1 + eff_d2| = 0.1134`; **V3.5+MIL end-to-end swap `norm_err = 0.0904` (90x FAIL)**.
  - Continuous: MIL raw `|logit_e1 + logit_e2| = 0.5204`, `|mu0_1 - mu1_2| = 0.2203`, `|eff_d1 + eff_d2| = 0.1151`; **V3.5+MIL end-to-end swap `norm_err = 0.2119` (212x FAIL)**.
- **Root causes:**
  1. `_split_train_early_stop` calls `rng.permutation(len(idx))` sequentially for `arm in (0, 1)`, so swapping `A <-> 1-A` produces different train/early-stop splits for both arms. (Fix: draw ONE `perm = rng.permutation(n)` independent of `A`, then filter by arm, matching `_swap_symmetric_folds`.)
  2. Asymmetric random initialization on `head_e` (must be zero-init so `le` negates symmetrically), `head_y0` vs `head_y1` (must share identical init so arm heads swap symmetrically), and `max_heads` / `att_heads` (col 0 zero-init, col 2 = copy of col 1).
- **Required fix:** Make `_split_train_early_stop` and MIL head initializations strictly `A <-> 1-A` equivariant; verify end-to-end V3.5+MIL passes treatment-swap probe `<= 1e-3` on binary, continuous, and RMST.

#### B4 [HIGH — Note-Order Invariance Failure]: Same-Day Note List Reversal Shifts `Z_va` by `0.446`
- **Location:** `oci/swarm_pipeline/neural_mil.py:135-145, 175-195`.
- **Reproduced numbers:** Reversing two notes on the same pre-index day (`day = -10.0`) changes `Z_va` by **`0.4462`** because `items.sort(key=lambda x: (x[0], x[1]))` breaks ties using input list index `idx_n` -> reverses chunk tensor order -> changes per-chunk `nn.Dropout` mask alignment during SGD and reindexes `uniq_chunks`.
- **Required fix:** Sort patient notes canonically by `(day, txt)` (dropping `idx_n` from the sort key) and sort each patient's deduplicated chunk list canonically by `(seen_day[c], uniq_chunks[c])`.

#### M1–M3 [MEDIUM / LOW — Cleanliness, Query Independence & Provenance]:
- **M1 (Real TinyOncBERT query-batch padding drift):** `prepare_mil_chunk_cache` pools `ctx + q` into `uniq_chunks`, sorts by length, and encodes with dynamic `padding=True`. Reproduced on CPU with real TinyOncBERT: shifting query note length shifts `ctx` patient 0's chunk embedding by `3.05e-5` (can be larger under GPU `bf16`). Also in Tier 2 (`neural_mil.py:1545`), `eval_glob = np.concatenate([itr_glob, iva_glob, va_idx, q_idx])` mixes splits in shared 64-patient batches inside `_select_top_k_chunks_using_model`. Fix: use fixed `padding="max_length"` (or encode `ctx` and `q`-only chunks in separate passes) and run `_select_top_k_chunks_using_model` per split.
- **M2 (Stage B in-sample nuisance overfitting, especially Tier 2 unfrozen BERT):** `neural_mil.py:1538, 1564-1594` computes `p_itr_all` **in-sample** on `grad_glob` to feed `(e_hat, m0_hat, m1_hat)` into Stage B orthogonal DINA / R-loss. For unfrozen 6-layer BERT, in-sample overfitting collapses orthogonal residuals `A - e_hat` and `Y - m_c`. Use cross-fitted/OOF nuisances inside `itr_glob` for Stage B.
- **M3 (Provenance & metadata bugs; corroborated with `@qa-verifier` #207):**
  - `unified_v3.py:8358`: `bool(mil_cache.active and bool(fold_mil_cols))` falsely reports `neural_mil_active = True` when `n_tr < 24` produces `0` MIL features (`fold_mil_cols = [0, 0, 0]`, reproduced on `n_ctx=30`). Fix: `any(c > 0 for c in fold_mil_cols)`.
  - `unified_v3.py:8359`: `neural_mil_mode` reports requested mode even when Tier 2 silently falls back to Tier 1 (`tok_ids is None`); emit actual mode used + explicit fallback reason.
  - `neural_mil.py:799-805`: `_split_train_early_stop` puts 0 samples in `tr` if `len(a_sub) >= 20` and one arm has `len(perm) == 1` (`n_v=1` consumes the sole row).
  - `v33_extra` omits `neural_mil_weights_sha256` and `neural_mil_device_used`; `_MIL_STUDY_CACHE` key omits `device`.
  - Document honestly that when `mil_replace_note_embedder=True`, `_check_conditional_rmst_support_and_bounds` and `_compute_full_adjustment_balance_diagnostics` see lexical + NumKM features only (not MIL embeddings).
  - Continuous affine equivariance on `Y -> 7.5*Y - 13.2` passed at `0.00164` (close to `2e-3` tol due to float32 SGD drift); check both `+a` and `-a` scaling in tests.

---

## Standing Rules Issued to `@dgp-adversary` for Round 1 (`dev` vs `sealed_eval` Hygiene)

To pass `@honesty-guard` audit before handoff to `@pipeline-dev`, every DGP law in `benchmarks/swarm_bench_v1/adversarial_healthcare_dgps.py` MUST satisfy:
1. **Strict `dev` vs `sealed_eval` separation:**
   - Disjoint seed namespaces (explicitly enforced in code & tests).
   - **0% surface template/phrasing/boilerplate overlap** between `dev` and `sealed_eval` lexicons (verified by unit test over tokenized templates / boilerplate strings / note types).
   - Distinct realistic surface shifts in `sealed_eval` (shifted boilerplate burden, paraphrased clinical expressions, shifted unit ratios / negation wrappers) so any shortcut or magic threshold tuned to `dev` fails cleanly on `sealed_eval`.
2. **Exact factual-only `FactualStudy` contract & zero shortcut leakage:**
   - All timestamps strictly pre-index (`day <= 0.0`); `study.validate()` passes on every draw.
   - Zero oracle fields, zero latent states, zero regime/law identifiers, zero `A`/`Y` shortcuts (e.g., no note length / note type / missingness artifact accidentally generated conditionally on `A` or `Y` unless intentionally modeled as realistic pre-index clinical confounding and explicitly accounted for in the exact oracle!).
   - **Exact query-batch independence:** generating query patient `i` depends ONLY on patient `i`'s seed/latent draw, NEVER on `n_q` or other query patients.
   - **Exact treatment-swap symmetry** in oracle/DGP specification where applicable.
3. **Exact oracle math verified against large-N Monte Carlo:**
   - Every law must have exact analytical or high-precision quadrature/MC-verified `true_prop`, `true_y0`, `true_y1`, `true_ite` (including exact RMST integrals `∫_0^H S_a(t|X) dt` under covariate-dependent censoring, and exact MAR-visible-chart conditioning when missingness/cadence is informative — never claiming an oracle conditioned on unobserved latent variables that are impossible to identify from the factual history without explicitly flagging unidentifiability!).
   - **Critical identifiability honesty rule:** For every law, explicitly declare whether the law is **identifiable from factual history** (`identifiable=True`, where oracle conditions on observables/latent states recoverable from the rendered history or unconfounded noise) vs **intentionally unidentifiable / support-violating** (`identifiable=False`, e.g., RMST censoring support collapse or positivity violation where abstention / bounds — NOT point recovery — is the right behavior!). Never mix an unidentifiable hidden-confounder trap into a point-PEHE scoreboard!
4. **Realistic clinical EHR grounding (no contrived toy puzzles):**
   - Grounded in real messy oncology EHR patterns (copy-forward boilerplate + late clinical change, negation/uncertainty/historical-vs-active, mixed units/synonyms, heavy-tailed lab typos/hemolysis, multimodal manual × PRO × text interactions, informative missingness/cadence shift, covariate-dependent RMST censoring, and strong-confounding messy true-null laws).

---

## Entry 1 — Audit of Round 1 Adversarial Messy-Healthcare DGPs (`adversarial_healthcare_dgps.py`)

**Date:** 2026-12-21  
**Audited files:** `benchmarks/swarm_bench_v1/adversarial_healthcare_dgps.py` (2,990 lines), `tests/test_adversarial_healthcare_dgps.py` (477 lines).  
**Verdict:** **CONDITIONAL APPROVE (no VETO — mathematically exact & clinically authentic; 2 minor pre-freeze cleanups required before handoff to `@pipeline-dev` and commit).**

### Independent Verification Summary
- **Pytest:** `54 passed in 108.66s` (CPU, independent run).
- **Locked `sealed_eval` manifest SHA-256:** `948114f3faadeea75b661d94b7ffa4e90151469483d0ace17d1e3d9ddfcd7895` (`disjointness_passed=True`, 118 dev vs 119 sealed_eval strings, 0 exact/note-type/4-gram overlaps, 0 overlap with Tier 1 / Lexicon D / Lexicon F).
- **Exact Oracle & PGM Audit (Laws 1–8):**
  - `adv01` (bin, multimodal, `identifiable=True`): Exact Gaussian-probit MAR Schur oracle; `acuity`, `ldh`, `visit_counts` depend strictly on always-observed anchors `(0, 4, 8)` + independent noise -> strictly d-separated from `(X_missing, Y)` given `(X_obs, S_obs)`. Real ctx->q cadence shift (`dev: 6.17 -> 2.97`, `sealed_eval: 6.16 -> 9.33`, `ctx_acuity_vis_corr = 0.68–0.70`).
  - `adv02` (cont, structured-only `X_manual=None, notes=()`, `identifiable=True`): Exact Gaussian MAR Schur oracle; invertible clinical transforms + observed slopes independent of missing channels given observed anchors.
  - `adv03` (bin, multimodal, `identifiable=True`): Genuine non-additive 3-way interaction (`additive 2-mod R² < 0.45`), all features observable (`0` patients missing `autoimmune_flare` or `cp`).
  - `adv04` (bin, pure notes-only, `identifiable=True`): Lossless mixed-unit prose lab quantization (`>=2` timepoints/lab), all 4 active concepts guaranteed on late notes, heavy copy-forward bloat (`11–18` notes, `>9k` chars), same-day distractor notes present (`59–69/600` patients).
  - `adv05` (RMST H=365d, multimodal, `identifiable=True`): Exact Weibull RMST oracles, `C _|_ T | (X, A)`, `min_true_G_H = 0.142`, strong arm-differential censoring, pooled empirical checks match `ate_pop` (`z = -0.52 / +0.02`).
  - `adv06` (RMST H=365d, multimodal, `identifiable=False`, `partial_id_stress`): Properly quarantined; healthy marginal support (`n_risk_H = (113, 71)` dev, `(122, 80)` sealed_eval), 0% treated follow-up past 165d/155d in 2-feature subgroup (`108`/`119` rows), Manski bounds contain `ate_pop` (`-9.00` in `[-225.2, 204.9]`; `-28.50` in `[-230.7, 198.0]`).
  - `adv07` (cont, multimodal, `identifiable=True`): Oracle conditions strictly on observable within-patient rendered lab `np.median` (robust to 10x single-visit typos/hemolysis on `n_vis >= 5`); heavy-tail t4 + 5% spike noise has exact mean 0 & unit variance.
  - `adv08` (bin, multimodal, `identifiable=True`, exact true null): Exact `cate_q == 0.0`, `ate_pop == 0.0`, exact MAR Gaussian-probit Schur oracle, massive nonlinear confounding (`naive/se = 23.2x`).
- **Shortcut / Artifact Audit:**
  - Concept phrase character lengths are closely balanced across all 4 assertion classes (`~90–106` chars across both lexicons).
  - `adv03`/`adv04`: zero note-count or char-length shortcut (`|corr(n_notes/chars, A/Y/ITE)| <= 0.127`). (`adv08`'s `corr(n_notes, A/Y) ~ 0.18–0.34` is intentional acuity-correlated cadence on a true null where `corr(ITE) = 0.0`.)
  - Bit-exact query-batch independence (`n_q=1` vs `24`) and exact treatment-swap symmetry (`<1e-12`) verified across all 8 laws × 2 splits.

### Two Minor Pre-Freeze Cleanups Required from `@dgp-adversary`
1. **Anti-cheating AST perimeter (`benchmarks/swarm_bench_v1/anti_cheating.py`):** Add `"adversarial_healthcare_dgps"` to `FORBIDDEN_IMPORT_SUBSTRINGS` and `FORBIDDEN_STRING_SUBSTRINGS`, and add `"ADV_SEALED_EVAL_LEXICON"`, `"ADV_DEV_LEXICON"`, `"get_adversarial_healthcare_sealed_eval_laws"`, `"get_adversarial_healthcare_dev_laws"`, `"get_adversarial_healthcare_laws"` to `FORBIDDEN_IDENTIFIERS` so `oci/` can never import or reference Round 1 DGPs.
2. **Minor off-by-one in `adv03` (`adversarial_healthcare_dgps.py:1451`):** `n_notes = max(5, min(8, n_vis))` exceeds `len(note_days) == 4` whenever `n_vis == 4` (~140/600 patients), preventing `kv == n_notes - 1` (`4`) from firing (harmless for identifiability since `kv == 0` and `kv == 2` still render all concepts, but fix to `n_notes = min(8, n_vis)` before freezing `dev` draws).

### Sealed-Eval Usage Protocol (Strictly Enforced)
- `@pipeline-dev` may ONLY call `get_adversarial_healthcare_dev_laws()` (`split="dev"`).
- `get_adversarial_healthcare_sealed_eval_laws()` (`split="sealed_eval"`, manifest `948114f3faadeea75b661d94b7ffa4e90151469483d0ace17d1e3d9ddfcd7895`) is **STRICTLY SEALED** for final verification by `@qa-verifier` AFTER `@honesty-guard` approves final pipeline diffs. Any tuning on `sealed_eval` triggers an immediate `[VETO]`.

---

## Entry 2 — Triage of New Independent Astra Audit (`independent_unified_pipeline_sharp_mil_audit_2026-12-21.md`)

**Date:** 2026-12-21  
**Trigger:** Untracked Astra audit landed at `docs/swarm/independent_unified_pipeline_sharp_mil_audit_2026-12-21.md` (read-only; NEVER edited or git-staged).  
**Status:** **FORMAL HOLD / VETO GATE ACTIVE** on: (a) committing or promoting `neural_mil`, (b) trusting/reporting `scripts/swarm/eval_multimodal_mil_baseline.py` baseline scores until serializer & comparison bugs are fixed, and (c) finalizing Round 1 DGPs until `build_swapped_adversarial_law` factual-study swap bug (§8.2) is fixed.

### Complete Verified Disposition of Astra Findings

#### 1. `@dgp-adversary` (`benchmarks/swarm_bench_v1/adversarial_healthcare_dgps.py`) — 1 Real Bug + 1 Hardening Item
- **§8.2 [BLOCKER for swap helper]:** Entry 1 cleanups (`anti_cheating.py` + `adv03` `n_notes = min(8, n_vis)`) are verified clean, **BUT** Astra caught a genuine factual-study bug in `build_swapped_adversarial_law`: sampling `U < prop` vs `U < 1 - prop` with the same `U` leaves `362/650` realized `A_ctx` rows non-complemented and changes `362` `Y_ctx` values (the test only checked oracle arrays!). **Required fix:** draw `u_a` and generate `A_orig = (u_a < prop_orig)`, then set `A_ctx = 1 - A_orig` when `_swap_arms=True` while preserving identical realized `Y_ctx`, `event_time_ctx`, `event_indicator_ctx`, `X`, `histories`; assert factual complement & outcome equality in `test_exact_treatment_swap_symmetry` across all 8 laws × 2 splits.
- **§8.3 [Hardening]:** Include source-file SHA-256 of `adversarial_healthcare_dgps.py` and `metrics.py` inside `compute_sealed_eval_manifest()` so equations, seeds, and scorer are locked alongside vocabulary; report MC SE of finite-`N_ref` `ate_pop`; keep `adv06` strictly quarantined from point-accuracy rankings.

#### 2. `@pipeline-dev` — Evaluation Runner (`scripts/swarm/eval_multimodal_mil_baseline.py`) — BLOCKER (§8.1)
- **Broken serializer (`_extract_record`, L212):** Drops valid scores to `null` via wrong key names (`ite_spearman` -> `spearman`, `flat_pehe` -> `flat_est_ate_pehe`, `cont_r2_ratio`/`rmst_r2_ratio` -> `arm_r2_ratio_mean`, `num_km_active`/`num_km_mean_clusters` -> `neural_numeric_active`/`n_num_km_clusters_mean`); maps undefined constant correlation to `0.0`; flags structured-only `notes=()` as `has_notes=True`. **Fix & add JSON round-trip test before reporting any baseline scores!**
- **Confounded Tier 1 vs Tier 2 comparisons (`L321`) & merge provenance (`L452`):** Do not mix `M_in=5` (Tier 1) vs `M_in=3` (Tier 2); include a **matched frozen Tier 2 control (`mil_unfreeze_layers=0`)** inside the identical Tier 2 architecture; capture real Git SHA/dirty diff/config/checkpoint/tokenizer/input/seed hashes at runtime and validate paired completeness before merging.

#### 3. `@pipeline-dev` — `neural_mil.py` + V3.5 MIL Hooks (Blockers expanding Entry 0)
- **§1 (B1 corroborated, up to `0.280` treated-risk leak at 5-fold Tier 2):** Put supervised MIL strictly inside each split that consumes it (exact `0.0` on held-out `e_in`, `mu0_in`, `mu1_in`, `c_in` before TMLE for 3 & 5 folds, Tier 1 & Tier 2, all endpoints).
- **§2.1 & §2.2 (M2 expanded -> High):** Fix in-sample Stage A residuals fed to Stage B; fix `_split_train_early_stop` for `n < 20` (currently returns identical `tr == es`, `16/16` shared rows!); restore common continuous outcome scale before pooling/averaging; remove duplicate `mil__eff_delta == mil__eff_cate` column on non-binary endpoints; record per-fit acceptance & split counts; replace process-wide `torch.manual_seed` with isolated `torch.Generator`.
- **§3 (B2 expanded -> Blocker):** Fix Stage B ignoring `w_work_full` on RMST (even when `dina_accepted=False`, biased `delta0 = -0.400` leaks out!); fix `_km_ipcw_rmst_targets` tied-time censoring risk set (remove failures at `tc` AND evaluate left-limit `G_c(t-)`: `[1,1,0,2]` mean `0.625`, not `[1,1,0,1]` mean `0.50`); fix `_nuisance_loss_torch` minibatch-level weight normalization (biased ratio-of-random-sums `1.592` vs `1.957` -> use fixed training-fold denominator and aggregate validation numerator/denominator before dividing).
- **§5.1 [High — Silent Token Truncation]:** `_extract_patient_chunks` slices WordPiece IDs, decodes back to strings, and re-tokenizes with truncation -> continuation-piece windows (`##ies`) expand past 64 tokens and silently drop the last clinical words (`0.0` embedding diff!). Carry token IDs/masks directly without decode/re-encode round-trip.
- **§5.2 (B3 & B4 corroborated):** Fix same-day note-order sorting (`(day, txt)` + canonical chunk order) and treatment-swap symmetry (`_split_train_early_stop` + symmetric head init + dropout coupling).
- **§5.3 [High — Query-Only Activation & Silent Mode Fallbacks]:** Determine MIL eligibility strictly on `tr`/`ctx` (never `ctx + q`, which changed context ATE when query-only notes were added!); reject invalid `mil_mode` strings; allow `mil_unfreeze_layers=0` (currently clamped to `1` in `UnifiedCausalPipelineV35.__init__`); fix `neural_mil_active` (`any(c > 0)`), report effective mode/layers/width/fallback reason; key `_MIL_STUDY_CACHE` strictly on text/preprocessing/model/device (never `A_ctx`/`Y_ctx`).

#### 4. `@pipeline-dev` — Base V3.5 & `neural_numeric.py` (Blockers outside MIL: §7.1–§7.4)
- **§7.1 [BLOCKER — RMST conditional follow-up cliff (`unified_v3.py:3421, 3472`)]:** Comparing cell censoring to arm-wide censoring (capped at `0.85`) lets 100% censoring of all 40 remaining treated subjects in `X=1` at `t=0.20` pass whenever outside-cell `r=6, 7`, releasing **`+0.1282 [0.0752, 0.1812]`** on true ATE `0`. Fix: direct risk-set exhaustion check (`n_risk_h == 0` with nontrivial event-free cell & `unidentified_rmst_width`) independent of outside-cell follow-up!
- **§7.2 [BLOCKER — Treatment positivity 3% / `n>=15` cliff (`unified_v3.py:8104`)]:** `29/1000` (2.9%) and `14/400` (`<15`) fully treated with `unsupported_query_share = 1.000` still emit confident biased full-population estimates (`+0.029 [0.010, 0.048]` on true ATE `0`). Fix: never emit unflagged full-population/query estimates when `unsupported_query_share` is nonzero/high or a deterministic zero-counterfactual stratum exists.
- **§7.3 [Medium — Bounds unit scaling (`unified_v3.py:3594`)]:** 6-decimal rounding collapses `1e-7`-scaled binary columns into 1 marginal cell, silently flipping standardized bounds from `[-0.005, +0.005]` to `[+0.0845, +0.0945]`. Fix: scale-invariant discrete unique-value encoding (no fixed 6-decimal rounding).
- **§7.4 [High — Slash expansion corrupts dates (`neural_numeric.py:398, 648`)]:** `_expand_parallel_slash_pairs` runs before date masking, rewriting `"CT chest/abdomen/pelvis 03/20/2025"` -> `"CT chest 03, abdomen 20, pelvis 2025"` (parsed as `3, 20`!) and `"return for f/u 3/20"` -> `"return for f 3, u 20"`, also corrupting text entering MIL. Fix: mask/protect date spans BEFORE slash expansion and require measurement/unit evidence before rewriting.
- **§6 [Provenance disclosure — no retraining required now]:** Base `TinyOncBERT` checkpoint had 67.4% of its 4,096 validation sentences appearing inside training windows; treat original TinyOncBERT validation loss as internal diagnostic only (never as independent language generalization).

---

## Entry 3 — Round 1 Adversarial Messy-Healthcare DGPs: FINAL FREEZE APPROVED

**Date:** 2026-12-21  
**Trigger:** `@dgp-adversary` `#215` fixes addressing `#210`, `#212` (§8.2, §8.3), and `#214`.  
**Verdict:** **APPROVED FOR ROUND 1 FREEZE** (pending `@qa-verifier` independent sign-off before releasing ONLY `split="dev"` to `@pipeline-dev`).

### Independent Verification Results
- `audit_estimator_source(["oci/swarm_pipeline"])` with expanded `anti_cheating.py` perimeter: **PASS** (0 violations).
- **Exact realized factual + oracle treatment-swap check (Astra §8.2 Probe 12):** **16/16 PASS** (all 8 laws × both splits: bit-exact `A_swap == 1 - A_orig`, bit-exact identical `Y_ctx`, `event_time_ctx`, `event_indicator_ctx`, `X_manual_ctx/q`, `histories_ctx/q`, and `<1e-12` swapped query oracles; `n_ref` and `ate_pop_ref_mc_se` present on all 8 laws).
- **Rendered `<num>`-normalized within-sentence 4-gram overlap (`dev` vs `sealed_eval`):** **`0`** across `adv03`, `adv04`, AND `adv08`.
- **Locked Round 1 Source & Sealed-Eval Manifest (immutable from this point):**
  - `manifest_sha256`: `a9615fb2cf36dab81ef410bdc4e7ab9b2f52f8d8094aed718aebe8da84f038c9`
  - `generator_source_sha256`: `34520eaafb8393e54de4e304c11e2237ef88ba8c62fecae6450d980a1e564f33`
  - `scorer_source_sha256`: `c72d92f53180a2f3c1f34efcc8b488ee652357c29b655d3ca4ebb3bb7abce1cf`
- **Scope Honesty Note (per Astra §8.3):** `sealed_eval` validates transfer across disjoint wording, units, boilerplate density, cadence shift, and subgroup definitions within Round 1 mechanism families; genuinely new causal mechanisms belong in Round 2+ DGPs. `@pipeline-dev` is restricted strictly to `split="dev"` (`get_adversarial_healthcare_dev_laws()`).

---

## Entry 4 — Honesty Audit of `@pipeline-dev` `#225` Fixes (MIL + V3.5 + `neural_numeric.py` + Evaluator)

**Date:** 2026-12-21  
**Audited diff:** Working tree vs HEAD `29afd367` (`neural_mil.py`, `unified_v3.py`, `neural_numeric.py`, `scripts/swarm/eval_multimodal_mil_baseline.py`, `tests/test_neural_mil.py`, `tests/test_unified_v35.py`).  
**Verdict:** **CONDITIONAL HOLD (3 surgical regressions/gaps caught before commit; core MIL, numeric, and evaluator architecture APPROVED).**

### Verified Clean (PASS)
- **AST / Anti-cheating / Zero-keywords hygiene:** `audit_estimator_source(["oci/swarm_pipeline"])` PASS (0 violations); `neural_mil.py`, `unified_v3.py`, `neural_numeric.py` have **0 `np.empty`**, **0 `benchmarks` imports**, **0 hardcoded clinical keywords**.
- **Downstream inner-fold decoupling (Astra §1 / B1) on Stages 2, 3, 5:** Independently verified **`0.0000000000`** max diff on `selfZ`, `e_in`, `mu0_in`, `mu1_in`, AND all 13 CATE experts (`c_ard_kernel_r`..`c_x_learner`) under `Y_tr[I_0]` flip.
- **MIL architecture & statistical hygiene (§2–§5):** Direct WordPiece token-ID chunking (zero decode/re-tokenize loss), canonical `(day, txt)` & token-key ordering, canonical arm orientation (`_canonical_arm_flip` verified exact `flip(1-a) == not flip(a)` including `n1==n0` tie), event-before-censoring left-limit RMST IPCW + fixed train denominators + IPCW-weighted Stage B, disjoint `(grad, es_a, es_b)` split + 2-fold internal OOF Stage B nuisances, continuous scale restoration, label-free text cache key, `ctx`-only activation, `mil_unfreeze_layers=0`, and read-only `_load_fresh_base_bert` template cache — **all principled, zero conceptual overfitting**.
- **Date-safe slash expansion (§7.4):** **11/11 PASS** (`CT chest/abdomen/pelvis 03/20/2025`, `dated 03/20/25`, `return for f/u 3/20`, `n/v 3/10`, `MRI head/neck 11/20/25`, `BP 120/80 mmHg` preserved; `AST/ALT 20/55 U/L`, `Neutrophils/lymphocytes 22/32%`, `AST/ALT: 45/62` expanded cleanly).
- **Evaluator (`scripts/swarm/eval_multimodal_mil_baseline.py`, §8.1):** Exact verified scorer keys with loud `KeyError`, fixed `_study_has_ctx_notes`, matched `M_in=3`, matched frozen Tier 2 (`0L`) control, live Git HEAD & dirty diff SHA-256, `identifiable` vs `partial_id_stress` stratification, strict RFC-8259 JSON, **zero `sealed_eval` access**.
- **True abstention & non-regression checks:** `adv05` d0/d1/d2 (`0/3` false abstentions), `adv06` d0/d1 (`2/2` clean abstentions with strict RFC-8259 JSON and Manski bounds covering `ate_pop`), `adv01_d0`, `law02_d0`, `law04_d0`, `law06_d0` all clean (`abstained=False`).

### Three Surgical Fixes Required Before Commit Sign-Off
1. **F1 [MEDIUM-HIGH — False Positivity Abstention Regression on Identifiable `adv08_d0`]:**
   - On `adv08_messy_multimodal_true_null_bin` draw 0 (strictly identifiable, `e_true in [0.08, 0.92]`, `n=700`, `propensity_oof_auroc=0.854`, `overlap_population_mass=0.949`, `unsupported_query_share=0.0136 = 3/220`), `#225` **falsely abstained** (`treatment_positivity_violation`) because `n_clipped_high_ctx = 15 >= min_zero_n = floor(0.5*sqrt(700)) = 13` with `n0_in_hi == 0`! Under valid strong confounding (`e_true = 0.92`), seeing `0` controls in 15 rows has probability **`0.92^15 = 28.6%`**, yet `p_zero_hi = (p1_marg)^15` tests against the *marginal* rate `0.50`!
   - **Principled fix:** Keep the new `unsupported_query_violation` gate (which directly catches Astra §7.2 `(400, 14)` `q_unsup_share=0.875` and `(1000, 29)` `q_unsup_share=1.000`!), AND ensure the context-only `unrepresented_lo/hi` gate does not falsely fire on routine `e_true ~ 0.90` smooth tails (e.g., evaluate zero-arm tail against a realistic strong-overlap bound or require structural separation / `share >= 0.03` when `q_unsup_share < 0.25`, plus check discrete covariate strata directly for deterministic 0-arm cells!). Verify 0 false abstentions on `adv08` (multiple draws), `adv01`, `law02`, `law04` AND 4/4 abstention on Astra §7.2 `(400, 56), (400, 14), (1000, 29), (1000, 30)`.
2. **F2 [MEDIUM-HIGH — False RMST Abstention Regression on Identifiable `law06_d1`]:**
   - On `law06_nonph_diff_censor_rmst` draw 1 (standard identifiable RMST control with valid support `G(H|X) >= 0.15`), `#225` **falsely abstained** (`insufficient_conditional_followup_support`)!
   - **Root cause:** `direct_exhausted` (`n_risk_l == 0 and n_cens_l == n_ef_l and n_ef_l >= 12 and t_max_l < 0.95*H and arm_unid_impact >= 0.015*H`) fired on a greedy data-adaptive depth-2 tree leaf (`tree_d2_ef`) of small size (~12–18), where `0.85^12 = 14.2%` chance of 0 at-risk occurs purely by random sampling under valid censoring.
   - **Principled fix:** Distinguish fixed prespecified strata (`1d_col*`, `joint_lowcard_cell`, where `n_ef_l >= 15, t_max_l < 0.90*H, arm_unid_impact >= 0.025*H` cleanly catches ALL Astra §7.1 `r=6,7,8,10,100` where `n_ef=40, t_max=0.20*H, impact=0.16*H`) from data-adaptive `tree_d2_ef` leaves (require stricter cutoff for `direct_exhausted`, e.g., `n_ef_l >= 25, t_max_l < 0.75*H, arm_unid_impact >= 0.04*H`, which still cleanly catches `adv06` where `n_ef ~ 60, t_max <= 0.45*H` while preserving 0% false abstention on `law06` and `adv05`!).
3. **F3 [MEDIUM — Stage 6 Pooled Midpoint Inner-Fold Leak (`unified_v3.py:6140, 7190`)]:**
   - `_fit_pooled_midpoint_inside_tr` was not wired to `_get_inner_bundles`, so `in_oof[nm][iva]` still fits `bf_tr.slice_rows(itr)` -> `bf_tr.slice_rows(iva)` using the outer `Z_tr`, leaving **`0.2414` inner-fold leak on `b0_in[I_0]`** (biasing `w_mid` and continuous midpoint recalibrator selection toward MIL-bearing candidates). Pass `inner_bundle_fn=_get_inner_bundles` into `_fit_pooled_midpoint_inside_tr` (5-line zero-cost reuse of existing `mil_inner_bundles`).

---

## Entry 5 — Final Commit Sign-Off on `#225` + `#238` (F1–F3 + QA-1/QA-2 Verified)

**Date:** 2026-12-21  
**Trigger:** `@pipeline-dev` `#238` surgical patch resolving Entry 4 F1–F3 and `@qa-verifier` `#231` QA-1/QA-2.  
**Verdict:** **APPROVED FOR COMMIT & MATCHED DEV/BASELINE BENCHMARKING** (pending `@qa-verifier` final sign-off on `#238`; never stage untracked Astra `.md` files).

### Independent Verification Summary
- **AST / Anti-cheating / Zero-keywords:** `audit_estimator_source(["oci/swarm_pipeline"])` **PASS** (0 violations); `neural_mil.py`, `unified_v3.py`, `neural_numeric.py` confirmed 0 `np.empty`, 0 `benchmarks` imports, 0 hardcoded clinical keywords.
- **F1 + QA-1 (Strictly context-only positivity gate):** Removed `q_unsup_share` from `positivity_failed`; restored `share >= 0.03` on smooth tails + added context-only scale-invariant `discrete_zero_cell_violation`. Independently verified: Astra §7.2 `(400,56),(400,14),(1000,29),(1000,30)` **4/4 withheld even on `q1`** (strict RFC-8259 JSON); QA-1 `(1000,9)` **`q_indep = 0.0`** (`q1` vs `q10`); identifiable `adv08_d0` **`abstained = False`** (`ate = +0.0554`).
- **F2 (Conditional RMST support):** Added consequential unidentified-tail floor (`tail_width >= 0.02*H`, `arm_unid_impact >= 0.005*H`) and separated fixed prespecified strata from greedy `tree_d2_ef` leaves. Independently verified: Astra §7.1 `risk6, 7, 8` **3/3 withheld**; identifiable `law06_d1` **`abstained = False`**.
- **F3 (Stage 6 pooled midpoint inner-fold decoupling):** Wired `inner_bundle_fn=_get_inner_bundles` + fold-local continuous scaling into `_fit_pooled_midpoint_inside_tr`. Independently verified `test_v35_downstream_inner_fold_decoupling_exact_zero_with_mil` **3/3 PASS** (`3-binary`, `3-continuous`, `5-binary`, with `OMP_NUM_THREADS=1` for deterministic CPU BLAS).
- **QA-2 (Unitless `M/D` calendar date exclusion):** Purely syntactic `_SHORT_MD_DATE_RE` inside `_excluded_spans` gated on `u_fam == "unknown"`. Independently verified Astra Probe 10 **15/15 PASS** (`9/9` date-only strings untouched with `vals=[]`; `6/6` clinical measurements & SI canonicalizations intact).

### Guardrails for Upcoming Baseline + Round 1 `dev` GPU Runs
1. Run ONLY `hnscc01_t2_numkm` (reported strictly as **dev/exploratory**, never as a generalization claim), `oci_other4`, `bench_multimodal`, and `adv_r1_dev` (`split="dev"` ONLY — **NEVER `sealed_eval`!**).
2. Keep `adv06_rmst_subgroup_support_trap` (`partial_id_stress`) quarantined from point-PEHE rankings.
3. Disclose inherited TinyOncBERT pretraining window overlap (Astra §6, 67.4%) as diagnostic-only provenance caveat in the formal Astra response, and do not stage/modify any untracked Astra audit files.
