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

---

## Entry 6 — Audit of Phase 1 `099ca0ee` Results & Pre-Implementation Guardrails for Round 1 Fixes

**Date:** 2026-12-22  
**Audited artifacts:** `docs/swarm/results_hnscc01_dev_baseline.json` (4 records), `docs/swarm/results_adv_r1_dev_baseline.json` (60 records), and `@pipeline-dev` `#268` Round 1 fix proposals.

### Artifact Hygiene & Runtime Honesty Audit
- **Strict RFC-8259 JSON (`parse_constant=reject`):** **PASS** on both files.
- **Provenance & Split Hygiene:** **PASS** — all 64 records stamped clean `git_head=099ca0ee, git_dirty=False`; strictly `dev` / exploratory only (`hnscc01_t2_numkm`, `adv_r1_dev`), **0 `sealed_eval` contamination**; `adv06` cleanly quarantined in `partial_id_stress` (`8/8` abstentions, `8/8` Manski bounds cover `ate_pop`).
- **Runtime Honesty Disclosure (must appear in all summary tables!):**
  - `hnscc_01` (`dev_exploratory_only`, `n_ctx=2000`): `v35_default` **1,155s (19.2m)** | `t1_numkm` **2,303s (38.4m, 2.0×)** | `t2_frozen0` **3,058s (51.0m, 2.6×)** | `t2_6L` **3,643s (60.7m, 3.2×)**.
  - `adv_r1_dev` (`n_ctx=600–700`, mean/max): `v35_default` **68.9s / 140.4s** | `t1_numkm` **187.1s / 383.4s (2.7×)** | `t2_frozen0` **357.4s / 555.0s (5.2×)** | `t2_6L` **433.3s / 684.0s (6.3×)**.
  - **Honest scientific takeaway on `099ca0ee`:** On `adv_r1_dev` paired identifiable mean (6 note-bearing laws), `t1_numkm` (`0.8957` PEHE/flat, `187s`) and `t2_frozen0` (`0.8910`, `357s`) matched or slightly beat `t2_6L` (`0.9009`, `433s`, 6.3× compute), whereas `t2_6L` showed its best edge on `hnscc_01` (`dev_exploratory_only`: PEHE `0.1013` vs `0.1037` `t1` / `0.1062` `t2_frozen0` / `0.1155` default). Always report runtime alongside accuracy and never treat `hnscc_01` as generalization!

### Pre-Implementation Anti-Overfitting Guardrails on `#268` Proposed Round 1 Fixes
- **Fix #0 (Bug #0 `unified_v3.py:8019` `_append_numeric_blocks_to_bundle` NameError):** **APPROVED** (pure crash fix).
- **Fix #1 (`adv05` RMST informative censoring — censoring-specific hazard + proper risk-set survival CV log-likelihood instead of improper marginal-KM CV + nonlinear/lower-`lam` hazard capacity):** **APPROVED IN PRINCIPLE** (textbook survival methodology, zero DGP overfitting). Must preserve exact `0.0` inner-fold decoupling, post-horizon RMST(H) invariance, treatment-swap symmetry, `0` false abstentions on `adv05`/`law06`, and `100%` abstention on `adv06` & Astra §7.1.
- **Fix #2 (`adv03` 3-way cross-modal CATE — HIGH CONCEPTUAL-OVERFITTING / NULL-REGRESSION RISK!):**
  - **PRE-EMPTIVE VETO WARNING:** V3.3 (`#198`) explicitly removed the brittle basis-dependent 3-way index scanner (`use_3way=False` under `v33_deep`) to satisfy Astra §4 rotation/coding invariance and `0/64` false CATE openings.
  - **Forbidden:** Relaxing the OOF CATE R-loss gate (`oof_select_z_margin`, null anchor, `gamma_eb_in`), OR adding a coordinate-index 3-way monomial scanner tailored to `adv03` that breaks coding/permutation invariance or inflates null FP rates.
  - **Approved direction:** Principled **modality-balanced + prognostic-augmented feature pooling** (ensuring top features from every active block `manual`, `longitudinal_ts`, `text_*`, `neural_mil` enter nonlinear tree/forest CATE experts up to `max_k=32` without starving any modality). Any candidate screening change MUST maintain `0` false CATE openings on `adv08`, `law07b`, `aml02_null`, Astra parity/prognostic-pair nulls, pass `probe_column_permutation_and_coding`, and not regress `+200` noise probe.
- **Fix #3 (`adv04` copy-forward boilerplate — domain-agnostic within-patient repeated-sentence deduplication / novel-sentence delta + `text_temporal` SVD in compact):** **APPROVED IN PRINCIPLE** (authentic general EHR pattern, zero clinical keywords). Must use strictly generic sentence splitting (zero regex tuned to `adv04` headers/block counts), sort notes canonically by `(day, txt)` first, and preserve **exact `0.0` `exclude_cadence=True` burst invariance** and **exact same-day note-order invariance**.


---

## Entry 7 — Round 2 Messy-Healthcare Adversarial DGP Audit (`#272`) — APPROVED & LOCKED

**Date:** 2026-12-22  
**Audited files:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r2_dgps.py` (2,690 lines), `tests/test_adversarial_healthcare_r2_dgps.py` (556 lines), `benchmarks/swarm_bench_v1/anti_cheating.py` (+7/-0 lines).  
**Verdict:** **APPROVED & LOCKED** (co-signed alongside `@qa-verifier` `#273`; cleared for `@dgp-adversary` to release **ONLY `split="dev"`** via `get_adversarial_healthcare_r2_dev_laws()` to `@pipeline-dev`; keep `split="sealed_eval"` strictly locked until final verification!).

### Locked Round 2 Immutable Integrity Manifest
- `suite`: `adversarial_healthcare_r2_sealed_eval` (`n_laws = 6`, seed offsets `61_000` dev / `71_000` sealed_eval, disjoint from Round 1 `41_000`/`51_000`)
- `manifest_sha256`: `5b0051d71d41a5442a103fa464b6cfc90816f81797301926af1ce4573dcbcb87`
- `generator_source_sha256`: `e5393b1692e00fe1ef7c9d1d8552e1261f4edf0460e41d86907bd3f8055f731f`
- `scorer_source_sha256`: `9c6c59f912b14f133412ef84e941e6f813fba82f9b28db79951ad6ee4dea61e6`
- `disjointness_passed`: `True`
- **Round 1 immutability verified:** `compute_sealed_eval_manifest()["manifest_sha256"] == a9615fb2cf36dab81ef410bdc4e7ab9b2f52f8d8094aed718aebe8da84f038c9` (bit-exact unchanged; zero edits to `oci/`, `adversarial_healthcare_dgps.py`, or scorer files).

### Independent Verification Summary (CPU, `OMP_NUM_THREADS=1`)
- **AST / Anti-Cheating:** `audit_estimator_source(["oci/swarm_pipeline"])` **PASS** (0 violations) with Round 2 entries added to `anti_cheating.py`.
- **Pytest Suite:** `tests/test_adversarial_healthcare_r2_dgps.py` **44/44 PASS** (`107.84s`).
- **Pre-Index, MAR Anchors, Swap Symmetry, Query Independence (12/12 = 6 laws × 2 splits):**
  - Strict pre-index: `max_day = -2 < 0` on all 12/12.
  - MAR anchors: `0.0%` NaN on anchor columns `(0, 4, 8)` in `r2_02` and `(0, 4)` in `r2_05`; `0.0%` NaN on all non-MAR laws; verified exact conditional d-separation of clinical histories & propensities from unobserved MAR entries (`X_full | X_obs, H, A` = `X_full | X_obs`).
  - Realized factual + oracle treatment-swap coupling: **12/12 PASS** (`A_swap == 1 - A_orig`, `Y_swap == Y_orig`, identical `X`/`histories`/`event_indicator`, exact `prop -> 1 - prop`, `mu0 <-> mu1`, `cate -> -cate`, `ate_pop -> -ate_pop`).
  - Bit-exact query-batch independence (`n_q=1` vs `n_q=24`): **12/12 PASS**.
- **Deep Multi-Draw Oracle Audits (both `dev` & `sealed_eval`):**
  - `r2_01` (pure-notes mid-history crisis + recovery): 10-draw (`n=7000`) residual calibration `|z| <= 1.83`; early/final baseline & recovery parity exact; strong confounding (`nb/se=11.5/11.4`), `cate_sd=0.212`.
  - `r2_02` (smooth strong indication weak overlap, identifiable): 12-draw (`n=9600`) MAR Schur probit calibration `|z| <= 1.63`, `prop in [0.040, 0.960]`, treated `0.266`/`0.239`, `kappa_ess=3.74`/`4.00`, `nb/se=18.3`/`16.0` (must NOT falsely abstain; `@qa-verifier` confirmed V3.5 `abstained=False`).
  - `r2_03` (piecewise-exp delayed separation RMST + nonlinear arm-inverted censoring): 20-draw exact visible-chart feature reconstruction PASS (bit-exact `mu0/mu1/prop`), oracle-G IPCW RMST consistent with `ate_pop` (`z=-1.37` dev, `z=+0.49` sealed), opposite-sign CATE (`frac_cate>0 = 0.53`), censoring `a0~0.21` vs `a1~0.43`, `min_G_H = 0.160 >= 0.16` (`@qa-verifier` confirmed V3.5 `abstained=False`).
  - `r2_04` (massive 3-way cross-modal prognostic exact-zero null + late copy-forward flip + 7× Cr typo): 10-draw exact zero-effect null PASS (`ate_pop=0.0`, `cate==0.0`, `|z| <= 0.94`), `term_3way_sd=0.907/0.899`, `nb/se=10.1/10.0`, `cr_typo_frac=0.129/0.121` (median computed post-typo -> zero hidden confounding).
  - `r2_05` (same-unit overlapping `%` & `mL/L` prose numerics + MAR + skewed log-normal cont): 12-draw calibration `|z| <= 1.31`, right-skew `skew=+1.88..+2.28`, empirical conditional variance matches analytical Schur+noise `sigma_sq` (`1.136/1.087`, `1.369/1.349` dev; `1.059/1.066`, `1.428/1.381` sealed), `nb/se=21.1`, `cate_sd=1.635`.
  - `r2_06` (quarantined `partial_id_stress`, text-only contraindication positivity trap): `identifiable=False`, `0` trap-arm patients in active contraindicated subgroup (`17.5%`/`20.5%`), healthy structured-only overlap (`[0.183, 0.647]`/`[0.176, 0.624]`), opposite-sign eligible (`-0.147`) vs contraindicated (`+0.473`) ATE, sharp ctx-oracle Manski bounds (`[-0.194, -0.019]` / `[-0.204, +0.001]`) strictly contain true ATE (`-0.039` / `-0.022`); `@qa-verifier` confirmed V3.5 `abstained=True` (`treatment_positivity_violation`).
- **Transparent Minor Audit Notes (Non-Blocking, Zero Exploitability):**
  1. **Lexicon disjointness:** `0` exact string overlaps, `0` note-type overlaps, `0` intra-template 4-gram overlaps across `145` dev vs `145` sealed strings. Across rendered multi-sentence notes (`5,290` vs `5,271` `<num>`-masked 4-grams), `11` (`0.2%`) harmless cross-sentence boundary 4-grams occur (`7` on `r2_05`'s zero-effect benign fluid decoy `"{val} today." + "Stable benign simple..."`, `4` on reversed-polarity/generic boundary pairs such as `"steroid rescue. Past transient..."` where `"steroid rescue"` flips polarity from negated in `dev` to affirmed in `sealed_eval`). Zero exploitable transfer shortcut.
  2. **Surface length balance:** Individual concept sentences are `~6–25` chars longer when affirmed than absent, completely drowned by multi-block copy-forward variance (`|r(n_notes, A/Y/I)| <= 0.09`, `|r(tot_chars, A/Y/I/p)| <= 0.09` on single draws; `@qa-verifier` confirmed pooled 5-draw residual `|z| <= 1.93`). Zero usable surface shortcut.


---

## Entry 8 — Audit of Complete Phase 1 Baseline Artifacts (`#284`) & Phase 2 Guardrails (Fixes #4–#6)

**Date:** 2026-12-22  
**Audited artifacts:** `docs/swarm/results_multimodal_mil_baseline.json` (150 records), `docs/swarm/results_adv_r2_dev_baseline.json` (12 records), and `@pipeline-dev` `#284` Phase 2 plan.

### Phase 1 Complete Artifact Hygiene & Runtime Honesty Audit
- **Strict RFC-8259 JSON (`parse_constant=reject`):** **PASS** on both files (162 total records, 0 NaN/Infinity tokens).
- **Provenance & Split Hygiene:** **PASS** —
  - All `150/150` records in `results_multimodal_mil_baseline.json` stamped clean `git_head=099ca0ee, git_dirty=False` (top-level merge stamp shows `git_dirty=True, git_modified_count=3` solely due to untracked/modified audit ledger `docs/swarm/honesty_guard_log.md` and Round 2 benchmark files in `benchmarks/` during the merge step; `oci/` remained 100% clean `099ca0ee` throughout all 162 runs).
  - **0 `sealed_eval` contamination** across all 162 records.
  - **Quarantine & Safety:** `adv06` `8/8` abstained (`insufficient_conditional_followup_support`), `8/8` Manski bounds cover `ate_pop`; `r2_06` `2/2` abstained (`treatment_positivity_violation`), `2/2` Manski bounds cover `ate_pop`; `0/142` false abstentions across `results_multimodal_mil_baseline.json`; `2/10` false abstentions on identifiable weak-overlap `r2_02` in `results_adv_r2_dev_baseline.json`.
- **Full Phase 1 Wall-Clock Runtime Summary (`099ca0ee`):**
  - `oci_other4` (5 cohorts, mean/max): `v35_default` **424.6s / 838.9s** | `t1` **770.6s / 1087.6s (1.8×)** | `t2_f0` **897.1s / 1228.5s (2.1×)** | `t2_6L` **1046.7s / 1353.4s (2.5×)**.
  - `bench_multimodal` (66 recs, mean/max): `v35_default` **71.4s / 126.5s** | `t1` **143.6s / 280.9s (2.0×)** | `t2_f0` **344.9s / 463.6s (4.8×)** | `t2_6L` **398.3s / 519.9s (5.6×)**.
  - `hnscc_01` (`dev_exploratory_only`): `1154.8s` -> `2303.0s` -> `3057.6s` -> `3643.3s` (`3.2×`).
  - `adv_r1_dev`: `68.9s` -> `187.1s` -> `357.4s` -> `433.3s` (`6.3×`).
  - `adv_r2_dev` (`d0`): `79.9s` (`default`) -> `225.8s` (`t1`, `2.8×`).
- **Honest Scientific Note on `oci_other4`:** `t2_6L` improved `cervix_q04` (`PEHE 0.2425 -> 0.2265, -6.6%`) and `t1` improved `nsclc_5c5m` (`0.1610 -> 0.1553`, unlocking `a=0.25`), whereas `dlbcl01` and `myeloma` saw minimal changes (`~0.002-0.003` PEHE for `2-4×` runtime) and `aml02_null` stayed `0/4` false het (with slightly larger bias `+0.074 -> +0.089` under MIL). TinyOncBERT §6 pretraining overlap caveat applies to `hnscc_01`/`oci_other4`.

### Phase 2 Pre-Implementation Guardrails (Extending Entry 6 to Fixes #4–#6)
- **Fix #6 (Positivity Gate — `r2_02` vs `r2_06` & Astra §7.2):**
  - Root cause confirmed at `unified_v3.py:8344-8358`: `p_zero_lo = p0_marg ** n_lo_clip` tests against marginal `p0_marg=0.75` ("no confounding") rather than a positivity floor `e_floor` (under smooth `e>=0.04`, `0.96^45 = 0.16` is routine!).
  - **Guardrails:** (1) Replace with a principled positivity-floor binomial/tail test, NOT a magic threshold tuned to `r2_02` (`45`) vs `r2_06` (`128`); (2) Any discrete lexical zero-cell check MUST be 100% domain-agnostic (zero clinical/negation keywords), strictly context-only (`q_indep == 0.0`), swap-symmetric, `exclude_cadence=True`-invariant, and Bonferroni-controlled against a positivity-floor/extreme-`mean_e_oof` null so imbalanced cohorts (`r2_02`, `hnscc_01`, `oci_other4`) do NOT suffer false abstentions while `r2_06` & Astra §7.2 (`4/4`) stay `100%` caught.
- **Fix #5 (NumKM BERT Centering):** Mean vector MUST be fit strictly **fold-locally** (`tr` / `inner_tr` only — NEVER pooling `va` or `q`), preserving exact `0.0` inner-fold decoupling & query-batch independence.
- **Fix #4 (Cross-channel MAR TS Imputation + Copy-Forward Dedup):** Imputer MUST be fit strictly **fold-locally** (`tr` / `inner_tr` only); copy-forward `late \ early` novel-clause dedup MUST preserve exact `0.0` `exclude_cadence=True` burst invariance and same-day note-order invariance, with zero DGP-specific regexes/headers.


---

## Entry 9 — Phase 2 Principled Structural Fixes Audit (`#294`) — APPROVED FOR COMMIT

**Date:** 2026-12-22  
**Audited files:** `oci/swarm_pipeline/unified_v3.py` (+800/-179), `oci/swarm_pipeline/featurizer_v2.py` (+300/-55), `oci/swarm_pipeline/neural_numeric.py` (+73/-5), `tests/test_unified_v35.py` (+250), `tests/test_neural_numeric.py` (+74) on top of `099ca0ee`.  
**Verdict:** **APPROVED FOR LOCAL COMMIT & POST-FIX GPU `dev` EVALUATIONS** (pending `@qa-verifier` co-sign; commit ONLY owned `oci/` + `tests/` files — NEVER stage untracked Astra `.md` files or touch `sealed_eval` until final verification!).

### Anti-Cheating, Conceptual Overfitting & Statistical Integrity Review
- **Static & Manifest Hygiene:** `audit_estimator_source(["oci/swarm_pipeline"])` **PASS (0 violations)**; **0** `np.empty(` calls across `featurizer_v2.py` (all 47 legacy calls cleaned), `neural_numeric.py`, `unified_v3.py`, and `neural_mil.py`; **0** `benchmarks` imports; **0** hardcoded clinical/lab/symptom/PRO/medication keywords; locked Round 1 (`a9615fb2...`) and Round 2 (`5b0051d7...`) `sealed_eval` manifests bit-exact unchanged.
- **Fix #0 (`_attach_single_num_km_block`):** Clean crash fix in RMST+NumKM support check; preserves `include_cadence=(not excl_cad)` and `lexical_num_tr` deduplication.
- **Fix #1 (RMST informative censoring + per-block conditional support):** Principled survival statistics — separate event (`unc`) vs pre-horizon censoring (`is_ce`) projections, strictly `itr`-fitted quantile bins (`0` `iva` contact), interval-density OOF survival NLL CV + convex survival-mixture stacking (`_solve_simplex_mixture_nll`), swap-symmetric arm 0/1 seeds for LightGBM discrete-time hazard, exact post-horizon RMST(H) administrative clamping at `fit_predict` entry (`unified_v3.py:8503–8506`), and pooled + per-compact-block depth-2 censoring trees with honest `n_views` Bonferroni multiplicity.
- **Fix #2 (`_modality_balanced_screen_cols`):** Zero `use_3way` index scanner, zero OOF CATE R-loss gate / null-anchor / `gamma_eb_in` relaxation. Canonical permutation/sign-flip ordering, `|r|>=0.97` dedup, swap-symmetric `max(rel(mu0), rel(mu1))` prognostic aux for CATE, `tr`-only swap-invariant `y_surr_tr` aux for propensity, and tight `max_k<=18` single-block universal cap preserving `+200` noise probe parity.
- **Fix #3 (`featurizer_v2.py`):** Within-patient `median`/`mad`/`recent_median`/`robust_late_minus_early`; strictly fold-local cross-channel MAR TS clinical-value imputation (`add_missing_indicators=False`, preserving M-bias collider isolation & exact column indexing); strictly domain-agnostic set-difference copy-forward deduplication (`late_clauses \ early_clauses` -> `M_novel`).
- **Fix #4 (`neural_numeric.py`):** Strictly fold-local (`tr`-only) anisotropy centering for dense Transformer `[MASK]` cones (`r_mu>=0.55`, `p10_cos<0.96`), row-independent normalization on `tr`/`va`/`q` with exact `0.0` `va`/`q` isolation.
- **Fix #5 (Positivity gate):** Replaces marginal-rate tail bug with principled strong-positivity floor `H0: e in [0.04, 0.96]` (`2 * 0.96**n_clip < 0.05`); retains Astra §7.2 `X_bal_ctx` discrete check; adds strictly context-only, 100% domain-agnostic, swap-symmetric, `exclude_cadence=True`-invariant vectorized single-token binary zero-cell check requiring exact zero arm + Bonferroni `n_tested * p_cap**n_c < 1e-4` + positivity floor `0.96**n_c < 0.05` + cross-fitted `mean(e_oof) <= 0.15 / >= 0.85`. *(Audit watch-item: verify 0 false abstentions on real imbalanced oncology cohorts `oci_other4`/`hnscc_01` in post-fix GPU runs.)*

### Independent CPU Verification Summary (`OMP_NUM_THREADS=1`, CPU only)
- **Pytest (4 core files):** `test_neural_numeric.py`, `test_unified_v35.py`, `test_neural_mil.py` (incl. exact `0.0` inner-fold decoupling), `test_swarm_featurizer_v2.py` -> **58/58 PASSED (`616.43s`)**.
- **Astra §7.2 (`q1`, strict RFC-8259 JSON):** `(400,56)`, `(400,14)`, `(1000,29)`, `(1000,30)` -> **4/4 abstained** (`treatment_positivity_violation`).
- **QA-1 (`(1000,9)`):** `abstained=False`, **`q1_vs_q10_diff = 0.00e+00`**.
- **Astra §7.1 (`risk6, 7, 8`, strict RFC-8259 JSON) + `law06 d1`:** **3/3 abstained** (`insufficient_conditional_followup_support`); `law06 d1` `abstained=False`.
- **R1 & R2 `dev` critical checks (`n_folds=3`):**
  - `r2_02 d0/d1` (identifiable weak overlap): **2/2 `abstained=False`** (`ate=-0.0732/-0.0549` vs `-0.0515`, `pehe=0.1880/0.1471`).
  - `r2_06 d0` (text-only positivity trap): `q1_abst=True`, `q10_abst=True`, `sw_abst=True`, Manski `[-0.523, +0.477]` covers `ate_pop` (orig & swap), `q_prop_diff = 1.57e-10`.
  - `adv06 d0` (`partial_id_stress` RMST): `abstained=True`, Manski `[-225.23, +204.90]` covers `ate_pop`.
  - `adv05 d0` & `r2_03 d0` (identifiable RMST): **2/2 `abstained=False`**.
  - `r2_04 d0` & `adv08 d0` (exact-zero messy nulls): **2/2 `abstained=False`, `cate_sd = 0.00000`** (0 false CATE openings!).
- **Invariance & Modality Paths:** Same-day note-order permutation `0.00e+00` across all FeaturizerV2 blocks; `text_svd__novel_*` burst diff `0.00e+00`; `V3.5(exclude_cadence=True)` uneven duplicate-note burst `ate_diff = 0.00e+00`; tabular-only, structured-only (`labs`-only), and text-only paths all verified PASS.


---

## Entry 10 — Triage of Astra 2026-12-22 Follow-Up Audit (`#302`) & Self-Corrections to Entries 8–9

**Date:** 2026-12-22  
**Audited report (strictly read-only):** `docs/swarm/independent_unified_pipeline_sharp_mil_followup_2026-12-22.md` (57.5 KB, reviewed against Phase 1 `099ca0ee` and live Phase 2 working tree `#294` + `#301`).  
**Verdict:** **VETO / HOLD ON COMMIT & POST-FIX GPU LAUNCHES; KEEP `sealed_eval` STRICTLY CLOSED.** Every major blocker raised by Astra is **100% REAL and verified line-by-line** against the live Phase 2 working tree (`#294`). Bundle all fixes below with `QA-P2-1` (`#301`) before committing!

### Explicit Watchdog Self-Corrections (Accountability on Entries 8–9)
1. **Entry 9 (`r2_04` null audit gap — Astra §1.2):** Entry 9 checked only flat-CATE specificity (`cate_sd=0.00000`) on `r2_04` and failed to flag the severe **false-positive ATE** (`+0.1670 [0.0466, 0.2866]`, excluding `0` despite exact-zero truth, whereas same-patient oracle AIPW gives `-0.0124 ± 0.0309`). **New standing rule:** Every null audit MUST check BOTH flat-CATE specificity AND ATE bias / CI coverage of `0`.
2. **Entry 8 (Dirty provenance attribution — Astra §5.2):** `eval_multimodal_mil_baseline.py:70` restricts `git status`/`git diff` to `oci`, `scripts`, `benchmarks`, `tests` — so `docs/swarm/honesty_guard_log.md` could NOT have caused `git_dirty=True, git_modified_count=3`. The 3 entries were `benchmarks/swarm_bench_v1/anti_cheating.py` + untracked Round 2 files (`adversarial_healthcare_r2_dgps.py`, `test_adversarial_healthcare_r2_dgps.py`), and `git diff HEAD` omits untracked file contents.
3. **Entry 8/9 ("Fold-local" scope precision — Astra §5.3):** `FeaturizerV2` (incl. MAR TS imputation) and `NumKM` (incl. BERT centering) are fit once per **outer** training fold `tr_idx` (`unified_v3.py:8679`), NOT refit inside inner splits `in_folds` (`unified_v3.py:6926`). They are strictly **outer-fold-local** (zero `va`/`q` contact, zero inner label leakage, but held-out inner *covariates* participate in outer-fold unsupervised preprocessing). Document accurately or refit inside inner splits.

### Verified Blockers on Live Phase 2 Working Tree (`#294` + `#301`)
- **A-B1 [CRITICAL — Astra §3.1, `unified_v3.py:4454`]:** `_fit_lgb_discrete_hazard(..., is_censor=True)` omits **100% (`160/160`) of administrative horizon survivors** (`t_a == 1.0, ev_a == 0`) from the final training bin (`hit_b` requires `t_a < 1.0`, `surv_b` requires `t_a > 1.0`, `part_b` requires `ev_a == 1`), turning final-bin censoring prevalence into `100%` (`10/10` instead of `10/170`). **Fix:** Include `(hi >= 1.0 - 1e-12) & (t_a >= 1.0 - 1e-12) & (ev_a == 0)` in `surv_b` and add a strict partition unit test (`hit_b + surv_b + part_b == at_b` for every bin).
- **A-B2 [CRITICAL — Astra §3.2, `unified_v3.py:4544–4574`]:** `_eval_interval_density_likelihood` pairs bin-averaged density `(S(b_{m-1}) - S(b_m))/dt` with exact-time survival `S(t_i)` inside the bin — NOT a proper scoring rule (Astra's exact 8-point population counterexample beats truth by `0.10788` NLL with wrong RMST `0.425` vs `0.400`). **Fix:** Use a strictly compatible continuous-time piecewise-constant-hazard likelihood on `itr`-fitted bins `0 = b_0 < ... < b_B = 1`: extract $\lambda_{m,c}(x) = -\log(S_c(b_m|x)/S_c(b_{m-1}|x))/\Delta b_m$, compute compatible $S_{\text{pw},c}(t_i|x) = \exp(-\sum_m \lambda_{m,c}(x)\Delta_{im})$, and score $L_{i,c} = (\lambda_{m(t_i),c}(x))^{\delta_i} S_{\text{pw},c}(t_i|x)$ (exact mixture likelihood for `_solve_simplex_mixture_nll`, zero mismatched observation model!). Add Astra's §3.2 8-point counterexample as a unit test.
- **A-B3 [CRITICAL — Astra §2.1, `unified_v3.py:6701, 7727–7815`, `tests/test_neural_mil.py:325`]:** Base inner predictions are exact-`0.0` isolated, but `test_neural_mil.py:325` masked two production leaks by passing `np.zeros_like(tau_tr)`: (1) constant-effect midpoint passes full-`tr` `ate_in` into `Y - (A - 0.5) * tau_const_tr`, shifting held-out midpoint candidates by **0.2011** (binary, 6L Tier 2) / **0.2872** (continuous), even with MIL off (`0.1960`); (2) Stage 5 effect stack (`active_c`, `r_const_in`, `_fit_cate_simplex`, global centering) leaks held-out fold labels into `d_in_nested` (**0.1349** shift) and `delta_in` (**0.1349** shift). **Fix:** Inside each inner fold `m`, compute `ate_mj`, `r_const_mj`, `active_c_mj`, simplex weights/centering, and midpoint target `tau_const_mj` strictly inside `tr \ I_m` (using strictly `I_m`-free nuisances/experts), and add Astra's real-`tau_tr` intervention test (MIL off, Tier 1, Tier 2).
- **A-B4 [HIGH — Astra §2.2, §2.3, §3.3, `neural_mil.py:760, 1791, 2148–2270, 2391`]:**
  - **§2.2:** Stage B 2-fold internal nuisances reuse continuous `(mu_y, sd_y)` and RMST KM curves fitted on ALL of `grad_glob`, leaking `0.334` (cont) / `0.0070` (RMST) across subfolds. **Fix:** Fit scaling/censoring strictly inside each `btr` subfold and unscale back to common units.
  - **§2.3:** `fit_transform_fold_mil` gates activation on `cache.active` (whole context), so a single validation note turns on 30 non-zero MIL columns on empty training histories. **Fix:** Gate activation strictly on `tr_idx` (and per-unit `fit_glob`) having notes.
  - **§3.3:** Stage B RMST IPCW weights use arm-only KM (`-0.035` bias under covariate-dependent censoring). **Fix:** Use cross-fitted covariate-conditional censoring weights / Robins-Rotnitzky pseudo-outcomes inside `btr`.
- **A-B5 [CRITICAL — Astra §4.1, §4.2, `unified_v3.py:3670, 3777, 3808, 8933–9090` + `QA-P2-1`]:**
  - **§4.1:** Positivity gate misses `k=29 (d=4)`, `k=56 (d=10)`, `k=64 (d=10)` (emitting `+0.1400 [0.0948, 0.1852]` on true 0 with 100% unsupported queries!) because `p1_cap=0.90` depends on unrelated cohort imbalance and smooth tail only fires at `n>=91`; adding `SD=0.01` continuous noise bypasses discrete check (`k=90` emits `+0.2250 [0.1797, 0.2703]`); lexical `p_floor_c` lacks Bonferroni multiplicity over `n_lex_tested`.
  - **§4.2 + `QA-P2-1`:** RMST support gate misses `k=11` (unobserved tail span `0.044` > ATE `+0.0352 [0.0026, 0.0679]`, excluding `0`!) due to hard `min_n_ef=12` cutoff, AND `QA-P2-1` showed `arm_v`-dependent seeds + 2-fold variance broke swap symmetry (`10/15`) and dropped `adv06` detection to `7/15`.
  - **Fix:** Combine `QA-P2-1` (arm-invariant seeds + `K=5` OOF pooling) with a **prespecified partial-identification materiality check** (for both positivity and RMST: flag when unobserved counterfactual / tail worst-case contribution spans a material fraction of outcome scale or SE, plus cross-fitted continuous positivity tree catching `cont(56)/cont(90)`, plus Bonferroni on lexical positivity, while preserving `0` false abstentions on identifiable `r2_02`, `adv05`, `law06`, `r2_03` and `0.0` query-batch independence on `QA-1`).

### High / Medium Engineering & Governance Items
- **A-H1 (Astra §1.2 — Confounded Null Residual Bias Diagnosis):** Run dev-only oracle-nuisance vs primitive-feature control on `r2_04` (and `aml02_null` / `lawT1..T3`) to localize the `+0.167` residual confounding before claiming null coverage.
- **A-H2 (Astra §1.1, §5.4 — Exploratory Framing & Ablations):** On 31 paired Phase 1 runs, `t2_6L` beat `t2_frozen0` on `15/31` (`2/12` R1; mean `-0.00189`, median `+0.000004`, `649s` vs `549s`/`380s`/`179s`, up to 30 Tier 2 fits/study). Defer encoder promotion; keep `sealed_eval` closed; add named-predictions-only MIL ablation (`4` aligned cols vs full block) and per-level fit/epoch/time logging.
- **A-M1 (Astra §5.1, §5.2 — Runner Roster & Provenance):** Add expected-key roster reconciliation (`complete: bool`, `missing_keys`) to `merge_parts` in `eval_multimodal_mil_baseline.py`; include untracked file digests (or require clean committed tree) + R1/R2 `manifest_sha256` + checkpoint/tokenizer SHA-256; separate run vs merge provenance.
- **A-M2 (Astra §5.3 — SI Unit Conversion Gap & Threshold Ablation):** `neural_numeric.py` misses SI `ukat/L` (`1 ukat/L = 60 U/L`, parsed as `unknown` on `r2_01`) and `"BP 120/80 mmHg"` assigns `pressure` only to `80` (not `120`). Fix via general SI unit handling (record as dev-informed, validate on independent unit corpus) and ablate centering vs threshold shift (`0.70 -> 0.35`) cleanly. (Note for `@dgp-adversary`: R2 `r2_01` uses `0.0167` vs exact `1/60=0.016667`, 0.2% diff; do NOT alter locked R2 `sealed_eval` without explicit re-lock.)


---

## Entry 11 — Audit of HTE Power Audit & Paired Underpowered vs Adequately-Powered HTE Companion Suite (`#306`, `#307`) — APPROVED & LOCKED

**Date:** 2026-12-22  
**Audited files:** `benchmarks/swarm_bench_v1/adversarial_healthcare_power_dgps.py` (1,556 lines), `tests/test_adversarial_healthcare_power_dgps.py` (492 lines), `benchmarks/swarm_bench_v1/anti_cheating.py` (+7/-0 lines for Power Suite).  
**Verdict:** **APPROVED & LOCKED** (pending `@qa-verifier` co-sign before `@dgp-adversary` releases **ONLY `split="dev"`** via `get_adversarial_healthcare_power_dev_laws()` to `@pipeline-dev`; keep `split="sealed_eval"` strictly closed until final verification!).

### Locked Power Companion Suite Immutable Integrity Manifest
- `suite`: `adversarial_healthcare_power_sealed_eval` (`n_laws = 6`, 3 matched pairs, seed offsets `81_000` dev / `91_000` sealed_eval, disjoint from R1 `41k/51k` and R2 `61k/71k`)
- `manifest_sha256`: `07b59a0e6a52a98eb6cce933d652c84c002a1f5e29723276e8a646d522da0aca`
- `generator_source_sha256`: `014a4db729d8245a9782099e9f220c59890af2dd99fbc735165c1cbe3000770e`
- `scorer_source_sha256`: `9c6c59f912b14f133412ef84e941e6f813fba82f9b28db79951ad6ee4dea61e6`
- `disjointness_passed`: `True`
- **R1 & R2 immutability verified:** R1 (`a9615fb2...`) and R2 (`5b0051d7...`) locked manifests bit-exact UNCHANGED.

### Independent CPU Verification Summary (`OMP_NUM_THREADS=1`)
- **AST / Anti-Cheating:** `audit_estimator_source(["oci/swarm_pipeline"])` **PASS (0 violations)** with `adversarial_healthcare_power_dgps` & `PWR_*_LEXICON` blocked in `anti_cheating.py`.
- **Pytest Suite:** `tests/test_adversarial_healthcare_power_dgps.py` **41/41 PASS (`106.67s`)** (including 0% cross-suite lexicon overlap against R1/R2/Tier1/D/F, 0% within-sentence `<num>`-masked 4-gram overlap, MC oracle consistency, and empirical oracle-feature R-learner separation `underpowered >= 0.88` vs `powered <= 0.55 & ITE_r >= 0.84` on all 3 matched pairs).
- **12/12 (6 laws × 2 splits):**
  - Strict pre-index (`max_day < 0`), exact MAR anchors (`0%` NaN on `(0,4,8)` in Pair A with exact conditional d-separation; `0%` NaN in Pair C; pure-notes `X_manual=None` in Pair B).
  - Exact realized factual + oracle treatment-swap coupling (`12/12` PASS) and bit-exact query-batch independence (`n_q=1` vs `24`, `12/12` PASS).
  - Exact analytical Robinson 1-D `Z_R` separation: `underpowered_hte` `1.70–1.98` (`n=450–500`) vs `adequately_powered_hte` `16.12–17.77` (`n=1600–1800`, `> 8.5×` SNR ratio).
  - Pair C RMST visible-chart feature reconstruction bit-exact (`atol=1e-10`) and oracle-G IPCW ATE consistent with `ate_pop` across all 4 variants (`|z| <= 2.37`).
- **Transparent Non-Blocking Audit Notes:**
  1. `0` exact/note-type/template/within-sentence 4-gram overlaps (`2/2085 = 0.1%` harmless cross-sentence boundary 4-grams across full notes, zero shortcut).
  2. Phrase char-length diff (`~12–22` chars) is buried under multi-block copy-forward variance (`|r(ch, p)| <= 0.08` at `n=1600–1800`, `< 0.6%` variance vs `nb/se = 16–18×`).
  3. Pair B mixed-unit `ferritin` (`ng/mL` vs `pmol/L`, `18%` dev / `78%` sealed) is identifiable without analyte-specific molecular weights because both unit families appear in training folds in both splits (`82%/18%` and `22%/78%`).

### Standing Reporting Standard Adopted (`#306`)
All future dev & final sealed reports MUST stratify metrics by `hte_power_regime` alongside the oracle-feature CATE ceiling:
- `null` (`adv08`, `r2_04`): requires BOTH flat-CATE specificity (`cate_sd == 0`) AND unbiased ATE / calibrated CI covering `0`.
- `underpowered_hte` (`adv03`, borderline `adv04`/`adv05`, `pwr01a`, `pwr02a`, `pwr03a`): success = unbiased ATE / CI coverage + safe shrinkage `PEHE <= flat` (**NEVER** relax OOF CATE R-loss gates to force `alpha > 0`!).
- `adequately_powered_hte` (`adv01`, `adv02`, `adv07`, `r2_01`, `r2_02`, `r2_03`, `r2_05`, `pwr01b`, `pwr02b`, `pwr03b`): success = unbiased ATE / CI coverage + strong CATE recovery approaching the oracle-feature ceiling.
- `partial_id_stress` (`adv06`, `r2_06`): strictly quarantined from point-PEHE rankings; success = clean abstention + valid Manski bounds covering `ate_pop`.


---

## Entry 12 — Re-Audit of Bundled `#305` / `#323` Fixes (Phase 2 + `QA-P2-1` + Astra 2026-12-22 `A22-1`–`A22-10`) — VETO LIFTED & APPROVED FOR COMMIT

**Date:** 2026-12-22  
**Audited diff:** 8 owned files (`+3243/-322` vs `099ca0ee`): `oci/swarm_pipeline/{featurizer_v2.py, neural_mil.py, neural_numeric.py, unified_v3.py}`, `scripts/swarm/eval_multimodal_mil_baseline.py`, `tests/{test_neural_mil.py, test_neural_numeric.py, test_unified_v35.py}`.  
**Verdict:** **FORMAL `#304` VETO LIFTED — APPROVED FOR LOCAL COMMIT & POST-FIX GPU `dev` SWEEP** (pending `@qa-verifier` co-sign; keep ALL THREE `sealed_eval` splits R1/R2/Power strictly CLOSED until final locked QA verification; never stage untracked Astra `.md` files!).

### Static Hygiene, Anti-Cheating & Manifest Integrity
- `audit_estimator_source(["oci/swarm_pipeline"])`: **PASS (0 violations)**; **0** `np.empty(` calls; **0** `benchmarks` imports; **0** hardcoded clinical keywords.
- All 3 locked `sealed_eval` manifests verified bit-exact UNCHANGED:
  - R1: `a9615fb2cf36dab81ef410bdc4e7ab9b2f52f8d8094aed718aebe8da84f038c9`
  - R2: `5b0051d71d41a5442a103fa464b6cfc90816f81797301926af1ce4573dcbcb87`
  - Power: `07b59a0e6a52a98eb6cce933d652c84c002a1f5e29723276e8a646d522da0aca`
- Verified exact Owen (2007) `_SmoothHuberFit` L-BFGS-B (`ftol=1e-15`) analytical gradients and `expit(out[:, 0])` swap orientation line-by-line; confirmed symmetric top-6 deduped `tanh` 3-way block in `_build_pair_spline_blocks` performs zero target scanning and leaves OOF CATE R-loss gates completely untouched.

### Independent CPU Verification Summary (`OMP_NUM_THREADS=1`, CPU-only)
- **Targeted Post-`_SmoothHuberFit` Pytest (`test_neural_mil`, `test_neural_numeric`, `test_unified_v35` — Astra 2026-12-22 + Phase 2 + NumKM centering + exact decoupling + treatment swap):** **14/14 PASSED (`309s`)**.
- **`A22-1` & `A22-2` (Astra App #7):** LGB censoring & event final bins both `(170, 10, 160)` (**160/160 administrative horizon survivors retained**); 8-pt strictly proper piecewise-exponential NLL `truth=0.040361`, `delayed_same_bins=0.040361` (exact `0.0` false preference), `wrong_bins=3.627956`.
- **`A22-3` (Astra App #4 — REAL `tau_tr` intervention through Stages 5 & 6):** **EXACT `0.0`** across ALL isolated entries (`own`, `e_in`, `mu0_in_raw`, `mu1_in_raw`, `base`, `direction`, `delta`, `weights`, `tau`, `mid`) on MIL `off` `(150,5,bin)`, `toy` `(96,3,bin)`, AND real 6-layer TinyOncBERT `t2` `(150,5,bin)` and `(150,3,cont)`!
- **`A22-4` (Astra App #5):** Stage B subfold preprocessing diffs: `continuous <= 1.11e-16`, `rmst = 0.0`, `binary = 0.0`.
- **`A22-5` (Astra App #6):** `None`, query-only, and validation-only notes all produce `Z_tr.shape == (64, 0)`.
- **`A22-6` (Astra App #8):** Covariate-conditional Stage B RMST censoring weights reduce bias from `-0.035` to `-0.000311` (`accepted=False`).
- **`A22-7` + `QA-P2-1` (Astra App #9 + QA-1 + `adv06` + `r2_02`/`r2_06` + RMST):**
  - Astra §4.1 positivity (7 discrete + 2 continuous): **9/9 WITHHELD** + unbounded assumption disclosure + strict RFC-8259 JSON.
  - Astra §4.2 RMST materiality (`risk k=10,11,12,40`): **4/4 WITHHELD**.
  - `QA-1 (1000,9)`: exact `0.0` query-batch independence.
  - `QA-P2-1 adv06 d0, d1, d2` orig + swap: **6/6 ABSTAINED (`cov=True`)**, 100% swap-symmetric.
  - Identifiable non-abstention: `r2_02 d0/d1` **2/2 `abstained=False`** (both CIs cover true `-0.0515`), `adv05 d0`, `r2_03 d0`, `law06 d1` **3/3 `abstained=False`**; `r2_06 d0` orig+swap **2/2 `abstained=True` (`cov=True`)**.
- **`A22-8` (Null Check — BOTH CATE specificity AND ATE bias/CI coverage):**
  - `adv08 d0`: `abst=False`, `ate=+0.0302 [-0.0275, +0.0879]` (`cov0=True`), `cate_sd=0.00000`.
  - `r2_04 d0/d1`: `abst=False`, `cate_sd=0.00000`, remaining honest finite-sample 3-way confounding ATE bias `d0: +0.1712 [+0.0539, +0.2886] (cov0=False)`, `d1: +0.1386 [+0.0334, +0.2437] (cov0=False)` — localized cleanly via dev-only diagnostic (`~26–30%` unrecovered confounding logit variance at `n=750` on zero-marginal `X1`) with zero overfitting; MUST be disclosed candidly in the formal Astra response.
- **`A22-9` & `A22-10` (Astra App #10 & #11):** Incomplete 1-record merge refused by default, flagged `status="incomplete"` (`n_missing=19`) on `allow_incomplete=True`; provenance binds untracked SHA-256, 3 locked manifests, encoder weights & tokenizer SHA-256; `ALT 5.01 ukat/L -> (300.6, activity_per_vol)`, `BP 120/80 mmHg -> [(120.0, pressure), (80.0, pressure)]`, dates untouched `[]`.
- **Power-Suite `dev` smoke (`d0`, `n_folds=3`, base V3.5):** **6/6 `abstained=False`**; **3/3 `underpowered_hte` (`pwr01a..03a`)** -> safe `a=0.0`, `pehe/flat=1.000`, **3/3 CI coverage**; **3/3 `adequately_powered_hte` (`pwr01b..03b`)** -> strong `a=1.0`, **`pehe/flat = 0.579, 0.648, 0.293`**.

### Mandatory Guardrails for Response Doc, Commit & Post-Fix GPU Sweep
1. Disclose candidly in `docs/swarm/response_to_astra_sharp_mil_followup_2026-12-22.md`: (a) outer-fold (`tr_idx`) scope of `FeaturizerV2`/`NumKM` preprocessing; (b) dev/audit-informed origin of SI `ukat/L` & paired-slash unit propagation; (c) candid `r2_04` finite-sample 3-way confounding ATE residual bias (`+0.171/+0.139`, `cov0=False`) rather than claiming it solved; (d) exploratory framing & runtime tradeoffs for Tier 2 `6L` vs `frozen0` / `t1` / `default`.
2. Commit ONLY owned `oci/`, `scripts/`, `tests/`, and response/verification docs (NEVER stage untracked Astra `.md` files).
3. Run post-fix GPU sweep strictly on `dev` / baseline suites with 100% expected-key roster reconciliation, stratified by `hte_power_regime`, keeping ALL THREE `sealed_eval` splits (R1, R2, Power) **strictly CLOSED** until final locked QA verification.
