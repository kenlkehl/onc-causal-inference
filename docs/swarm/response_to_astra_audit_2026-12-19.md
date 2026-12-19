# Technical Response & Independent Reproduction of Astra's Unified Pipeline Audit

**Date:** 2026-12-19 · **Branch:** `swarm/bounds-and-hillclimb` · **Audited Snapshot:** `446a51036e3ab8dbf5ac6b5db6fb8bc1aaab313b`  
**Audit Reviewed:** [independent_unified_pipeline_audit_2026-12-19.md](independent_unified_pipeline_audit_2026-12-19.md)  
**Independent Reproducer:** `@audit-check` · **Script:** [scripts/swarm/reproduce_astra_audit.py](../../scripts/swarm/reproduce_astra_audit.py)  
**Environment:** Python 3.13.7 (`~/thisenv/bin/python`), single-threaded CPU (`CUDA_VISIBLE_DEVICES=`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `n_jobs=1`), verified against exact commit `446a51036e3ab8dbf5ac6b5db6fb8bc1aaab313b` via isolated git-object snapshot overlay.

---

## Executive Verdict

**Astra's independent audit is thorough, mathematically sound, and empirically reproducible to 4–5 decimal places across virtually every claim.** We accept Astra's core decision:

1. **Withdraw clinical-default & calibrated-95%-interval claims** for frozen `V1`, `V2`, `V21`, and `V22`; keep them strictly as historical research/development baselines (never silently rewriting prior results or locked manifests).
2. **Fix every blocking engineering, statistical, theoretical, scoring, oracle, benchmark, and packaging defect** cleanly in `V3` (`UnifiedCausalPipelineV3` + `NestedSmallBaseline`), updated shared schema/metrics/oracles/repeated-draw validation, and revised theory/errata documents.
3. **Audit of Astra's own work (mistakes / nuances found):** We verified every equation, line citation, and quantitative claim in Astra's 355-line audit. **We found zero substantive errors in Astra's core technical, mathematical, or statistical conclusions.** We identified only **two minor factual slips** in Astra's prose, neither of which weakens the underlying defect:
   - **§1.2 (9-treated-in-120 crash attribution):** The `59-versus-0` `ValueError` at `unified_v2.py:1721` is **100% real**, but Astra attributed it to `x_learner_fwl` having *"7 versus 8 treated training observations across two folds."* With 9 treated among 120, `U2:2176` sets `K = 2` folds with `4` and `5` treated training observations (`4 + 5 = 9`, not `7 + 8 = 15`), so `x_learner_fwl` (`>= 8` gate) is skipped on *both* folds; the actual candidate causing the `59-versus-0` crash is **`causal_forest`** (`n_tr >= 60` gate at `U2:2065`, receiving `n_tr = 59` vs `61`). Separately, `x_learner_fwl` *does* trigger the identical partial-registration crash at `11` treated in 120 (`K = 3` folds -> `7, 7, 8` treated -> `79-vs-0` crash at `U2:1721`). Both gates share the exact same root bug and both are being fixed.
   - **§3 (Original 16 Tier 3 predecessor PEHE transcription):** Astra wrote *"(.173 versus .177 and .179)"* for V1 vs its two predecessors on the 16 original Tier 3 rows. The exact saved `pehe_norm_rms` values are `0.1728` (`.173`, V1) vs `0.1791` (`.179`, `semiparam_block_fwl_tmle`) and `0.1785` (`.178`, `nonlinear_adaptive_causal` — a 0.001 slip from `.177`). Zero impact on the conclusion.

### Reproducing All Checks

```bash
PYTHONPATH=/data1/ken/pcori_dev/onc-causal-inference-swarm-lab PYTHONSAFEPATH=1 \
  CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/thisenv/bin/python scripts/swarm/reproduce_astra_audit.py
```

---

## Summary Classification & Fix-Owner Matrix

| Audit Section | Finding | Classification | Exact Fix Owner(s) & Target Deliverables |
|---|---|---|---|
| **§1.1** | Outer fold not isolated in V1 / V2 / V21 / V22 (`<120` pooling overwrite, global Platt/residual/scale, pre-computed OOF stacking, `t_plug_stack` centering & query weight mismatch) | **`CONFIRMED (Fixing)`** | `@architect-v3` (`oci/swarm_pipeline/unified_v3.py`, `tests/test_unified_v3.py`) |
| **§1.2a** | 1-treated-event-in-120 unwritten `np.empty` cells (`96` cells) & zero query folds | **`CONFIRMED (Fixing)`** | `@architect-v3` (`unified_v3.py`, `test_unified_v3.py`) |
| **§1.2b** | 9-treated-in-120 partial-registration `59-vs-0` crash at `U2:1721` | **`CONFIRMED WITH NUANCE (Fixing)`** *(minor Astra attribution slip: `causal_forest` at `4/5` treated, not `x_learner_fwl` at `7/8`; `x_learner_fwl` crashes identically at `11` treated)* | `@architect-v3` (`unified_v3.py`, `test_unified_v3.py`) |
| **§1.2c** | `schema.py` casts `event_indicator_ctx` to `int8` before validating; 1-arm study passes `validate()` and crashes (`LinAlgError`); V1 treats `"rmst"` as continuous | **`CONFIRMED (Fixing)`** | `@verifier` (`oci/swarm_pipeline/schema.py`, `benchmarks/swarm_bench_v1/schema.py`) & `@architect-v3` (`unified_v3.py`) |
| **§2.1a** | V2/V21/V22 ATE/SE/CI invariance (`0.0` diff); fold-variance identity `(V−C)/K` vs `[V+(K−1)C]/K`; heuristic Student-$t$ df; mixed `ate_se` scaling & EIF ratio naming | **`CONFIRMED (Fixing)`** | `@theorist` (`iteration2_theory_addendum.md`, `verify_iteration2_addendum.py`), `@architect-v3` (`unified_v3.py`), `@verifier` (`metrics.py`) |
| **§2.1b** | 0-events-in-200 collapsed CI (`±0.00000394`, `<=45.2%` coverage ceiling) & TMLE `-8` logit boundary hit (`.03181` vs score `0`) | **`CONFIRMED (Fixing)`** | `@architect-v3` (`unified_v3.py`, `test_unified_v3.py`), `@theorist` (`iteration2_theory_addendum.md`) |
| **§2.1c** | 20-draw negative controls (`19/20`, `19/20`, `0/20` on 3-way sign interaction; `ESS` `496` vs true `375`) | **`CONFIRMED (Fixing)`** | `@architect-v3` (`unified_v3.py`: unscreened RBF + ExtraTrees + nonlinear balance diagnostics), `@verifier` (`repeated_draw_eval.py`) |
| **§2.2** | RMST `[-3, 4]` clip bias (`0.815 -> 0.8867`), continuous-vs-midpoint bias (`0.5315 vs 0.5255`), and optimistic inner survival tuning | **`CONFIRMED (Fixing)`** | `@architect-v3` (`unified_v3.py`, `test_unified_v3.py`), `@theorist` (`iteration2_theory_addendum.md`) |
| **§2.3** | CATE gate vs deployed predictor mismatch (`delta_lofo` `1/sd` explosion `467`, `c_log` drop `1.96 -> 1.31`, asymmetric-arm skew `-0.6 vs 0.0`, `t_plug_stack` weights `0.335/0.570` on nulls, additive guard vs logit deployment & `bag_deatten`) | **`CONFIRMED WITH NUANCE (Fixing)`** *(exact for cutoff `3` / pooled MAD; note single-arm two-point `[-1, +9]` has zero arm MAD)* | `@architect-v3` (`unified_v3.py`, `test_unified_v3.py`), `@theorist` (`iteration2_theory_addendum.md`) |
| **§2.4** | Marginal coherence mismatch under contrast clipping (`0.442 / 0.558` vs `0.4 / 0.6`); single CI scored against both `ate_pop` and `ate_query` | **`CONFIRMED (Fixing)`** | `@architect-v3` (`unified_v3.py`: exact 2-multiplier joint box+moment projection), `@theorist` (`theoretical_bounds.md`, `iteration2_theory_addendum.md`), `@verifier` (`metrics.py`) |
| **§2.5** | Block-ridge FWL `p0 > 0.45*n` LOO exception (`4.51571 vs 4.57251`) & "do-no-harm" overclaim | **`CONFIRMED WITH NUANCE (Fixing)`** *(`@theorist` further proved `h_f0 + h_ext` requires $\lambda_0=0$ even when `use_fwl=True`; exact joint hat matrix fixes all $\lambda_0 \ge 0$ & all $p_0$)* | `@architect-v3` (`unified_v3.py`: exact joint block-penalized ridge hat diagonal), `@theorist` (`theoretical_bounds.md`, `verify_iteration2_addendum.py`) |
| **§3** | Saved suite comparisons, 92.5% continuous denominator share, WTL counts, hidden null failures, release-gate gaps, loose probe/test criteria (`log-OR=0.15` "null") | **`CONFIRMED WITH NUANCE (Fixing)`** *(one 0.001 slip in prose: `.177` vs exact `.178` for `nonlinear_adaptive_causal` on original 16 Tier 3 rows)* | `@theorist` (`iteration2_final_report.md` Errata), `@verifier` (`metrics.py`, `anti_cheating.py`, `repeated_draw_eval.py`), `@architect-v3` (`test_unified_v3.py`) |
| **§4.1** | Tier 2B MNAR conditioning on unbinned continuous `Z` (36 draws); Tier 2C MAR visible-chart identification gap (`+0.0200 / 0.0287`) | **`CONFIRMED (Fixing)`** | `@verifier` (`repeated_draw_eval.py`: identifiable vs partial-ID strata; historical locked files left untouched) |
| **§4.2** | `longitudinal_text_only` exposes structured labs in Tier 1/2/2B-collider; cadence attenuated only in propensity; undated external notes | **`CONFIRMED (Fixing)`** | `@verifier` (`repeated_draw_eval.py` pure notes-only with zero labs), `@architect-v3` (`unified_v3.py` explicit cadence ablation/handling) |
| **§4.3** | Tier 2B/2C threshold sampled per cohort call (`38.0% / 50.4% / 59.1%`); repeated visibility of Tier 3; overbroad OOD/FM claims | **`CONFIRMED (Fixing)`** | `@verifier` (`repeated_draw_eval.py`: thresholds fixed per law), `@theorist` (`iteration2_final_report.md` Errata) |
| **§4.4** | Mixed neural ablations (`aml02` Brier `.0731/.0632/.0542`; arm RMSE `1/5` T2B, `7/6` T3); silent neural disable & external path | **`CONFIRMED (Fixing)`** | `@architect-v3` (`unified_v3.py`: explicit provenance, SHA-256, device & fallback logging), `@theorist` (`iteration2_final_report.md`) |
| **§5.1** | 20k logit-DGP oracle uses linear-on-outcome basis (projection RMSE `0.02744` vs reported `0.00921`) & wrong known-$\mu_0$ docstring | **`CONFIRMED (Fixing)`** | `@verifier` (`benchmarks/swarm_bench_v1/oracles.py`, `scripts/swarm/bench_n20k_scenario.py`) |
| **§5.2** | 2-unique-value ECE cancellation (`2.8e-17 vs 0.455`); external RMST `G`-floor telescoping & reference framing; `input_digest()` omitting labs; `code_dirty`/`git_dirty`; `pyproject.toml` excluding `benchmarks` | **`CONFIRMED (Fixing)`** | `@verifier` (`oci/swarm_pipeline/schema.py`, `metrics.py`, `eval_external_oci_cohorts.py`), `@architect-v3` (zero `benchmarks` import in `unified_v3.py`) |

---

## Point-by-Point Empirical Verification

### §1. Blocking Defects

#### §1.1 Outer-Fold Non-Isolation — `CONFIRMED (Fixing)` · Owner: `@architect-v3`
All code paths cited in `engine_nonlinear.py` (1901–1938, 2216–2217, 2292–2321), `engine_semiparam.py` (2018–2100, 2175–2216), `unified.py` (328–349, 2645–2735, 3503–3636, 4264, 4288), and `unified_v2.py` (1327–1381, 1654–1736, 2016–2042, 2108–2109, 2171–2173, 2197–2254) are exact. Our reproduction matches Astra's perturbation table to all 4 reported decimal places:

| Perturbation (fold 0 only) | Changed labels | Max Δ base cols | Max Δ `e_oof` | Max Δ `μ₀` (Astra \| Ours) | Max Δ `μ₁` (Astra \| Ours) | Max Δ V22 `t_plug_stack` (Astra \| Ours) |
|---|---:|---:|---:|---:|---:|---:|
| V1, cyclic shift (`+1`), pinned folds (`n=400`) | 42 | — | `0.0` | `0.0649` \| **`0.0649`** | `0.0535` \| **`0.0535`** | — |
| V22, cyclic shift (`+1`, `n=400`) | 36 | `0.0` | `0.0` | `0.1600` \| **`0.1600`** | `0.1622` \| **`0.1622`** | `0.2521` \| **`0.2521`** |
| V22, flip all fold-0 labels (`n=400`, 196 treated) | 81 | `0.0` | `0.0` | `0.1488` \| **`0.1488`** | `0.3090` \| **`0.3090`** | `0.3706` \| **`0.3706`** |
| V22, flip all fold-0 labels (`n=160`, 79 treated) | 33 | `0.0` | `0.0` | `0.2186` \| **`0.2186`** *(pre-pool `0.1320` \| **`0.1320`**)* | `0.1840` \| **`0.1840`** *(pre-pool `0.1354` \| **`0.1354`**)* | `0.2678` \| **`0.2678`** |

**Fix (`@architect-v3`):** Outside-in hermetically isolated cross-fitting in `UnifiedCausalPipelineV3` and `NestedSmallBaseline`, where featurizer, continuous scaling, inner-OOF nuisance stacking/calibration, and inner-OOF CATE stacking/attenuation are computed exclusively inside `tr = (folds != k)` and applied once to `va` and `q`, enforced by a hard regression assertion requiring **exact `0.0`** pre-targeting delta under both fold-0 flip and within-arm cyclic shift (`n=400` and `n=160`).

#### §1.2 Incomplete Fold Outputs, Crashes & Schema Validation — `CONFIRMED WITH NUANCE (Fixing)` · Owners: `@architect-v3`, `@verifier`
- **1-treated-event-in-120 (`CONFIRMED`):** Filling `np.empty` inside `u._store` with `0.01` vs `0.99` leaves **exact `96` unwritten treated-arm OOF cells** (`24 × 4`, matching Astra) and shifts mean predicted treated risk from **`0.023231`** to **`0.021207`** (Astra: `0.02323` vs `0.02121`). Worse, across two identical unmodified runs (`seed=0`), uninitialized heap memory silently swung the unmodified finite ATE by **`+8.7` percentage points** (`-0.3645` vs `-0.2776`, treated risk `0.0244` vs `0.0934`).
- **9-treated-in-120 crash (`CONFIRMED WITH NUANCE` — minor Astra attribution slip):** On `binary(120)` with `A = (i < 9)` and `Y = (i % 2)`, `V22` indeed crashes at `unified_v2.py:1721` with `ValueError: ... array at index 0 has size 59 and the array at index 2 has size 0`. **Nuance / correction to Astra's prose:** With `9` treated among `120`, `U2:2176` sets `K = 2` folds (`n_min_arm = 9 < 10`), yielding training sets of `n_tr = 59` (`4` treated, `55` control) and `n_tr = 61` (`5` treated, `56` control) — *not* `7` vs `8` treated (`4 + 5 = 9`). Consequently `x_learner_fwl` (`m1_tr >= 8`, line `2049`) is skipped on *both* folds and never registered; the actual candidate crashing at index `2` of `sorted(cands_oof)` (`block_fwl_dr`, `block_fwl_r`, `causal_forest`) is **`causal_forest`** (`n_tr >= 60`, line `2065`, lengths `[0, 61]`). Crucially, testing `11` treated in `120` (`K = 3`, `n_tr_treated = [7, 7, 8]`) reproduces the exact same crash via `x_learner_fwl` (`79-vs-0` at index `9`), confirming that *every* conditional CATE registration (`x_learner_fwl`, `causal_forest`, `dina_bin`, swallowed exceptions) shares the same bug.
- **Fractional `event_indicator_ctx` silent cast (`CONFIRMED`):** Passing `[0.5, 1.5, 0.2, 0.9, 1.0, 0.0]` into `FactualStudy` (`446a510`) silently truncates to `int8` `[0, 1, 0, 0, 1, 0]` in `__post_init__` (`schema.py:89–102`) before `validate()` (`122–140`), which passes cleanly.
- **1-arm study (`CONFIRMED`):** `A_ctx = np.zeros(120, dtype="int8")` passes `validate()` and terminates inside `V22` with `LinAlgError: Eigenvalues did not converge` (on `binary(120)` and `continuous(120)`). Also verified `unified.py:4245–4264` treats non-binary endpoints (`"rmst"`) as continuous, ignoring censoring.

**Fixes:** `@verifier` already landed `oci/swarm_pipeline/schema.py` (re-exported in `benchmarks/swarm_bench_v1/schema.py`) validating raw `{0, 1}` before casting and rejecting single-arm studies cleanly. `@architect-v3` eliminates all `np.empty` allocations in `unified_v3.py` (using `np.nan` sentinels + completeness assertions across every candidate × arm × fold × split) and adds explicit sparse-support fallbacks plus regression tests for 1-treated-event, 9-treated, and 11-treated cohorts.

---

### §2. Statistical Validity

#### §2.1 Shared Nuisance Bias, Coverage & Negative Controls — `CONFIRMED (Fixing)` · Owners: `@architect-v3`, `@theorist`, `@verifier`
- **V2 / V21 / V22 ATE invariance:** Matched all `16` Tier 2C and `22` Tier 3 studies by ID; max absolute difference in `ate_pred`, `ate_se_reported`, and `ate_ci_width` is exactly **`0.0`**.
- **Fold-variance covariance identity:** Confirmed both algebraically and via 200k MVN draws (`K=5, V=1.0, C=0.4`): $\mathbb{E}[\widehat V_{\text{fold}}] = (V-C)/K = 0.12$ (`MC 0.1199`) vs $\operatorname{Var}(\bar\psi) = [V+(K-1)C]/K = 0.52$ (`MC 0.5195`). Untargeted null AIPW conditional bias $(\hat e - e)[(\hat\mu_1 - m)/\hat e + (\hat\mu_0 - m)/(1-\hat e)]$ is exact.
- **EIF ratio / z-score naming:** Confirmed in `metrics.py:370–371, 493` and `t2b_collider_het_bin`: oracle EIF $|z| = \mathbf{2.0765}$ (`2.08`) vs reported-SE $|z| = \mathbf{1.9469}$ (`1.95`).
- **0-events-in-200 counterexample:** Reproduced exactly: `ATE = 0.0`, `SE = 2.0107e-6` (`0.00000201`), 95% CI `[-3.9410e-6, +3.9410e-6]` (`±0.00000394`); `0.999^100 * 0.995^100 = 0.5481`, bounding conditional coverage at **`<= 45.19%`** (`45.2%`).
- **TMLE `-8` boundary hit:** Reproduced exactly: `ate_s = 0.031808` (`.03181`), `mean(phi_i) = 2.2e-18` (`0.0`), while the unsolved arm-1 targeting score residual is `-0.032143` (and arm-0 `-0.000335`).
- **Independent 20-draw negative controls (`n=500, p=12, n_q=200`, seeds `20261219 + i`):** Every single table entry reproduces Astra's numbers identically:

| Design | Mean crude diff (Astra \| Ours) | Mean strat diff (Astra \| Ours) | Mean V22 ATE (Astra \| Ours) | Mean rep SE (Astra \| Ours) | Zero in CI (Astra \| Ours) | Gate open (Astra \| Ours) | Mean rep ESS (Astra \| Ours) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Randomized | `−0.0067` \| **`−0.0067`** | `−0.0081` \| **`−0.0081`** | `−0.0045` \| **`−0.0045`** | `0.1409` \| **`0.1409`** | `19/20` \| **`19/20`** | `2/20` \| **`2/20`** | `495.8` \| **`495.8`** |
| One main effect | `+0.9814` \| **`+0.9814`** | `−0.0328` \| **`−0.0328`** | `+0.0248` \| **`+0.0248`** | `0.1250` \| **`0.1250`** | `19/20` \| **`19/20`** | `6/20` \| **`6/20`** | `391.0` \| **`391.0`** |
| Three-way sign interaction | `+0.9791` \| **`+0.9791`** | `−0.0232` \| **`−0.0232`** | `+0.9837` \| **`+0.9837`** | `0.1268` \| **`0.1268`** | `0/20` \| **`0/20`** | `5/20` \| **`5/20`** | `496.2` \| **`496.2`** |

In the 3-way interaction design, all 20 V22 ATEs fell in **`[+0.8565, +1.1820]`** (Astra: `[+0.857, +1.182]`), true overlap ESS is **`375.0`**, and mean query propensity RMSE is **`0.2522`** (Astra: `0.252`).

**Fixes:** `@theorist` corrected `iteration2_theory_addendum.md` & `verify_iteration2_addendum.py` (removing any exact-coverage theorem claim, adding the `(V-C)/K` identity and 0-event ceiling). `@architect-v3` adds boundary-aware sparse-event variance/abstention, wider `[-20, 20]` TMLE with explicit `tmle_score_residual` / `tmle_boundary_hit` logging, unscreened isotropic RBF + ExtraTrees nuisance capacity, and linear/nonlinear weighted balance diagnostics in `unified_v3.py`. `@verifier` separates raw SE vs `t_crit`, fixes EIF ratio naming in `metrics.py`, and builds the repeated-draw coverage harness (`repeated_draw_eval.py`).

#### §2.2 Production RMST vs Tested Helper — `CONFIRMED (Fixing)` · Owners: `@architect-v3`, `@theorist`
- **Heavy-censoring `[-3, 4]` clip bias:** Exact match — `compute_discrete_rmst_pseudo_outcome` returns **`0.815, −6.585, 2.665`** with probabilities `0.90, 0.02, 0.08`; unclipped weighted mean is **`0.8150`**, while `np.clip(yrr, -3.0, 4.0)` shifts it to **`0.8867`** (without `eta_g = 0.05` binding).
- **Within-bin continuous midpoint bias:** Exact match — production helper (`use_continuous_l=True`) averages **`0.5315`** (`0.50 × 0.5375 + 0.25 × 0.051 + 0.25 × 1.0`) vs true RMST **`0.5255`** and conditional midpoint **`0.5375`**.
- **Optimistic inner survival tuning:** Confirmed directly in `unified_v2.py:1462–1558` (`_extract_z` fits `fwl_t`/`fwl_ev` and feature screening on the full arm training fold, and pooled `km` uses all rows including inner validation).

**Fixes:** `@architect-v3` removes the `[-3, 4]` clip for ATE/TMLE, moves all survival screening/hazards strictly inside inner folds, and aligns continuous time / fine-grid hazards so both exact analytical counterexamples (`0.815` and `0.5255`) pass on the production path. `@theorist` added explicit unclipped/matching-grid caveats in `iteration2_theory_addendum.md`.

#### §2.3 Heterogeneity Gate vs Deployed Predictor — `CONFIRMED WITH NUANCE (Fixing)` · Owners: `@architect-v3`, `@theorist`
- **`delta_lofo` `1/sd` explosion:** Confirmed — max change in held-out `delta_lofo` on the `n=400` fold-0 flip test is **`467.25`** (Astra: `467`).
- **Threshold drop (`V2 -> V21`):** Confirmed — for `K_lib = 10` at multiplicity floor $M_{\text{gate}} = \sqrt{10}$ and $\nu_{\text{het}} \to \infty$, $\sqrt{1 + c_{\log}\log(1+\sqrt{10})}$ drops from **`1.9627`** (`1.96`) to **`1.3088`** (`1.31`).
- **Asymmetric-arm skew bias (`CONFIRMED WITH NUANCE`):** Residuals `[-1, +9]` with probabilities `(0.9, 0.1)` indeed have mean **`0.0`** and clipped mean **`−0.6`** at cutoff `3` (vs `0.0` for symmetric control), invalidating eq. (3.5) of `iteration2_theory_addendum.md` whenever conditional error distributions differ across arms. *(Minor nuance: inside `U2:1750–1753`, the cutoff is `3 * mad_s` computed on pooled `r_const`; for a degenerate single-arm two-point `[-1, +9]` law the arm MAD alone would be `0`, but in any two-arm cohort with a continuous control arm the pooled MAD stays $O(1)$ and the asymmetric clipping bias still produces a spurious nonzero contrast.)*
- **V22 `t_plug_stack` weights on continuous Tier 2C nulls:** Confirmed exactly in both live runs and saved `gate_and_expert_diagnostics`: **`0.3354`** (`0.335`) on `t2c_null_cont_skew_exp` and **`0.5698`** (`0.570`) on `t2c_null_cont_t3_outliers` (with both gate and arm guard open: `gamma_star = 0.1235` and `0.2010`).
- **Midpoint / guard / deployment mismatch:** Confirmed directly in `unified_v2.py:1787–1830, 2128–2153, 2267–2271` (midpoint fit to pre-guard `gamma_eb`, guard evaluates additive clipping while deployment uses logit recalibration + unevaluated `bag_deatten`).

**Fixes:** `@architect-v3` replaces exploding `1/sd` rescaling with normalized simplex stacking (`w >= 0, sum(w) = 1`), removes unverified `bag_deatten`, and evaluates the exact complete deployed rule on strictly isolated outer-fold OOF predictions against a separately fitted constant-effect baseline. `@theorist` tightened eq. (3.5), added the `[-1, +9]` counterexample, and removed any formal null-distribution claim for the CATE gate.

#### §2.4 Marginal Coherence Under Contrast Clipping — `CONFIRMED (Fixing)` · Owners: `@architect-v3`, `@theorist`, `@verifier`
- Calling `u2._calibrate_and_reconstruct_arms` directly on 5 rows (`b=0.5`, `psi0=0.4, psi1=0.6`, `tau=[1.4, -0.1, -0.1, -0.1, -0.1]`, input mean `0.2`) returns exact arm means **`0.442` and `0.558`** and mean CATE **`0.116`** for **both** binary and normalized RMST, while pointwise `max|mu1 - mu0 - cate| == 0.0`.
- Also confirmed `metrics.py:247–252, 339–341` compares one CI against both `ate_pop` and `ate_query`.

**Fixes:** `@theorist` proved and verified (`<1e-11` KKT error) the exact 2-Lagrange-multiplier joint box+moment projection onto $\{\mu_0, \mu_1 \in [0, 1],\, \overline{\mu_0} = \hat\psi_0,\, \overline{\mu_1} = \hat\psi_1\}$ and revised `theoretical_bounds.md` & `iteration2_theory_addendum.md`. `@architect-v3` implements this exact joint projection in `unified_v3.py`. `@verifier` separates population-ATE vs realized-query-ATE targets in `metrics.py`.

#### §2.5 Block-Ridge FWL LOO Exception — `CONFIRMED WITH NUANCE (Fixing)` · Owners: `@architect-v3`, `@theorist`
- Exact reproduction on `n=60, p0=28, p1=3` (`default_rng(0)`): `primary_fwl = False` (`28 > int(0.45 * 60) = 27`), selected penalties `lam0 = 10.0`, `lam1 = 29.2401773821`, reported LOO MSE **`4.51571`** vs brute-force 2-stage LOO refit MSE **`4.57251`**, with full-fit agreement **`1.47e-14`** (Astra: `1.5e-14`).
- **Additional nuance uncovered by `@theorist`:** Even when `use_fwl = True` (`p0 <= 0.45 * n`), adding `h_f0 + h_ext` is exact only for unpenalized $\lambda_0 = 0$; for penalized $\lambda_0 > 0$, exact LOO requires the joint block-penalized ridge hat matrix $H_{\text{joint}}(D_\lambda)$.

**Fixes:** `@architect-v3` replaces the `45%` width cutoff and approximate diagonal sum with the exact joint block-penalized ridge hat diagonal (Woodbury/Cholesky) for ALL `p_0` in `unified_v3.py`. `@theorist` generalized Lemma 4.3 to $H_{\text{joint}}(D_\lambda)$ (`1.3e-15` match to brute-force refits) and qualified "do-no-harm" in `theoretical_bounds.md`.

---

### §3. Saved Comparisons, Denominator Concentration & Release Criteria — `CONFIRMED WITH NUANCE (Fixing)` · Owners: `@theorist`, `@verifier`, `@architect-v3`

Every cell in Astra's main comparison table, matched nonsurvival comparisons, win/tie/loss counts, denominator shares, hidden failures table, and release-gate diagnostic table reproduced cleanly from our 6 saved JSONs:

- **Main comparison table:** Exact match on all 8 rows (`2 V1` through `3 all V22`, e.g. `2C V22`: `11/16`, PEHE `.329`, pooled skill `.585`, macro skill `.320`, mean $R^2$ `.060`, null SD `.119`, flat `2/10`; `3 all V22`: `18/22`, `.157`, `.349`, `.151`, `−.141`, `.024`, `6/19`).
- **Tier 2C pooled-skill denominator shares:** **`92.48%`** continuous, **`4.17%`** binary, **`3.35%`** RMST (exact match). Dropping the top 2 contributors (`t2c_het_cont_lognorm_outliers`, `t2c_het_cont_t3_outliers`) drops V22 pooled skill from **`0.5845`** to **`0.3579`** (`.585 -> .358`). On Tier 3, dropping the top 2 contributors (`oci_cont_hetero_pos`, `oci_cont_hetero_neg`) drops the V22–V21 pooled-skill gap from **`0.0270`** to **`0.0076`** (`.027 -> .008`).
- **Win / tie / loss counts (`tol = 1e-10`):**
  - `V22` vs `V21` PEHE: Tier 2C **`6` improved / `6` tied / `4` worsened**; Tier 3 **`10` improved / `7` tied / `5` worsened**.
  - `V22` vs its own flat estimated ATE: Tier 2C **`8` / `6` / `2`**; Tier 3 **`9` / `7` / `6`** (and negative oracle-mean CATE $R^2$ on **`11/19`** heterogeneous Tier 3 studies).
- **Hidden failures table:** Exact match across all 5 studies (`t2c_null_cont_skew_exp`: `+2.144`, `[1.668, 2.619]`, `8.83` SEs, SD `0.429`; `t2c_null_cont_t3_outliers`: `+2.228`, `[1.673, 2.783]`, `7.87` SEs, SD `0.692`; `t2c_null_notes_only_bin`: `+0.071`, `[0.010, 0.131]`, SD `0.000`; `oci_cont_null`: `−2.468`, `[−4.904, −0.031]`, SD `0.384`; `oci_rmst_null_cov_730`: `−63.50`, `[−241.87, 114.87]`, SD `13.48`; plus `t2c_het_multimodal_zxh_bin`: constant `+0.042` vs population truth `−0.030`).
- **Release-gate diagnostic table:** Exact match on all 4 frozen comparisons (`V1 on 2`: `81.8% / 1.89 / .456 / .029 / .019`; `V2 on 2B`: `87.0% / 1.79 / .474 / .052 / .029`; `V22 on 2C`: `68.8% / 4.61 / .220 / .048 / .033`; `V22 on visible 3`: `81.8% / 1.60 / .676 / .053 / .027`).
- **Predecessors & matched comparisons (`1` minor 0.001 slip in Astra's prose):** All Tier 2 predecessor and Tier 2B/2C/3 matched nonsurvival numbers match identically, *except* on the 16 original Tier 3 rows where Astra wrote *"(.173 versus .177 and .179)"* — the exact saved `pehe_norm_rms` values are **`0.1728` (`.173`, V1)** vs **`0.1791` (`.179`, `semiparam_block_fwl_tmle`)** and **`0.1785` (`.178`, `nonlinear_adaptive_causal`, not `.177`)**. Null SDs match exactly (`.106` vs `.095` and `.070`).
- **Weaknesses in probes & unit tests (`CONFIRMED`):** Confirmed `anti_cheating.py:466–496` allows reversal gap `0.12` and null SD `0.14`; `test_unified_v21.py:123–133, 433–436` sets a constant `0.15` log-odds contrast (which induces nonzero risk-difference heterogeneity!) in its binary "null"; `test_unified_v2.py:137–162, 194–211` and `verify_iteration2_addendum.py:184–206` do not test end-to-end 95% coverage.

**Fixes:** `@theorist` added the Post-Audit Errata to `iteration2_final_report.md` withdrawing clinical-default language. `@verifier` adds macro CATE skill & flat-ATE comparisons to `metrics.py`, tightens `anti_cheating.py`, and builds `repeated_draw_eval.py`. `@architect-v3` adds separate zero-effect, constant-RD, and constant-OR controls in `test_unified_v3.py`.

---

### §4. Identification, Leakage Boundaries & Conceptual Overfitting

#### §4.1 Visible-Record Information Set Mismatches — `CONFIRMED (Fixing)` · Owner: `@verifier`
- **Tier 2B MNAR:** Confirmed in `tier2b_locked.py:751–1005` — `_visible_record_mnar_oracle` conditions on exact unbinned latent `Z_masked` (`n_mc=36`), and `_realize_observed` subsequently discretizes categorical/ordinal columns into 4–5 levels before exposing `X_obs`.
- **Tier 2C MAR visible-chart identification gap:** Using 512 antithetic draws per query row from the generator's conditional Gaussian sampler, we reproduce Astra's identification gap $\frac{\mathbb{E}[e\mu_1 \mid W]}{\mathbb{E}[e \mid W]} - \frac{\mathbb{E}[(1-e)\mu_0 \mid W]}{\mathbb{E}[1-e \mid W]} - \mathbb{E}[\mu_1 - \mu_0 \mid W]$ identically:
  - `t2c_het_mod_snr_bin_mar`: mean gap **`+0.0200`** (`0.01996`), RMS gap **`0.0287`** (`0.02868`), max abs gap **`0.1123`** (`0.11226`).
  - `t2c_het_multimodal_zxh_bin`: mean gap **`+0.0089`** (`0.00890`), RMS gap **`0.0160`** (`0.01598`), max abs gap **`0.0423`** (`0.04234`).

**Fix (`@verifier`):** Historical locked Tier 2/2B/2C generators stay untouched as archive; the new repeated-draw validation suite (`repeated_draw_eval.py`) assigns treatment strictly from the exposed chart for identifiable visible-chart strata and quarantines partial-ID / MNAR / collider stress tests into a separate stratum.

#### §4.2 Feature Engineering & Adjustment Sets — `CONFIRMED (Fixing)` · Owners: `@verifier`, `@architect-v3`
- Confirmed `tier1_dev.py:438–444`, `tier2_locked.py:499–592`, `dgp_core.py:627–899`, and `tier2b_locked.py:683–708` include structured `labs` (and vitals/PROs in Tier 1/2) even when `modality="longitudinal_text_only"`. Confirmed `unified_v2.py:1384–1403, 1953–1965` attenuates `cadence` only in propensity while outcome/CATE/midpoint and text features still consume utilization signals. Confirmed `eval_external_oci_cohorts.py:497–524, 579–594` defaults missing `day_from_index` to `0.0` and spaces undated narrative chunks by 14 days.

**Fixes:** `@verifier` enforces strictly zero structured labs inside pure notes-only studies in `repeated_draw_eval.py`; `@architect-v3` documents adjustment-set assumptions and supports full-pipeline cadence ablation in `unified_v3.py`.

#### §4.3 Threshold-Per-Call Prevalence Drift & Evaluation Reuse — `CONFIRMED (Fixing)` · Owners: `@verifier`, `@theorist`
- **Tier 2B threshold-per-call drift:** Confirmed directly in `tier2b_locked.py:376–391, 478–486` (and `dgp_core.py:657–663`, `tier2c_locked.py:332–345, 865–872`). On `t2b_paraphrase_notes_cont`, `recent_cns_spread` prevalence across `ref / ctx / q` is **`38.02% / 50.44% / 59.11%`** (Astra: `38.0% / 50.4% / 59.1%`).
- **Tier 3 cohort reuse:** Confirmed — all **`22/22`** cohort entries in `results_tier3_external_oci_v2.json` and `results_tier3_external_oci_v21_v22.json` are identical, and **`16`** input digests match `results_tier3_external_oci.json`.

**Fixes:** `@verifier` samples all concept thresholds once per fixed DGP law (never per cohort call) and uses a fresh Lexicon D in `repeated_draw_eval.py`. `@theorist` withdrew overbroad OOD/foundation-model claims in `iteration2_final_report.md`.

#### §4.4 Mixed Neural Comparison & Silent Fallbacks — `CONFIRMED (Fixing)` · Owners: `@architect-v3`, `@theorist`
- **Saved numbers:** Exact match — on `oci_val_long_aml02_null`, binary excess Brier moves **`.0731` (V1) -> `.0632` (V2 lexical) -> `.0542` (V2 GPU)**, with GPU ATE **`+0.0639`** and CI lower bound **`−0.0023`**. Comparing GPU vs lexical `arm_rmse`, enabling embeddings improved **`1`** and worsened **`5`** changed Tier 2B rows (`17` unchanged), and improved **`7`** and worsened **`6`** changed Tier 3 rows (`9` unchanged).
- **Silent disable & external path:** Confirmed in `unified_v2.py:1924–1947` and `neural_text.py:45–51`.

**Fixes:** `@architect-v3` logs explicit `neural_text_active`, `neural_model_path`, `neural_weights_sha256`, `neural_device_used`, and `neural_fallback_reason` in `extra` on every run of `unified_v3.py`.

---

### §5. Scoring, Theoretical Limits & Reproducibility

#### §5.1 20,000-Patient "Oracle Ceiling" Contrast Mismatch — `CONFIRMED (Fixing)` · Owner: `@verifier`
- Confirmed `results_n20k_stress_test.json` contains only `crossfit_dr_ridge` and `unified_causal_pipeline_v2`.
- Confirmed mathematically that `oracles.py:61–94` computes the unknown-$\mu_0$ semiparametric linear-contrast information $w = (\sigma_1^2/e + \sigma_0^2/(1-e))^{-1}$ (whereas known $\mu_0$ would use $e/\sigma_1^2$), and assumes a contrast linear on the outcome probability scale rather than `bench_n20k_scenario.py`'s logit scale.
- Exact reproduction on the 100,000-row references (`default_rng(spec.seed + 1000)` + `_eval_dgp`):

| Scenario | Reported oracle PEHE (Astra \| Ours) | Linear projection RMSE on `phi_oracle` (Astra \| Ours) | Saved V2 PEHE (Astra \| Ours) |
|---|---:|---:|---:|
| Clean, 6 features | `.00921` \| **`0.00921`** | `.02744` \| **`0.02744`** | `.02867` \| **`0.02867`** |
| Cluttered, 50 features | `.00920` \| **`0.00920`** | `.02743` \| **`0.02743`** | `.03425` \| **`0.03425`** |
| Nonlinear, 20 features | `.01124` \| **`0.01124`** | `.02803` \| **`0.02803`** | `.03847` \| **`0.03847`** |

**Fix (`@verifier`):** Exact joint logistic Fisher information propagated through the risk-difference Jacobian in `oracles.py` and `bench_n20k_scenario.py`, plus corrected docstring distinguishing known vs unknown $\mu_0$.

#### §5.2 Other Scoring, Provenance & Packaging Issues — `CONFIRMED (Fixing)` · Owners: `@verifier`, `@architect-v3`
- **2-unique-value ECE cancellation:** Exact match — on `7 × 0.1 (truth 0.75)` + `13 × 0.9 (truth 0.55)`, `_weighted_ece_adaptive` (`metrics.py:52–57`) returns **`2.78e-17`** (`2.8e-17`) vs exact weighted L1 ECE **`0.455`**.
- **External efficiency references:** Confirmed in `eval_external_oci_cohorts.py:854, 913, 973–981, 1049–1065, 1135–1205` (propensity `[0.01, 0.99]` truncation, arm-pooled censoring, and `G_after` floored at `0.05` while retaining unadjusted `h_ce` increments, breaking telescoping when `G` binds).
- **`FactualStudy.input_digest()` omitting labs:** Confirmed (`schema.py:166–186`) — mutating a query lab value from `1.0` to `9.9` leaves `input_digest()` **bit-for-bit identical**.
- **Audit trail:** Confirmed all 3 locked-source manifest hashes match, all 6 suite combined prediction digests match, and all 3 Tier 2 ledgers match their JSON combined digests. Confirmed `results_tier2c_locked.json` records `code_dirty=False` while all 5 `tier2c_eval_ledger.jsonl` rows record `git_dirty=True` (and Tier 2 / 2B ledgers flip `[False, True, True, True, True, True]` after the first entry). Confirmed Tier 2 saved `static_audit` and `invariance_probes` fields are `None`.
- **Packaging (`pyproject.toml`):** Confirmed `[tool.setuptools.packages.find].include` is `['oci', 'oci.*', 'synthetic_data', 'synthetic_data.*', 'causal_programs', 'causal_programs.*']`, excluding `benchmarks` while `unified.py:54` and `unified_v2.py:50` import `benchmarks.swarm_bench_v1.schema`.

**Fixes:** `@verifier` moved shared types into `oci/swarm_pipeline/schema.py`, fixed `input_digest()` to hash all inputs canonically, fixes 2-unique-value ECE and per-arm reporting in `metrics.py`, and updates `eval_external_oci_cohorts.py` (honest reference labeling + `G`-floor telescoping fix). `@architect-v3` imports strictly from `oci.swarm_pipeline.schema` (zero `benchmarks` runtime dependency) in `unified_v3.py`.

---

### §6. Alignment with Astra's Recommended Acceptance Plan

Our ongoing remediation directly implements Astra's §6 repair sequence:
1. **Priority 1 (`@architect-v3`, `@verifier`):** Complete fold integrity, strict schema validation before casting, explicit sparse-support handling, zero `benchmarks` runtime imports, and two strictly outside-in cross-fitted models (`NestedSmallBaseline` + `UnifiedCausalPipelineV3`) verified against every Astra Appendix perturbation/crash/boundary probe.
2. **Priority 2 (`@verifier`, `@theorist`, `@architect-v3`):** Exact joint logistic Cramér–Rao oracle, fixed ECE & per-arm metrics, unclipped continuous-consistent RMST, corrected theory/errata docs, and clear separation of identifiable vs partial-ID/MNAR/collider regimes.
3. **Priorities 3–4 (`@verifier`):** New `repeated_draw_eval.py` comparing `NestedSmallBaseline`, `UnifiedCausalPipelineV3`, frozen `UnifiedCausalPipelineV22`, and `crossfit_dr_ridge` across identical fixed-law repeated draws (including randomized, linear, 3-way sign interaction, rare-event `p0=0.001 / p1=0.005`, asymmetric skew, heavy/differential censoring RMST, fixed-law Lexicon D notes-only, identifiable visible-chart MAR, and separate partial-ID/collider strata).
4. **Priority 5 (Future Post-Freeze Step):** Preserve all current suites (Tiers 2, 2B, 2C, and visible Tier 3) strictly as development history; any promotion beyond research candidate requires an independent evaluator to freeze a brand-new concealed suite *after* model freeze.
