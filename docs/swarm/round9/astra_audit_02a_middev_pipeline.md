# Round 9 Audit #2a — Mid-Development Scientific and Statistical Audit

**Auditor:** Astra  
**Candidate:** `UnifiedCausalPipelineV35.round9_unified()`  
**Commit:** `49bddd3f726fc45fa01ecb36c2478041d9c09b27`  
**Reference:** M1j lock `c8370880`  
**Branch:** `swarm/r9-impl-b`  
**Disposition:** **HOLD — Iter-3 corrections required before M3 freeze**

---

# 1. Executive summary

The Iter-2 candidate contains substantial improvements in causal estimation, multimodal adjustment, support assessment, calibration, and prediction authentication. Several of the most challenging numerical and statistical requirements have been implemented successfully.

Nevertheless, I identified **six P0 defects**, including demonstrated validation-fold leakage, a counterexample to the validity of conditional RMST identification bounds, and a confirmed change in the historical `V35_BASE` estimator.

| Severity | Findings | Assessment |
|---|---:|---|
| **P0** | **6** | Must resolve before M3 freeze |
| **P1** | **9** | Important statistical, implementation, and generality defects |
| **P2** | **2** | Defensive hardening and specification synchronization |
| **Total** | **17** | Iter-3 remediation required |

The most consequential results are:

- **Follow-up support leakage.** Changing only held-out censoring observations changed the support partition of 320 unchanged training observations.
- **Positivity partition leakage.** Full-context treatment-dependent support decisions enter ostensibly fold-local identification-bound estimation.
- **Invalid conditional RMST lower bound.** Under independent censoring, the calculated population lower endpoint exceeded the true arm RMST. Tripling the synthetic population preserved the discrepancy.
- **Historical baseline contamination.** Identical synthetic multimodal data produced ATE estimates of `0.69292459` under M1j and `0.71973833` under HEAD.
- **Broken column-permutation invariance.** An orthogonal tied design produced completely disjoint sets of boosted interaction parents after column reversal.
- **Incomplete authentication.** Full-argument validation and strict digest construction accepted an artificially narrowed abstention confidence interval.

I recommend withholding M3 approval until these six defects are corrected and independently retested.

## 1.1 Major strengths

The following improvements deserve particular recognition.

1. **Canonical physical-arm orientation** is implemented through the main propensity and Riesz fitting paths, substantially improving treatment-swap robustness.
2. **Fixed-midpoint continuous calibration** preserves the candidate contrast algebraically and passed signed-affine synthetic checks.
3. **Dynamic quantile-bin degrees of freedom** correctly use occupied bins rather than blindly assuming all bins are populated.
4. **Six-stream capture-state processing** separates context-derived state counts from row-specific query processing.
5. **Symmetric MKL interaction construction** extends structured-stream interactions without an explicit manual-by-encounter-only rule.
6. **Per-block adjustment SVD**, exact fallback-horizon arithmetic, and explicit horizon dispatch materially improve the identification-bound implementation.
7. **Digest byte encoding** passed all four frozen golden vectors.
8. **Static anti-cheating compliance** passed the frozen AST scanner.

## 1.2 Audit conduct and limitations

The audit was performed read-only against the specified commit and reference.

- All 15 scoped pipeline modules were examined alongside the protocol, theory notes, Round 9 tests, and frozen anti-cheating implementation.
- The pipeline diff contains approximately 16,051 additions and 813 deletions.
- No repository or worktree files were created, modified, or deleted.
- No fits were performed on sealed, retired, or benchmark suites.
- No sealed scenario definitions were inspected.
- Python verification used isolated synthetic in-memory data with the requested thread, offline, and bytecode restrictions.
- Eighteen selected synthetic test functions passed, including the four golden digest vectors and the five-state integration fixture.

The verification included CPU-based estimator executions, direct mathematical counterexamples, synthetic encoded numeric mentions, and mock-encoder tests. It did not include a full production neural-checkpoint execution, the full historical regression suite, or authoritative Gate 6 probe execution. Consequently, passing findings below are scoped to the reviewed paths and performed checks.

File references below are relative to `oci/swarm_pipeline/` unless otherwise stated.

---

# 2. Detailed findings

## 2.1 P0 — Must fix before M3

### P0-01 — Follow-up partition selection leaks validation censoring information

**Locations**

- `followup_support.py:1163–1205,1208–1244`
- `followup_support.py:1427–1518,1524–1546,1581–1586`
- `unified_v3.py:6383–6468,15728–15765`
- `docs/swarm/round9/theory_notes_r9.md:256–260`

**Finding**

Individual candidate models and their cutoffs are fitted using outer-training observations. However, the choice of which candidate supplies the final fold partition is made using aggregated information from all outer validation folds.

The implementation:

1. Fits candidate-specific training partitions.
2. Collects validation predictions.
3. Computes full-context timing, censoring-survival, population-mass, and impact statistics.
4. Selects a strongest landmark and model family.
5. Applies additional full-context corroboration.
6. Exports that winning candidate's stored fold partitions.

Reusing the stored partitions preserves the winning candidate's individual fits. It does not remove validation dependence from the selection of the winner.

There is additional contamination from the full-context non-follow-up mask and marginal-support decisions in `unified_v3.py`.

**Reproduced counterexample**

Construct an RMST study with:

```python
i = np.arange(1000)
a = i % 2
folds = (i // 2) % 5
h = (i // 10) % 10
g = np.where(h < 2, 0, np.where(h < 6, 1, 2))
x = np.column_stack((g == 0, g == 1)).astype(float)

t = np.choose(g, [0.24, 0.62, 1.0])
t[a == 0] = 1.0
event = np.zeros(1000, dtype=np.int8)
```

Run `screen_followup_support` with `interaction_screen=True` and the fixed folds. Then change only:

```python
t[(folds == 0) & (g == 1)] = 1.0
```

The observations in `folds != 0` remain identical.

| Quantity | Original | Perturbed |
|---|---:|---:|
| Winning family | Linear | Linear |
| Winning landmark fraction | 0.625 | 0.250 |
| Fold 0 training unsupported, group 0 | 160 | 160 |
| Fold 0 training unsupported, group 1 | 320 | 0 |
| Fold 0 training unsupported, group 2 | 0 | 0 |

**320 training classifications changed solely because of validation censoring observations.**

The multiplicity constant of 124 is arithmetically consistent with two arms, two families, and 31 landmarks. Multiplicity correction does not establish training-fold isolation.

A secondary discrepancy occurs at `followup_support.py:721,734–754`, where the linear candidate advertises inner-five-fold selection but uses three folds. The GBDT branch uses five at lines 1071–1098.

**Required fix**

- Perform landmark eligibility, family comparison, timing assessment, corroboration, and support-rule selection independently within each `D_-k`.
- Fit the winning rule using only that training population.
- Apply that frozen rule to `D_k`.
- Keep any full-context global screen separate from the partitions used for estimating bounds.
- Recompute non-follow-up partitions and marginal eligibility inside the same outer-training boundary.
- Reconcile the linear and GBDT inner-fold contracts.

**Acceptance criterion:** Holding outer fold assignments fixed, arbitrary changes to validation treatment, censoring, or event outcomes must leave the complete training partition, selected family, landmark, cutoff, and fitted nuisance parameters unchanged.

---

### P0-02 — Positivity identification bounds inherit full-context treatment information

**Locations**

- `unified_v3.py:16391–16454,16955–16957,17088–17122`
- `unified_v3.py:17327–17370,17381–17423`
- `unified_v3.py:17571–17621`
- `joint_support.py:673–684,696–775`
- `stratified_bounds.py:1380–1416`
- `theory_notes_r9.md:254–264`

**Finding**

Regime B does not generally construct its support partition independently within each outer-training sample.

The full-context masks `u0_pos` and `u1_pos` incorporate:

- Empirical treatment-empty discrete cells.
- Prespecified-stratum treatment counts.
- Lexical treatment-empty cells.
- Propensity-tail decisions.
- Global overlap and clipping decisions.
- Joint-support results.

The fold-local joint-support procedure is called conditionally on a global hard-screen result. The remaining globally fitted predicates are combined with its output.

In particular:

```python
u0_non_uni = u0_pos & (~joint_context_hit_arm0)
```

This operation also loses information concerning overlapping predicates. A row satisfying both a joint predicate and a separate unsupported predicate can lose the latter during subtraction.

When explicit partitions are absent, `_build_fold_part` slices the static full-context mask into training and validation components.

**Mathematical counterexample**

At `unified_v3.py:17351–17355`, an empirically unsupported cell is determined by a condition equivalent to

\[
U_{0}(x)=
1\left\{\sum_{i:X_i\in C}1(A_i=0)=0\right\}.
\]

Suppose every training observation in cell \(C\) is treated. A single validation observation switching from treated to control changes the full-context predicate for every training observation in that cell.

A second fixed support violation can keep the overall abstention branch unchanged throughout this perturbation.

Therefore, the resulting fold partition is not measurable with respect to \(D_{-k}\).

There is also a covariate-preprocessing issue. The diagnostic adjustment representations at `unified_v3.py:15642–15660,17381–17423` are fitted on all context observations before being passed into fold-specific adjustment. Subsequent training-only SVD cannot undo upstream empirical vocabulary selection, clustering, or centering.

Likewise, `joint_support.py:673–684` applies minimum-frequency filtering to the complete context before entering the fold loop.

**Required fix**

Implement a single fold-local positivity-partition builder that independently fits:

- Treatment empty-cell predicates.
- Prespecified-stratum support decisions.
- Propensity and tail screens.
- Joint lexical and structured predicates.
- Empirical feature inclusion and preprocessing.
- Any required nested propensity predictions.

Pass explicit partitions for both arms into the bounding routine. Preserve predicate provenance before unioning masks.

For learned support rules, eliminate the static-mask fallback from the authoritative Round 9 estimation path.

---

### P0-03 — Conditional-horizon RMST coarsening can invalidate identification bounds

**Locations**

- `stratified_bounds.py:303–341,355–382`
- `stratified_bounds.py:405–435,468–507`
- `stratified_bounds.py:1205–1235,1272–1286`
- `unified_v3.py:4528–4570`
- `theory_notes_r9.md:278–282,515–520`

**Finding**

The conditional RMST procedure uses a bounded-resolution time grid when the number of distinct observed times is large.

Within a grid bin, it treats event and censoring observations at distinct times according to a common grouped-time event-before-withdrawal convention.

This can introduce nonvanishing bias even under independent censoring.

The discrete-time DR identity in the theory notes applies to the true event and censoring time grid with the appropriate risk sets. Observations censored earlier in a broad bin cannot automatically remain in the risk set for events occurring later in that bin.

**Reproduced population counterexample**

I constructed an empirical product distribution in which \(T\) and \(C\) are exactly independent.

```python
T_values = np.r_[np.linspace(0.1, 0.7, 40),
                 np.full(20, 0.750001)]

C_values = np.r_[np.linspace(0.11, 0.7, 40),
                 np.full(40, 0.75)]

T = np.repeat(T_values, len(C_values))
C = np.tile(C_values, len(T_values))

observed = np.minimum(T, C)
event = (T <= C).astype(int)
```

Use no adjustment covariates, identical independent training and evaluation population distributions, normalized horizon 1, and a supported conditional horizon of 0.75.

Direct evaluation of `_fit_predict_rmst_cond_horizon_dr` gives:

| Quantity | Exact population value | Implementation |
|---|---:|---:|
| Supported horizon | 0.750000 | 0.750000 |
| RMST through supported horizon | 0.51666667 | 0.52264554 |
| Post-event survival at supported horizon | 0.33333333 | 0.35134186 |
| True full-horizon RMST | 0.51666700 | — |
| Proposed lower endpoint | — | **0.52264554** |
| Proposed upper endpoint | — | 0.61048100 |

The proposed lower endpoint excludes the actual full-horizon arm mean.

Repeating the empirical population three times preserves the erroneous endpoint to floating-point precision.

A simpler individual-score check also showed that two distinct event times, `0.101` and `0.110`, both received the pseudo-outcome `0.11538462` under a grid with no preceding censoring.

**Impact**

The problem concerns the validity of the conditional Regime C arm endpoints. Correct downstream interval and confidence calculations cannot generally recover identification validity after systematic endpoint bias.

**Required fix**

Use exact training event/censoring jump times for the support-bound estimator, with continuous-time evaluation of held-out event contributions or an appropriately derived exact-time augmentation.

If computational coarsening must be retained, provide a valid coarsening-error envelope and propagate it into the identification bounds. A fixed grid resolution alone is insufficient.

Add an empirical-product-distribution regression test requiring

\[
L_a \le E[\min(T,H)] \le U_a
\]

for independent censoring with numerous distinct censoring and event times.

---

### P0-04 — Bare V35_BASE historical behavior has changed

**Locations**

- `unified_v3.py:1392–1403,1436–1452`
- `unified_v3.py:9999–10030,10259–10290`
- `unified_v3.py:9723–9755,9820–9834`
- `unified_v3.py:18776–18846`
- `theory_notes_r9.md:580–581`
- `protocol_r9.md:81,100–103,170–176`

**Finding**

The manual-block protection introduced in `_modality_balanced_screen_cols` is unconditional.

Specifically, narrow manual blocks receive expanded capacity and larger unconditional inclusion floors even when every Round 9 opt-in toggle is disabled.

The legacy propensity and outcome nonlinear models call this helper.

**Direct helper reproduction**

For a standard normal matrix of shape `(128, 80)` generated with `default_rng(3)`, using the first 18 columns as manual and the remaining columns as longitudinal features, zero relevance scores, and `max_k=32`:

| Revision | Selected columns |
|---|---|
| M1j | `[1, 9, 59, 69]` |
| HEAD | `[1, 4, 6, 8, 9, 16, 59, 69]` |

**End-to-end reproduction**

A continuous synthetic study used 88 context patients, 10 manual covariates, nine queries, and 28 longitudinal channels.

The numerical data were generated as follows:

```python
r = np.random.default_rng(43)
x = r.normal(size=(88, 10))
q = r.normal(size=(9, 10))
a = r.binomial(1, 1 / (1 + np.exp(-0.4 * x[:, 0])))
y = x[:, 0] + a * (0.7 + 2*x[:, 1]) + r.normal(size=88)*0.3
```

For each patient and query, `default_rng(777)` generated 28 pairs \((v,w)\), represented as longitudinal observations `(-10, v)` and `(-1, v+w)`.

Historical Python sources were loaded directly from the Git reference into memory. Both revisions were compared using the same sequential worker setting and estimator seed 0. HEAD was additionally verified using the unmodified default constructor.

| Output | M1j | HEAD |
|---|---:|---:|
| ATE | 0.692924590 | 0.719738329 |
| ATE SE | 0.210768693 | 0.212285253 |
| Query CATE range | 5.830541662 | 5.903088716 |
| First query propensity | 0.58419310 | 0.59469215 |

The HEAD all-default execution reproduced the changed result exactly.

Several simpler tabular comparisons agreed, demonstrating why default-flag assertions and narrow fixtures are insufficient.

The legacy path also contains changes in diagnostic emission and shared numerical primitives, including `unified_v3.py:1604,1992,2078–2086,2930,12575`. Some may be benign in isolation, but historical parity needs to be demonstrated explicitly.

**Required fix**

- Introduce an explicit Round 9 mode for all new screening floors, caps, transforms, and diagnostics.
- Restore the M1j behavior when that mode is disabled.
- Audit shared numerical primitives for historical-path changes.
- Add frozen synthetic parity vectors exercising multimodal width above 64, narrow manual blocks, noisy longitudinal streams, missingness, ties, and empty modalities.

**Freeze implication:** Existing paired comparisons using HEAD's bare constructor cannot be assumed to represent the M1j baseline.

---

### P0-05 — Canonical tie handling fails column-permutation invariance

**Locations**

- `unified_v3.py:962–978,1002–1028`
- `unified_v3.py:2428–2455,2480–2489`
- `unified_v3.py:11934`
- `stratified_bounds.py:117–164`
- `theory_notes_r9.md:536–565`

**Finding**

The added Gram-squared tie key and row-energy sign convention reduce ordinary collisions. They do not uniquely distinguish exchangeable columns in orthogonal designs.

For centered, balanced binary columns:

- Odd moments vanish.
- Column magnitudes and moments match.
- Row energies are constant.
- Pairwise squared correlations vanish.

All affected columns receive the same keys. Stable sorting then resolves the selection boundary using input order.

**Reproduced nonlinear-screen failure**

```python
from scipy.linalg import hadamard

X = hadamard(512).astype(float)[:, 1:258]
y = X[:, 0] * X[:, 1]

a = np.zeros(257)
b = np.zeros(257)

_R9_CANON_GRAM_TIEBREAK.set(True)

_fast_wide_2way_chi2_boost(X, a, y)
_fast_wide_2way_chi2_boost(X[:, ::-1], b, y)
```

After undoing the column reversal:

| Diagnostic | Result |
|---|---:|
| Boosted parents, original | 32 |
| Boosted parents, reversed | 32 |
| Shared boosted parents | **0** |
| Maximum score discrepancy | **512.0000000000048** |

This directly contradicts the helper's exact permutation-invariance claim.

**Independent adjustment-SVD failure**

For `hadamard(64)[:, 1:34]`, the 32-component rank cutoff splits a 33-dimensional tied eigenspace.

The maximum absolute difference between the original and column-reversed transformed training Gram matrices was **6.42467658**.

The additional component-wise clipping after SVD can also break rotational invariance within a tied subspace.

**Required fix**

- Retain or exclude complete tied equivalence classes at every hard selection boundary.
- Avoid splitting repeated singular-value groups.
- Use radial clipping within retained degenerate subspaces.
- Use invariant pooled representations where retaining the complete tied group exceeds budget.
- Apply the same policy to pair limits, feature limits, and per-block SVD truncation.

An arbitrary deterministic coordinate choice does not provide permutation equivariance on a genuinely symmetric input.

---

### P0-06 — Full-argument validation does not independently authenticate S1 bounds and fold provenance

**Locations**

- `schema.py:523–590,688–709`
- `schema.py:1070–1074,1154–1243,1250–1274`
- `schema.py:1807–1831`
- `theory_notes_r9.md:341–345,365–372`

**Finding**

The implementation contains extensive consistency checks for supplied score arrays and derived intervals. Important raw-data reconstruction requirements remain incomplete, especially on the Regime A branch.

**Reproduced mutations**

I generated a binary synthetic study with 18 context observations and six manual features, producing Regime A.

Its original outputs included:

```text
Manski ATE bound       [-0.55555556, 0.44444444]
Manski population CI   [-0.80891944, 0.72013616]
```

Each of the following was tested independently using full-argument `validate`, followed by strict v2 digest construction.

| Mutation | Result |
|---|---|
| Change effective fold seed from 17 to 1017 | Accepted |
| Reverse the context fold-ID vector | Accepted |
| Replace Regime A with `None` | Accepted |
| Replace population CI with empirical Manski bound and update its width | Accepted |
| Supply complemented factual binary outcomes to validation | Accepted |

The reversed fold vector was genuinely different from the original.

The fourth mutation removes material uncertainty while preserving internal width arithmetic.

A digest will generally change when a serialized field is changed. That property cannot establish that the serialized field was calculated correctly.

**Required fix**

Implement an independent reconstruction routine for all S1 branches that consumes raw context inputs and authoritative invocation metadata.

It should recompute:

1. Effective fold count and treatment-symmetric fold IDs.
2. Raw Manski arm and ATE endpoints.
3. Manski confidence intervals.
4. Regime-specific required and forbidden fields.
5. Degenerate and crossover fallback intervals.
6. All supported and unsupported deterministic quantities specified in §2.5.

Pass the invocation seed explicitly to the external validation boundary where necessary.

A strict mutation suite must reject every mutation above independently.

---

## 2.2 P1 — Important statistical and implementation defects

### P1-01 — Propensity screening remains outcome-adaptive

**Locations**

- `wide_screen.py:471–489,523–543`
- `unified_v3.py:10002–10018,12243–12253`
- `unified_v3.py:12545–12553,12615–12625`
- `unified_v3.py:15932–15949`

The requested zero-target-Y property does not hold literally for propensity feature selection.

The shared wide-screen mask uses outcome information, including the arm-centered outcome and, for RMST, event and censoring channels.

The propensity stack separately incorporates outcome-derived auxiliary relevance scores.

**Synthetic evidence**

For a fixed `(128,100)` Gaussian design from `default_rng(55)`, alternating treatment, and the Round 9 wide-screen settings:

| Training outcome | Selected count | Column 2 | Column 65 |
|---|---:|---|---|
| `X[:, 2]` | 2 | Included | Excluded |
| `X[:, 65]` | 6 | Excluded | Included |

Training outcomes alone change the covariates received by the propensity learner.

Direct Riesz adjustment restores the full manual feature matrix in an important branch. However, propensity-derived inputs can still reflect outcome-adaptive screening.

This is primarily an estimand and nuisance-learning design issue. The example does not demonstrate exposure to outer-validation outcomes.

**Fix:** Separate the assignment-only feature-selection path from the prognostic path. If outcome-adaptive covariate selection is scientifically intended, specify it explicitly and establish the required nested cross-fitting and null behavior.

---

### P1-02 — Post-selection CATE amplification uses incorrectly described disjoint predictions

**Locations**

- `unified_v3.py:13969–14055,14076–14138`
- `unified_v3.py:17859–17897`
- `theory_notes_r9.md:88–98`

The implementation estimates a bagging correction from two predictions described as disjoint-training-fold estimates.

The base expert predictions are cross-fitted. Their stacking weights are subsequently estimated using residual outcomes from all observations in `itr_m`.

The recorded prediction is:

\[
p_{i,m}=C_{i,m}\widehat w_m,
\qquad
\widehat w_m=\arg\min_w
\sum_{j\in I_m}L(R_j,C_{j,m}w).
\]

For \(i\in I_m\), its own response participates in \(\widehat w_m\).

Both purportedly disjoint predictions for row \(i\) therefore share outcome information through the fitted stacking weights.

The resulting covariance ratio is subsequently converted into a query-only CATE multiplier bounded between 1 and 1.45. This modifies the deployed contrast after OOF selection.

For example, with five folds and estimated correlation 0.5, the unattenuated multiplier is approximately 1.325.

The correction's formula also assumes a dependence structure that is difficult to justify for overlapping training samples, adaptive expert selection, and estimated stacking weights.

**Fix:** Remove the multiplier pending validation, or use fully nested predictions whose base experts, stacking weights, centering, and calibration exclude the scoring observation. Evaluate the entire proposed deployment transformation within the selection process.

---

### P1-03 — Beta calibration solves the wrong constrained optimization problem

**Locations**

- `arm_calibration.py:181–240`
- `arm_calibration.py:410–421,682–683`
- `arm_calibration.py:904–940`
- `unified_v3.py:13342–13414`
- `theory_notes_r9.md:55–58,67–70`

The two-slope Beta objective is strictly convex under the implemented positive ridge penalties. Its midpoint/difference parameterization correctly supports complement symmetry.

The slope constraints are implemented incorrectly.

For

\[
b_1=b_m+\tfrac12 b_d,\qquad
b_2=b_m-\tfrac12 b_d,
\]

the feasible set requires

\[
0.25\le b_m+\tfrac12 b_d\le3,\qquad
0.25\le b_m-\tfrac12 b_d\le3.
\]

The implementation optimizes over a rectangular relaxation in \((b_m,b_d)\), then clips the resulting individual slopes. This postprocessing need not satisfy the constrained optimum's KKT conditions.

**Synthetic evidence**

Use 200 evenly spaced probabilities from 0.001 through 0.999, unit weights, and \(Y=1\{p>0.2\}\).

| Candidate | Intercept | Slope 1 | Slope 2 | Penalized objective |
|---|---:|---:|---:|---:|
| Returned | 6.586517 | 3.000000 | 1.842024 | 0.172947 |
| Feasible alternative | 4.471444 | 3.000000 | 3.000000 | 0.087644 |

The returned point's intercept gradient is approximately `0.08014`, despite the intercept being interior.

A separate continuous-outcome discrepancy occurs when the training outcome is constant. The specified fallback is the observed constant. The implementation returns the input predictions unchanged.

With constant training outcome 17, arbitrary incoming predictions beginning at `0.001` and `0.006015` retained those values.

The main continuous midpoint path otherwise uses a training-derived constant contrast and preserves CATE algebraically.

**Fix**

- Optimize directly over bounded \((a,b_1,b_2)\), preserving the symmetric ridge formulation.
- Require optimizer feasibility and first-order convergence.
- Return the exact training constant for constant continuous outcomes.
- Reconcile the use of inner IPW calibration weights with the theory's stated nested Riesz-weight convention.
- Preserve the Iter-2 parametric and isotonic improvement thresholds of 1.5 and 2.0 if formally adopted.

---

### P1-04 — Implemented deployment projection differs materially from the theoretical contract

**Locations**

- `arm_calibration.py:833–852,855–901`
- `unified_v3.py:14370–14419,17838–17856`
- `theory_notes_r9.md:84–98`

The implemented positive-alpha Stage B path uses logit-moment projection for RMST and midpoint-preserving projection for binary outcomes.

The theory specifies logit-moment projection for both bounded outcomes.

Additionally, the RMST implementation applies a smoothed interior transformation using a default scale of `1e-4`. The theory's perturbation bound is written for direct clipping at `1e-5`.

These transformations have different effects near boundaries and on individual CATEs.

The supplied Stage B helper tests passed. They establish useful properties of the helper independently of whether each deployment path invokes it.

**Fix:** Freeze one scientifically justified projection rule per outcome type. Update the actual deployment route, mathematical perturbation bound, clipping constant, and diagnostics together. Add tests that instrument which projection is invoked during a positive-alpha binary release.

---

### P1-05 — Gate I2/I3 implementation and authenticated evidence are inconsistent

**Locations**

- `feasibility.py:773–837,877–979`
- `feasibility.py:1214–1289`
- `unified_v3.py:17436–17458,17512–17541,17602–17617`
- `theory_notes_r9.md:155–159,161–180`
- `tests/test_r9_track_b_feasibility_bounds_support.py:3165–3287`

**Positive verification**

The Iter-2 implementation applies:

- `p_treat < 0.01`.
- `p_shared < 0.025`.
- The ceiling-based 80% reduced-fold criterion.
- Base propensity IPW for hard ESS collapse.
- Raw propensity leave-top-one-out ESS.
- Sharpened Clause 1 conditions.

The supplied high-dimensional IV synthetic fixture passed.

**Remaining issues**

**A. Gate I2 is formally inconsistent with the theory.**

The current code omits the previously specified AUROC condition for treatment-association probabilities between 0.002 and 0.01.

It also selects the manual shape matrix whenever any manual column exists. A constant manual placeholder can prevent the fallback assessment of a high-dimensional longitudinal or encounter block.

**B. The authenticated ESS values do not independently explain the hard decision.**

The hard Gate I3 branch uses propensity IPW. The primary reported ESS fields use targeting/Riesz weights.

For 100 alternating treatment observations, propensities 0.9 for treated observations and 0.1 for controls, one treated propensity of 0.03, and constant Riesz weights:

- Hard decision: `collapsed_ess_infeasible`.
- Reported treated ESS: `50.0`.
- Reported raw leave-one-out treated ESS: approximately `49.0`.
- Actual deciding clipped-IPW ESS: approximately `6.51`.

The decision cannot be independently reconstructed from the principal reported ESS values.

**C. The I3/I4 arbitration helper has an uncovered state.**

For `gate_i3_triggered=True`, `gate_i4_triggered=False`, a nonempty unsupported mask, and healthy complements, the helper can return:

```text
primary_reason = None
empirical_support_status = supported_point_identified
force_regime_a = False
```

The surrounding caller can subsequently retain an abstention reason and construct a positivity-bound regime.

I reproduced the helper state directly. Its reachability through every production gate combination remains unproven.

**Fix**

- Synchronize the adopted Iter-2 predicates with the frozen scientific specification.
- Assess all relevant varying structured streams when constructing shape diagnostics.
- Authenticate the actual deciding IPW ESS and corroboration quantities, in a versioned payload if necessary.
- Complete the I3/I4 decision table.
- Add a broader synthetic IV negative-control panel varying assignment strength, nuisance complexity, rare reversals, and irrelevant structured dimension.

The current passing IV fixture cannot establish a general false-positive guarantee.

---

### P1-06 — Fold-local support metrics are partly determined by validation composition

**Locations**

- `stratified_bounds.py:1030–1064,1105–1150,1161–1185`
- `stratified_bounds.py:1260–1266,1289–1295`
- `schema.py:630–681`
- `theory_notes_r9.md:343–348`

Three related defects affect the 14-key training-support record.

1. `global_arm_failed_tr` is assigned from `not s_valid`, conflating local model admissibility with an independently established global support failure.
2. The reported Rao–Blackwellized ESS ratio can be overwritten with zero to encode failures involving a different condition.
3. An empty validation unsupported subset causes an early `continue`, skipping training-only U-A eligibility calculations.

**Reproduced counterexample**

Use:

```python
i = np.arange(160)
a = i % 2
folds = (i // 2) % 2
u = i < 60
t = np.where(u, 0.5, 1.0)
event = np.zeros(160, dtype=int)
```

Keep fold 0's training unsupported mask fixed. Change only whether its validation unsupported mask is empty.

| Fold 0 arm-1 training metric | Empty validation U | Nonempty validation U |
|---|---:|---:|
| `n_unsup_arm_tr` | 15 | 15 |
| `ess_unsup_tr` | `None` | 15.0 |
| `t_pool_tr` | `None` | 0.5 |
| `t_fb_tr` | `None` | 0.5 |
| `case_ua_eligible_tr` | False | True |

A training-only eligibility record should not depend on how many validation observations require the fitted estimator.

**Fix:** Compute every training eligibility predicate and diagnostic before inspecting validation subset sizes. Preserve measured ESS values. Introduce explicit additional failure indicators where the operational criteria exceed the frozen schema. Compute global and local failures independently.

---

### P1-07 — Known-unit numeric routing fails in low-anchor-density settings

**Locations**

- `neural_numeric.py:2145–2151,2463–2477,2503–2510`
- `neural_numeric.py:2920–2933,2997–3029`
- `neural_numeric.py:3162–3175,3210–3216`
- `tests/test_r9_long_doc_copy_forward.py:737–849`

The enlarged known-unit routing tolerance is conditional on the vMF bipartite routing branch becoming active.

That branch depends on successful embedding centering, sufficient anchor diversity, and other embedding diagnostics.

Consequently, a study with only one well-defined numeric measurement concept can retain the historical signed-log tolerance of 2.8, even when the unit family and measurement template match exactly.

**Synthetic evidence**

Use one known-unit anchor, a normalized 32-dimensional embedding, 50 observations with values between 9 and 11, and 45 training observations.

With `use_paraphrase_numkm=True`, evaluate values:

```text
10, 100, 1000, 10000, 0
```

The corresponding standardized last-value outputs were approximately:

```text
0.1925, 3.3202, 0.0, 0.0, -3.3202
```

The 100-fold and 1000-fold values were rejected by scale routing and entered the missing-value path.

The existing wide-range test passed, but it deliberately includes enough unrelated anchors to activate centering. That leaves the sparse-anchor case uncovered.

**Additional concerns**

- The known-family similarity threshold can fall to 0.10, including some matches involving an unknown incoming unit.
- The boilerplate `c_tight` guard computes variance from patient-day dictionary values. Repeated same-day observations overwrite earlier values and can conceal real variation.
- The absolute variance tolerance of `1e-9` is sensitive to numerical measurement scale.

**Fix**

Separate unit-compatible scale tolerance from embedding-centering availability. Give exact-template, known-unit matches a robust wide-range path. Require stronger semantic evidence for uncertain unit compatibility.

Compute boilerplate variation using all eligible training mentions or an explicitly defined within-day aggregation with a relative tolerance.

---

### P1-08 — Nonlinear and cross-modal screening calibration is overstated

**Locations**

- `unified_v3.py:1138–1186,1207–1224,1240–1268`
- `round3_components.py:1971–1993,3285–3310`
- `wide_screen.py:229–249,429–438`
- `theory_notes_r9.md:536–565,578`

**A. Harmonic CATE Rao statistic**

The implementation removes the nuisance contrast coefficient from the residual, then centers harmonic columns using their unweighted means.

Let

\[
D=\operatorname{diag}(w_iW_i^2).
\]

After fitting the constant contrast, the appropriate efficient-information matrix for harmonic modifiers is

\[
G_{\mathrm{eff}}
=
H^\top DH-
\frac{(H^\top D\mathbf1)(H^\top D\mathbf1)^\top}
{\mathbf1^\top D\mathbf1}.
\]

Ordinary centering does not generally make \(H^\top D\mathbf1=0\). Therefore, the current denominator is not generally the nuisance-adjusted Rao information.

The fixed degrees of freedom also need numerical-rank qualification.

**B. Quantile-bin calibration**

The occupied-bin calculations correctly use `n_nz - 1`. However, even in the ideal Gaussian fixed-design case, a statistic based on \(nR^2\) has a scaled Beta finite-sample distribution. Its chi-square interpretation is asymptotic.

The claim of exact finite-sample chi-square calibration and zero false-positive inflation is unsupported.

**C. Cross-modal maximum statistic**

`round3_components.py` selects the maximum of treatment-direction and residual-direction quadratic statistics, then applies a single chi-square tail probability.

Unless the directions are identical, the maximum generally has a different null distribution. For independent statistics with individual tail probability \(p\), the maximum has tail probability \(2p-p^2\).

The existing block-count correction does not by itself correct this additional selection.

**D. Correlated-wide sphericity test**

For independent centered standardized Gaussian columns, the expected squared sample correlation is \(1/(n-1)\). The implementation uses \(1/n\).

The difference is usually modest at the conservative 10-SD trigger. The expression is an approximate screening diagnostic and needs qualification for centered, clipped, non-Gaussian data.

**Fix**

- Use weighted nuisance residualization and numerical rank for harmonic tests.
- Correct the two-direction multiplicity or derive a joint-null calibration.
- Qualify asymptotic and heuristic score interpretations explicitly.
- Use an appropriate centered-correlation sphericity reference and synthetic null-calibration tests.
- Retain the successfully implemented occupied-bin degrees-of-freedom calculation.

---

### P1-09 — Strict release-state validation and digest construction accept contradictory data

**Locations**

- `schema.py:1285–1351,1366–1381,1401–1467`
- `schema.py:1490–1510,1559–1626`
- `schema.py:1807–1831,1875–1886,1952–1969`
- `unified_v3.py:17902–17938,18205–18234`
- `theory_notes_r9.md:317–334,374–392`

**Positive verification**

The generated prediction payload has the intended seven major sections, 27 feasibility metrics, 46 identification-bound fields, and six capture streams. The four frozen golden byte vectors passed.

The production S2 collapse code resets alpha, preserves the pre-collapse value, reprojects the constant candidate, and assigns flat context and query contrasts explicitly.

**Remaining defects**

On a released binary S2 prediction, I independently altered the following quantities.

| Mutation | Full validation and strict digest |
|---|---|
| Set `ctx_ate_coherence_err=None` | Accepted |
| Add 3 to both bounded context arm predictions | Accepted |
| Invert first structural query-support flag | Accepted |
| Invert top-level unseen-capture alias | Accepted |
| Set a stream's absolute rate shift to 8 | Accepted |
| Set `selected_alpha_pre_collapse=NaN` | Accepted |
| Insert a NaN propensity stacking weight | Accepted |

Deleting all three context projection vectors bypassed ordinary validation under the tested configuration, although strict digest construction subsequently caught the missing information.

Additional strictness concerns include:

- Missing optional-valued keys such as `skip_reason` are converted through `.get`, allowing absence and explicit `None` to become indistinguishable.
- `rmst_support_lrt_diag.streams` receives similar treatment.
- Unexpected nested raw keys can disappear during canonical payload construction.
- An unrecognized digest version falls through to the legacy v1 path.
- The released branch synthesizes a complete null identification-bound payload when the corresponding raw section is absent.

Canonical NaN encoding is legitimate for fields permitting NaN, particularly S1 withheld outcomes. It must not allow NaN to bypass finite-value constraints on selected alpha, stacking weights, or released diagnostics.

**Fix**

Use a common validated, typed payload constructor for both emission and authentication.

Enforce:

- Required nullable keys explicitly.
- Finite, admissible numerical domains.
- Exact bounded arm ranges.
- Cross-field alias equality.
- Rate and absolute-shift arithmetic.
- Structural-support consistency where reconstructible.
- Exact alpha-collapse relationships.
- Explicit digest-version enumeration.

Preserve the four existing golden vectors or formally version any required schema changes.

---

## 2.3 P2 — Defensive hardening and specification synchronization

### P2-01 — Numerical boundary conventions need consolidation

**Locations**

- `feasibility.py:60–87`
- `stratified_bounds.py:810–835,1307–1315`
- `schema.py:1194–1207`
- `unified_v3.py:11934,14494`

The general Kish ESS helper returns zero if either

\[
\sum w\le10^{-12}
\]

or

\[
\sum w^2\le10^{-24}.
\]

The frozen boundary convention and the validator primarily use the first condition.

For four weights equal to \(4\times10^{-13}\), the total exceeds \(10^{-12}\), and the mathematical Kish ESS is 4. The shared helper returns zero.

Production inverse-propensity weights are ordinarily far above this range, making this a defensive hardening issue.

Other minor numerical concerns:

- The Imbens–Manski critical-value scale guard floors the horizon scale at one, introducing a possible rescaling discrepancy at extremely small positive horizons.
- `_R9_CANON_GRAM_TIEBREAK` is reset on the normal return path without a surrounding `finally`. A failed sequential fold can leave its context setting active for subsequent work.

**Fix:** Centralize the Kish convention, use scale-relative numerical guards consistently, and move contextual resets into `try/finally`.

---

### P2-02 — Documentation and test coverage lag the integrated implementation

**Locations**

- `docs/swarm/round9/theory_notes_r9.md:55–70,84–98,155–180,565–581`
- `followup_support.py:721,734–754`
- `wide_screen.py:268,429–461`
- `unified_v3.py:18823–18846,18936–18958`
- `tests/test_r9_unified_entrypoint.py:156–198`
- `tests/test_r9_track_a_integration.py:173–192`
- `tests/test_r9_track_b_feasibility_bounds_support.py:2580–3163,3288–3495`

The specification needs a consolidated Iter-2 amendment explaining:

- Updated calibration thresholds.
- Binary versus RMST Stage B behavior.
- IPW versus targeting ESS conventions.
- Linear versus GBDT cutoff CV counts.
- The correlated-wide forward-screen rule.
- The post-selection bagging correction.
- Exact default activation of optional features.
- The treatment of absent versus explicitly null digest sections.

Existing tests provide considerable coverage, but several crucial assertions are limited to helper-level behavior, nominal constructors, or favorable fixtures.

The five-state test beginning at `test_r9_track_b_feasibility_bounds_support.py:3080` constructs a partially enabled V35 configuration. It cannot independently establish that the canonical fully enabled Round 9 candidate follows every required path.

**Fix:** Maintain a single frozen configuration manifest and add matched stage-level, entrypoint-level, and historical differential tests for each scientific requirement.

---

# 3. Component-by-component verification matrix

### Status definitions

- **PASS** — reviewed implementation and performed checks support the stated property.
- **QUALIFIED** — substantial implementation is correct, with identified limitations or incomplete execution coverage.
- **FAIL** — a specific contract violation or counterexample was established.

| # | Component | Status | Independent assessment |
|---:|---|---|---|
| 1 | `arm_calibration.py` | **FAIL** | Convex symmetric Beta objective and fixed-midpoint logic are sound in principle. Slope constraint optimization and constant-outcome fallback require correction. P1-03, P1-04. |
| 2 | `modality_presence.py` | **PASS** | Training-derived vocabulary, means, variance screening, and context-derived six-stream masks are appropriately separated. Synthetic unseen-state subset checks passed. Lines 260–366, 383–443. |
| 3 | `feasibility.py` | **QUALIFIED** | I1 and key Iter-2 I2/I3 mechanisms are implemented. IV fixture passed. Gate evidence, arbitration, and boundary issues remain. P1-05, P2-01. |
| 4 | `stratified_bounds.py` | **FAIL** | Per-block preprocessing, horizon dispatch, and CI arithmetic have substantial strengths. Conditional RMST, partition provenance, tied-rank handling, and diagnostic independence fail. P0-02, P0-03, P0-05, P1-06. |
| 5 | `joint_support.py` | **FAIL** | Fold-local lexical/factor construction is present. Empirical eligibility and the enclosing global mask construction violate complete isolation. P0-02. |
| 6 | `followup_support.py` | **FAIL** | Candidate-specific training cutoffs and 124-test accounting are present. Global winner selection leaks validation information. P0-01. |
| 7 | `round3_components.py` | **QUALIFIED** | Physical orientation, residual guards, multipool construction, and symmetric MKL additions are substantial improvements. Maximum-statistic calibration requires qualification. P1-08. |
| 8 | `wide_screen.py` | **QUALIFIED** | RMST outcome/censoring channels and iterative correlated screening are functional. Shared outcome-adaptive assignment selection and approximate sphericity remain. P1-01, P1-08. |
| 9 | `neural_text.py` | **QUALIFIED** | Pre-index restriction, day-based ordering, copy-forward handling, and positional pooling appear domain-general. Mock-encoder copy-forward checks passed. Full neural execution remains unverified. |
| 10 | `neural_numeric.py` | **FAIL** | Extended SI grammar and the supplied dense-anchor wide-range fixture passed. Sparse-anchor routing and boilerplate variance guarding remain defective. P1-07. |
| 11 | `featurizer_v2.py` | **QUALIFIED** | New copy-forward and long-document features are principally toggle-controlled. Full-context diagnostic refitting contaminates the downstream bounds representation. P0-02. |
| 12 | `encounter_features.py` | **PASS** | Training-derived vocabulary, observation-rate summaries, missingness handling, and multiplier caps passed the targeted synthetic fixture. Lines 329–362, 510–579, 673–723. |
| 13 | `phrase_adjustment.py` | **QUALIFIED** | Generic training-prefix assignment fitting and chronological summaries. Separate phrase-adjustment toggle remains disabled at the canonical entrypoint. Lines 101–147, 529–570. |
| 14 | `unified_v3.py` | **FAIL** | Integration contains confirmed support leakage, historical-path drift, tied-column failure, and unvalidated post-selection rescaling. |
| 15 | `schema.py` | **FAIL** | Golden byte encoding passes. Independent raw-data reconstruction and released-state semantic validation remain incomplete. P0-06, P1-09. |

## 3.1 Invariance verification

The principal nonconstant continuous synthetic study used 112 context observations, six Gaussian manual features, and nine query observations. Treatment was sampled from a logistic propensity depending on the first feature. The outcome contained a prognostic term, a heterogeneous treatment effect depending on the second feature, and Gaussian noise.

The canonical candidate released S3 with selected alpha `1.0`.

| Invariance | Observed result | Assessment |
|---|---|---|
| Treatment swap, ATE | Absolute discrepancy `0.0` | PASS |
| Treatment swap, CATE | Maximum discrepancy approximately `2.07e-11` | Numerically satisfactory |
| Treatment swap, query propensity complement | Maximum discrepancy `1.11e-16` | Floating-point complement discrepancy |
| Treatment swap, propensity stacking weights | Exact equality | PASS |
| Treatment swap, corresponding Riesz arm weights | Exact equality | PASS |
| Outcome shift `+600000` | CATE discrepancy approximately `2.78e-10` | PASS |
| Positive affine scaling `2.5Y+300` | CATE discrepancy approximately `6.60e-10` | PASS |
| Negative affine scaling `-2.5Y+7` | CATE discrepancy approximately `2e-10` | PASS |
| Ordinary column reversal | CATE discrepancy approximately `7.91e-11` | Numerically satisfactory on this design |
| Tied orthogonal column reversal | Interaction score discrepancy `512` | **FAIL** |
| Tied per-block SVD reversal | Gram discrepancy `6.42468` | **FAIL** |
| Query singleton, S3 | Exact equality in checked outputs | PASS |
| Repeated/subset query, S3 | Exact equality in checked outputs | PASS |
| Reversed query order, S3 | Exact equality in checked outputs | PASS |
| Extreme-skew binary singleton and duplicates | Exact equality of all four prediction vectors and queried masks | PASS |
| RMST horizon rescaling `1 → 37` | Identical normalized tested S1-C bounds and support mask | PASS |

The ordinary column-permutation comparison showed differences in some internal weight dictionaries despite near-identical final predictions. Exact internal feature-selection invariance remains unestablished.

### Physical orientation and numerical guards

`unified_v3.py:12236–12241,12574–12598,12661–12688,14502,16181` implements the main physical-arm fitting and conversion sequence.

The residual guard and numerical uncertainty formulas at `round3_components.py:1503–1549` correctly distinguish inactive residual directions from division by small residual norms. The supplied guard-crossing and adaptive-Hadamard synthetic fixture passed.

The audit supports the intended canonical orientation. It does not establish bitwise equality of every exported intermediate `e_oof_raw` and every selected block across all possible inputs. The external complement operation remains susceptible to ordinary floating-point rounding.

## 3.2 Fold honesty and query independence

| Component | Training-fold isolation | Query-batch independence |
|---|---|---|
| Multipool Riesz construction | Substantial positive evidence | No failure observed |
| Symmetric structured MKL tensors | Training-derived Gram maps | No failure observed |
| Rank-harmonic and quantile screens | Training-derived | No failure observed |
| Wide interaction rescue | Training-derived | No query dependence identified |
| Additive Grid-Nyström RKHS | Training-derived standardization and basis | Row-independent query multiplication |
| Correlated wide screen | Outer-training data, outcome-adaptive | No query dependence identified |
| Stage-A calibration | Training-only at outer level | Rowwise evaluation |
| Continuous fixed midpoint | Training-only | Rowwise evaluation |
| Post-selection CATE multiplier | Inner outcome reuse | No batch aggregation |
| Modality capture masks | Context-only state counts | Exact tested invariance |
| Numeric clustering | Training-derived clusters | Mock-encoder tests passed |
| Follow-up winner selection | **Failed** | Candidate scoring principally rowwise |
| Positivity support partitions | **Failed** | Separate from the training leakage |
| Stratified training diagnostics | **Failed** | Validation composition affects eligibility |

### Additional follow-up query concern

`followup_support.py:844–889,1001–1014` evaluates uncertain GBDT query coordinates using corners and selected combinations.

For a nonmonotone depth-two tree with response

\[
f(x)=1\{0.2<x<0.8\},
\]

a query centered at zero with uncertainty interval \([-1,1]\) has a true attainable maximum of 1. The bracketing helper returns zero for both endpoints in this example.

This is an additional limitation of the support procedure discussed under P0-01. Exact batch independence does not establish the conservativeness of uncertainty brackets.

Use reachable tree-leaf intervals or another conservative enclosure when the support decision depends on unknown coordinates.

## 3.3 Mathematical verification of selected components

### Continuous fixed-midpoint projection

At `arm_calibration.py:904–940` and `unified_v3.py:14370–14419`, the shared midpoint is estimated once.

For an unbounded continuous outcome,

\[
\mu_0=b-\frac{\tau}{2},
\qquad
\mu_1=b+\frac{\tau}{2}.
\]

Replacing \(b\) by \(g(b)\) gives

\[
\left[g(b)+\frac{\tau}{2}\right]
-
\left[g(b)-\frac{\tau}{2}\right]
=\tau.
\]

This preserves the candidate contrast exactly in real arithmetic. The synthetic signed-affine results support the implementation.

The subsequent query-only multiplier identified in P1-02 is a separate transformation.

### Quantile-bin ANOVA

`unified_v3.py:1210–1217,1251–1262` computes the number of occupied bins or positive-information bins dynamically.

The correct nuisance-adjusted dimension is used:

\[
df = K_{\mathrm{occupied}}-1.
\]

The main remaining concern is the statistical interpretation of the resulting score, as described in P1-08.

### Additive Grid-Nyström RKHS

`unified_v3.py:3080–3195` applies:

- Training means and standard deviations.
- Training-derived grid limits.
- A geometric bandwidth ladder.
- Regularized grid eigendecomposition.
- Training feature centering.
- Training-derived RMS normalization.
- Row-independent query evaluation.

This is a coherent additive approximation. The narrowest bandwidth and top-feature budgets are strong inductive assumptions, but I found no explicit scenario-dependent branching in this construction.

### Logistic label symmetry

`stratified_bounds.py:58–90` uses the signed response \(s_y=2y-1\) in the logistic objective.

Under \(y\mapsto1-y\) and \(\beta\mapsto-\beta\), the signed linear score is invariant. The quadratic penalty is also symmetric.

One minor qualification is that the optimizer clips the linear predictor while computing a gradient that omits the derivative of the clipping operation. This can matter in extreme separation. It should be addressed during numerical hardening.

### Noncircular horizon fallback

`stratified_bounds.py:890–943` implements

\[
t_{\mathrm{fb}}=
\min(t_{\mathrm{pool}},\min_{\ell\in E}t_{\ell,\mathrm{raw}})
\]

when eligible leaves exist, and the pool horizon otherwise.

`schema.py:694–705` independently checks the corresponding arithmetic within `1e-12`.

This part is implemented correctly. The training eligibility supplying the inputs requires P1-06 remediation.

### Imbens–Manski and Hoeffding–KL confidence intervals

`stratified_bounds.py:759–835` solves

\[
\Phi\left(c+\frac{\widehat U-\widehat L}
{\max(\widehat s_L,\widehat s_U)}\right)
-\Phi(-c)=0.95.
\]

Direct numerical checks gave:

| Standardized interval width | Critical value | Reconstructed probability |
|---:|---:|---:|
| 0 | 1.959964 | 0.950000 |
| 0.25 | 1.850183 | 0.950000 |
| 1.2 | 1.665390 | 0.950000 |
| 12 | 1.644854 | 0.950000 |

The implementation uses `ddof=1` endpoint SEs, the simultaneous normal critical value, a KL boundary envelope, and the deterministic outcome domain.

The arm-scale and zero-weight logic is substantially aligned with the specification, subject to P2-01.

**Statistical qualification:** These formulas do not independently establish finite-sample coverage for adaptively selected partitions or biased DR scores. The identification and cross-fitting defects must be repaired before interpreting coverage claims.

---

## 3.4 Conceptual overfitting and domain-generality assessment

**Overall assessment: Qualified.**

I found no affirmative evidence of explicit scenario identification, sealed-data lookup, study-ID-dependent estimation, or an intentionally hardcoded clinical outcome law in the reviewed candidate changes.

Several design choices nevertheless create material generalization risk.

| Area | Assessment |
|---|---|
| Manual-block protection | The privileged floors at widths up to 32 are asymmetric and unconditionally affect the legacy path. Requires scientific justification and isolation. |
| Cross-modal interactions | The new structured MKL loop is symmetric over active structured-stream pairs. No explicit manual-by-encounter-only interaction requirement was identified. |
| Clinical text | Copy-forward handling operates through chronology, repetition, sentence structure, and relative document position. No new scenario-specific clinical phrase switch was identified. |
| Note metadata | `neural_text.py:1709–1732` includes note type in deterministic sorting. The inspected code does not select a privileged clinical note type by name. |
| Chronological summaries | `phrase_adjustment.py:101–147` uses distinct sorted days and a recent novelty window. Selecting the latest chronological day is defensible, though the 30-day window warrants sensitivity analysis. |
| Numeric unit parsing | General SI grammar is a positive feature. Unit relaxation remains entangled with unrelated anchor availability and embedding anisotropy. |
| Encounter summaries | Coverage-based multiplier caps and observed-rate features are reasonable safeguards. Their fixed budgets remain empirical choices. |
| SPAM kernels | Multiple scales mitigate single-bandwidth specialization. The finest scale and small top-feature limits need robustness checks under independent synthetic curves. |
| Follow-up interaction screens | Symmetric block construction is encouraging. Model-family, timing-grid, and candidate-admission choices require genuinely nested estimation. |
| CATE amplification | The unexplained correction range and application after model selection create the strongest conceptual-overfitting concern outside support estimation. |

The absence of explicit dataset-specific branching cannot establish that fixed thresholds were selected independently of development outcomes.

Before freeze, document a statistical rationale and a perturbation analysis for the most influential thresholds. Evaluate negative controls using independent synthetic designs spanning dimension, signal smoothness, measurement scale, stream availability, and assignment strength.

---

## 3.5 Bare V35_BASE isolation assessment

**HG9-G2-1 disposition: FAIL.**

| Historical-path component | Assessment |
|---|---|
| Constructor defaults | Most new capability flags default to disabled. |
| `featurizer_v2.py` | Copy-forward additions principally follow explicit flags. |
| `neural_numeric.py` | Legacy syntax and historical mention cap have explicit fallback branches. |
| `round3_components.py` | Shared kernel and numerical changes require differential regression coverage. |
| `wide_screen.py` | Correlated screening is opt-in. Shared helper changes still need regression testing. |
| `followup_support.py` | New interaction path is gated, with legacy branch changes requiring separate testing. |
| `unified_v3.py` | Confirmed historical output drift through shared multimodal screening. |
| Prediction diagnostics | Expanded diagnostic structures require an explicit compatibility policy. |

The confirmed end-to-end estimator discrepancy is sufficient to reject historical-path isolation regardless of the status of other individual modules.

---

## 3.6 State machine and digest verification

| Requirement | Result |
|---|---|
| Synthetic S1-A generation | Passed |
| Synthetic S1-B generation | Passed |
| Synthetic S1-C generation | Passed |
| Synthetic S2 generation | Passed |
| Synthetic S3 generation | Passed |
| Context-derived S2/S3 opening | Implemented |
| Translation-invariant opening check | Passed tested shift |
| Bounded S2 exact flatness | Passed |
| Positive-alpha collapse and pre-collapse retention | Implemented in production code |
| Seven-section canonical payload | Passed |
| Four frozen golden vectors | Passed |
| 27-key feasibility metric payload | Passed |
| 46-key identification-bound payload | Passed |
| Six-stream capture payload | Passed |
| OOF selection semantic strictness | Failed |
| RMST diagnostic required-nullable strictness | Incomplete |
| MIL diagnostic payload shape | Supported by golden-vector verification |
| Independent raw Manski reconstruction | Failed |
| Effective fold provenance reconstruction | Failed |
| Released bounded arm validation | Failed |
| Capture-state arithmetic validation | Failed |

The decisive distinction is between deterministic serialization and scientific authentication. The byte encoding is substantially successful. The pre-serialization validation boundary requires additional work.

---

## 3.7 Edge-case verification

| Edge case | Observation |
|---|---|
| Tiny samples | Synthetic studies of size 2, 3, 10, 24, 40, and 80 completed across binary, continuous, and RMST outcomes. |
| One-observation arm | Sparse abstention behavior completed in the tested tiny configurations. |
| Zero-observation arm | Public `FactualStudy` validation explicitly rejects the input. Direct bounds-helper tests for `n=1` and `n=8` returned `[-1,1]`. |
| Constant continuous outcome | End-to-end tested releases were flat with zero SE where appropriate. Standalone calibration fallback violates its constant-prediction specification. |
| Constant binary outcome | Tested configurations completed with abstention or flat release. |
| All-NaN manual columns | Tested configurations completed without uncaught estimator crashes. |
| Empty note histories | Presence and mock-encoder tests completed. |
| Extreme binary skew | A single positive outcome among 80 observations produced a valid flat S2 release. |
| Tied discrete covariates | Dynamic occupied-bin logic passes. Orthogonal extreme ties fail permutation invariance. |
| Rank deficiency | Ordinary regularized paths have appropriate safeguards. Tied eigenspace rank boundaries remain defective. |
| Large positive outcome offset | `+600000` preserved the tested release state and CATE within numerical tolerance. |
| Negative affine transformation | `-2.5Y+7` passed the tested continuous comparison. |
| RMST horizon rescaling | Tested Regime C bounds and masks rescaled consistently. |
| Numerous distinct censoring times | Conditional RMST identification counterexample established. |

### Zero-arm contract qualification

`schema.py:278–287` and `unified_v3.py:169–186` reject single-arm factual studies before estimation.

The bounds helper supports a broader mathematical domain and correctly handles the tested zero-arm overrides.

The specification should explicitly distinguish lower-level mathematical support from the public estimator's admissible input domain.

---

## 3.8 Static linter and invariance-probe contract

**Locations**

- `benchmarks/swarm_bench_v1/anti_cheating.py:2393–2417,2862,3109–3156,3951–4017`
- `protocol_r9.md:170–176`

The actual frozen scanner returned:

| Check | Result |
|---|---:|
| Python files scanned | 31 |
| AST violations | **0** |
| `np.empty(` occurrences in active scoped V3.5/R9 modules | **0** |

The frozen entrypoint requirements, mandatory negative probes, fixed estimator seed, and independently authenticated Probe 6 design remain identifiable in the reviewed contract.

A coverage gap remains. The public query-batch probe checks selected first-row prediction quantities and does not exhaust every structural mask, capture alias, duplicated-query arrangement, reversal, or internal diagnostic.

Preserve the frozen probe implementation. Supplement it with independent synthetic unit tests covering those additional properties.

**Gate 6 disposition:** Static component passes. Overall Gate 6 certification remains outstanding.

---

# 4. Prioritized Iter-3 action checklist

## Priority 1 — Restore scientific validity

- [ ] **P0-01:** Move all follow-up landmark and family selection inside the outer-training boundary.
- [ ] **P0-02:** Construct every learned positivity and support predicate independently within each outer-training sample.
- [ ] **P0-03:** Replace coarsened conditional RMST scoring or provide a mathematically valid identification-error envelope.
- [ ] **P1-06:** Compute genuine training-only global failure, local eligibility, ESS, and horizon records.
- [ ] Add fixed-fold adversarial perturbation tests for treatment, outcome, event, censoring, and validation subset composition.
- [ ] Add the independent-censoring empirical-product counterexample as a permanent regression fixture.

## Priority 2 — Restore benchmark and invariance integrity

- [ ] **P0-04:** Restore exact historical defaults and shared helper behavior under bare V35.
- [ ] Freeze matched M1j synthetic outputs for tabular and high-width multimodal inputs.
- [ ] **P0-05:** Replace arbitrary tie-boundary splitting with complete equivalence-class handling.
- [ ] Test column reversal, random permutation, sign flips, and rotations within repeated eigenspaces.
- [ ] Require exact equality of all checked singleton, repeated, subset, and reversed-query outputs, including capture and structural masks.

## Priority 3 — Complete authentication

- [ ] **P0-06:** Independently reconstruct Manski bounds, confidence intervals, effective folds, and regime predicates from raw context.
- [ ] **P1-09:** Reject missing, contradictory, nonfinite, and inadmissible released diagnostics.
- [ ] Require explicit nullable keys in strict canonical records.
- [ ] Verify every supplied alias against its canonical source.
- [ ] Reject unknown digest versions.
- [ ] Preserve all four golden byte vectors or formally introduce a new schema version.

## Priority 4 — Resolve statistical design discrepancies

- [ ] **P1-01:** Separate assignment-only and outcome-adaptive screening.
- [ ] **P1-02:** Remove or honestly nest and validate the CATE bagging correction.
- [ ] **P1-03:** Correct Beta constraints and constant-outcome fallback.
- [ ] **P1-04:** Reconcile binary and RMST Stage B projection with the scientific specification.
- [ ] **P1-05:** Authenticate the actual I3 decision evidence and complete I3/I4 arbitration.
- [ ] **P1-07:** Support wide-range known-unit measurements under sparse anchor vocabularies.
- [ ] **P1-08:** Correct harmonic nuisance information and qualify screening null-calibration claims.

## Priority 5 — Pre-freeze Audit #2b

The independent pre-freeze audit should require:

| Acceptance requirement | Required evidence |
|---|---|
| Historical isolation | Exact matched synthetic parity against M1j |
| Support fold honesty | Zero changes under fixed-fold held-out perturbations |
| Conditional RMST validity | Exact-time and independent-censoring population fixtures |
| Query independence | Exact `0.0` discrepancies across all tested prediction vectors and masks |
| Treatment symmetry | Canonical physical intermediate comparisons and swapped final outputs |
| Outcome equivariance | Positive and negative affine transforms, large offsets, constant outcomes |
| Column invariance | Orthogonal ties, repeated eigenspaces, threshold-boundary tests |
| State-machine authentication | Exhaustive valid-state and invalid-mutation fixtures |
| Digest compliance | Golden vectors plus exact required-field enforcement |
| Static compliance | Zero AST violations and zero forbidden active allocations |
| Generality | Independent synthetic negative controls and threshold sensitivity analysis |

All new regression fixtures should remain independent of sealed and retired benchmark suites.

---

# 5. Final assessment

The Iter-2 candidate has a credible foundation, particularly in physical-arm symmetry, multimodal representation, fixed-midpoint calibration, deterministic serialization, and explicit abstention machinery.

The remaining defects affect the scientific interpretation of reported bounds, the honesty of fitted support partitions, and the integrity of the baseline comparison. These are central to the Round 9 evaluation.

**Final Audit #2a verdict: HOLD.**

**Outstanding findings: 6 P0, 9 P1, 2 P2.**

M3 freeze is not recommended at commit `49bddd3f`. Priority should go to support isolation, exact-time identification validity, historical baseline restoration, tied-design invariance, and independent prediction authentication before any further performance-oriented tuning.