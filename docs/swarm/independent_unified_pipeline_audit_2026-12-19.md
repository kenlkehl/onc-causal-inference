# Independent audit of the unified causal pipelines

19 December 2026 · `swarm/bounds-and-hillclimb` · reviewed snapshot `446a51036e3ab8dbf5ac6b5db6fb8bc1aaab313b`

## Decision

**Keep these models as research candidates. I would withdraw the recommendation to use them as a clinical default and the claims of calibrated 95% intervals and reliable subgroup discovery.** V22 can recover useful heterogeneity on some studies. Reverting to V2 or V1 would leave major problems in place.

**What changed across versions.** V1 combined two earlier approaches. V2 rebuilt the feature and estimation pipeline and added survival outcomes. V21 relaxes the threshold for predicting differences between patients and caps large continuous residuals. V22 adds the difference between its two fitted arm models as another candidate. V21 and V22 are subclasses that change defaults (`unified_v2.py` 2289–2320). They inherit V2's adjustment and uncertainty calculations. A higher score for personalizing effects cannot fix an incorrect population average.

### Four findings that change the decision

1. **Held-out labels feed back into their own predictions.** On a 400-row binary study, changing only fold 0 outcomes left all fold 0 base arm estimates unchanged. A stacked probability used by the ATE estimator moved by **0.309**, and V22's new treatment-effect candidate moved by **0.371**. A second test preserving event counts reproduced the problem in V1 and V22. This is internal training/validation leakage. I found no evidence that these estimators read query labels or the evaluator's oracle.
2. **Rare events can send uninitialized memory into the ATE fit.** One treated event in 120 patients left 96 cells unwritten. A separate, valid nine-treated input crashed during CATE stacking. With no events in 200 patients the nominal 95% interval was just ±0.00000394. For one simple rare-risk design that result alone bounds coverage at 45.2% (§2.1).
3. **A null can look convincingly positive.** On two saved Tier 2C continuous nulls, V2, V21 and V22 all estimated effects above +2, with intervals entirely above +1.66. On my independent, fully observed three-way confounding stress test, V22 missed zero in **20/20** trials. It covered zero in **19/20** trials in each of two controls. I designed the stress test to isolate a failure mode. Its frequency in typical studies remains unknown.
4. **Reported improvements mix different questions.** V22 improved pooled centered CATE skill on Tier 2C versus V2, from 0.501 to 0.585. Three continuous studies supplied 92.5% of the denominator. Average uncentered CATE R² was 0.060, and spurious variation on nulls more than doubled. The ATE and its interval did not change.

**Repair order** — Make fold outputs complete, rebuild cross-fitting from the outside in, define the adjustment set and target population for each study, then evaluate ATE, heterogeneity, and arm risk separately on new repeated draws. Keep the current results as development history.

## Scope and evidence

I traced the two precursor engines (`486b042`), the original `UnifiedCausalPipeline` (`485bc1d`), V2 (`4f12da3`), V21 and V22 (`238be7d`), both feature pipelines, the frozen text path, the theory and verification scripts, benchmark generators, evaluation harnesses, tests and saved results. I reviewed the earlier internal audit as a set of claims to check. I changed no estimator, benchmark, lock, or recorded result.

I recomputed comparisons from per-study rows, checked the lock and ledger hashes, ran targeted tests and independent CPU experiments, and evaluated several formulas on counterexamples. I did not rerun the full locked model competitions or GPU experiments, verify patient-level pretraining overlap, or inspect the contents of sealed evaluation datasets. The archived scores are evidence about the recorded runs. A digest alone cannot reconstruct a prediction.

Paths below are relative to the worktree. **U1** means [unified.py](../../oci/swarm_pipeline/unified.py), **U2** means [unified_v2.py](../../oci/swarm_pipeline/unified_v2.py), **B** means [benchmarks/swarm_bench_v1](../../benchmarks/swarm_bench_v1), and **external** means [eval_external_oci_cohorts.py](../../scripts/swarm/eval_external_oci_cohorts.py). Line references use the reviewed snapshot. ATE is the population average treatment effect, CATE the conditional mean difference, and OOF means out-of-fold.

## 1. Blocking defects

### 1.1 The outer fold is not isolated in any generation

**Predecessors.** [engine_nonlinear.py](../../oci/swarm_pipeline/engine_nonlinear.py) 1901–1938 fits propensity and outcome weights on the whole OOF matrix and reapplies them to those rows. Lines 2216–2217 reuse other folds' nuisance predictions for the X-learner. Lines 2292–2321 hold out rows to fit weights but choose the penalty on the same assembled scores later used for gating. [engine_semiparam.py](../../oci/swarm_pipeline/engine_semiparam.py) 2018–2100 screens, fits and gates on the same scores. Its nuisance stack at 2175–2216 inherits the cross-fold dependency below. These earlier implementations run separately from V22.

**V1.** U1 2645–2735 screens candidates, estimates slopes, optimizes weights, and scores the selected direction on the same observations. The comment at 4288 calls this leave-one-fold-out. The earlier [red-team audit](red_team_flaw_audit.md) correctly identified that error. The problem also reaches the ATE. U1 3503–3598 fits weights on other OOF rows, then makes full-sample calibration choices. Even the “disjoint” X-learner at 3600–3636 derives weights from those rows. Binary folds use outcomes at 328–349 and 4264. I pinned the split in the diagnostic below to remove that explanation.

**V2 through V22.** A model fitted without fold 0 predicts its base scores correctly. But the weights for fold 0 are learned from folds 1–4, whose base models **trained on fold 0**. Excluding rows of an already-computed prediction matrix cannot remove that path. U2 1327–1351, 2197–2254. Additional paths matter independently.

- If either arm has fewer than 120 observations, U2 2243–2250 replaces even the fold-specific predictions with predictions using full-data weights. The held-out row's outcome directly enters its own weighting problem.
- U2 1354–1381 and 1654–1675 select Platt calibration and residual correction globally. Continuous scaling uses all context outcomes at 2171–2173. Global scaling can cancel under exact equivariance. The binary experiment below needs no scaling.
- U2 2016–2042 uses precomputed residuals, global caps and the targeted influence scores as training labels. The other folds' residuals already depend on the validation fold. The CATE stack again splits rows of that matrix at 1688–1736. A full-sample ATE in the final targeting equation is legitimate. Feeding that ATE back into supposedly independent validation predictions requires separate justification.
- V22 adds `t_plug_stack` at 2108–2109. Its training-fold centering uses contrasts from other OOF fits which have seen the held-out outcomes. Its query side uses full-data arm weights at 2251–2252, while validation generally uses fold weights. This is a new route through an inherited problem.

**What changed when only held-out labels changed**

| Pipeline and perturbation | Changed labels | Max change in held-out μ₀ | Max change in held-out μ₁ | Max change in V22 T candidate |
|---|---:|---:|---:|---:|
| V1, cyclic shift within each arm, fixed folds | 42 | 0.0649 | 0.0535 | — |
| V22, cyclic shift within each arm | 36 | 0.1600 | 0.1622 | 0.2521 |
| V22, flip all fold 0 labels | 81 | 0.1488 | 0.3090 | 0.3706 |
| V22, flip all fold 0 labels, n = 160 | 33 | 0.2186 | 0.1840 | 0.2678 |

The first three rows use n = 400, including 196 treated. In both V22 sizes all base arm columns on the held-out rows were invariant. At n = 160 the maximum changes before the pooling overwrite were 0.1320 and 0.1354. Propensity predictions were invariant in these tabular probes. I measured nuisance inputs **before** the ATE fluctuation. A change in the final ATE alone would be expected. The experiment falsifies strict separation without quantifying how much bias it causes in any archived study.

**Fix.** For each outer training set, create inner predictions, screens, calibration choices, weights and pseudo-labels exclusively within it. Fit the selected rule on that training set and apply it once to the outer fold. Give the heterogeneity gate an independently scored direction, using a separate evaluation split or deeper nesting. A smaller library with fixed weights is a useful control. Test by perturbing every held-out fold while holding assignments fixed. Require identical *pre-targeting* nuisance and candidate predictions. See [Chernozhukov et al. on cross-fitting and orthogonal scores](https://arxiv.org/abs/1608.00060).

### 1.2 Incomplete fold outputs can silently corrupt estimates or crash

**V2, V21, V22.** U2 1972–1974 returns only `m_fwl` for a small or constant-outcome arm. The collector at 2191–2195 creates other candidates on the first fold that supplies them, using `np.empty(n)` for context and zeros for query. The key intersection at 2234 checks for presence somewhere in each arm. It never requires every fold. V1 at least used NaN sentinels and finite-column checks (U1 2952–2974, 3534–3545).

- With one treated event, the fold containing it lacks four treated-arm candidates. In my 120-row case that left 24 × 4 OOF cells unwritten and the corresponding query fold set to zero. I observed values above 10²⁰⁰ in probability columns. Filling only the collector allocations with 0.01 versus 0.99 changed mean predicted treated risk from 0.02323 to 0.02121 on identical data. The unmodified run also returned an apparently usable estimate. This is a risk for sparse endpoints. I have no evidence of which, if any, archived results encountered it.
- CATE registration uses zero-filled predictions but empty training vectors for skipped folds (U2 2026–2032). A conditional expert or a swallowed exception at 2045, 2065–2071 or 2098–2105 can leave partial columns. With 9 treated among 120, the X-learner has 7 versus 8 treated training observations across two folds. U2 1721 raised a 59-versus-0 length error. A one-arm study passed schema validation and ended in an eigensolver failure.
- The shared schema also casts survival flags to `int8` before validating them (B/schema.py 89–102, 122–140). Fractional flags can silently become valid integers. U1 4245–4264 and the original engines treat every nonbinary endpoint as continuous, ignoring censoring if directly given today's RMST schema. The archived V1 comparisons correctly omit survival.

**Fix.** Validate raw inputs before casting, reject unsupported endpoints and absent treatment arms, explicitly handle insufficient support, and require a finite prediction and the right row count for **every** candidate × arm × fold × split before stacking. Use a declared per-fold fallback or remove that candidate consistently. Log exceptions and tests for a singleton event, constant arm, near-empty arm, empty feature block and single failed learner. Never let missingness encode a zero prediction.

## 2. Statistical validity

### 2.1 The confidence procedure cannot detect shared nuisance bias

U2 1624–1651 takes the larger of the influence-score and fold-mean variance estimates and chooses Student-t degrees of freedom from weight dispersion and empirical fourth moments. V21 and V22 only change downstream CATE machinery. I matched all 16 Tier 2C and 22 Tier 3 studies by ID. The maximum absolute differences in ATE, reported SE and interval width from V2 to either V21 or V22 were all zero.

The [theory addendum](iteration2_theory_addendum.md) 97–124 calls this an exact finite-sample procedure. Its variance identity at line 104 drops dependence. For exchangeable fold means with variance V and pairwise covariance C, the expected sample variance divided by K is **(V − C)/K**, while the variance of the mean is **[V + (K − 1)C]/K**. Overlapping training sets allow nonzero C. Taking a maximum can widen a particular interval, but supplies no coverage theorem. A common offset can leave both variances tiny. The degrees of freedom are also heuristic. An empirical fourth-moment ratio remains random under Gaussian sampling.

U2 1648 reports `ate_se` as the raw SE multiplied by the t critical value divided by 1.95996. This reproduces the interval through a normal multiplier but mixes SE and critical value in calibration comparisons. B/metrics.py 488–518 compares these values with the spread of normalized errors across different studies. This conflates sampling variability, between-study bias and scale. The per-study “EIF ratio” uses absolute error divided by oracle SE, whereas the aggregate “efficiency ratio” reverses the direction (lines 370–371, 493). Some report z values are error divided by an oracle benchmark, different from the routine z based on reported SE. For example, Tier 2B collider heterogeneity has magnitudes 2.08 and 1.95 respectively.

The residual update (U2 1654–1675, 2254–2258) occurs **after** ATE estimation. It can only smooth functions of the estimated propensity and outcome, and cannot recover a confounder absent from both. Under a zero effect with conditional outcome mean m, the conditional mean of the untargeted augmented inverse-probability score at fixed fitted functions is

`(ê − e) × [(μ̂₁ − m)/ê + (μ̂₀ − m)/(1 − ê)]`.

Aligned errors therefore need not cancel. An intercept update cannot generally remove covariate-dependent product bias. A closed heterogeneity gate can coexist with a badly biased ATE.

#### A finite-sample counterexample with no observed events

I ran the entire V22 pipeline on `binary(200)` from the appendix with `A_ctx=np.tile([0,1],100).astype("int8")`, `Y_ctx=np.zeros(200)`, seed 0 and neural text off. Both arms have the same constant fallback, so the unwritten-cell bug in §1.2 is absent. V22 returned **ATE 0, SE 0.00000201, 95% interval [−0.00000394, +0.00000394]**. The residual variance nearly vanishes when both arms lack events (U2 1972–1974, 1591–1649).

Hold these covariates and assignments fixed. Suppose independent outcomes have constant risks .001 under control and .005 under treatment. The true risk difference is .004. The all-zero outcome vector has probability `.999^100 × .995^100 = .5481`. On every such draw the interval misses. Even granting a hit on every other draw, **conditional coverage cannot exceed 45.2%**. This bound requires neither confounding nor simulation error. Use a boundary-aware interval for simple randomized risks and abstain when sparse data cannot support the adjusted analysis.

There is also no check that the targeting equation was solved. In a deliberate helper stress test, keep the same outcomes and assignments, set propensity to .5 and initial control and treated risks to .5 and .99, and use five folds `i % 5`. U2 1591–1618 stops the logit update at −8. The resulting ATE is .03181 while the mean augmented score is zero. This last example injects bad starting risks directly into `_honest_ate_and_ci`. The full pipeline example above uses its actual fitted risks. Report boundary hits and score residuals, especially for RMST pseudo-outcomes outside [0, 1].

#### Independent negative controls

I generated 20 matched draws per design, n = 500, 12 independent normal features, 200 independent query rows, and identical potential outcomes `Y(0) = Y(1) = S + ε` with independent standard normal noise. The randomized and interaction designs use the same S, the product of the signs of the first three observed features. The simple design uses the sign of the first feature. Treatment probability is 0.5 in the randomized design and `0.5 + 0.25 S` otherwise. These are deliberately diagnostic draws. The sign interaction has no marginal or pairwise mean signal. All treatment cells were observed. Stratification by the known S is an oracle diagnostic control.

| Design | Mean crude difference | Mean stratified difference | Mean V22 ATE | Mean reported SE | Zero in interval | Gate open | Mean reported overlap ESS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Randomized | −0.0067 | −0.0081 | −0.0045 | 0.1409 | 19/20 | 2/20 | 495.8 |
| One main effect | +0.9814 | −0.0328 | +0.0248 | 0.1250 | 19/20 | 6/20 | 391.0 |
| Three-way interaction | +0.9791 | −0.0232 | +0.9837 | 0.1268 | 0/20 | 5/20 | 496.2 |

Gate open means `gamma_star > 0`. There is no nominal significance level. In the third design all estimates lay between +0.857 and +1.182. True overlap ESS under the code's definition is 375. The apparent 496 reflects failure to learn the propensity. Average query propensity RMSE was 0.252, close to predicting 0.5 for everyone. Marginal screening, pair scanning and shallow learners (U2 899–946, 1949–2005) offer no automatic protection. These data demonstrate a failure even with observed confounders and good support. They do not isolate the contribution of fold leakage or predict the frequency of this mechanism in practice.

**Fix.** Separate raw SE, critical value, interval and sensitivity assumptions. Report arm-specific support, effective sample sizes, propensity calibration, weighted balance on nonlinear features, tail weights and clipping rates. Use known assignment in randomized studies. Evaluate repeated-sample coverage within fixed laws, including known-propensity, known-outcome and misspecified-both controls. Predefine when identification or overlap is too weak to issue an estimate.

### 2.2 The production survival estimator differs from the tested one

For restricted mean survival time (RMST), U2 1411–1446 uses the appropriate left/right censoring denominators for its **discrete event-first convention**. The [test](../../tests/test_unified_v2.py) 244–271 verifies midpoint outcomes with `use_continuous_l=False` and a near-zero censoring floor. Production uses continuous observed times, midpoint conditional means, a 0.05 floor, and a further clip to [−3, 4] at 1452, 1570 and 2218. Neither the discrete telescoping identity nor a test of the unclipped helper validates all of those changes.

- **Correct hazards, biased after clipping.** Normalize the horizon to 1 and take 20 equal bins. Independently censor at 0.025 with probability 0.9, otherwise follow through 1. The event occurs at 0.075 with probability 0.2, otherwise after 1. For observed censor, event and horizon rows, the helper returns 0.815, −6.585, 2.665 with probabilities 0.90, 0.02, 0.08. The weighted mean is exactly 0.815. The pipeline clip makes it **0.8867**. The censoring floor did not bind. Differential censoring alone can therefore create an arm contrast.
- **Continuous time versus grid.** With event probability 0.5 at 0.051 and the remainder after 1, independent censoring at 0.025 with probability 0.5, correct event-bin hazards and fitted censor hazard zero, the production helper averages 0.5315 versus true RMST 0.5255. The conditional midpoint is 0.5375. A correct bin hazard does not identify the within-bin mean. Continuous event/censor ordering within a bin also differs from the discrete convention.
- **Inner survival tuning is optimistic.** U2 1462–1474, 1482–1528 and 1554–1558 fit supervised time/event scores, feature screening and the pooled hazard on all arm training patients before inner validation. The pooled hazard candidate is evaluated on its own counts. Outer base hazard fits do exclude the outer fold. The issue here is inner selection, followed by the broader downstream reuse in §1.1.

Define one time scale, tie convention and estimand. Test the exact production path with independent, differential and covariate-dependent censoring, both kinds of one-model misspecification, and tail support failures. Report floor/clip frequencies and sensitivity. Estimate supervised scores and all candidate hazards inside inner splits. Compare with a [cross-fitted treatment-specific survival estimator](https://pmc.ncbi.nlm.nih.gov/articles/PMC11339859/) integrated to the same horizon.

### 2.3 The heterogeneity gate and the deployed predictor differ

**V2.** U2 1684–1784 calls the rule multiplicity-protected. It uses a transformed positive score, a partially diagonalized Gram matrix, box-constrained weights and fold-specific rescaling. The fitted weights do not sum to one. The diagnostic `cate_weights` normalizes average raw weights, omitting the fold standardizations and subsequent steps. It is not a decomposition of individual predictions. A near-constant direction in the other folds can explode after division by its training SD. In the n = 400 flip test the maximum change in the internal `delta_lofo` direction was 467 before shrinkage. This is not a 467-unit change in the final bounded CATE.

**V21.** U2 1748–1773 lowers the log penalty coefficient from 2 to 0.5 and winsorizes continuous residuals at three MAD-based scales. For ten active candidates at the multiplicity floor and large effective sample size the one-sided score threshold drops from about 1.96 to 1.31. These are tuning choices, with no established null distribution for the selected score. The clipped numerator also determines effect amplitude. The skewness result in [the addendum](iteration2_theory_addendum.md) 145–147 assumes identical conditional error laws across arms. Equal means do not imply equal clipped means. For example, residuals −1 and +9 with probabilities 0.9 and 0.1 have mean zero and clipped mean −0.6 at cutoff 3. Symmetric control errors have clipped mean zero. If skew varies with X, the gate can see a spurious interaction.

**V22.** Adding the T candidate also changes the multiplicity floor, normalization and fitted ensemble. An improvement from V21 to V22 cannot be assigned to an independent new source of information. The new candidate had reported weights 0.335 and 0.570 on the two continuous Tier 2C nulls. The gate and arm guard both accepted variation there.

**All V2 variants.** U2 2128–2153 fits the midpoint using the pre-guard contrast. Lines 1787–1830 then search over attenuations on those same outcomes and compare with zero while holding that midpoint fixed. For binary outcomes the guard uses additive clipping, while deployment recalibrates on the logit scale. Query contrasts get a further bagging multiplier (2267–2271) that the guard did not evaluate. A score improvement on factual arms cannot validate the counterfactuals, particularly where overlap is weak. Even at population level, a midpoint fit to an incorrect contrast τ̃ targets `b(X) + (e(X) − ½)(τ(X) − τ̃(X))`, so changing τ̃ changes the correct regression target.

**Fix.** Score the complete rule, including attenuation and recalibration, on untouched patients. Compare against a separately fitted constant-effect path. Report predictive improvement, calibration and subgroup error separately. Reserve inferential labels for a prespecified, independently validated test. The [R-learner formulation](https://arxiv.org/abs/1712.04912) motivates residualization but does not establish the error rate of this selection rule.

### 2.4 Coherence holds pointwise, but the marginal guarantee fails

U1 2483–2490 and U2 1844–1897 clip contrasts and shift a midpoint. Shifting the midpoint cannot undo a change in the mean contrast. With the same five context and query rows, midpoint 0.5, arm targets 0.4 and 0.6, and raw contrasts `[1.4, −0.1, −0.1, −0.1, −0.1]`, the input mean is 0.2. I called U2's reconstruction directly. Both binary and normalized RMST returned means **0.442 and 0.558**, hence mean CATE **0.116**. The identity μ₁ − μ₀ = CATE holds exactly. This contradicts the simultaneous claim in [theoretical_bounds.md](theoretical_bounds.md) 307–316 and [the addendum](iteration2_theory_addendum.md) 189 even without population shift.

If both marginal targets are required, jointly project onto arm bounds and both moment constraints on the designated standardization population. For new query patients, an empirical mean difference from a context ATE can be perfectly legitimate. B/metrics.py 247–252 and 339–341 compare one interval with both a reference ATE and a realized query ATE. Define separate targets and uncertainty for each.

### 2.5 The block-ridge guarantee has a concrete exception

U2 565–591 disables the Frisch–Waugh–Lovell (FWL) projection when manual width exceeds 45% of training n, yet still passes the sum of leverages to 452–503. With correlated blocks the sequential smoother is `H₀ + H₁(I − H₀)`. Adding the diagonals omits the cross term, and the standard joint-fit deletion identity need not apply. At n = 60, 28 manual and 3 correlated extra features, the code reported LOO MSE **4.51571**. Refitting the same two stages at the selected fixed penalties after deleting each row gave **4.57251**. Full fits agreed to 1.5 × 10⁻¹⁴. The result disproves exactness in this case. I have no evidence that the small discrepancy drove the benchmarks.

The [original theory](theoretical_bounds.md) 342–355 also extrapolates a finite example to “do no harm.” Orthogonalization does not guarantee that validation always discards noise. Screening and penalty selection themselves are learned. Use an actual joint penalized fit or explicit refits for the nonorthogonal case. Test both sides of the width cutoff and compare against a manual-only alternative on fresh draws.

## 3. What the saved comparisons establish

I used [Tier 2](results_tier2_locked.json), [Tier 2B](results_tier2b_locked.json), [Tier 2C](results_tier2c_locked.json), and the [original](results_tier3_external_oci.json), [V2](results_tier3_external_oci_v2.json) and [V21/V22](results_tier3_external_oci_v21_v22.json) external files. Each row below uses the complete indicated suite. “Hits” counts reference ATEs inside nominal 95% intervals. PEHE is root mean squared CATE error. PEHE and false CATE SD are root-mean-square aggregates after division by each study's outcome scale. Pooled skill centers predictions and truth and excludes nulls. Macro skill averages per-study centered skills equally. Mean R² uses uncentered errors on non-nulls. Flat means predicted SD below 10⁻⁶ of outcome scale on a heterogeneous study.

| Suite | Model | Hits | PEHE ↓ | Pooled skill ↑ | Macro skill ↑ | Mean R² ↑ | Null SD ↓ | Flat |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | V1 | 18/22 | .245 | .647 | .361 | .247 | .000 | 3/19 |
| 2B | V2 | 20/23 | .284 | .063 | .109 | −.142 | .000 | 9/17 |
| 2C | V2 | 11/16 | .331 | .501 | .270 | .010 | .058 | 3/10 |
| 2C | V21 | 11/16 | .330 | .570 | .314 | .053 | .122 | 2/10 |
| 2C | V22 | 11/16 | .329 | .585 | .320 | .060 | .119 | 2/10 |
| 3, all | V2 | 18/22 | .162 | .291 | .110 | −.182 | .000 | 11/19 |
| 3, all | V21 | 18/22 | .159 | .322 | .137 | −.154 | .030 | 6/19 |
| 3, all | V22 | 18/22 | .157 | .349 | .151 | −.141 | .024 | 6/19 |

**What V1 improved.** The precursor semiparametric engine had 19/22 hits on Tier 2 with .608 pooled skill and .258 PEHE. The nonlinear engine had 18/22, .277 and .334. V1 improved PEHE and pooled skill over both. On the original 16 Tier 3 rows V1 improved PEHE only modestly (.173 versus .177 and .179), with higher null SD (.106 versus .095 and .070). These are the recorded head-to-head comparisons available for the original design decision.

**Matched comparisons.** V1 has no survival implementation. On the same 19 nonsurvival Tier 2B studies, V1 → V2 moved coverage from 15 to 16 hits, pooled skill .149 → .048, PEHE .292 → .309 and null SD .018 → .000. On the same 16 nonsurvival Tier 3 studies, V1/V2/V21/V22 had 11/12/12/12 hits, skill .414/.302/.327/.355 and PEHE .173/.184/.181/.178. V1's null SD there was .106 versus .027 for V22. On the matched 12 nonsurvival Tier 2C studies V1 and V22 both hit 7, while V22 reduced PEHE from .419 to .377. The gain depends on the loss and the suite.

**What V22 adds.** At tolerance 10⁻¹⁰, V22 improved PEHE over V21 on 6 Tier 2C studies, worsened 4 and tied 6. On Tier 3 the counts were 10, 5 and 7. Relative to predicting its *own estimated ATE* for everyone, V22 improved/tied/worsened squared error on 8/6/2 and 9/7/6 studies respectively. I used `Var(true CATE) + (estimated ATE − true query ATE)²` for the flat comparator. Negative R², seen in 11 of 19 heterogeneous Tier 3 rows, instead compares against the *oracle* query mean. V22 has real predictive wins on these draws, with no uniform dominance.

### Where the averages hide failures

| Saved study | True population ATE | V22 ATE | Nominal 95% interval | Predicted CATE SD, raw units |
|---|---:|---:|---:|---:|
| `t2c_null_cont_skew_exp` | 0 | +2.144 | [1.668, 2.619] | 0.429 |
| `t2c_null_cont_t3_outliers` | 0 | +2.228 | [1.673, 2.783] | 0.692 |
| `t2c_null_notes_only_bin` | 0 | +0.071 | [0.010, 0.131] | 0.000 |
| `oci_cont_null` | 0 | −2.468 | [−4.904, −0.031] | 0.384 |
| `oci_rmst_null_cov_730` | 0 | −63.50 days | [−241.87, 114.87] | 13.48 days |

The two continuous Tier 2C null errors are 8.83 and 7.87 reported SEs. B/tier2c_locked.py 560–611 gives the learner the underlying covariates with no missingness and puts a shared nonlinear component into treatment and prognosis. This adverse design isolates a genuine vulnerability. The binary notes null shows why zero heterogeneity is not proof of valid adjustment. On `t2c_het_multimodal_zxh_bin`, V22 instead returns a constant +0.042 against a population truth of −0.030.

B/metrics.py 254–290, 523–565 pools centered sums of squares on non-nulls. Studies contribute in proportion to query size times normalized true CATE variance. On 2C, continuous, binary and RMST contribute 92.48%, 4.17% and 3.35%. Dropping the two largest contributors as a sensitivity check takes V22 skill from .585 to .358. On Tier 3, removing the two largest contributors reduces the V22–V21 gap from .027 to .008. Neither calculation is a replacement leaderboard. Report uncentered error, macro and pooled skill, null behavior, and study-level paired uncertainty together. Resampling a handful of distinct study types does not establish within-mechanism coverage.

### The written release criteria and the actual checks differ

[Benchmark protocol](benchmark_audit_and_protocol.md) 229–237 sets a 90–98% coverage band, RMSE/oracle SE ≤ 1.35 and SE calibration 0.80–1.25. Using the recorded overall summaries as a diagnostic gives the following results. The protocol names specific regimes for some gates, so this is not a reconstruction of every Tier 1 gate.

| Frozen comparison | Hits | RMSE / oracle SE | SE calibration | Binary mean arm ECE | Binary mean absolute arm bias |
|---|---:|---:|---:|---:|---:|
| V1 on 2 | 81.8% | 1.89 | .456 | .029 | .019 |
| V2 on 2B | 87.0% | 1.79 | .474 | .052 | .029 |
| V22 on 2C | 68.8% | 4.61 | .220 | .048 | .033 |
| V22 on visible 3 | 81.8% | 1.60 | .676 | .053 | .027 |

The same protocol gives binary expected calibration error (ECE) and absolute bias targets of .025 and .015. These summaries do not support the “safer clinical default” language in [the V2 report](iteration2_final_report.md) 145–163. One draw per study is too little to estimate nominal coverage precisely. Passing invariance tests is a different result. For example, B/anti_cheating.py 466–496 permits a reversal gap of 0.12 and null SD of 0.14 in its binary probe. The protocol specifies a 0.015 reversal target. [The V21/V22 tests](../../tests/test_unified_v21.py) 576–595 call a high-dimensional noise check “Gate 5” without measuring the protocol's 75% retention requirement.

[The V2 tests](../../tests/test_unified_v2.py) 137–162 draw noise columns independently of the outcomes. They bypass the prediction-generation path that leaks labels. Lines 194–211 check algebraic width and a variance floor. [The theory verification](../../scripts/swarm/theory_scripts/verify_iteration2_addendum.py) 184–206 checks that a wider t interval covers at least as often as a narrower normal interval. Neither measures end-to-end 95% coverage. In the V21 tests 123–133 and 433–436 a “null” sets the **log-odds** contrast to 0.15. Its risk difference varies with baseline risk. Penalizing all resulting variation rewards suppression of genuine risk-difference heterogeneity. Include separate zero-effect, constant risk-difference and constant odds-ratio controls.

## 4. Identification, leakage boundaries and conceptual overfitting

### 4.1 Some “visible record” benchmarks use a different information set

- **Tier 2B MNAR.** B/tier2b_locked.py 751–840, 882–926 and 958–1005 conditions the missing-data calculation on the exact continuous values of nonmissing latent features. It then bins some of those same values into four or five categories before giving them to the model. Treatment uses a propensity averaged over missing values but still conditional on the finer observed values. Two identical exposed categories can therefore have different assignment and outcome laws. The “exact visible” oracle also uses 36 importance draws. Integrate over the category intervals and missing dimensions jointly, or expose the continuous values. Report Monte Carlo error.
- **Tier 2C MAR.** B/tier2c_locked.py 455–471, 474–535, 767–812 and 1054–1113 draws treatment and outcome from full features, hides some confounders and scores against projected arm means. MAR describes missingness. It does not imply treatment exchangeability conditional on the incomplete chart. Even a perfect regression of the observed outcome on arm and chart can target the wrong contrast. The EIF benchmark uses the fuller information set. The “closed-form” nonlinear projection is a 48-draw approximation.
- **Size of this mismatch.** Reusing the generator's conditional sampler with 512 antithetic draws per query row, I compared `E[e μ₁ | W]/E[e | W] − E[(1−e) μ₀ | W]/E[1−e | W]` with `E[μ₁−μ₀ | W]`, where W is the visible input to the projection. On the MAR binary study the mean gap was +0.0200 and RMS gap 0.0287, with a maximum absolute gap of 0.1123. On the multimodal study they were +0.0089, 0.0160 and 0.0423. These diagnostics measure the gap between two population quantities. They do not decompose V22's error. A missing-data identification strategy could exploit additional structure. Simple imputation plus a missingness flag does not supply it.

Decide whether a study asks about full-state effects, effects conditional on recorded history, or arm associations. In an identifiable visible-chart benchmark, assign treatment using only the exposed record, as attempted in the original MAR design (B/tier2_locked.py 430–455). Put partially identified stress tests in a separate stratum. Match the information available to the estimator, comparator and efficiency calculation.

### 4.2 Feature engineering cannot decide which variables are safe to adjust for

The original development and locked longitudinal studies call the same simulator (B/tier1_dev.py 438–444, B/tier2_locked.py 499–513, B/dgp_core.py 627–695 and 779–899). They expose structured labs, vitals and patient-reported scores even with the `longitudinal_text_only` label. In the original burst case the burst enters the treatment function itself (B/tier2_locked.py 521–541, 583–592). It does not isolate collider bias as later versions attempt. Tier 2B improves this design, but its collider studies still include structured lab values (B/tier2b_locked.py 683–708).

V2 separates a cadence block. U2 1384–1403 and 1953–1965 attenuate that block only for propensity fitting. Outcome, CATE, and midpoint fits still consume the blocks. Note content, repeated text and recency-weighted representations also carry utilization information ([featurizer_v2.py](../../oci/swarm_pipeline/featurizer_v2.py) 4406–4520, 4615–4636). In a graph `A ← U → visits ← V → Y`, visits can predict the outcome and still induce bias when conditioned on. Even an excellent factual score cannot tell whether a variable belongs in the adjustment set. See [VanderWeele on confounder selection](https://pmc.ncbi.nlm.nih.gov/articles/PMC6447501/).

Require a study-specific time zero, exposure definition, outcome horizon, allowed pre-treatment covariates and sensitivity analysis. If day zero mixes pre- and post-treatment entries, dates alone do not rule out leakage. External 497–524 defaults some missing days to zero and 579–594 assigns 14-day spacing to undated text. These assumptions warrant validation. I found no direct evidence of a future-label leak. Quarantine uncertain timing and ablate utilization across **all** features and stages. If patients repeat, split and estimate uncertainty by patient or site. The current row contract has no grouping field.

### 4.3 New wording and seeds do not guarantee a new problem

1. The Tier 2B and 2C narrative generators both use six thresholded concepts, a severity/drift process, early/recent states and deltas. Tier 2C explicitly gives all concepts without hedging at the first early and final recent scheduled visits (B/tier2c_locked.py 317–402). New phrase banks are useful lexical stress tests. They leave much of the latent representation and temporal grammar familiar.
2. Thresholds are sampled **once per cohort call**, separately for reference, context and query (B/dgp_core.py 657–663, B/tier2b_locked.py 376–391 and 478–486, B/tier2c_locked.py 332–345 and 865–872). For the 2B continuous paraphrase study I reproduced recent CNS prevalence of 38.0%, 50.4% and 59.1%, respectively. The model averages over context but is scored against a separate reference. Heterogeneous effects can turn an intended sampling experiment into an unacknowledged transport problem. Draw thresholds once per law, or declare the shift and provide target covariates and a transport estimator.
3. V2's report 150–161 explicitly uses observed failure patterns to propose the smaller log penalty and MAD clipping. The chronology supports freezing before the recorded 2C evaluation. The new tests also assert gains on particular seeds and the same 2% ±15-spike family ([tests](../../tests/test_unified_v21.py) 68–105, 369–452). Those are useful regression fixtures. They cannot show calibration on new mechanisms. All 22 Tier 3 cohort entries in the V2 and V21/V22 files match, and 16 input digests also appear in the original. Count Tier 3 as repeatedly visible synthetic validation. Independent clinical replication remains an open question.
4. Absence of causal pretraining does not eliminate selection on synthetic patterns. The claims about complete out-of-distribution protection and superiority to foundation models in [the original synthesis](final_hillclimb_and_bounds_report.md) 205–211 and [the V2 synthesis](iteration2_final_report.md) 163 go beyond these comparisons. The submitted Tier 2C lineup has ridge and four closely related pipelines. It does not resolve that architecture comparison.

### 4.4 The neural comparison is mixed

On `oci_val_long_aml02_null` the original V1 binary excess Brier was about .0731. V2 lexical already reached .0632, and V2 with the encoder reached .0542. The matched change attributable to enabling this path is the latter step. The neural ATE was still +.0639 with a true zero and a lower interval end of −.0023. Enabling text embeddings improved arm RMSE on 1 and worsened it on 5 changed Tier 2B rows, versus 7 and 6 on Tier 3. One extra interval hit on each suite is weak evidence of a general increment. The original report's diagnosis of an unconstrained negative calibration slope at line 194 also conflicts with U1 2525. A negative *evaluated* arm slope can occur despite a positive fitted midpoint slope.

U2 1924–1947 can silently disable the encoder based on path, CPU availability, number of unique notes or a caught exception. [neural_text.py](../../oci/swarm_pipeline/neural_text.py) 45–51 points outside the worktree. The local training config identifies a synthetic training split. I found no evidence of query-label pretraining and could not verify patient-level disjointness. Pin model and tokenizer hashes, log fallbacks and actual device in every artifact, and report paired lexical, structured-only and embedding ablations.

## 5. Scoring, theoretical limits and reproducibility

### 5.1 The 20,000-patient “oracle ceiling” uses the wrong contrast

The [stress results](results_n20k_stress_test.json) contain ridge and **V2 only**. [bench_n20k_scenario.py](../../scripts/swarm/bench_n20k_scenario.py) 90–115, 134–150 generates treatment effects on the logit scale. B/oracles.py 61–94 assumes a contrast linear on the **outcome** scale. Risk difference `expit(η₀ + 0.34 + 0.48 f) − expit(η₀)` varies with baseline risk even for identical f. The modifier-only basis omits that dependence. The full-linear basis misses it too. Also, the two-arm variance expression in that function corresponds to estimating an unknown baseline. If μ₀ were known as the docstring says, information for a linear contrast would instead use treated-arm weight `e/σ₁²`.

I regenerated each fixed 100,000-row reference, then least-squares projected true risk difference on the supplied oracle columns. Even the best coefficients in those columns have the following residual errors before any training-sample noise.

| Scenario | Reported oracle PEHE | Projection RMSE | Saved V2 PEHE |
|---|---:|---:|---:|
| Clean, 6 features | .00921 | .02744 | .02867 |
| Cluttered, 50 features | .00920 | .02743 | .03425 |
| Nonlinear, 20 features | .01124 | .02803 | .03847 |

The two right columns use reference and query samples respectively. The projection error is specific to this basis. A correctly specified nonlinear model could do better. Use the joint logistic likelihood, account for nuisance coefficients and propagate its covariance through the risk-difference Jacobian, as the [protocol](benchmark_audit_and_protocol.md) 190–193 anticipates. Do not translate the present number into a universal R² or correlation ceiling.

### 5.2 Other scoring and provenance issues

- **Calibration cancellation.** B/metrics.py 52–57 returns absolute average bias when quantile edges have at most two distinct values. For seven predictions of .1 with true risk .75 and thirteen of .9 with true risk .55, the helper returned 2.8 × 10⁻¹⁷. Two distinct risk groups have weighted absolute calibration error **.455**. Group distinct values directly when feasible. Pooled arm ECE at 333–337 can separately hide opposing arm errors. Keep per-arm metrics.
- **External efficiency references.** External 854, 913, 973–981 and 1049–1065 truncates true propensities to [.01, .99], uses estimated arm-wide noise levels in continuous studies, and takes a maximum of two approximations in survival. Lines 1135–1205 pool censoring by arm even for covariate-dependent censoring. Lines 1164–1185 floor G but retain unadjusted hazard increments, which breaks the telescoping identity when the floor binds. Treat these as comparisons with estimated reference scales. They are not exact attainable bounds. Direct error against the recorded truth remains informative.
- **Isolation.** B/runner.py 282–312 constructs truth alongside the study, holds predictions in memory, and rechecks hashes before scoring. This is useful integrity checking. The [protocol](benchmark_audit_and_protocol.md) 246–249 calls for freezing predictions on disk before loading oracle arrays. Study IDs themselves include null, heterogeneity and mechanism hints. I found no branch exploiting them in the reviewed estimators. B/schema.py 166–186 omits labs, vitals, patient-reported series and manual feature names from the input digest and rounds note days. I changed a query lab without changing the digest. Hash a canonical serialization of all inputs and persist row predictions, settings and diagnostics.
- **Audit trail.** All three current locked-source hashes agree with their manifests and result metadata. I recombined the per-study prediction digests in order and matched all six suite files and all Tier 2 ledgers. This verifies consistency among the recorded hashes. The underlying arrays remain unverified. B/runner.py 171–190 checks one generator file and IDs, excluding shared dependencies. Tier 2C says `code_dirty=false` but all five [ledger entries](tier2c_eval_ledger.jsonl) say `git_dirty=true`. Earlier ledgers turn dirty after the first entry, plausibly because logging itself writes files (runner 341–364). This discrepancy does not establish tampering. Capture the pre-run tree, code-only diff, dependencies and invoking command separately from generated output. The saved Tier 2 per-method static and invariance fields are null. A separate scan of all eight swarm modules passed during this audit.
- **Packaging and static checks.** U1 54, U2 50 and both precursor engines import `benchmarks.swarm_bench_v1.schema`. The scanner permits this contract import (B/anti_cheating.py 29–39) despite the broader wording of the protocol. This import supplies data types and is no evidence of oracle access. The package discovery list in [pyproject.toml](../../pyproject.toml) 84–85 excludes `benchmarks`, so the wheel alone would lack a required module. Move the shared types into `oci` and test imports from an installed wheel outside the checkout.
- **Preserve good boundaries.** [V1 feature fitting](../../oci/swarm_pipeline/featurizer.py) 2665–2742 and [V2 feature fitting](../../oci/swarm_pipeline/featurizer_v2.py) 3745–3767, 4366–4396 and 5000–5081 separate train fitting from query transformation. V2's context symbol cache does not itself imply label leakage. Document frequencies and eligibility are computed on the training slice. External 1248–1283 separates prediction from oracle scoring. Retain these protections and test them independently of the internal outcome-perturbation checks.

## 6. Recommended acceptance plan

| Priority | Work | Evidence required before promotion |
|---|---|---|
| 1 | Fix incomplete folds, unsupported inputs and silent fallbacks. Introduce an independently cross-fitted baseline with a small library. | Every eligible cell written exactly once, deterministic sparse-event results, no validation-label response in pre-targeting predictions, explicit reasons for abstention. |
| 2 | Specify each study's target population, adjustment set, timing, missingness and censoring assumptions. Correct the oracles, variance references, ECE and tests. | Analytical examples and simulation agree for the actual production path. Separate identified, missing-confounder, transport and collider stress tests. |
| 3 | Reassess ATE inference independently of personalization. | Repeated draws per fixed mechanism with bias, RMSE, raw SE, coverage, interval length, support and Monte Carlo uncertainty. At 500 independent draws, nominal 95% coverage has roughly a 1 percentage point Monte Carlo SE. Include randomized and known-nuisance controls. |
| 4 | Evaluate CATE and arm predictions under a locked procedure. | Paired comparisons with flat ATE, simple regularized outcome, cross-fitted DR/R and survival baselines. Report macro and pooled results, arm errors, null amplitudes, clinically relevant thresholds, and independent subgroup validation. Ablate embeddings, cadence, the T candidate, winsorization and bagging separately. |
| 5 | Have an independent evaluator create a genuinely new suite after selection. | Concealed IDs and laws, fixed populations, fresh document processes, nonlinear shared confounding, arm-specific skew, varying overlap and nonproportional hazards. Freeze complete software and predictions. Publish all failures and count used suites as development data. |

The most useful next experiment is a **small, fully nested baseline against the frozen versions on identical draws**. This distinguishes gains from model complexity from gains due to evaluation reuse, and tests whether modeling the shared confounding actually reduces the observed ATE failures.

## Appendix. Reproducing the main checks

I used Python 3.13.7, NumPy 2.3.5, SciPy 1.15.3, scikit-learn 1.6.1, EconML 0.16.0 and LightGBM 4.7.0 from the available `~/thisenv` environment with the worktree first on `PYTHONPATH`. BLAS, MKL and OpenMP were limited to one thread per process. The following probes require no held-out data. Run from the worktree with its dependencies available.

### Held-out outcomes and incomplete cells

```python
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from scipy.special import expit
from benchmarks.swarm_bench_v1.schema import FactualStudy
import oci.swarm_pipeline.unified_v2 as u

def binary(n):
    r = np.random.default_rng(71)
    x = r.normal(size=(n, 5))
    a = (r.random(n) < expit(.6*x[:, 0])).astype("int8")
    y = (r.random(n) < expit(.6*x[:, 0] - .5*x[:, 1] + .4*a*x[:, 2])).astype(float)
    return FactualStudy("audit", "binary", "tabular_only", a, y, 16,
                        x, r.normal(size=(16, 5)))

def inspect(s):
    model = u.UnifiedCausalPipelineV22(use_neural_text=False)
    with patch.object(u, "_nested_stack", wraps=u._nested_stack) as stack, \
         patch.object(u, "_honest_ate_and_ci", wraps=u._honest_ate_and_ci) as ate, \
         patch.object(u, "_lofo_stack_and_gate_cate",
                      wraps=u._lofo_stack_and_gate_cate) as gate:
        model.fit_predict(s, seed=0)
    bases = [c.args[0] for c in stack.call_args_list if "fit_mask" in c.kwargs]
    return [*bases, *ate.call_args.args[3:5], gate.call_args.args[0]["t_plug_stack"]]

for n in (400, 160):
    s = binary(n)
    held = u._swap_symmetric_folds(s.A_ctx, 5, 17) == 0
    y = s.Y_ctx.copy()
    y[held] = 1 - y[held]
    before, after = inspect(s), inspect(replace(s, Y_ctx=y))
    print(n, [float(np.max(abs(x[held] - z[held]))) for x, z in zip(before, after)])
```

For the count-preserving check replace the flip with a one-place cyclic shift within each arm of fold 0, in row order. For V1 compute its original fold vector with `Y_bin=s.Y_ctx`, pin that vector only for the outer split in both calls, and capture `mu0_oof` and `mu1_oof` from `_fit_nuisances`. For the shape failure start from `binary(120)` and use treatment `i < 9` and outcome `i % 2` for zero-based row i. To detect unwritten cells reproducibly in CPython, fill only U2's `_store` allocations with two different markers. The same 96 treated-arm entries retain each value.

```python
# Uses binary() and inspect() from the previous example.
import sys
s = binary(120)
y = s.Y_ctx.copy()
y[s.A_ctx == 1] = 0
y[np.argmax(s.A_ctx)] = 1
s = replace(s, Y_ctx=y)
allocate = np.empty
def marked(shape, *args, **kwargs):
    z = allocate(shape, *args, **kwargs)
    caller = sys._getframe(1)
    if caller.f_code.co_name == "_store" and caller.f_globals is vars(u):
        z.fill(marker)
    return z

for marker in (.01, .99):
    with patch.object(np, "empty", marked):
        treated = inspect(s)[1]
    print(marker, np.sum(treated == marker))  # 96 each
```

### Independent null simulation

```python
# Uses the imports above. The same random stream is reset for each matched design.
for design in ("randomized", "main", "interaction"):
    results = []
    for i in range(20):
        r = np.random.default_rng(20261219 + i)
        x = r.normal(size=(500, 12))
        q = r.normal(size=(200, 12))
        S = np.prod(np.sign(x[:, :3]), axis=1)
        if design == "main":
            S = np.sign(x[:, 0])
        e = .5 + (0 if design == "randomized" else .25)*S
        a = (r.random(500) < e).astype("int8")
        y = S + r.normal(size=500)
        s = FactualStudy("audit", "continuous", "tabular_only", a, y, 200, x, q)
        p = u.UnifiedCausalPipelineV22(use_neural_text=False).fit_predict(s, seed=0)
        results.append([p.ate, p.ate_se, p.ate_ci_low <= 0 <= p.ate_ci_high,
                        p.extra["gamma_star"] > 0, p.extra["ess_ate"]])
    print(design, np.mean(results, axis=0))
```

For the FWL check, use NumPy `default_rng(0)`, draw a 60 × 28 standard normal X, then `Z = X[:, :3] + rng.normal(size=(60, 3))` and `y = 2*X[:, 0] + 2*Z[:, 1] + rng.normal(size=60)`. Pass X and Z as the manual and text SVD blocks. Refit centered ridge on X followed by centered ridge on Z against its residuals, using fixed penalties 10 and 29.2401773821 and recomputing training means on each deletion. For the 20k projection check, use `default_rng(spec.seed + 1000)` and `_eval_dgp` from the stress script, then regress `cate` on `phi_oracle` with `np.linalg.lstsq`.

### Repository test results

I ran two batches from the checkout with `python -m pytest -p no:cacheprovider -q` and the environment above. **100 passed, 1 skipped** across these ten files under `tests/`.

| Batch | Files | Outcome |
|---|---|---|
| Predecessors, V1 and features | `test_unified.py`, `test_engine_nonlinear.py`, `test_engine_semiparam.py`, `test_swarm_featurizer.py`, `test_swarm_featurizer_v2.py`, `test_neural_text.py` | 62 passed, 1 skipped. The local TinyOncBERT check ran. The GPU memory test was skipped. |
| V2 through V22 and evaluation | `test_unified_v21.py`, `test_unified_v2.py`, `test_swarm_bench_v1.py`, `test_external_oci_eval.py` | 38 passed, including the visible external loading and blinding checks. |

The independent failures above coexist with a passing suite. Add the held-out perturbation, marker, no-event, and nine-treated checks as regression tests before tuning the library again. Preserve the separate simulation tests for statistical performance.
