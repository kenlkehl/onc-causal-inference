# Can the PFN tell which patients benefit?

**Independent audit · December 18, 2026 · SparseTabularCausalPFN · unified v4**

## Decision

**Keep this run as a learning experiment. Withhold approval for downstream patient-level use or expensive multimodal training based on its current score.** The most concerning finding is a false treatment effect in a simple observational study where one measured variable suffices for adjustment. Two other failures make this easy to miss. The model suppresses real interactions even when it finds them, and the checkpoint score barely changes if every patient receives the same effect estimate within a study.

There is evidence of real learning. The PFN picks up single-variable treatment effects across binary, continuous and restricted mean survival time (RMST) outcomes. It does better with larger context cohorts. I would first test whether later checkpoints correct the failures below. I would keep joint training for that comparison. The same failures across endpoints give little evidence that splitting by outcome would resolve them.

**Evidence boundary.** I reviewed commit `669ce42a7ddd`, reconstructed 12,000 draws from the first 62,400 training studies, rescored all five scheduled evaluations through step 5,000, and ran independent synthetic experiments on a frozen step-5,200 checkpoint, 11.6% through the planned 45,000 steps. The production run uses the fixed generator. The optional adaptive teacher was inactive. All model experiments here concern this early tabular checkpoint. The multimodal findings concern the design and planned sampling schedule. No sealed cases or real patient outcomes were used. No production code, settings or training state were changed.

### What failed, in priority order

| Question | Finding | Why it matters |
|---|---|---|
| Can it adjust for an obvious confounder? | With zero treatment effect in every subgroup, the predicted average changed by **10.9 percentage points** when I reversed treatment assignment preferences. | It can turn treatment selection into apparent treatment benefit or harm. |
| Can it recover a large interaction? | Across three endpoints, it recovered **at most 1%** of the true two-variable effect amplitude in a simple randomized test. | Knowing which two features matter was insufficient. A learned multiplier nearly removed their product from the fit. |
| Would routine evaluation catch either problem? | At step 5,000, a flat prediction per study retained **98.6%** of the improvement over zero. | The current checkpoint can improve mainly through study averages. |
| Does a varied prior cover the hard cases? | Of 12,000 studies, **eight** used exactly two modifier inputs with a product or epistasis term and neither input directly involved in prognosis or assignment. | Counting named operators overstates exposure to interactions that have no other obvious clues. |
| Is every training target recoverable from the record? | In 1,208 of 4,135 studies up to 24 columns, identical query records had conflicting true effects. | Some error measures a gap between the information supplied and the oracle target. |

## 1. The final prediction can undo adjustment for confounding

**A negative control with no unmeasured confounding.** Make A, B and C independent binary variables. Only A predicts the outcome. Risks are 25% and 51% in the two A groups under either treatment. In one version the higher-risk group has an 80% chance of treatment and the lower-risk group 20%. In a second version those chances reverse. Both arms are well represented in each group. In a third version everyone has a 50% chance of treatment. The correct treatment effect is exactly zero for everyone.

I generated 32 paired studies of 2,048 context patients, with the same patients and outcomes across the three versions. The predictions below average over the same balanced query population. Effects are treatment minus control, in percentage points. The simple comparator computes the arm difference separately in each A stratum, then averages the two differences equally.

| Treatment more common in | Crude difference | Adjust for A | PFN internal ridge | Final PFN | Final PFN given correct confounder hint |
|---|---:|---:|---:|---:|---:|
| Higher-risk group | +16.11 | +0.77 | +1.16 | **+6.62** | +7.21 |
| Neither group | +0.48 | +0.47 | +0.47 | +0.73 | — |
| Lower-risk group | −14.92 | +0.85 | +0.51 | **−4.30** | −5.76 |

The matched difference between the two preferential assignment schemes was **10.93 points** for the PFN (95% paired simulation bootstrap interval 9.44 to 12.46), −0.08 for direct adjustment, and +0.65 for the internal ridge estimate. The PFN also invented subgroup contrasts. Its estimated effect in high-risk patients minus that in low-risk patients averaged −5.81 points under the first policy and +6.41 under the last. Correctly flagging A did not resolve the average bias. These differences are systematic across simulations of this law. They do not estimate bias in an arbitrary oncology cohort. [Results](./pfn_foundations_audit_2026-12-18/confounding.csv)

### A check without sampling noise

I set the empirical risks to exactly 25% and 50% in **each arm of every A × B × C cell**, with equal cell sizes and the same treatment probabilities. The adjusted difference is exactly zero. I traced what happens as the internal regression becomes two arm predictions, passes through the learned calibration and histogram calculation, and then receives the attention correction. For the middle column I subtracted the attention contribution from the output logits and recomputed the arm means.

| Context patients | Treatment more likely for | Raw arm difference | Calibrated histogram before attention | Final difference |
|---:|---|---:|---:|---:|
| 960 | Higher risk | +0.65 | +3.22 | **+9.77** |
| 960 | Lower risk | −0.56 | −1.57 | **−9.33** |
| 2,240 | Higher risk | +0.39 | +2.39 | **+6.05** |
| 2,240 | Lower risk | −0.34 | −1.39 | **−6.58** |
| 8,000 | Higher risk | +0.20 | +1.44 | **+2.68** |
| 8,000 | Lower risk | −0.17 | −1.24 | **−2.08** |

At 2,240 the model estimated treatment probabilities near 21% and 78%, quite close to the true 20% and 80%. With A alone as input it still predicted +4.13 and −3.87 points. Equal assignment yielded +0.28 with three variables. The bias declines with sample size, yet the final head amplifies a small initial error. The generated arm-specific histograms and attention both contribute in this example. This localizes a behavior. It does not identify which part of training produced it. [Exact counts](./pfn_foundations_audit_2026-12-18/exact.csv) · [Arm calculation](../oci/tabular_pfn/model.py#L2473) · [Calibration and attention](../oci/tabular_pfn/model.py#L2518)

**What I would test first.** Give the model the same underlying risks with assignment varied independently, including a nonzero constant effect and real heterogeneity. Evaluate the internal estimate, calibrated estimate and final estimate separately. Compare a jointly learned arm head with a treatment-effect head that refines the regression estimate directly. Require the refinement to earn its improvement against adjustment and against the internal solver in both randomized and confounded studies. Bias on these controls should be a release criterion. A constant-zero estimator must also pass positive controls.

## 2. A correct interaction is found and then suppressed

In a randomized study, let B and C each be −1 or +1 with equal probability. Suppose treatment improves the outcome when B and C match, and worsens it when they differ. Looking at either variable alone averages the effect to zero. This is an intentionally clean test of learning a combination of predictors.

I compared three treatment laws with the same baseline risk and sampling draws. The sign is governed by B, by B × C, or by A × B × C. Each law was repeated with 12 independent context samples of 2,048 patients and 128 balanced queries. The effect direction alternates across seeds. For binary outcomes the true effects are ±12 points, a **24-point subgroup gap**. For continuous outcomes they are ±0.6 noise standard deviations. For survival the log hazard shift is ±0.55 and the target is the difference in expected time alive through a fixed horizon, with complete follow-up through that horizon.

**Recovery** is the projection of centered predictions onto centered truth, summed across studies, divided by the sum of squared centered truth. Zero means no aligned variation, 100% means the right amplitude along the true signal. It can exceed 100% or be negative. It is distinct from correlation, calibration slope of truth on predictions, and variance explained. I also measured prediction error to capture extraneous variation.

| Outcome | One modifier | Pair | Three-way | Pair using empirical arm means in all eight cells | PFN vs cell RMSE for pair |
|---|---:|---:|---:|---:|---:|
| Binary | 46.4% | −0.2% | 0.1% | 109.8% | 12.28 vs 6.57 points |
| Continuous | 64.0% | 1.0% | 0.0% | 100.3% | 0.598 vs 0.114 noise SD |
| RMST | 52.9% | 0.1% | −0.2% | 103.8% | 13.64% vs 4.57% of horizon |

The elementary estimate used all three available columns. It had no knowledge of the active pair. The same sample contains ample information. With 497 additional independent binary distractors, the correct B × C pair was still in the solver's candidate set in all 12 randomized examples per endpoint. Even providing both true modifier hints gave only 0.17% recovery in the wide binary pair test. The model is capable of recovering ordinary main effects and has a specific failure on these simple interactions. [Full stress table](./pfn_foundations_audit_2026-12-18/stress.csv)

### What changes when the gates open?

The solver multiplies each candidate product by a learned number between 0.001 and 1 before ridge regression. A tiny multiplier imposes heavy shrinkage on its contribution. I recorded the actual multiplier, then temporarily set **all three pair multipliers to 0.5** on the local model. This gave the model no information about which pair was correct. Separately, I kept the original model and recoded C as "B equals C". With B retained this transformation is invertible.

| Outcome | Mean multiplier on true pair | Mean absolute interaction statistic | Normal recovery | All gates at 0.5 | Equality column |
|---|---:|---:|---:|---:|---:|
| Binary | 0.00177 | 6.36 | −0.2% | **55.5%** | 53.0% |
| Continuous | 0.00293 | 12.69 | 1.0% | **59.8%** | 65.4% |
| RMST | 0.00163 | 9.14 | 0.1% | **48.1%** | 55.5% |

The statistic is a standardized residual score. It has no inferential z-test interpretation here. The corresponding absolute scores in randomized null controls were 0.86, 0.65 and 0.76. The binary pair RMSE fell from 12.28 to 6.26 points when I opened the gates. On the binary single-modifier law it rose from 7.09 to 7.55. I would **avoid a blanket gate override**. This intervention establishes a bottleneck for pairs in this checkpoint. Three-way products have no comparable explicit solver basis. Their failure needs a separate investigation. [Ablation](./pfn_foundations_audit_2026-12-18/gates.csv) · [Interaction score](../oci/tabular_pfn/model.py#L1667) · [Pair selection and scaling](../oci/tabular_pfn/model.py#L2172)

**Other sensitivity checks.** Adding noise columns reduced binary recovery from 46.4% to 36.2% for a single sign-changing modifier and from 36.8% to 6.3% when treatment had the same direction for everyone but different magnitudes. Simply reversing the order of 500 columns had negligible impact. Recoding all three binary features from x to 1−x moved the single-modifier predictions by 2.07 points on average. Interchanging treatment names and undoing the sign moved them by 1.03 points. The latter two results are useful regression tests for arbitrary coding choices.

## 3. Why the usual metrics barely notice

The scoring code already calculates useful within-study diagnostics. **The rule that selects the best checkpoint uses overall effect RMSE relative to predicting zero**, averaged across the three endpoints. It rewards estimating the average treatment effect as well as variation between patients. The same issue affects interpretation of the total training loss and pooled correlation. [Scoring](../oci/tabular_pfn/outcomes.py#L121) · [Monitoring and selection](../oci/tabular_pfn/training.py#L1577)

For each study, write an effect as a study mean plus a patient deviation. Then

`MSE = (predicted mean − true mean)² + mean squared error in the deviations.`

I replaced every prediction by the model's own mean over that study's queries. This preserves its mean error exactly and removes every bit of personalization. No oracle information goes into this substitution. The same checkpoint wins. An oracle that knows only the true query mean would score 0.5522, better than this checkpoint despite giving every patient in a study the same answer. That oracle is a diagnostic bound for constant predictions.

![Selection score and recovery under controlled changes to the treatment law](./pfn_foundations_audit_2026-12-18/diagnostics.png)

*Left, the actual and flattened scores on the 64-study selection panel. Right, the separate step-5,200 randomized trials in section 2. Each plotted percentage is an amplitude along the true effect pattern.*

| Step | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 |
|---|---:|---:|---:|---:|---:|
| Actual | 0.7298 | 0.7157 | 0.7455 | 0.6912 | 0.6667 |
| One value per study | 0.7312 | 0.7179 | 0.7476 | 0.6964 | 0.6715 |

At step 5,000 the retained improvement is `(1 − 0.67145) / (1 − 0.66674) = 98.6%`. This is a comparison on the selection score scale. It is specific to this panel and checkpoint.

### Where the model earns credit

The selection panel has 800 context patients, 500 columns and 128 queries per study, without hints. Binary units are risk differences, continuous outcomes use context outcome SDs and RMST uses fractions of the horizon. The gain below is the percent reduction in **total** MSE versus the flattened PFN. Negative entries indicate that individual differences made predictions worse.

| Outcome | Studies / varying | PFN RMSE | Flat RMSE | Gain in MSE, 95% interval | Within-study correlation | True / predicted within-study SD¹ |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 31 / 23 | 0.06838 | 0.06837 | −0.02% [−3.65, +3.03] | +0.077 | 0.0514 / 0.0143 |
| Continuous | 20 / 11 | 0.2590 | 0.2740 | +10.67% [−7.39, +22.51] | +0.120 | 0.2555 / 0.0691 |
| RMST | 13 / 8 | 0.05165 | 0.05078 | −3.46% [−11.83, +0.17] | −0.204 | 0.0417 / 0.0067 |

¹ Root mean square of within-study SDs, including constant studies. Intervals resample whole studies within endpoint 20,000 times, paired between estimates. They describe sensitivity to the mix of these few studies. The panel was reused for selection, so these are exploratory. One continuous study supplies 78% of that endpoint's net gain. The 20,000-context monitor has just four binary studies, one continuous study with constant truth, and three RMST studies. Its apparent +22.4% binary gain disappears if the single best study is omitted. [Panel breakdown](./pfn_foundations_audit_2026-12-18/monitor_detail.csv)

### Evidence that personalization is learning

I linked the reconstructed studies back to the logged predictions' pre-update improvement over their own mean. For steps 2,001–5,200 I calculated **the fraction of within-study effect variance recovered in squared error**, `1 − sum(centered error²) / sum(centered truth²)`, in normalized units. This pooled measure includes the penalty for inventing heterogeneity in homogeneous studies. The denominator differs from the preceding table. A flat prediction scores zero. This is a descriptive training result from changing weights, not an independent evaluation of the frozen model.

| Outcome | Fewer than 1,000 context patients | At least 1,000 | At least 1,000, hint draw disabled² |
|---|---:|---:|---:|
| Binary | −5.4% (1,666) | **+16.4%** (2,052) | +15.3% |
| Continuous | +10.2% (866) | **+36.7%** (953) | +33.5% |
| RMST | +0.9% (833) | **+24.0%** (1,023) | +22.3% |

² The deterministic training draw skipped offering any hints. Restricting to that subset avoids credit for simulator-supplied knowledge. Counts in parentheses are studies. The 1,000 cutoff is exploratory. I would not infer a sample-size requirement for a new population from it. [Reconstruction](./pfn_foundations_audit_2026-12-18/training.csv)

The possibility that CATE has essentially no gradient is a less convincing explanation here. In the small step-5,000 gradient probe the ratios of total effect-loss gradient norm to outcome-loss gradient norm were 0.31, 0.68 and 0.31 respectively. Both the auxiliary regression and final effect losses reward study means. Neither ratio separates the gradients for learning the mean from those for learning differences between people. [Loss terms](../oci/tabular_pfn/model.py#L2621)

## 4. Where the unified generator still narrows the problem

**I did not find the same one-equation failure in the current single-binary slice.** In 39 sampled training studies with a binary endpoint and exactly one complete, nonconstant binary predictor, I found all three effect links, all four structural families, mean baseline risks from 2.0% to 98.2%, and mean effects from −12.9 to +31.8 points. That small sample rules out one universal equation in that slice. It cannot establish adequacy of the mixture.

Three less visible restrictions remain.

**The treatment response has a short list of shapes.** The program assigns overlapping sets of columns to treatment, baseline and effect. It partitions each set into groups, applies transformations, adds standardized terms and smoothly bounds the resulting score. For the effect, one such score feeds a choice of zero (15%), constant link shift (25%), one signed sigmoid (45%), or a signed contrast with a crossing placed using the observed range (15%). Nonlinear terms inside the score can be quite complex. Whole programs still share this construction. In particular the 45% component can vary greatly while keeping one sign on the treatment link. Divergent pathways for toxicity and response, different modifiers of early versus late survival, and several subgroups with distinct dose or treatment responses deserve independent tests. [Library](../benchmarks/prior_rounds/library/unified_v4.json) · [Term construction](../causal_programs/unified.py#L353) · [Effect functions](../causal_programs/unified.py#L765)

**The realized amount of decision-relevant variation is concentrated.** In the 12,000 draws, roughly three quarters of squared effect magnitude was attributable to study means. The training loss has several components and nonlinear transformations, so this is not a gradient decomposition.

| Outcome | Studies | Within-study share of squared effect | Share of variation in top 10% of studies | Any sign change | ≥10% on each side beyond a margin |
|---|---:|---:|---:|---:|---:|
| Binary | 6,022 | 23.1% | 59.9% | 15.4% | 5.8% |
| Continuous | 2,989 | 23.0% | 50.2% | 15.9% | 8.8% |
| RMST | 2,989 | 25.1% | 62.5% | 20.3% | 5.6% |

The first two percentages use normalized query targets. The last two use all simulated patients, with margins of ±3 percentage points, ±0.2 noise SDs or ±3% of the RMST horizon. These are illustrative sensitivity cutoffs. Benefits of different sizes in the same direction can also matter. For RMST a time-varying hazard pattern can change the sign of the days gained even within a single link direction. [Coverage table](./pfn_foundations_audit_2026-12-18/coverage.csv)

**A modifier often comes with other clues.** Of 7,221 studies with structural modifiers, only 911 (12.6%) had all modifiers outside both direct assignment and baseline supports. Of 533 studies with the epistasis operator, 65 had exactly two modifiers, and zero of those 65 had both outside the other supports. Counting ordinary products as well gives eight of 245. Only one of those eight met the two-sided margin criterion. The dedicated interaction path tends to select three inputs when available. With fewer available, overlap is especially likely. Other operators can also encode interactions. These counts concern the specified structural slice, not every possible functional interaction. The exposure gap is a plausible reason for suppressed pair gates. A matched retrain is needed to establish causation. [Support sampling](../causal_programs/unified.py#L608)

There are two more ways the visible input predicts how to solve the problem.

- In studies with at least 200 columns, the median count of distinct direct input variables across all three equations was **five**. The central 50% spanned two to nine. Dense studies explicitly couple the assignment and prognosis supports. The generator also attaches some correlated proxy variables preferentially to active columns. A model can learn that unusual correlations or redundancy signal relevance. I would evaluate matched datasets with proxies on inactive variables and with the same marginal distributions for all columns. [Tabular construction](../oci/tabular_pfn/unified_prior.py#L185)
- Training offers role hints with probability 0.5. When one eligible true modifier exists and hints are offered, the generator includes it, sometimes alongside distractors. A real investigator can miss the only relevant feature. Test omitted, systematically wrong and site-specific hints separately. Selection itself runs without hints. [Hint sampler](../oci/tabular_pfn/outcomes.py#L721)

### Binary risk and the scale of modification

A constant odds ratio or relative risk can produce different absolute benefits as baseline risk changes. In the replay, with constant link effects, median within-study risk-difference SD was 0.87 points for odds ratios and 0.82 for risk ratios, effectively zero for directly constant risk differences. Baseline predictors can therefore be essential to absolute-benefit estimates even when they leave the structural treatment coefficient unchanged. Preserve structural labels for interpretation. Add a separate test of whether excluding each variable hurts absolute-benefit prediction.

A second dependence is artificial. The binary generator keeps **both possible signs** feasible for the entire cohort. One extreme baseline risk can shrink everybody's effect. Among nonzero designs, the multiplier fell below 0.9999 in 49.1% of risk-difference, 36.3% of risk-ratio and 4.7% of odds-ratio studies. In 26.7% of risk-difference studies it fell below half. The model may learn a relationship between extremes, sample size and overall effect size that will fail elsewhere. Challenge it with independently generated arm risks and fixed population-level parameters. [Feasibility calculation](../causal_programs/unified.py#L787)

## 5. What is the causal target when the chart is incomplete?

The oracle computes expected outcomes using a more complete patient state than the model sees. In the replay, 16.4% of studies explicitly included an unmeasured common cause. Across studies with direct confounding inputs, an average of 36.5% of queries were missing at least one. Where structural modifiers existed, 37.4% of queries were missing at least one modifier. The extraction-corruption mechanism was also active in 25.6% of studies. These categories overlap. [Mechanisms](../causal_programs/unified.py#L665) · [Model inputs](../oci/tabular_pfn/unified_prior.py#L223)

**An observable lower bound.** Within each study of up to 24 columns I grouped queries by exact values of all visible columns, including missingness positions. I assigned each group its best possible constant prediction, the mean of the true effects within the group. Even using the answers, the residual squared error accounted for 10.2% of within-study target variance for binary, 8.8% for continuous and 6.4% for RMST. The calculation applies to the narrow studies only. Exact matches become uninformative as width grows. This is a sample bound for a predictor that gives identical records identical estimates, not a population Bayes error estimate.

It is legitimate to train with full-state oracle means. Squared error on noisy targets can still teach conditional averages. The evaluation should distinguish three questions.

1. What is the benefit conditional on the **visible record**? In simulations, fix that record, integrate the hidden state under the generating distribution, and use this as the primary patient-effect target.
2. What would be predictable with the full state? Keep this oracle as a secondary measure of information lost to chart capture.
3. Can that visible-record target be identified under the treatment and follow-up design? Report randomized, adequately adjusted, missing-confounder and hidden-confounder studies separately. Mixing them makes reliance on the training distribution hard to see.

### Why more context alone cannot settle this

Consider two constructed populations with measured subgroup s equal to −1 or +1.

- **Population R.** Randomize treatment with probability 0.5. Control and treated event risks are `0.5 − 0.05s` and `0.5 + 0.05s`. The effect is `+0.10s`.
- **Population H.** An independent hidden U is 0 or 1 with equal probability. Treatment probability is `0.2 + 0.6U`. Control risk is `0.5 + [0.05 + (2U−1)/6]s` and treated risk is control risk minus `0.10s`. The effect is `−0.10s`.

In H, 80% of treated patients and 20% of controls have U = 1. Averaging their outcomes gives exactly R's observed risks in each subgroup and arm. Both populations have perfect measured overlap. They agree on the entire observable data distribution and give **opposite treatment rankings**. This is a proof by example, separate from the empirical PFN tests. A prior can favor one explanation. It cannot recover which one holds from arbitrarily many rows of those same observations. Known randomization, design information, extra measurements and explicit sensitivity analyses matter.

### The query cohort can change the simulator's truth

The simulator standardizes columns, chooses thresholds, standardizes intermediate scores and enforces some range and strength constraints using context and query rows together. I held every context row, the first query and the seed fixed, then replaced only the other 127 query feature vectors. Across 512 seeds per size, eight normal columns and the production binary mechanism, the following changes occurred **before running any model**.

| Context size | Replacements | Context outcomes changed | Mean absolute change to fixed query effect | 95th percentile |
|---:|---|---:|---:|---:|
| 80 | Same distribution | 1.00% | 0.40 points | 1.78 points |
| 80 | All eight means shifted by +1 SD | 4.95% | 1.76 points | 8.09 points |
| 800 | Same distribution | 0.22% | 0.09 points | 0.37 points |
| 800 | Shifted | 1.30% | 0.44 points | 1.88 points |
| 5,000 | Shifted | 0.26% | 0.09 points | 0.38 points |

The structural column sets stayed fixed. This is dependence on query **covariates** in the generator. I found no evidence in this test of the model reading query outcomes. A cohort-relative law can be intentional, but it complicates transport and sample-size comparisons. I would fit all parameters on an independent reference population, freeze the resulting program, and apply it to any number of context and query draws. Require invariant labels for existing rows when other queries change. [Results](./pfn_foundations_audit_2026-12-18/query_dependence.csv) · [Normalization and knots](../causal_programs/unified.py#L284)

## 6. What the current tests and architecture leave unresolved

**The independent clinical challenge reuses a narrow equation.** The group variable is binary. Other columns are continuous, transformed counts or heavy-tailed distractors. The baseline, assignment score, interaction threshold and contrast weights recur across seeds. In 25 new development draws at 1,000 context patients and 2,000 columns, filtering for the unique nonconstant column containing only 0, 1 and missing values recovered the subgroup column **25 times out of 25**, without treatment or outcome data. This demonstrates a shortcut's availability. It does not show that this checkpoint exploited it. The challenge still tests controlled changes in width, law and assignment. Treat it as a regression test for one family. Its promotion checks compare against another model on total effect error, arm error and false heterogeneity. Both models could fail the controls above. [Generator](../oci/tabular_pfn/unified_challenge.py#L98) · [Promotion rule](../oci/tabular_pfn/unified_challenge.py#L201)

**Leave-one-out residuals have a limited guarantee.** The model chooses features and learned gates using context treatment and outcome information before computing ridge residuals. Exact leave-one-out algebra for a fixed regression design does not redo that upstream selection after removing each row. To estimate the impact, recompute the *full* screen, gates and nuisance fit within separate folds and compare residual bias under null effects, especially at high width. A formal claim about cross-fitting would need that separation and additional assumptions. [Implementation](../oci/tabular_pfn/model.py#L1932) · [Chernozhukov et al. on cross-fitting](https://arxiv.org/abs/1608.00060)

**Survival is direct RMST, with a restricted event-time prior.** The simulator uses 180-, 365- and 730-day horizons. Five event patterns allow nonproportional hazards, but the same patient effect score drives both time periods using pattern-specific multipliers. Early and late modifiers cannot be independently selected in this design. The context pathway includes pooled Kaplan–Meier and arm-stratified Cox/Breslow working-time estimates. These can affect predictions even though the target is RMST. In the independent randomized single-modifier example, complete-follow-up recovery was 52.9%. It fell to 41.6% or 41.0% with different independent dropout rates by arm, depending on which arm lost more follow-up. Null RMSE stayed near 2% of the horizon. This narrow test cannot establish robustness to covariate-dependent loss, informative dropout, unsupported late follow-up or five-year use. [Event model](../causal_programs/rmst.py#L65) · [Working times](../oci/tabular_pfn/outcomes.py#L835)

**Uncertainty needs a bias test.** The arm histograms are trained against smoothed oracle means. The [paired patient bootstrap](../oci/tabular_pfn/intervals.py#L1) resamples context patients with weights and query fixed. Neither ensures coverage of true patient-level causal effects in a biased model. Measure repeated-sampling coverage for arm means and their difference as context increases in the exact-null family with random outcomes, the pure pair, weak overlap and hidden-confounder settings. A narrowing interval around a biased effect should fail. I did not measure interval coverage here.

### Before spending on multimodal training

- **What text can contribute.** In Stream C the causal mechanism is bound to documented columns. Unobserved values may come from donor draws. The model can use prose to recover facts omitted from its structured feed, but incidental language details cannot independently change the causal target once the completed inputs and program are fixed. Test facts available only in prose, negation, timing, conflicting statements and matched paraphrases with independent outcome rules. Contrast full documented inputs, available structured inputs, text alone, both, and text shuffled within closely matched records. [Binding](../oci/longitudinal/rich_cache.py#L1286) · [Donor mechanism](../causal_programs/unified.py#L1005)
- **Repeated identities.** Replaying the standard 1,500-step schedule against the training cohort index gave 3,250 planned Stream C studies and 12.86 million appearances of 194,887 charts from 71 cohorts. Median appearances per chart were 54, with 10th–90th percentiles of 37–98. Of 372,039 planned query appearances, **98.1%** involved a chart selected in an earlier training episode. This calculation precedes any failed bindings or skipped steps. Sampling is without replacement within an episode. Treatment and outcomes are redrawn. The risk is memorized chart representations and optimistic training diagnostics. This calculation provides no evidence of train/test patient overlap. Require separate patient, writer and site holdouts. [Sampling audit](./pfn_foundations_audit_2026-12-18/designprobe.json) · [Sampler](../oci/longitudinal/rich_cache.py#L1148)
- **Selection misses the very stream being added.** In mixed training, the checkpoint comparison averages the longitudinal and v23 monitors. The rich-record score is used only if both are absent. Track per-stream gains and make failure on Stream C visible in the decision to advance. [Selection code](../oci/longitudinal/multimodal_pfn.py#L5273)

## 7. How to prevent another late discovery

| Priority | Action | Decision it supports |
|---|---|---|
| 1 · Current run | Replay the zero-effect reversal, positive controls, pair gates, nuisance estimates and flattened comparisons at 10k and 20k, retaining identical seeds. Add independent replicates and report intervals across studies. | Determine which failures persist as training matures. Keep earlier checkpoints for comparison. |
| 2 · Before model selection | Make a separate development panel spanning small and large context sizes, low and high width, all endpoints, overlap and missingness. Generate independent **equation families** with several visually identical candidate modifiers. Block paired inference by family and seed. | Require a positive improvement over the model's own flat prediction on recoverable heterogeneous tasks, and compare with explicit simple estimators. Inspect average bias, false subgroup gaps and calibration separately. |
| 3 · Before a restart | Run matched short retrains changing one thing at a time. Test broader support for pure interactions, pair gating conditioned on residual evidence, a separate centered effect loss and constraints on the final correction. | Establish which change fixes a failing control while preserving null behavior and ordinary prediction. Keep nulls and small effects in training. |
| 4 · Before multimodal transfer | Freeze a visible-record estimand, separate identification regimes and build the text controls above. Reserve new mechanism families and independent authors for final testing. | Establish the incremental contribution of text and whether it transports beyond the generator. |
| 5 · Before real-world claims | Predefine target population, time zero, contrast, adjustment and censoring assumptions. In independent randomized or suitably justified observational data assess calibration by predicted-benefit strata and treatment ranking with uncertainty. | Evidence about ranking and grouped effects is possible without observing both outcomes per patient. [Rank-weighted treatment evaluation](https://arxiv.org/abs/2111.07966) is one option. |

For each prior version I would save a **realized coverage table**, both overall and conditional on what the learner can see. Cross tabulate endpoint, width, context, measurement quality, confounding, baseline risk, effect size and sign balance, distinct parent sets, marginal clues and interactions. Count unique fitted laws and effective signal after clipping. Report how many studies account for most of a metric. Run a covariate-only shortcut search. Those checks measure what the learner actually encounters.

I would keep the adaptive teacher off until these tests are in place. Optimizing a single score can reward improvement in study means or focus on fundamentally unidentified cases. Keep fixed evaluation distributions, explicitly protect null and rare but learnable cases, and decide tolerable errors before inspecting new results. This audit is now development material. It should never count as untouched final evidence.

## Reproduction and scope

The [audit package](./pfn_foundations_audit_2026-12-18/README.md) contains the synthetic observations summarized at study level, source for each diagnostic, table generation, run configuration and reproduction commands. Evaluation resampling used whole studies. Controlled experiments reused seeds across interventions and outcomes, with 12 independent seeds for each main stress condition, 32 separate seeds for the binary negative controls and deterministic cell counts for the exact checks. The 128 query rows are never treated as independent study replications. The test mechanisms were deliberately chosen to be diagnostic. Their prevalence in actual clinical populations is unknown.

**Bottom line.** The architecture can learn patient-level effects. The current evidence does not establish reliable adjustment or adequate sensitivity to complex modifiers. I would use the confounded null, a strong pure interaction and removal of personalization as routine tests of every future training run.
