# When a few follow-up weights create spurious treatment effects

December 19, 2026 · Exploratory survival analysis

## An example that led to this experiment

In a [transfer study](pfn_curved_interactions_2026-12-19.md) with 1,306 melanoma patients in the study sample, a randomized treatment had no effect on restricted survival time. On 499 patients from another cohort, the curved regression assigned benefits with a standard deviation of **21.56% of the horizon**. The corresponding standard deviation in 192 new patients from the original population was 21.70%. A shift between populations was an unlikely explanation. The narrow regression gave 1.13% on the external patients.

The observed time to the event or last contact was always between zero and the horizon. The adjustment for early censoring produced a working response between −10.03 and +5.20 horizons. That is possible because the adjustment estimates a mean through weighted residuals. It does not represent a physically possible event time. In this example the largest inverse follow-up weight was 20. One group of three features contributed variation of 21.89% of the horizon on its own, before bounding the predicted means and summing with other contributions. This was a particularly bad case selected after inspecting errors.

Changing the censoring estimate alone in the replay reduced the predicted variation to 0.37%. A simple weight limit of five produced 0.28%. In another case with true variation of 2.72%, both adjustments reduced an 18.70% prediction to less than 0.3%. Local removal of a spectacular failure can coexist with excessive shrinkage of real effects. The test below addresses both.

## Proposed adjustment

Estimate the risk of loss to follow-up separately from the event of interest. The [reference calculation](../oci/estimator_lab/censor.py) fits separate event and censoring rates in six intervals, by treatment, allowing associations to vary with time. Compute the restricted-time response from a predicted mean and a correction using observed event and risk history. The correction uses the inverse probability of remaining under follow-up, with a limit for weak support. Each patient's estimates come from other folds.

A model for loss to follow-up is allowed to use a large collection of variables. Searching many variables in small treatment arms may fit noise, especially when loss is unusual. Exponentiating those fitted rates can yield very small estimated chances of continued observation. The [alternative](../oci/representation_lab/followup.py) checks whether adding predictors actually improves held-out prediction of loss.

For each outer training sample and each arm, construct two sets of predicted censoring rates in the training patients by two-fold internal cross-fitting. Let \(r_{0ik}\) use only the interval and arm and \(r_{1ik}\) use the existing regression. Interpolate on the log-rate scale with a single coefficient \(0\leq\lambda\leq1\) per arm. With \(d_{ik}\) denoting an observed loss in interval \(k\) and \(t_{ik}\) time at risk, maximize

\[
\sum_{ik}\{ d_{ik}\log r_{ik}(\lambda) - t_{ik}r_{ik}(\lambda)\}-2\lambda^2,
\qquad r_{ik}(\lambda)=r_{0ik}^{1-\lambda}r_{1ik}^{\lambda}.
\]

Both endpoints are zero when there was no loss in the relevant training arm. Those intervals make no contribution to choosing the coefficient. The second derivative is nonpositive. Find the constrained maximum by bisection on the score. The penalty is an exploratory default. Refit the two endpoint models on the full outer training sample and apply that coefficient to the untouched outer patients. Repeat across the three outer folds. Keep the event hazard model unchanged.

This step estimates how much to trust the *working model for loss*. Poor prediction in a small sample does not establish independence of event and censoring. Attenuating a genuinely informative effect may increase bias. A correct treatment assignment model does not fix an incorrect follow-up model.

## Comparison

Keep all 192 survival settings in the paired study, both the combined note and time-series representation and the structured measurements. Use both regression families. Each comparison has identical observed times and treatment assignments. Compare four approaches.

1. **Original** uses covariates and the original weight limit of 20. Check both prediction matrices against the saved fits.
2. **Limited** uses the same rates and a weight limit of five.
3. **Marginal** estimates censoring by treatment and interval alone and keeps the limit at 20.
4. **Calibrated** uses internal validation to choose the contribution of covariates and keeps the limit at 20.

Check predictions of means by treatment arm, average benefit and patient-specific benefit, including the split between errors in level and in variation. Pay particular attention to spurious variation in constant-effect cases, lost variation in nonconstant cases and sensitivity to excluding individual cancer populations. The existing hybrid is a separate untreated reference. This exploratory comparison does not change its training or its inference. A separate stress test with genuinely strong covariate-dependent censoring is necessary to distinguish useful adaptation from always favoring the simple model.

[Driver](../scripts/estimator_lab/followup_transfer.py) · [Estimation tests](../tests/test_followup_calibration.py) · [Replay tests](../tests/test_followup_transfer.py)

~~~bash
out=lab/reader_work/followup
run=(python -m scripts.estimator_lab.followup_transfer "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report "$out/summary"
~~~

## Where should the adjustment fail?

Use an [independent simulation](../scripts/estimator_lab/censoring_cases.py) to change the mechanism of loss to follow-up without changing the underlying patients, event times or treatment assignments. Draw 24 settings with varying interval boundaries, early and late event rates, treatment prevalence and outcome scales. The effects include true zeros, shared time-varying changes of the event hazard, and modification by either one or three patient factors. Event hazards can change with time. There are 32 observed variables in random order. Each study has 1,250 or 5,000 context patients and 1,024 new patients. Treatment is randomized or depends on measured baseline predictors.

The seven follow-up settings yield 672 paired conditions.

| Observed process | Scientific purpose |
|---|---|
| Complete follow-up | Check that adjustment preserves restricted observations |
| Loss depends on treatment and time | Detect needless variance from additional predictors |
| Also depends strongly on a measured risk factor | Check whether the model can recognize genuine dependence |
| Depends on a product of two measured factors | Check dependence without clear marginal evidence |
| Dependence reverses over time | Check the working time model |
| Some subgroups rarely remain under observation | Probe sensitivity to very low conditional support |
| Loss and the event share a hidden variable | Demonstrate the limitation of observed-data adjustment |

The hidden binary variable affects the event rate in every case. It is independent of the measured variables and treatment. Only the last case also uses it to generate loss to follow-up. The scoring function integrates over its two equally likely values to calculate the arm means given observed predictors. It integrates the piecewise exponential survivor exactly, with intervals that differ from those in the working model. Each patient contributes only their assigned treatment, recorded follow-up time and event indicator to the fitted study. The [checks](../tests/test_censoring_stress.py) verify the integral against random times, confirm that the patients are unchanged when censoring varies and alter the hidden scoring target while holding the forecast fixed.

In addition to both regression families and all four weight choices, compare an arm-specific Kaplan–Meier influence response. For each approach measure how the working response changes along true prognosis within the observed arms. Use this only as a diagnostic. Even the complete response has sampling error. A null treatment effect does not imply absence of prognostic variation.

~~~bash
out=lab/reader_work/censor_stress
run=(python -m scripts.estimator_lab.censoring_stress "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --reps {0..23}
"${run[@]}" --frozen "$key" --report "$out/summary"
~~~

The [stress comparison](../scripts/estimator_lab/censoring_stress.py) uses protocol `e5951e723b2a15879fb39475de2e7e52fb2738e3921489a2f0073fe275a06ef6`.

## What happened in the clinical simulations?

We obtained predictions in all 192 paired survival studies. These are external predictions under a shared mechanism, with six pairs of historical and new populations. Errors are root mean squares in percentage points of the restricted horizon. For a 730-day horizon, one point is 7.3 days. “Arms” pools the two mean predictions. “Grouped” measures agreement with the true arm means after grouping patients by predicted outcome within treatment and study.

| Predictors | Method | CATE | ATE | Arms | Grouped | Predicted spread if truly flat |
|---|---|---:|---:|---:|---:|---:|
| Notes and series | Existing hybrid | 7.03 | 2.41 | 8.33 | 2.71 | 0.53 |
| Notes and series | Curved, original weights | 7.71 | 2.75 | 8.65 | 3.44 | 3.62 |
| Notes and series | Curved, cap of five | 7.16 | 2.71 | 8.33 | 2.87 | 0.25 |
| Notes and series | Curved, by arm and interval | 7.03 | 2.60 | 8.24 | 2.75 | 0.30 |
| Notes and series | Curved, calibrated weights | 7.03 | 2.60 | 8.24 | 2.76 | 0.29 |
| Documented fields | Existing hybrid | 6.64 | 2.03 | 7.42 | 2.81 | 0.39 |
| Documented fields | Curved, original weights | 6.49 | 2.00 | 6.56 | 2.96 | 1.08 |
| Documented fields | Curved, calibrated weights | 5.85 | 1.90 | 6.21 | 2.47 | 0.45 |

In the 48 studies with a constant true effect, the more careful weighting largely removed a problem with spurious personalization. Across the other 144 studies, the predicted spread with notes and series was 4.91 points and the true spread was 8.99. Centered error improved from 8.05 to 7.54. This combination is possible when many genuine differences are hard to predict. The pooled slope of actual versus predicted centered effects across all studies was 1.00, consistent with little benefit from simply amplifying every prediction.

On notes and series, changing the weights reduced the curved method's patient-effect error by 0.31 to 0.80 points in every leave-one-population-pair-out analysis. The comparison with the existing hybrid ranged from a 0.11 improvement to a 0.07 deterioration. For the average effect the hybrid retained an advantage in each omission. In randomized studies the calibrated method did better than the hybrid for the average (1.47 vs 1.62), but in studies with treatment selection its error was greater (3.37 vs 3.00). On the measured fields the calibrated method improved CATE, ATE, arm error and grouped calibration versus the hybrid in each omission. Its spurious spread was slightly greater.

A simpler explanation fits much of the improvement. Even when the simulator used covariates to determine loss, the selected coefficient averaged only .058 using the learned representations and .131 using the measured fields. The marginal fit gave almost identical performance. The next test therefore asks whether this approach preserves genuine dependence under stronger censoring.

## Results under controlled changes in follow-up

We ran all 672 settings. Each row below includes 96 settings with the same underlying people and event processes. Each cell gives **CATE / ATE** root mean squared error as percentage points of the horizon, using the curved regression. The first column of errors uses the arm-specific Kaplan–Meier response. The other four differ only in how they compute the censoring weights for the augmented response.

| Loss mechanism | Kaplan–Meier | Original | Calibrated | Limit of five | Marginal |
|---|---|---|---|---|---|
| None | 4.49 / 1.68 | 4.49 / 1.68 | 4.49 / 1.68 | 4.49 / 1.68 | 4.49 / 1.68 |
| Arm and time | 4.64 / 1.79 | 4.60 / 1.79 | 4.58 / 1.77 | 4.56 / 1.75 | 4.58 / 1.77 |
| Measured factor | 5.99 / 4.19 | 4.93 / 1.86 | 4.62 / 1.82 | 4.63 / 1.84 | 4.64 / 1.92 |
| Measured pair | 6.85 / 5.01 | 5.09 / 1.90 | 4.99 / 1.86 | 4.80 / 1.86 | 4.79 / 1.99 |
| Changes direction | 5.52 / 3.55 | 4.79 / 1.84 | 4.59 / 1.82 | 4.65 / 1.79 | 4.60 / 1.85 |
| Poor support | 11.74 / 9.03 | 7.49 / 2.40 | 7.20 / 2.42 | 5.65 / 2.80 | 5.92 / 3.84 |
| Hidden common factor | 7.15 / 5.66 | 7.83 / 6.44 | 7.76 / 6.45 | 7.79 / 6.44 | 7.79 / 6.45 |

**The calibration can detect observed dependence.** At 5,000 context patients it used an average coefficient of .050 for arm and time alone, .868 for a measured factor, .932 for the pair and .890 for a change in direction. When dependence came from the hidden common cause the average was only .076. A low coefficient can reflect either little dependence or an inability to see it. The hidden case shows why a good fit to observed censoring alone cannot validate the survival estimates.

**A censoring model can be accurate and still produce unstable patient predictions.** With poor support, minimum follow-up probabilities at the horizon averaged about .009 and the chosen coefficient averaged .982 at 5,000 patients. Limiting weights reduced CATE error and increased ATE error. The narrower regression gave 5.68 / 2.45 with calibration and 5.54 / 2.80 with a limit. More conservative function estimation protected against some of the large errors in the curved model while preserving average effects. Neither strategy fixes lack of support. In applications these cases warrant reporting the estimated follow-up support in each arm and reassessing the horizon.

## Can a small correction preserve average effects when weights are limited?

The preceding experiment suggests letting the flexible regression use a less variable response and estimating the contribution of unusually long observed follow-up separately. This is a new exploratory test using the same simulation families and **24 new parameter draws**, numbered 200 through 223. The earlier settings were 0 through 23. Hold all other features of the design fixed. Fit the censoring model with calibration for both weight limits.

Let $Z_{20}$ and $Z_5$ be the two working responses with maximum weights 20 and 5. Write $D=Z_{20}-Z_5$. A short follow-up can influence both estimates in exactly the same way. An event well into a period when very few people remain can have much larger influence on the first. Regressing $D$ on many factors could fit those rare observations arbitrarily closely. Instead compare three simple additions to the predictions from $Z_5$.

**Mean adjustment.** Add the within-treatment mean of $D$ to the corresponding arm predictions. This is appropriate if the expected change is the same for all patients in that arm. When treatment is selected and the adjustment varies with patient state, the adjustment can represent a different mix of patients.

**Adjustment proportional to sensitivity.** For fixed fitted models and within a treatment and covariate profile, denote true event and censoring survival by $S,G$, true event hazard by $h$, fitted event hazard by $h_*$, and fitted remaining restricted time given survival by $R_*$. Let $w_j$ denote the effective inverse follow-up weight for limit $j$. Under conditional independence of the two times, the expected contribution of the risk set is $S G$, and the event intensity in that set is $h$. Subtracting the two working-response formulas gives

$$
E[D\mid X,A]=\int_0^1 S(t) G(t) R_*(t) [w_{20}(t)-w_5(t)] [h_*(t)-h(t)]\,dt .
$$

Time has been divided by the horizon. For a working local alternative $h=(1-b)h_*$, the derivative of this expression at $b=0$ is

$$
v(X,A)=\int_0^1 S_*(t) G(t) R_*(t) [w_{20}(t)-w_5(t)] h_*(t)\,dt .
$$

Approximate $G$ with its estimate. The [calculation](../oci/representation_lab/weight_tail.py) interpolates the capped cumulative hazards at the bin boundaries in exactly the same way as the response calculation. It uses ten quadrature points per interval. [An independent test](../tests/test_weight_tail.py) integrates over the possible observations under two nearby event processes and checks the numerical derivative.

For each treatment separately, use cross-fitted estimates to form $B=\sum_i D_i$ and $K=\sum_i v_i$. The working estimate of the coefficient is $B/K$. The patient-specific addition is the coefficient times the new patient's estimated sensitivity under that treatment. The true error may have different signs at different times and across different people. This approximation applies only to the difference in weighting, with no restriction that treatment hazards have a constant ratio.

**Shrunk adjustment.** Multiply $B/K$ by $K^2/(K^2+\sum_i D_i^2)$. This is a heuristic reduction in influence when the squared total sensitivity is small relative to the estimated noise. That noise proxy omits dependence from model fitting. In both sensitivity adjustments set the coefficient to zero if $K$ is negligible, limit it to the range −1 to 1 after shrinkage, and bound the adjusted predictions to the feasible time interval.

The main comparisons are the shrunk and mean adjustments against the two unchanged regressions, particularly under weak follow-up. Check CATE, ATE and arm prediction together, including the less flexible regression, the randomized studies and the deliberately unmeasured censoring factor. Keep support failures in the report. This procedure does not obtain information beyond the observed follow-up.

~~~bash
out=lab/reader_work/support_slope
run=(python -m scripts.estimator_lab.support_slope "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --reps {200..223}
"${run[@]}" --frozen "$key" --report "$out/summary"
~~~

This comparison uses protocol `6982decc8cd3ff250908dd40815a791f8f3496e6ff9b848370e2537fc0c7797b`.

## Results of separating the average correction

All 672 planned studies passed the minimal support check. Each of seven censoring conditions includes 24 parameter draws at 1,250 and 5,000 patients under both assignments. The findings below concern the 96 cases of weak follow-up support. Scores are in percentage points of the RMST horizon.

| Regression | Weight limit and adjustment | CATE | ATE | Arms | Grouped calibration | Variation recovered |
|---|---|---:|---:|---:|---:|---:|
| Curved | 20 | 5.97 | 2.55 | 6.74 | 3.28 | 65.8% |
| | 5 | 4.94 | 2.68 | 5.75 | 2.99 | 79.8% |
| | 5 plus arm mean | 4.88 | 2.57 | 5.75 | 2.99 | 79.8% |
| | 5 plus sensitivity | 4.93 | 2.54 | 5.75 | 2.95 | 79.2% |
| | 5 plus shrunk sensitivity | 4.93 | 2.59 | 5.74 | 2.96 | 79.4% |
| Narrow | 20 | 5.20 | 2.52 | 6.02 | 3.09 | 75.8% |
| | 5 | 4.92 | 2.67 | 5.72 | 2.99 | 80.0% |
| | 5 plus arm mean | 4.85 | 2.56 | 5.71 | 2.98 | 80.1% |
| | 5 plus sensitivity | 4.90 | 2.54 | 5.71 | 2.94 | 79.4% |
| | 5 plus shrunk sensitivity | 4.90 | 2.58 | 5.70 | 2.95 | 79.7% |

**The main advantage came from limiting the influence of long follow-up when fitting patient differences.** Adding the arm mean largely recovered the original accuracy of the average effect. In the curved regression it reduced average-effect RMSE from 2.50 to 2.39 under randomization and from 2.85 to 2.73 under selection. For each regression, omitting one parameter draw at a time preserved the advantage of this correction over the higher weight limit for patient effects, arm outcomes and calibration in all 24 comparisons. For the average effect, 23 omissions out of 24 favored this correction over the lower limit alone, and 23 favored the original higher limit over this correction.

Estimating a more detailed sensitivity offered little additional benefit. None of the changes fixed censoring that depended on an unmeasured common cause. The curved regression's ATE error remained 6.31 points under every option in that condition. The narrow and curved regressions isolate the behavior of the working response. They do not establish how the full hybrid estimator will react to that change.

## Will the change transfer to the full hybrid?

Hold the treatment regressions and trained combination rule fixed. Change the working response supplied to every component and its corresponding two follow-up diagnostics. Compare the original model, calibrated follow-up with the original weight limit of 20, calibrated follow-up with the lower limit of 5 and the latter plus the within-arm mean difference in working responses. Clip the last adjustment to the feasible range. The **mean correction versus the original** is the primary comparison. In this experiment an identical program can behave differently under different working responses because those responses enter both the statistical fits and the choice of weights.

Use 24 new parameter draws numbered 400 to 423 in the same seven censoring settings (672 studies). Score all supported studies. Check the weak-support cases first, the unobserved common cause as a failure condition, and the results with no censoring for equality. Repeat on the [six clinical transfer populations](pfn_cohort_transfer_results_2026-12-19.md) with both the large note reader and the separately encoded series supplied. Keep the same assignments and require reproduction of the original scores. Clinical comparisons use 192 studies, each evaluated on internal and external patients. These are exploratory analyses and the primary [reserved study](pfn_reserved_histories_2026-12-19.md) keeps its original prediction code.

~~~bash
out=lab/reader_work/hybrid_followup
run=(python -m scripts.estimator_lab.hybrid_followup "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key"
"${run[@]}" --frozen "$key" --report "$out/summary"
~~~

The [experimental driver](../scripts/estimator_lab/hybrid_followup.py) substitutes the working response inside a single process for one fit at a time. Run disjoint parts in separate processes. The [tests](../tests/test_hybrid_followup.py) check the equivalence with the original predictor, restoration on failure, the correction for each arm and the rejection of unsupported follow-up.

## Results with the full hybrid

The [fixed comparison](../scripts/estimator_lab/hybrid_followup.py) completed all 672 stress conditions and 192 clinical simulations. The study digest was `92915f7d91cc364b8a57cc9fb3443c7f02af40d646eab64ce51ca6842145e0cb`. In the six external cohorts, the proposed mean correction improved overall CATE, ATE, pooled arm error and grouped calibration compared with the original predictor, including after omitting each cancer. **Calibrating the censoring model accounted for almost all of that improvement.** The bound on the weights and the separate correction for the mean made little difference in these histories.

Each entry is RMSE in percentage points of the restricted time horizon. Arm and calibration pool the two arms.

| External patients | CATE | ATE | Arm | Calibration |
|---|---:|---:|---:|---:|
| Original | 7.033 | 2.408 | 8.332 | 2.711 |
| Calibrated with limit of 20 | 6.922 | 2.264 | 8.250 | 2.658 |
| Calibrated with limit of 5 | 6.922 | 2.264 | 8.250 | 2.658 |
| Limit of 5 with adjustment for arm means | 6.922 | 2.264 | 8.250 | 2.658 |

The first calibration step lowered random-assignment ATE error from 1.616 to 1.416 and selective-assignment error from 2.998 to 2.872. CATE error changed from 6.855 to 6.716 and from 7.206 to 7.121, respectively. The clinical data here are generated records with simulated survival and loss to follow-up.

### Censoring stress test

Each cell gives CATE / ATE RMSE. Each row pools 24 draws, two sample sizes and both allocation policies.

| Loss to follow-up | Original | Calibrated | Lower limit | Lower limit with corrected mean |
|---|---|---|---|---|
| None | 4.32 / 2.10 | 4.32 / 2.10 | 4.32 / 2.10 | 4.32 / 2.10 |
| Depends on arm | 4.71 / 2.37 | 4.62 / 2.35 | 4.62 / 2.35 | 4.62 / 2.35 |
| Simple covariate model | 4.80 / 2.50 | 4.68 / 2.31 | 4.81 / 2.39 | 4.82 / 2.41 |
| Pair of covariates | 4.87 / 2.49 | 4.77 / 2.44 | 4.88 / 2.53 | 4.88 / 2.54 |
| Changes over time | 4.74 / 2.49 | 4.68 / 2.39 | 4.71 / 2.41 | 4.73 / 2.45 |
| Weak support | 5.83 / 3.20 | 5.73 / 3.12 | 5.35 / 2.68 | 5.46 / 2.89 |
| Shared hidden cause | 6.97 / 5.57 | 6.92 / 5.56 | 6.92 / 5.56 | 6.92 / 5.56 |

The primary mean adjustment was unfavorable in the pair case. CATE improved under just one of the 24 omissions there and ATE under none. Calibration with the higher weight limit improved CATE and ATE in all 24 omissions for both the pair and simple covariate scenarios. Conversely the lower limit alone performed best with weak support. No choice resolved the effect of a shared hidden cause.

On this evidence, the most promising general change is to test calibrated censoring with the existing weight limit. The [reserved comparison](pfn_reserved_histories_2026-12-19.md) retains the original estimator as primary. The second, independently drawn follow-up experiment can also test the primary mean adjustment above without substituting one model into the main comparison.
