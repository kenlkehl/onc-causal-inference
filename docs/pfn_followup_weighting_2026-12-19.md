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
