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
