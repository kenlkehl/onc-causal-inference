# Comparing two frozen models with one observed outcome per patient

December 19, 2026 · Study design and simulation

Suppose two models give estimated outcomes under each treatment for every participant in a new randomized trial. Can we tell whether one improves treatment decisions? We can test **which predictions have lower squared error** for arm means, treatment effects and several averages. The comparison can be quite noisy. A test of clinical utility also needs the decision rule, harms and costs.

## Why the comparison works

Let \(u_i\) and \(v_i\) be two estimates of a conditional mean \(\mu_i\) for the same person. A positive value of

\[
(v_i-\mu_i)^2-(u_i-\mu_i)^2
=2(u_i-v_i)\left\{\mu_i-(u_i+v_i)/2\right\}
\]

favors \(u\). The unobserved squared truth cancels. This lets us use any unbiased observation of the **mean** on the right. An individual with a treated outcome provides information about the treated mean and another with a control outcome provides information about the control mean. Random allocation with known positive probabilities makes it possible to add their contributions. We never need to impute what would have happened to an individual under the unassigned treatment.

For an arm, set \(w_{ia}=2(u_{ia}-v_{ia})\) for that arm and zero for the other. For benefit, put \(h_i=(u_{i1}-u_{i0})-(v_{i1}-v_{i0})\). Use the two weights \((-2h_i,2h_i)\). Write \(m=(u+v)/2\), choose a frozen anchor \(b\), and let \(p_{ia}\) be the known chance of assignment to arm \(a\). The [audit code](../oci/representation_lab/randomized_audit.py) computes

\[
\widehat G=\frac{1}{n}\sum_i\left[
\sum_a w_{ia}(b_{ia}-m_{ia})+
\frac{w_{iA_i}}{p_{iA_i}}(Y_i-b_{iA_i})
\right].
\]

The default anchor is the midpoint. An anchor estimated independently of trial outcomes can reduce noise without changing the conditional expectation. This quantity measures *the change in mean squared error*. Taking its square root does not give a difference of RMSEs. Changing the group being averaged over changes the estimand.

* Replace \(h_i\) by its sample mean to compare errors in the average effect for these patients.
* Replace \(h_i\) by its deviation from that mean to compare errors in patient-to-patient variation. Against a constant effect, this asks whether the differences predicted between patients improve on no personalization. It is insensitive to error in the population mean.
* Replace the coefficient differences by their means in fixed common groups to compare errors in the group means. For a bin, summing a constant times the individual residuals gives that same constant times the summed residual. Use the same boundaries for both fits. This addresses calibration in the specified groups. A model may have different calibration in groups formed from its own predictions.

The individual effects here are differences of **conditional expectations**. Even in a trial there is no observation of both potential outcomes in a person. This procedure neither recovers that missing pair nor supplies a confidence interval for a specific patient's benefit. Comparisons require the models to target the same population and quantity. More information in one model can change the conditional distribution given that model's features.

## Precision

Condition on the patients, both sets of predictions and the randomization probabilities. With independent assignments and outcomes the variance of the average is the sum of the variances of the random terms divided by \(n^2\). Replacing each variance by its second moment gives an upper bound. The second output of the code is the square root of the corresponding sample quantity. Its **square** is conservative in expectation. It is not a guaranteed bound in each realized trial. Sampling a population of patients, blocked randomization, clustering, adaptive choice of models and fitting on the same outcomes all require separate treatment.

The [simulation](../scripts/estimator_lab/trial_precision.py) can additionally calculate exact conditional means and variances. For patient \(i\), let \(d_i=\sum_a w_{ia}(\mu_{ia}-b_{ia})\). The variance of the random correction for that patient equals

\[
\sum_a \frac{w_{ia}^2}{p_{ia}}
 \{\operatorname{var}(Y_{ia}\mid X_i)+(\mu_{ia}-b_{ia})^2\}-d_i^2.
\]

We verify the calculation by [enumerating an entire small randomized experiment](../tests/test_trial_precision.py), including random outcomes, unequal allocation probabilities, a different anchor and common groups. The [other tests](../tests/test_randomized_audit.py) compare directly with known squared errors. In real data the exact variance is unknown.

## How large are the differences relative to the noise?

Use the external queries in the [transfer studies](pfn_cohort_transfer_results_2026-12-19.md). The comparison reuses saved predictions from studies with either randomized or selected **training** treatment. Test treatment always uses a new independent fair coin. Follow-up through the requested horizon is complete in the test trial. Each patient contributes only their assigned outcome, drawn from the original response model, with the same measurement units, treatment-arm parameters and noise distribution. Follow-up in the training study stays as originally simulated. Thus this isolates the difficulty of evaluation even in a particularly favorable setting.

Compare the archived hybrid with arm averages in the training study, the [combined correction](pfn_adjustment_transfer_2026-12-19.md) with the hybrid, and the [equal blend with the curved regression](pfn_curved_interactions_2026-12-19.md) with the hybrid. Use the original hybrid to define common groups by deciles, keeping ties together. Compute the exact signal and noise for each case and repeat the trial 256 times, sharing draws across all paired comparisons. Verify saved study identities, prediction checksums, original scores and the error decomposition. Report how often the estimated gain has the correct sign. Exclude exact ties from the sign calculation. The same people appear in many settings. The settings are sensitivity analyses, not independent trials.

Run with the two archives present and the historical transfer inputs in their original locations.

~~~bash
python -m scripts.estimator_lab.trial_precision lab/reader_work/random_audit
~~~

## What would be needed for real records?

Keep the audit predictions fixed before accessing the test assignments or outcomes. Prespecify the population, common groups, contrasts, time horizon and a practically important error reduction. Check precision at that scale. A randomized external trial can be restricted to patients supported by both training studies if the target population is redefined explicitly. With an observational test cohort, the randomization argument is unavailable. One would need credible adjustment for assignment, overlap, correct timing, and a separate analysis of sensitivity to unmeasured confounding. For censored survival data one also needs identifiable follow-up, a valid way to score censored observations and an analysis of the added uncertainty. A test assuming complete follow-up cannot verify a censoring correction.

## Results on a test trial of about 500 patients

Each model comparison used either 499 or 500 patients from the new population. Five populations had 500 patients and one had 499. The numbers below are the percentage of simulated trials that identified the direction of the error difference **for that particular case**, whether favorable or unfavorable to the hybrid. Both the notes and time series were available. These proportions describe how reliably we could select a model given the observed outcomes. For example, a value of 71% does not mean that the hybrid was the better model in 71% of cases.

| Comparison with using the two study arm means | Binary | Continuous | Restricted time |
|---|---:|---:|---:|
| Outcome under control | 77.6% | 88.0% | 84.9% |
| Outcome under treatment | 76.8% | 87.2% | 84.8% |
| Patient treatment effect | 70.6% | 78.2% | 76.1% |
| Average treatment effect in these patients | 68.2% | 71.3% | 71.7% |
| Variation in effect across patients | 60.1% | 69.9% | 66.8% |

Mean squared errors favored the hybrid on all five measures for all endpoints when averaged over scenarios. The last row is particularly revealing. In a binary study, getting the average effect right can make an individualized predictor look successful. It is harder to show that the deviations from that average are real. Even restricting to mechanisms with built-in variation, the chance of selecting the better predictor of those deviations was only 62.9%, 76.0% and 72.0%, respectively. Across all binary cases the median absolute difference for personalization was just 0.08 times the standard deviation of the estimated difference.

Closer comparisons were also difficult. For binary outcomes the 50% blend versus the original hybrid was ordered correctly 66.2% of the time for CATE and 59.4% for variation alone. Only 1.6% and 1.0% of those comparisons had a true difference at least 1.96 times the theoretical standard deviation. That threshold describes signal size. It is not a test rejection rate.

As a check, across all nondegenerate comparisons the median ratio of the empirical to the theoretical standard deviation was 0.997. The analogous median for the square root of the second moment bound was 1.007. The numbers are consistent with noise in the outcomes being sufficient to explain the weak discrimination.

A useful next step for a real trial is to calculate the anticipated standard error for **the actual pair of candidate forecasts** and ask whether a difference worth acting on could be resolved. A trial that can distinguish arm forecasts may have little sensitivity to a change in personalization. An inconclusive head-to-head result in that setting cannot establish equivalence.
