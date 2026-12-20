# Does a treatment score put the right patients first?

December 20, 2026 · Validation with one observed outcome per participant

Suppose a model predicts which patients gain the most days alive from receiving treatment B instead of A. A randomized trial can tell us whether the patients at the top of this list gain more days **on average** than the patients at the bottom. Each patient contributes only the outcome observed under their assigned treatment. Even a very large trial would leave the other outcome for each individual unknown.

This [analysis](../scripts/estimator_lab/rank_trial.py) checks the ordering, the size of the differences it predicts, and the implications of using the ranking for allocation. For calibration of each arm and comparisons of mean squared error, use the complementary [paired error analysis](pfn_randomized_audit_2026-12-19.md).

## When the calculation applies

1. Fix model weights, inputs, forecast calibration, patient inclusion, treatment definitions, time zero, direction of improvement, endpoint, horizon and decision rules before looking at the evaluation assignments or outcomes. Derive both predictions from information available at the treatment decision. Evaluation patients are independent of training and tuning.
2. Include the whole independent validation sample. Assume independent participants, no interference, independent Bernoulli assignment at known probabilities strictly between zero and one, and outcomes corresponding to the assigned treatments. The calculation allows different probabilities for different people. Matching, fixed block sizes, cluster assignment or nonrandom treatment selection require their own analysis. Feeding a propensity model into this command does not justify a causal interpretation in an observational cohort.
3. Use the assigned arm. With crossover, this evaluates the effect of assignment. Measure the chosen endpoint consistently in both arms. For binary and continuous endpoints the outcome must be observed. Restricted mean survival time (RMST) permits early right censoring by enclosing all compatible completions. This can be uninformative when many patients lack follow-up.

## What to look at

Two arm forecasts give an estimated benefit score, reversed if a smaller response is better. Higher score always indicates greater expected benefit from assignment to arm 1. Results use the original outcome units. Multiply a binary contrast by 100 to read it in percentage points.

* **Rank** averages the true benefit difference between two patients ordered by the model, counting ties as zero, then divides by two. The pairs include all ordered draws with replacement from the study. It is positive when the model tends to place larger benefits first. It does not report a proportion of pairs ordered correctly.
* **Fifth contrast** compares mean benefit among the top 20% with mean benefit among the bottom 20%. The **half contrast** uses the top and bottom halves. A model that halves every predicted effect can have the same ordering and different calibration.
* **Fifth allocation** estimates the change in mean outcome across everyone when giving arm 1 to the top 20%, relative to assigning it uniformly at the same rate. The analogous calculation at 50% is one quarter of the half contrast. A one-point fifth allocation gain amounts to one additional favorable outcome per 100 people, on average across the full group.
* **Threshold allocation** asks whether using arm 1 above a prespecified benefit threshold would beat assigning it uniformly at the same rate. This measures value from selecting patients. It leaves the overall treatment rate unchanged in expectation. The two models can select different rates, so their difference compares their gains over their own rate-matched controls.

Ties at a quota boundary receive fractional weight, equally across the tie. A constant ranking consequently gets zero for every ranking contrast. For the threshold policy, assignment must be strictly above the threshold.

The output reports each result in the candidate, the optional reference, and the direct paired difference, candidate minus reference. Positive paired values favor the candidate. A paired result uses both rankings on the **same assignments and patients**. Subtracting the margins of separate intervals would usually waste information.

## Why this works

Condition on the evaluation patients and the forecasts for all of them. Let $s_i$ be a predicted benefit and let $d_i=\mu_{i1}-\mu_{i0}$ be the true conditional mean difference. Each requested quantity can be written as $n^{-1}\sum_i w_i d_i$. Reverse the sign of the weights when lower outcomes are better.

For the rank measure, $w_i$ equals the fraction strictly below $s_i$ minus the fraction strictly above it. Interchanging the indices in half of the sum gives

$$
\frac1n\sum_i w_i d_i=\frac{1}{2n^2}\sum_{ij}\mathrm{sign}(s_i-s_j)(d_i-d_j).
$$

For a top fraction $q$ let $h_i$ denote that patient's probability of selection including fractional ties. Define $\ell_i$ analogously for the bottom. The comparison weights are $(h_i-\ell_i)/q$ and the allocation weights are $h_i-q$. Each set of weights sums to zero. A common benefit therefore cannot generate a positive population contrast.

Use fixed arm forecasts $b_{ia}$ to reduce noise. These are the candidate forecasts, or the average of both models when comparing them. Let $p_i$ be the probability of treatment 1. For the observed assignment $A_i$ and outcome $Y_i$, substitute

$$
\tilde d_i=b_{i1}-b_{i0}
+\frac{A_i}{p_i}(Y_i-b_{i1})
-\frac{1-A_i}{1-p_i}(Y_i-b_{i0}).
$$

Randomization implies that each weighted residual has expectation $\mu_{ia}-b_{ia}$. Thus the substituted difference is unbiased even if both forecasts are biased. Use the difference of the two models' weights to compare rankings. The individual terms can be very noisy, and one term on its own should never be read as the benefit for that person.

For complete observations, the reported standard error uses the sample variance of the random correction divided by $n$. Its square is conservative in expectation conditional on all patients, because variation of the conditional means can also contribute. This standard error by itself gives no finite-sample guarantee.

## What uncertainty does the interval cover?

The 95% bounds cover all the reported contrasts **together for a single invocation**, including paired differences. They concern expected benefit in the enrolled set, conditional on the covariates, the forecast rules and the list of patients. They exclude uncertainty from changing the target population or choosing the model on the evaluation trial. The calculations do not supply confidence intervals for an individual patient's effect.

Binary outcomes and restricted times have fixed ranges. For a bounded continuous endpoint, specify its genuine limits in advance. For other continuous endpoints the report omits the finite-sample interval. A sample minimum and maximum cannot serve as advance limits.

For each contrast, write the random part of the estimator as the mean of independent signed corrections $D_i$. Derive their ranges $[a_i,b_i]$ from the known probabilities, predeclared outcome limits, weights and forecasts, considering both arms. Consider positive $\lambda$ small enough that every $1+\lambda D_i$ is nonnegative. At $m=n^{-1}\sum_i E[D_i]$,

$$
E\left[\exp(-n\lambda m)\prod_i(1+\lambda D_i)\right]
=\exp(-n\lambda m)\prod_i(1+\lambda E[D_i])\le1.
$$

Average these quantities over 13 fixed values of $\lambda$. A value of the average exceeding $1/\delta$ happens with probability at most $\delta$ at the correct $m$. It decreases with $m$, so solve for the lower confidence limit. Repeat with opposite signs for the upper limit. The grid is logarithmic, from $0.4/\sqrt{n}$ to 0.9 after scaling by the largest possible negative correction. With no possible negative value, zero is a valid lower limit. This requires no common mean across participants.

Also compute the one-sided Hoeffding limit with radius $\sqrt{\frac12\log(1/\delta)\sum_i (b_i-a_i)^2}/n$ in each direction. Intersect both methods and the logical range. For $K$ reported quantities allocate $\delta=.05/(4K)$ to each bound in each direction, so the union bound controls the chance of any missed target. The [implementation](../scripts/estimator_lab/rank_bounds.py) falls back to the entire feasible range if a numerical or sampling discrepancy produces an empty intersection.

For an RMST outcome censored before the horizon, the unobserved restricted time lies between the observed follow-up and the horizon. Each signed contribution uses its more conservative completion at each end. Both lower bound formulas are increasing in every signed observation, and the corresponding upper bounds have the same monotonicity. Taking these worst cases can only widen the interval. The output separates the range of **possible point estimates given follow-up** from the wider uncertainty bounds and omits the point estimate when completions disagree.

## Running it

The prediction file is a JSON object with an endpoint, a horizon (null outside RMST), and a list of patients with unique identifiers and two expected outcomes. Use the same patient IDs in the line-delimited outcome file. Here are two illustrative records.

~~~json
{"endpoint":"binary","horizon":null,"patients":[{"id":"a","mu0":0.23,"mu1":0.34},{"id":"b","mu0":0.44,"mu1":0.48}]}
~~~

~~~json
{"id":"a","treatment":1,"probability":0.5,"y":1}
{"id":"b","treatment":0,"probability":0.6,"y":0}
~~~

Patient order can differ. Under survival, include an event field in every outcome record, with 1 for an event and 0 for censoring. Express follow-up and predictions in the same units. For the example command the outcome is favorable. Use the lower option for adverse outcomes.

~~~bash
python -m scripts.estimator_lab.rank_trial predictions.json trial.jsonl ranked.json \
    --better higher --independent-randomization
~~~

To compare a second frozen model add the reference option with its forecast filename. The bounds option accepts two numbers for a bounded continuous response. The threshold option accepts a fixed benefit threshold in outcome units. The destination must be new. The output contains aggregate results only.

[Unit tests](../tests/test_rank_trial.py) enumerate all assignments in a seven-person example with unequal probabilities and check both rankings and their differences against known targets. Further [tests](../tests/test_rank_bounds.py) cover the inversion, handling of ties, conservative completion and range calculation.

## Measuring precision before relying on the ranking

The [binary example](../scripts/estimator_lab/rank_resolution.py) holds a deliberately miscalibrated forecast fixed. A clinical attribute $x$ is evenly spaced from −1 to 1. The predicted benefit is $.02+.06x$, so the ordering is identical for everyone across the three designs. The true benefit is $.02+ax$ with $a$ equal to 0, .03 or .12. At .12, the range of benefit goes from about ten points of harm to fourteen points of benefit. The forecast gets the ranking right but predicts only half the variation. Baseline risk also varies. We simulate 256 independent validation trials for each cohort size and value of $a$.

A second [precision analysis](../scripts/estimator_lab/crossover_audit.py) uses the [transport study](pfn_transporting_curves_2026-12-20.md). Take the 499 or 500 destination patients and compare the equal blend with the base reader. Each person receives a fresh Bernoulli assignment with equal probability and a single response generated with the corresponding arm mean. Binary responses are Bernoulli. Continuous response noise is Gaussian with the simulation noise unit as its standard deviation. The restricted time equals the horizon with probability 40% of the horizon-normalized mean and otherwise follows a scaled beta distribution with concentration five and a conditional mean that preserves the target. This assessment treats the validation endpoint as completely observed. Early right censoring would add uncertainty.

The simulation checks the estimator against the following conditional variance formula for equal allocation. Put $u_{ia}=\mu_{ia}-b_{ia}$ and let $v_{ia}$ be the outcome variance under arm $a$. The variance of the audited ranking contrast is

$$
\frac1{n^2}\sum_i w_i^2\left[2\sum_{a=0}^1(v_{ia}+u_{ia}^2)-(u_{i1}-u_{i0})^2\right].
$$

Each correction contributes a squared coefficient of four when its arm is selected, with probability one half. Subtracting the square of the expectation gives the bracketed expression. The [simulation checks](../tests/test_crossover_audit.py) verify both moments for all three outcome types. A trial of a given size can resolve a broad difference between the highest and lowest scores yet struggle to distinguish two similar rankings.

~~~bash
d=lab/reader_work/transport_paths
python -m scripts.estimator_lab.rank_resolution "$d/rank_trial"
python -m scripts.estimator_lab.crossover_audit "$d" --frozen "$key"
~~~

Use the same frozen identifier as for the forecast study. The full intervals for each model comparison use the first random draw. The 256 replicates estimate correct sign frequencies relative to the known target, excluding contrasts whose target is effectively zero. The larger experiment is a sensitivity analysis of precision for these particular populations and assignment mechanisms. No predictions are fitted to validation responses.

## How easily could an ideal ordering be detected?

Even an ideal ordering can be hard to verify in a single trial. With 500 participants, a true 4.8 percentage point difference in benefit between the highest and lowest fifths produced the right sign 65% of the time. With 20,000 participants it reached 98%. The **simultaneous finite-sample interval** excluded zero in the positive direction in only 5% of those larger trials. Requiring strong protection across five contrasts is expensive. A positive estimate is a much weaker criterion.

For a larger 19.2-point difference, 4,000 validation patients gave the right sign in every repetition. The simultaneous interval excluded zero in 46% of them. Using every patient's rank had greater sensitivity in this example with a linear effect. When effects were constant, simultaneous coverage of all five null targets was at least 99.6% at each sample size. These are conservative intervals. Their detection percentages should not be used to rule out designs based on a single prespecified contrast or a justified asymptotic analysis.

All numbers except sample size and frequencies are in percentage points. The two scenarios have the same predictor. Differing true effects produce different rank and fifth targets. SE is the exact conditional standard error of one trial. Positive counts point estimates above zero. Clear counts lower bounds above zero. Half-width is the median distance between interval endpoints divided by two. Coverage checks all five intervals together.

| Statistic | Participants | True | SE | Positive | Clear | Half-width | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rank | 500 | 1.00 | 2.49 | 66.4% | 0.0% | 10.06 | 100.0% |
| Fifths | 500 | 4.80 | 13.64 | 65.2% | 0.0% | 55.49 | 100.0% |
| Rank | 500 | 4.00 | 2.48 | 92.6% | 0.4% | 10.03 | 100.0% |
| Fifths | 500 | 19.20 | 13.58 | 92.6% | 0.4% | 55.36 | 100.0% |
| Rank | 4,000 | 1.00 | 0.88 | 89.5% | 0.8% | 3.56 | 100.0% |
| Fifths | 4,000 | 4.80 | 4.83 | 85.2% | 0.8% | 19.49 | 100.0% |
| Rank | 4,000 | 4.00 | 0.88 | 100.0% | 71.5% | 3.54 | 100.0% |
| Fifths | 4,000 | 19.20 | 4.81 | 100.0% | 46.1% | 19.41 | 100.0% |
| Rank | 20,000 | 1.00 | 0.39 | 98.8% | 7.4% | 1.60 | 100.0% |
| Fifths | 20,000 | 4.80 | 2.16 | 97.7% | 5.1% | 8.75 | 100.0% |
| Rank | 20,000 | 4.00 | 0.39 | 100.0% | 100.0% | 1.59 | 99.6% |
| Fifths | 20,000 | 19.20 | 2.15 | 100.0% | 100.0% | 8.72 | 99.6% |

This example establishes how the test behaves for a known ranking under one risk and outcome model. It gives no estimate of how often a learned model will rank patients correctly in a new clinical study.
