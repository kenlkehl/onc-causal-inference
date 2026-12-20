# Would a small group with a different treatment response be missed?

December 20, 2026 · Exploratory studies on unsealed synthetic data

Suppose 5% of patients benefit by 30 percentage points and the rest see no change in risk. Giving everyone the correct average benefit of 1.5 points produces a study-wide CATE error of 6.54 points. In the subgroup, the same prediction misses by 28.5 points. The study average alone does little to tell us how useful a model is for these patients.

We test whether explicitly looking for such a group can help the existing treatment model. The subgroup definition is unknown to the estimator. It may depend on up to three variables that are easy to observe in a table or hard to separate in an embedding. The true response can also be exactly constant, or can vary in a different way.

## How an imperfect reader affects this problem

Let $G$ be the indicator for the subgroup, $p$ its prevalence and $d=b+\Delta G$ the individual benefit. If $Z$ denotes all the information available for a new patient, the optimal prediction under squared loss is $b+\Delta E[G\mid Z]$. The fraction of variation it recovers is

$$
\frac{\operatorname{Var}(E[G\mid Z])}{p(1-p)}.
$$

This is an upper bound for a predictor on those inputs when the target is the benefit at the underlying patient state. It assumes the population distribution is known. For a single binary report with sensitivity $s$ and false positive rate $f$, write $q=sp+f(1-p)$. The fraction is $p(1-p)(s-f)^2/[q(1-q)]$. This follows by computing the covariance between the report and membership. With a binary report the conditional mean is linear in the report.

At 5% prevalence a report with 90% sensitivity and 90% specificity leaves at most **25%** of the variation recoverable. Improving specificity to 98% raises that to about **61%**. Extra measurements can improve these figures. The calculation demonstrates how a small error in reading a common negative finding can matter. It says nothing about how sensitive or specific an actual model is.

Even with perfect measurements, the study has to supply evidence for a contrast. In a simple trial with treatment probability $e$, common residual variance $\sigma^2$ and a known group, the standard error of a difference of treatment effects is approximately

$$
\sigma / \sqrt{n e(1-e)p(1-p)}.
$$

With 4,096 balanced assignments, 5% prevalence and a binary response variance of .25 this is about 7.2 percentage points. Searching many candidate groups is a harder problem. This benchmark assumes away errors in prognosis and treatment assignment. It is separate from the [likelihood diagnostic](pfn_binary_signal_2026-12-19.md) computed for each simulated binary study after prediction.

## A search over partitions

Use the [frozen hybrid](pfn_estimator_training_2026-12-18.md) to estimate the average level of each arm and the differences in prognosis across patients. Consider replacing the variation in benefit with a regression on an unknown subgroup. The [search](../oci/representation_lab/thresholds.py) uses measurements from the study context to learn decision thresholds. The input for a patient can be a measurement or a coordinate of a learned representation. Impute missing values with their context medians, add varying missingness indicators and drop constant columns. Include the following possibilities.

| Size | Quantiles tested for each feature | Membership functions |
|---|---|---|
| One | 1/16, 1/8, 1/4, 1/2, 3/4, 7/8, 15/16 | One side of the threshold |
| Two | 1/4, 1/2, 3/4 | Four possible joint cells and the split by the product of signs |
| Three | 1/2 | Eight joint cells and the split by the product of signs |

Choose the attainable fraction closest to each quantile, keeping ties together. Duplicate splits keep their mass in the prior. All feature combinations on this grid enter, including those with no marginal signal. There is only one varying component per candidate model. An individual function need not correspond to any biological variable. The grid omits many possible thresholds and has no way to undo an arbitrary rotation.

For a study row let $r$ be the residual of treatment on the measured inputs and $u$ the residual of the observed response. Use the same [cross-fitted nuisance fits](../oci/estimator_lab/adjustment.py) as the original hybrid. For restricted mean survival time use its standard censoring adjustment and work in fractions of the horizon. The censoring step and cross-fitted regressions have different estimation errors. The working regression relies on the quality of both. Causal interpretation requires exchangeability, adequate overlap and, for survival, adequate and conditionally independent follow-up. An undetected common cause can mimic a real treatment interaction.

Fit the residual regression $u=r(c+\beta B)+\epsilon$ for a binary candidate $B$, eliminating the intercept coefficient $c$ first. With $W=\sum r^2$, $a=\sum ru/W$, $z_i=r_i(u_i-r_i a)$ and $h=\sum B_i r_i^2/W$, its score and information before scaling by noise are

$$
S=\sum B_i z_i,\qquad I=W h(1-h).
$$

The average residual noise estimate is $v_0=\sum z_i^2/W$. To allow differing noise in the subgroup, use $v=\max(0.5v_0,(\sum z_i^2(B_i-h)^2+8v_0)/(I+8))$. The added eight information units are a stabilizer chosen in advance. Return the candidate's mass to the common-effect model if either treatment has fewer than five people inside or outside the group, or if $I\le .5$.

Use a zero-centered normal prior on $\beta$ with standard deviation $s$. Treating $S$ as normal with mean $I\beta$ and variance $Iv$ yields

$$
E[\beta\mid S,B,s]=\frac{s^2 S}{v+Is^2},\qquad
\log BF=-\frac12\log(1+Is^2/v)+\frac{S E[\beta\mid S,B,s]}{2v}.
$$

Average over three prior scales of .15, .40 and .80 times the standard deviation of the working response. Give a common effect half the mass. In the remaining half give one, two and three features weights .40, .35 and .25. Divide that weight equally among all choices of variables and thresholds of the same order. When there are multiple features give the individual cells 65% of the mass collectively and the product of signs 35%. Accumulate the conditional means using weights proportional to prior mass times the working Bayes factor. These are working scores, with estimated noise, approximate residuals and a restricted function library. Their normalized weights are not calibrated probabilities that a clinical subgroup exists.

The GPU implementation uses sums of products of signs. For example, the indicator for the high, low, high combination is $(1+x_1)(1-x_2)(1+x_3)/8$ for signs $x_j$. Apply these expansions to the sufficient statistics in blocks, and multiply the fitted coefficients back through the same basis for prediction. No patient by subgroup matrix is required. [Tests](../tests/test_thresholds.py) compare against direct enumeration in small samples, including missing observations and changes in the query batch.

## How the search enters the treatment model

The main [comparison](../oci/representation_lab/group_effect.py) is the hybrid against a version that can use the new search when the working evidence is strong. If $P$ is the total weight on eligible partitions, the weight given to the search is $\max(0,(P-.80)/.20)$, capped at one. This rule can make the model more confident in a false interaction when a prognostic effect was missed. Compare to replacing the variation outright, a half blend and a common difference. Include simple observed arm means. The primary method name in the archive is `guarded`.

For each estimate keep the hybrid's midpoint predictions and the mean of each arm across its fixed context anchors. For bounded outcomes use the [joint bounds](pfn_absolute_risk_2026-12-20.md) so these constraints remain feasible. They can move individual midpoint predictions. Predictions on new patients remain free to change their overall mean. [Tests](../tests/test_group_effect.py) check agreement with the original hybrid, invariance to time units and isolation of the prediction patients.

## Evaluation design

The [simulator](../scripts/estimator_lab/group_design.py) generates a rare group determined by one, two or three variables. Each member must meet every requirement. The requested marginal cutoffs vary continuously in the design. Require 4% to 17% joint prevalence in context and require each condition to matter. No condition in a pair or triple can hold for more than 82% of people. In the other studies generate zero effect, common nonzero effect, a split on the product of three signs or a smooth function of three variables. Draw the effect direction, size, study average, prognostic effects and allocation model. Use the same patient state and law for each pair of observational and randomized conditions.

* **Measurements.** Twelve populations with 78 mildly correlated measurements each. Compare a shuffled table with the identical information standardized and rotated across all dimensions. Use the first 4,096 or all 16,384 context patients. Predict the same 1,024 new patients. The simulation uses the larger group to set its cutoffs and means. The observer uses only the requested context size. Six populations use binary variables for the subgroups and six use graded measurements.
* **Clinical records.** Six familiar development populations. Test two independent designs per population, one using binary measurements and one using graded measurements for the subgroups. Include 4,096 context patients and 512 prediction patients per population. Compare all 78 variables, the 144-coordinate neural and local reader, the same reader plus the full PFN number channel, the same reader plus the dated series, and a reader combining local phrases with [grouped expressions](pfn_context_language_2026-12-20.md) without historical treatment labels. The prognosis and assignment models can depend on either kind of variable. The choice of which variables matter has no dependence on their recovery in the text. A missing value corresponds to the neutral rank in the simulator.
* **Prognosis and treatment.** The selected-treatment policy and prognosis both depend on the rare pair, even when treatment benefit is constant. They also share other risk factors. The assignment probabilities lie between .04 and .96. Randomized allocation uses the same expected marginal prevalence. No estimator receives the policy or assignment probabilities.
* **Outcomes.** For group membership $G$, set the difference to a common level plus $\Delta(G-\bar G)$ where the bar is the full context average. For binary risk and fractions of restricted survival time, the magnitude of $\Delta$ ranges from .09 to .19 or from .25 to .38. The average lies between −.075 and .075. The midpoint stays inside a fixed corridor to ensure feasible outcomes. For continuous outcomes, multiply the differences by 3.4 noise units. Use heteroscedastic errors, sometimes with heavy tails. Simulate [survival times in two intervals](pfn_reserved_histories_2026-12-19.md) with horizons ranging from 180 to 1,825 days, allowing differential censoring. Check follow-up support before any fit.

The [study driver](../scripts/estimator_lab/group_studies.py) records source, reader and model hashes and checks pairing across fits. It passes only the measured inputs, factual treatment and outcome to each model. [Verification](../tests/test_group_studies.py) covers recoding the simulation targets and checking for an effect on estimator inputs.

Evaluate CATE root mean squared error over the three uncommon-group mechanisms first. Report errors inside and outside each group, the average estimated separation in the direction of the true gap and the fraction of that separation recovered. The latter can exceed one or be negative. In the archive the average regret assumes a higher mean response is preferable, splitting ties equally. Inspect error in the study average, arm calibration, the spread of predictions on constant effects and behavior on the other effects. Each condition has equal weight in a summary and each subgroup-specific error gives equal weight to each contributing condition. The same people appear in many conditions. A large number of fitted models does not imply many independent samples.

### Reproduction

Use the prepared development representations. Lock each panel before evaluation. Different workers may split the indices and outcomes.

~~~bash
for panel in vectors clinical; do
    d="lab/reader_work/group_$panel"
    study=(python -m scripts.estimator_lab.group_studies "$panel" "$d")
    key=$("${study[@]}")
    if [[ $panel == vectors ]]; then ids=({0..11}); else ids=({0..5}); fi
    "${study[@]}" --frozen "$key" --indices "${ids[@]}"
    "${study[@]}" --frozen "$key" --report "$d/summary"
done
~~~
