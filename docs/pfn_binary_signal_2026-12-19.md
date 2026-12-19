# When is there enough information to discover variation in a binary treatment effect?

December 19, 2026 · Scoring diagnostics on synthetic data

An apparently small interaction can be easy to discover if it occurs often, treatment is balanced and it aligns with a well-measured variable. The same number of patients can give little evidence if only a few are informative or the signal is spread across a large set of correlated features. These calculations separate the information in the factual responses from how well a particular search can use it.

All results use the [six transfer populations](pfn_cohort_transfer_results_2026-12-19.md) after the original predictions were archived. The simulation provides the two true risks only to the scoring code. No mapping, coefficients or features selected with the true answers are exported to a predictor. No validation or test cohort from the sealed benchmark enters this work.

## How different is the true population from one with constant benefit?

Fix the study's context patients. Let $p_{ia}$ be the risk for patient $i$ under treatment $a$, $e_i$ the chance of receiving treatment 1 and $d(p,q)$ the relative entropy of two Bernoulli variables. For any constant risk difference $c$ allow a different baseline $b_i$ for every patient. The expected log likelihood ratio against the closest such alternative is

$$
 K=\min_{c,\{b_i\}}\sum_i(1-e_i)d(p_{i0},b_i)+e_i d(p_{i1}, b_i+c).
$$

Both probabilities must be interior. Each summand is weighted by the probability of seeing that outcome. Knowing both potential outcomes for every patient would give a different answer. Baseline risk differences can account for what appears to be an association of a patient's traits with response. Allowing those differences makes it harder to distinguish genuine modification from differences in prognosis.

The [solver](../scripts/estimator_lab/binary_information.py) uses strict convexity in the fitted probabilities. The second derivative for a Bernoulli risk $q$ is $p/q^2+(1-p)/(1-q)^2$. If $g_{ia},h_{ia}$ are the weighted first and second derivatives for the two arms, a feasible Newton step has changes $u_i,u_i+t$ in the two probabilities. Set $u_i=-(g_{i0}+g_{i1}+h_{i1}t)/(h_{i0}+h_{i1})$. Solve the remaining one-dimensional equation $\sum_i [g_{i1}+h_{i1}(u_i+t)]=0$. Shorten the step to stay inside the feasible set and decrease the objective. [Tests](../tests/test_binary_information.py) check the solution against an ordinary numerical optimizer, symmetry on switching arms and zero distance with a constant nonzero treatment effect.

$K$ measures how far apart the distributions are in **expected** natural log likelihood. The computation uses the true probabilities. Actual observations can yield more or less evidence. A large value does not guarantee that a learner can find the unknown direction.

## How much of that information lines up with a single usable interaction?

Let $v_{ia}=p_{ia}(1-p_{ia})$, $\tau_i=p_{i1}-p_{i0}$ and
$$
 I_i=\left(\frac{v_{i1}}{e_i}+\frac{v_{i0}}{1-e_i}\right)^{-1}.
$$
Expand the two divergences to second order and minimize over the baseline changes as above. The result is $2K\approx\sum_i I_i(\tau_i-\bar\tau_I)^2=S^2$, where the bar is an information-weighted mean. This is a local approximation. $S$ is a measure of the signal available if someone already knows the pattern to test.

For a candidate direction $f$, the component of the signal in that direction has magnitude $S|\mathrm{Corr}_I(f,\tau)|$. Search each of the three transformations used in the [product model](pfn_soft_prior_2026-12-19.md), with one, two or three distinct factors. Use the highest component in the context set as a diagnostic of the geometry of the search. Check the signed correlation of that same direction in the external cohort. A maximum chosen using the answers will look good even for many unrelated measurements. The external cohort checks how much of that alignment repeats.

To put the magnitude on a familiar noise scale, generate three independent noise vectors with conditional variance $1/I_i$. Replace $\tau$ in the weighted sum for each candidate with each Gaussian noise vector. Center on the same patients. The resulting normalized score for any one specified direction has variance one. Take the maximum absolute score across the same directions for each draw and report the median of the three maxima. This describes the scale of the search. Three draws are insufficient for significance testing. The treatment estimator can combine many terms and learns the nuisance functions from data, so this score is neither its actual power nor a bound for all methods.

The [scoring pass](../scripts/estimator_lab/transfer_information.py) includes the 192 binary study conditions. The 48 constant-effect or no-effect conditions supply checks on the distance calculation. Use the 144 others to compare the geometry of text alone, dated series alone, both together and the documented measurements. A projection chosen with the answer is used only to quantify alignment. The prediction errors in the report always come from the previously recorded estimator.

~~~bash
python -m scripts.estimator_lab.transfer_information lab/reader_work/information
~~~

## Results

**Three-factor effects had a similar median amount of information in the factual responses as single-factor effects. Much less of it lined up with any one product in the search.** Combining text and dated measurements gave the following results. The first five numeric columns are medians taken separately over the 48 conditions of each order. The last column is the achieved reduction in centered mean squared effect error from the original hybrid.

| Factors in the effect | Distance K, nats | Signal S | Best squared correlation | Best component | Largest noise score | Actual personalization gain |
|---|---:|---:|---:|---:|---:|---:|
| One | 5.08 | 3.19 | .73 | 2.84 | 5.14 | 42.9% |
| Two | 5.30 | 3.24 | .40 | 1.99 | 5.16 | 16.0% |
| Three | 5.37 | 3.33 | .24 | 1.63 | 5.20 | 1.7% |

In the three-factor cases the median signed correlation on external patients was .48. Providing all 70 documented measurements raised the best squared correlation in context to .39, the external correlation to .60, and the gain to 4.7%. A smaller candidate set also reduced the median largest noise score to 4.45. The ideal component exceeded the noise comparison in 1 of 48 conditions with the two readers and 4 of 48 with the documented measurements.

The treatment model can learn shorter patterns without paying the noise cost of selecting among all triples. It also uses priors, alternative regressions and combinations of features. Strong positive gain for one-factor studies is compatible with a median score below the highest noise value in the **entire** search. The best component can depend on any number of measurements up to three, regardless of how the effect was generated.

### Variation across studies matters

For three-factor step functions the median distance to a constant benefit was 11.59 nats. For three-factor smooth surfaces it was 2.31. More flexibility in the search can help only if observations contain enough information to use that flexibility. The 48 conditions with exactly constant differences all had distances below $10^{-12}$.

Here are all 144 varying-effect studies with the combined reader. Classify them by comparing $S$ and the strongest component with the noise maximum in each study. These exploratory strata use knowledge of the answers. They are unavailable to a deployed model.

| Signal relative to the noise comparison | Conditions | Median K | Median best component | Actual personalization gain |
|---|---:|---:|---:|---:|
| Below even with the correct direction | 108 | 3.25 | 1.57 | 1.1% |
| Above with correct direction, below with the best available product | 22 | 22.97 | 4.48 | 19.2% |
| Above with the best available product | 14 | 35.01 | 6.23 | 47.5% |

Contexts ranged from 1,306 to 3,307 patients. Across the 72 designs with varying benefit, median K was 5.39 under random assignment at different treatment rates, 5.09 under selection, and 6.67 in a hypothetical repeat with balanced assignment. These numbers describe how far the factual response distributions are from the closest constant alternative conditional on known covariates. They do not include the additional difficulty of estimating confounders or predicting from a partial chart. It would be premature to use these as a sample size calculation for clinical applications.
