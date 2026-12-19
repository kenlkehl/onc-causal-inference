# How much treatment effect variation could a perfect reader find?

[Explore the interactive calculation](treatment_signal.html) by opening the HTML file locally.

Consider a study with **20,000 randomized patients**. The treatment helps some patients by 2.5 percentage points and harms others by 2.5 points. The effect depends on an unknown combination of three of twelve characteristics. Ten clues in the chart each indicate the correct state of a characteristic 67% of the time. Clues are independent conditional on the characteristic. A perfect reader knows exactly which clues go together and how reliable each one is.

In this example, even the best possible estimator can recover **at most 5.1% of the original variation in benefit** on average. There are two separate reasons.

1. Measurement noise obscures the clinical state. Putting the clues together leaves 23.9% of the variation in the conditional effect available from the record. Even a study of unlimited size would face this limit.
2. The finite study also has to discover the treatment rule. Of the variation available, an estimator could recover at most 21.2% on average under the assumptions below. Multiplying these two fractions gives the limit above.

The picture changes when measurement improves or effects are larger. With 74% reliable clues, the chart retains 60.7% of variation. At an effect of ±5 points, a correctly specified ideal estimator could recover **at least 88.9% of that 60.7%**. At 67% reliability and ±10 points, it could recover nearly everything available, which still amounts to less than a quarter of the original variation.

These are finite-sample inequalities for a specific randomized experiment. They give neither a universal minimum cohort size nor a guarantee about clinical data. The calculation grants the estimator extra knowledge solely to illustrate limits. It supplies nothing to the [learned reader](pfn_estimator_unspoken_2026-12-19.md).

## Assumptions and target

Let $K$ independent fair signs represent clinical states $Z_j$. Each has $c$ noisy sign observations. A clue has conditional mean $\lambda Z_j$, so its probability of being correct is $(1+\lambda)/2$. Given the states, all the clues are independent. Let $W$ denote all observed clues and $m_j(W)=E[Z_j\mid W]$. With $b$ positive clues for a state,

$$
m_j(W)=\tanh((2b-c)\operatorname{atanh}(\lambda)).
$$

For a set $S$ of $d$ states write $Z_S=\prod_{j\in S} Z_j$ and $x_S=E[Z_S\mid W]=\prod_{j\in S}m_j$. Distinct products of the same order are orthogonal in population. Their common mean square is $Q=(E[m_j^2])^d$. All calculations below allow exact observations by taking $\lambda=1$ and $Q=1$.

Draw $S$ uniformly among $M={K\choose d}$ subsets and the direction $g$ as a fair sign, once for the study. Assign treatment $A$ by a fair coin. The risk is

$$
P(Y=1\mid A,Z,S,g)=\tfrac12+\tfrac12(2A-1) h g Z_S.
$$

The patient effect given the actual state is $h g Z_S$. Given only the chart the correct effect is $h g x_S$. The variance ratio between these two targets is $Q$. For an independent new patient, measure performance as the expected reduction in squared error relative to always assigning the true population average of zero, divided by the variance of the target. Average over studies, histories, assignments and outcomes.

## Prediction without knowing the relevant combination

Assume the ideal observer knows all details except the identity and direction of the treatment rule. Write $R_i=(2A_i-1)(2Y_i-1)$ and use $P_0$ for a no-effect reference distribution with the same records and independent fair outcomes. The likelihood ratio on $n$ observed patients is

$$
L_{S,g}=\prod_i(1+h g R_i x_S(W_i)).
$$

Let $\pi_{S,g}$ denote the posterior probabilities, $v_S=\pi_{S,+}-\pi_{S,-}$ and $D$ the context. The conditional mean $h\sum_S v_S x_S(W)$ minimizes expected squared error, including among nonlinear or randomized estimators. By orthogonality its fraction of recoverable variation explained is

$$
U=E_D \sum_S v_S^2.
$$

Its fraction of underlying state variation explained is $Q U$. The following bounds apply to $U$. Upper bounds apply to any fit averaged over this distribution. Lower bounds apply to the correctly specified optimal fit.

### Upper bounds

Write $L$ for the average likelihood over the $2M$ states. Multiplying $v_S$ by $L$ gives $(L_{S,+}-L_{S,-})/(2M)$. Since $\|v\|_2\le 1$,

$$
U \le E_0\|Lv\|_2 \le
\sqrt{ E_0\|Lv\|_2^2}
=\sqrt{\frac{(1+h^2 Q)^n-(1-h^2 Q)^n}{2M}}.
$$

Another bound uses $\sum_S v_S^2 \le \max_S (\pi_{S,+}+\pi_{S,-})$. Under $P_0$, the expected maximum of the $M$ direction-averaged likelihoods divided by $M$ can be bounded by an $\ell_t$ norm. For any $t\ge1$, convexity also bounds the moment of a direction-averaged likelihood by the average of its two moments. This gives

$$
U\le M^{1/t-1}
\left(E_W\frac{(1+h x_S)^t+(1-h x_S)^t}{2}\right)^{n/t}.
$$

The [calculator](../scripts/estimator_lab/ideal_power.py) uses a grid of admissible exponents, takes the smaller upper bound, and caps it at one. Expectations are finite sums over binomial counts. These formulas are evaluated in ordinary floating point. The headline upper limits have been rounded up.

### Lower bounds

A constructive check uses the vector $B$ with coordinates $B_S=\sum_i R_i x_S(W_i)/\sqrt Q$. Let $u$ denote the one nonzero signed coefficient indicating the true rule. Then $E[u^\top B]=nh\sqrt Q$ and $E[\|B\|^2]=nM+n(n-1)h^2Q$. The best scalar multiple of $B$ therefore guarantees

$$
U\ge \frac{nh^2Q}{M+(n-1)h^2 Q}.
$$

For stronger signals use $U=E[u^\top v]$. Given the true signed rule $j$, the error $1-u^\top v$ is the posterior mass on other subsets plus twice the mass on the opposite sign of $j$. The expected mass on competitor $l$ is at most

$$
E_0 \frac{L_j L_l}{L_j+L_l}\le\tfrac12 E_0\sqrt{L_j L_l}.
$$

The right side is half the $n$th power of the one-patient affinity. The opposite sign has affinity $a=E\sqrt{1-h^2 x_S^2}$. For different subsets the product signs are independent fair signs conditional on their magnitudes, with arbitrary random signs assigned to zero entries. Averaging the square roots over signs leaves $f(|x_j|) f(|x_l|)$ where $f(x)=(\sqrt{1+hx}+\sqrt{1-hx})/2$. Cauchy–Schwarz bounds this expectation by $E f(|x_S|)^2=(1+a)/2$. Hence

$$
U\ge 1-a^n-(M-1)((1+a)/2)^n.
$$

A wide interval means the bounds are inconclusive. For example, the upper limit of 100% at ±5 points with 67% reliable clues leaves considerable uncertainty. [Small exhaustive tests](../tests/test_estimator_power_bounds.py) integrate every context for several tiny studies to check the bounds.

## Estimating effects without a glossary

The [empirical experiment](../scripts/estimator_lab/hint_power.py) relaxes several of these assumptions. It varies baseline risk from .25 to .75 before adding patient-specific prognostic variation, study-average treatment effects between −.08 and .08, treatment probability from .30 to .70, signs, number of hidden variables (9–16), strength, synonym frequency and number of clues (7–12). One-, two- and three-variable effects and weighted sums of all three have latent standard deviations of 1, 2.5, 5 or 10 percentage points. Constant effects provide a separate specificity check. Each of 36 populations supplies contexts of 4,096 and 20,000 patients and 1,024 new patients at each size. Six repetitions vary treatment, outcome and relevant observations. The six repetitions are separate fits. Populations are the resampling unit.

The model learns the indicators directly from shuffled words as in the [measurement study](pfn_estimator_unspoken_2026-12-19.md). For this diagnostic only, two [sparse regressions](../scripts/estimator_lab/weak_search.py) assume independent randomization and estimate the treatment fraction from the observed data. Both use all single, pair and triple terms. The first thresholds treatment contrasts with a penalty for the number of possible terms of that order. The second uses a continuous weight from an approximate Gaussian spike-and-slab calculation with five coefficient scales. Neither knows the true number of active effects or their magnitude. In each case a single mean effect is fit from the factual responses, and an analogous sparse prognosis fit supplies both arm risks. A constant-effect comparator shares that prognosis fit. The more general adaptive estimator from the measurement study is tested on the first repetition of every design. It does not receive an assignment flag. These are additional diagnostics outside the frozen comparison.

The empirical outcomes have a different law from the ideal-observer calculation. For example, prognostic variation, a nonzero average contrast and changing frequencies alter the distribution of the score. A direct numerical comparison to the ideal bounds as though they applied to the same experiment would be misleading.

## What happened as the effect size changed

In these studies the effect varied symmetrically around the study's mean for a single hidden interaction. At a magnitude of 2.5 percentage points, one subgroup's effect exceeds the mean by 2.5 points and the other subgroup's falls short by 2.5 points. Only the noisy record is observed. The true standard deviation of the effect **given the record** is about 1.85 points for the three-way interaction at that magnitude.

The table shows the percentage reduction in centered squared error compared with assigning everyone the same benefit. A negative number means the predicted differences made matters worse. Each cell uses 216 fitted studies across 36 independent populations. The constant comparator and both original searches were specified before seeing these results. I added the hierarchical shrinkage experiment after seeing that both original search rules overpredicted small differences.

| Patients | True magnitude | Hard search | Soft search | Hierarchical, 50% null component | Hierarchical, 90% null component |
|---:|---:|---:|---:|---:|---:|
| 4,096 | ±1 point | −222.8% | −255.3% | −32.6% | −7.0% |
| 4,096 | ±2.5 points | −37.6% | −38.7% | −3.8% | −0.3% |
| 4,096 | ±5 points | −1.4% | 9.2% | 8.0% | 3.7% |
| 4,096 | ±10 points | 74.8% | 78.2% | 71.3% | 63.5% |
| 20,000 | ±1 point | −29.4% | −35.5% | −0.8% | 0.0% |
| 20,000 | ±2.5 points | 9.8% | 22.4% | 12.9% | 6.5% |
| 20,000 | ±5 points | 79.2% | 83.1% | 77.3% | 71.5% |
| 20,000 | ±10 points | 96.7% | 96.7% | 96.4% | 95.9% |

Large negative percentages in the first row reflect a small denominator. For 4,096 patients at ±1 point the soft rule had CATE RMSE 2.00 points and average-effect RMSE 1.44 points. The 50% hierarchical rule had errors 1.67 and 1.44 points. With 20,000 patients the respective errors were 1.10 and .68 points versus 1.01 and .68 points. Both methods estimate a common average separately.

For the soft rule at 20,000, 95% population bootstrap intervals for the gain are **15.2–28.5%** at ±2.5 points and **76.2–87.8%** at ±5 points. The record retains about 55% of underlying three-way variation on average in these studies. At ±5 points, the soft rule recovers about **46% of the variation between the underlying patients** when scored directly against their hidden states. This is why it matters what the target conditions on.

### Why the new shrinkage rule behaves differently

The [hierarchical rule](../scripts/estimator_lab/sparse_pool.py) assigns prior mass to a study with no effect modification. In the other component, each product's prior odds are $s/(D M_d)$, where $M_d$ is the number of terms of its order and $D$ is the number of orders present. The study-wide density parameter $s$ takes values .10, .45, 1.5 and 4 with probabilities .20, .40, .30 and .10. This component also allows no active terms.

For estimated coefficient $b_j$ and estimated variance $v_j$, let $B_j$ be the ratio of the normal density averaged over the five nonzero coefficient scales to the density at the null. Let $o_j(s)$ be the prior odds above. Under the working independence model, the likelihood of a whole study relative to no variation is

$$
L(s)=\prod_j \frac{1+o_j(s) B_j}{1+o_j(s)}.
$$

Weight every density by its posterior probability using this study-level likelihood. At each density the conditional probability of including term $j$ is $o_j(s)B_j/(1+o_j(s)B_j)$. The extra null component gives every term zero weight. Unlike the first soft search, the strength of evidence in other terms now influences how much to shrink a given contrast. These are approximate probabilities under the assumed normal model.

For constant effects, the soft rule generated 1.15 points of spurious patient variation at 4,096 and .50 at 20,000. The 50% hierarchical rule reduced those values to .37 and .10. The 90% rule produced .15 and .02. With 99% mass on the null component, the figures were .02 and less than .01. At 20,000 that more conservative rule recovered just 3.0% of the signal for ±2.5 points and 64.0% for ±5 points. **Protection against false variation has a real price.**

The number of interacting characteristics matters too. At 20,000 patients and a magnitude of 5 points, the 50% rule recovered 93.0%, 87.9% and 77.3% for a single trait, a pair and a triple respectively. For the sum of three effects at the same total latent standard deviation it recovered 65.4%. There is no single sample-size threshold for learning treatment effects.

None of the search rules receives the true magnitude or order of the interaction. These diagnostics require randomization and do not replace the main observational model. The empirical comparison is developmental and reuses the same records to compare shrinkage settings.

## Reproduce the diagnostic

Open the [interactive calculation](treatment_signal.html) locally to vary the number of patients, strength, interaction order and measurement reliability. The script runs entirely in the browser. The test suite compares 288 settings against the Python calculations when Node is available.

~~~bash
mkdir -p lab
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.estimator_lab.ideal_power lab/ideal_clues.csv
python -m scripts.estimator_lab.hint_power 0
python -m scripts.estimator_lab.hint_power 0 --pooled --root lab/pool_power
python -m scripts.estimator_lab.power_report lab/all_power --pooled lab/pool_power
~~~

The output includes all three shrinkage settings, separate arm errors and calibration, uncertainty from resampling the 36 groups, comparisons by clue strength and the matched first repetition with the adaptive regression.
