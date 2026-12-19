# What would a perfect learner do with 500 candidate measurements?

**At 20,000 patients, reliable measurements make the difference between nearly solving the problem and barely detecting any useful variation.** This is a mathematical example. It sets limits on how much anyone can expect to recover in one deliberately difficult situation. The error percentages in the example are assumptions about hypothetical measurements. They have not been measured for the clinical text reader.

[Explore the effects of sample size, interaction order and measurement errors](interaction_limits.html)

## An example where knowing the treatment mechanism would matter

Suppose treatment is randomized with equal probability. Patients have 500 independent binary characteristics, each equally likely to be positive or negative. The effect on the probability of response is **+5 percentage points** for half the patients and **−5 points** for the rest. The difference depends on the product of three unknown characteristics coded as signs. None is predictive of benefit on its own, even with unlimited data. Neither is any pair. The average response over the two possible treatments is 50% for each patient.

A learner knows this description, including the effect size, and the measurement error rate. It does not know which three features matter or the direction of benefit. Give equal probability to every triple and both directions. This is favorable information about the family of mechanisms. To perform well the model still has to recognize the right pattern among 20,708,500 possible triples.

Use mean squared error for the **underlying patient effect**. Predicting the correct average of zero for every patient makes an error of five points in root mean square. The gain below is the percentage reduction in *squared* error relative to that prediction. It averages over the hidden mechanism, the training observations and fresh patients. The lower and upper limits enclose the best possible average performance in this experiment. The numbers are rounded.

| Independent probability of misreading each characteristic | Best gain at 20,000 patients | Best possible even with the correct triple and direction |
|---:|---:|---:|
| 0% | 89.7–91.6% | 100% |
| 5% | 11.9–12.8% | 53.1% |
| 10% | 0.093–0.096% | 26.2% |

Two things happen when the record becomes less reliable. Even if the clinical mechanism were known, a new patient's group could be misclassified. In addition, association with the recorded group weakens in the training data. At 5% measurement error a true five-point effect looks like a 3.645-point effect in recorded groups. Recognizing the right triple becomes difficult against millions of competitors. Even with perfect measurements, reducing the true effect magnitude from five points to three brings the best possible gain down to **3.2–3.4%**.

This is an average-case upper bound for a specified family. It applies to any learner given the stated observations, including a pretrained learner with independent prior data. Prior information about **which specific factors matter in this population** could change it. Correlated clinical measurements, asymmetric errors, prognostic markers that point toward the modifiers, larger effects, unequal assignment or a different risk midpoint also change the problem.

## Can one method handle unknown order and magnitude?

Consider a second population of studies. One quarter have no effect. Among the remainder, one, two and three interacting characteristics are equally likely. Draw an effect magnitude of 2, 5, 8, 12 or 16 points with equal probability. Independently draw a misreading rate of 0%, 5% or 10%. Both directions are equally likely. The learner knows this **distribution**. No label discloses which law was chosen. These choices illustrate a range of effects and do not represent a fitted oncology prior.

An [implementable predictor](../scripts/estimator_lab/sign_ideal.py) integrates over all these possibilities. At 20,000 patients and 500 columns the bounds put its gain at **67.95–67.97%**, close to the 70.10% measurement ceiling on the mixture. At 4,096 patients its gain falls to **53.1–53.2%**. These are ratios of average errors across studies. Large effects carry more weight because they contribute more variation. This does not imply dependable recovery of small interactions. For instance, large well-measured effects make the mixed result look good even when the three-point example remains essentially unsolved.

The predictor uses the product of randomized assignment sign and binary outcome sign. It works under an arbitrary risk midpoint that can vary between patients and studies, subject to valid probabilities. Its gain as an estimator based on that product is unchanged. The universal upper bound on performance using the full observations is for the 50% midpoint only. A different midpoint can offer additional information. The predictor estimates **the contrast alone**. Observational assignment, unequal treatment probabilities and estimation of arm means require more. This is a comparison for the general estimator, with no proposed use in clinical decisions.

### What if the effect is small and the model needs to work that out too?

Keep the five-point effect from the first example. Give the learner the broad mixture of possibilities in the preceding section. The table bounds this specific predictor's average gain **within each setting**, using the same 500 measured signs, 20,000 patients and random assignment.

| Factors in the product | Perfect measurements | 5% errors | 10% errors |
|---|---:|---:|---:|
| One | 97.8–97.9% | 77.4–77.8% | 55.5–56.4% |
| Two | 93.3–93.9% | 40.3–42.3% | 7.3–9.1% |
| Three | 77.6–79.3% | 6.7–8.4% | −1.5 to −0.2% |

A predictor can be optimal averaged over its prior and worse than predicting no personalization for some of its mechanisms. The [mathematical comparison with unknown rotations](pfn_estimator_geometry_2026-12-18.md) covers an additional difficulty. Even perfectly preserved information can be difficult to use when the factors remain distributed across unknown directions.

## How to calculate the limits

### The outcome and measurement model

For patient $i$ let the true factors $X_{ij}$ be independent fair signs. Suppress $i$ where clear. Draw a single subset $S$ of order $k$ and a sign $s$ for the study. Write $f_S(x)=\prod_{j\in S}x_j$. With $A$ an independently randomized fair assignment, let

$$
 \tau(X)=s\,d f_S(X),\qquad
 P(Y=1\mid A,X)=b(X)+(A-1/2)\tau(X).
$$

The magnitude $d$ lies between zero and one and $b(X)$ is constrained so both probabilities are valid. The recorded traits are $W_j=X_jE_j$ with independent sign errors $P(E_j=-1)=e$. The errors are independent of the factors, treatment and outcome. Then

$$
 E[\tau(X)\mid W,S,s,d,e]=s a f_S(W),\qquad a=d(1-2e)^k.
$$

The squared correlation between the true and recorded products is $(1-2e)^{2k}$. That is the gain an oracle with knowledge of the mechanism can achieve from a new patient's recorded features. It would be a different question to score against the conditional effect given the recorded history. The irreducible error in this calculation is relevant only when the target is the underlying effect.

Form $H=(2A-1)(2Y-1)$. Averaging over treatment gives $E[H\mid X]=\tau(X)$ and hence $E[H\mid W]=sa f_S(W)$ at the given mechanism. Because $H$ is binary this determines its law. At $b(X)=.5$, even the conditional law given $A,W$ is the same, so assignment adds no information once we have $(W,H)$. We use this equality only for the upper bound over **all** estimators. A varying baseline can carry additional information in the full outcome data.

### Posterior prediction without knowing the subset

Let $t_j=\sum_{i=1}^n H_i f_j(W_i)$ be the score of a candidate subset $j$. Relative to fair signs, average the likelihood over the two possible directions. For magnitude $a$ the likelihood ratio and signed conditional mean are

$$
 L(t,a)=(1-a^2)^{n/2}\cosh(t\,\mathrm{atanh}(a)),\qquad
 v(t,a)=a\tanh(t\,\mathrm{atanh}(a)).
$$

For candidate $j$ average $L$ over the magnitude and error distribution for that order, multiply by the prior mass of that particular subset and call the result $D_j$. Average $v$ with weights proportional to $L$ and call that $v_j$. With null mass $\pi_0$, the posterior probability of support $j$ and the predictor are

$$
 P_j=\frac{D_j}{\pi_0+\sum_\ell D_\ell},\qquad
 \hat\tau(W)=\sum_j P_j v_j f_j(W).
$$

The predictor scans **all** candidate sets. The [implementation](../scripts/estimator_lab/sign_ideal.py) counts agreements with bit operations. Coefficients are stored by order and agreement count. It needs one count per candidate, without building a patients-by-candidates matrix. The optional prediction tolerance bounds the sum of absolute omitted coefficients and hence the maximum change in any single prediction.

Under the stated prior, conditional expectation minimizes squared error. Distinct products of independent fair signs are orthonormal over a new patient. Therefore the reduction in error is the expected squared norm of the prediction. Averaging over the unknown true support converts the sum of squares into

$$
 E\sum_j P_j^2v_j^2 = E[1_{\{S\ne\varnothing\}} P_S v_S^2].
$$

Divide by $E[d^2]$ to get the fractional gain. The null contributes zero on the right but affects every posterior probability. This is why the accuracy averaged across the mixture must be distinguished from accuracy in a particular difficult cell.

### Why evaluating twenty million competing explanations is tractable

Condition on the true nonempty support and the sequence $B_i=H_i f_S(W_i)$. At fixed orientation and magnitude this sequence is independent of the recorded factors. For any false candidate $j$ the score is

$$
 t_j=\sum_i B_i f_{S\triangle j}(W_i).
$$

Here $\triangle$ denotes symmetric difference of sets. Each nonempty product gives a fair sign. For two different false candidates the two nonempty products are distinct and their product is another nonempty product. Both have mean zero and their correlation is zero. For fair signs this implies independence of the pair. The false scores are thus **pairwise independent** and each has the law of $2\,\mathrm{Bin}(n,.5)-n$, even conditional on the true score. There can be higher-order dependencies. Assuming independence of the entire search would require an additional argument.

Fix the true score. Set $T=\pi_0+D_S$ and $Z=\sum_{j\ne S}D_j$. We need $E[D_S/(T+Z)]$. For any threshold $h$, truncate each false weight above $h$ to zero. Denote the truncated sum by $U$, its mean by $\mu$, and the sum of the individual second moments by $V$. Pairwise independence gives $E[U^2]\le \mu^2+V$. Let $q=\max(0,1-\sum_{j\ne S}P(D_j>h))$. Then for $\mu>0$,

$$
 \frac{D_S q^2}{Tq+\mu}
 \;\le\; E\left[\frac{D_S}{T+Z}\right]
 \;\le\; \frac{D_S}{T}
 \left(1-\frac{\mu^2}{T\mu+\mu^2+V}\right).
$$

* For the lower bound, restrict to the event that no competitor was cut off. Its probability is at least $q$. On the event $Z=U$ and the conditional mean of $U$ is at most its unconditional mean divided by the event probability. Jensen's inequality gives the result. Use zero when $q=0$.
* For the upper bound, replace $Z$ by the smaller $U$. Cauchy–Schwarz gives $\mu^2\le E[U/(T+U)]E[U(T+U)]$. Subtract the resulting lower bound on $E[U/(T+U)]$ from one.

All moments are sums of binomial probabilities. Optimize the two bounds separately over thresholds for each true score. Finally average over the true score, whose distribution for a positive orientation is $2\,\mathrm{Bin}(n,(1+a)/2)-n$. The calculation uses absolute scores by symmetry. Evaluating only a subset of thresholds can widen the bounds. The [code](../scripts/estimator_lab/risk_limits.py) uses log sums and includes the worst-case contribution of very small omitted tail probabilities in the upper limit. The displayed values use ordinary floating point arithmetic.

### Bounding a broad predictor in one particular study family

The squared-norm identity used for the mixture is a prior-average identity. A different calculation is needed to assess the same estimator under a fixed true mechanism. Orient the true sign positively, condition on $|t_S|$ and write $c=a\tanh(|t_S|\mathrm{atanh}(a))$, where $a$ here is the actual effective magnitude. Let $v=|v_S|$ under the fitted prior, $P=P_S$, and $B=D_S/T$. On this event the gain numerator is

$$
 2cv\,E[P]-v^2 E[P^2]-E\sum_{j\ne S}P_j^2 v_j^2.
$$

The sign average in $c$ follows from the ratio of probabilities of the two opposite scores. The bounds on the competitors hold **separately for each sign**. To see why the sign average is valid even when conditioning on their unsigned weights, use the following symmetry. Conditional on any fixed sequence $B_i$, negating every $B_i$ can be coupled to negating $H_i$ and keeping every $W_i$ fixed. All scores then reverse sign and all unsigned weights are unchanged. Conditional on either signed score, the sequence of $B_i$ is uniform among sequences with that sum, so the coupled distributions agree for the unsigned weights.

For the first two terms use $E[P]^2\le E[P^2]\le B E[P]$. Optimize over the interval for $E[P]$ above. For a false coordinate condition also on its score, so its contribution has numerator $v_j^2D_j^2$. The denominator is the square of $T+D_j+Z_{-j}$, where $Z_{-j}$ now sums the remaining false weights. Replacing $Z_{-j}$ by zero bounds its contribution above. Pairwise independence gives the conditional mean of $Z_{-j}$ as the sum of the remaining false prior masses. Replacing $Z_{-j}$ by that mean bounds its contribution below by Jensen's inequality. Now average over each fair score, add up the terms with the correct signs, average over the true score and divide by the actual $d^2$.

## Reproducing the calculations

~~~bash
python -m scripts.estimator_lab.risk_limits limits.csv
python -m scripts.estimator_lab.risk_specific specific.csv
python -m scripts.estimator_lab.risk_page limits.csv specific.csv interaction_limits.html
python -m pytest -q tests/test_estimator_{risk_limits,risk_specific,sign_ideal}.py
~~~

The tests compare [mixture bounds](../scripts/estimator_lab/risk_limits.py) and [mechanism-specific bounds](../scripts/estimator_lab/risk_specific.py) with sums over every possible observed dataset for small designs. Tests of the [predictor](../scripts/estimator_lab/sign_ideal.py) independently enumerate all candidate mechanisms and query patterns, including their signs, and compare predictions and posterior probabilities. The interactive display uses only the resulting theoretical bounds.
