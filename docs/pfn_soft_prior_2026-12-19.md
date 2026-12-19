# Can the treatment or outcome model help locate an interaction?

December 19, 2026 · Exploratory study · Synthetic data

A characteristic of the patient can influence treatment choice, the prognosis, the response to treatment, or any combination. If some of those roles overlap, learning about the first two could make the third easier to discover. A strong interaction may also have no effect on either treatment assignment or prognosis alone. We need to retain a way to find it.

## Hypothesis

A search among 144 features offers 487,344 possible triples. Under a uniform distribution a particular triple has prior mass about 0.000002. Suppose instead that 20 variables together receive 60% of the mass on individual variables, with the rest sharing 40%. A specified triple from the first group has about 84 times its probability in the uniform search with distinct indices. Lowering the search cost can matter for a marginal signal. Favoring irrelevant features can be expensive. Keep a uniform model as a separate alternative.

## Working score

Use only context treatments and outcomes and the fixed pretreatment representation. Let $A$ be treatment and $Y$ be the endpoint, using the existing censoring adjustment for restricted times. Cross-fit the assignment probability and the two arm means. For their treatment-probability-weighted mean $\hat m$ define $r=A-\hat e$, $u=Y-\hat m$. The empirical constant contrast is $c=\sum r u/\sum r^2$. The centered score and weights are

$$
s_i=r_i(u_i-r_i c),\qquad w_i=r_i^2.
$$

If the nuisance functions are correct and the outcome is conditionally unbiased, then for fixed $c$,

$$
E[s_i\mid X_i]=e(X_i)(1-e(X_i))(\tau(X_i)-c).
$$

This follows by conditioning on the two assignments. In practice $c$ uses the same patients, and the nuisance functions may be inaccurate. Incomplete adjustment can look like a treatment interaction.

### Using treatment and prognosis to guide the search

For each centered, scaled feature, compute its inner products with centered $A$ and $Y-cA$, each scaled to Euclidean norm one. Average the two squared inner products, subtract one and truncate to $[0,100]$. One is the approximate scale of a squared score for an independent noise column. Normalize these nonnegative values to sum to one, giving $v$. Use uniform weights when all are zero. Set $q_j=.25/p+.75v_j$. For an order $d$ product of distinct feature indices $S$ use

$$
\pi(S\mid d)=\frac{\prod_{j\in S}q_j}{\sum_{|U|=d}\prod_{j\in U}q_j}.
$$

Every product enters. The denominator is an elementary symmetric polynomial computed by a short recurrence. The uniform arm uses $q_j=1/p$. A mixture arm gives these two possible distributions equal prior weight. These are data-dependent preferences. In the idealized constant-effect model with known nuisance functions, an assignment residual and its product with centered outcome noise have zero conditional covariance. The same is true for centered outcome noise and this product under common conditional variance across arms. These observations motivate seeking other evidence of importance, but do not imply independence of our estimated scores. Neither the weights nor the evidence provide a test of statistical significance.

### Prediction and limits

Repeat the [dense integration](pfn_all_interactions_2026-12-19.md) using continuous features, empirical ranks and median signs with weights .4, .4 and .2. Use masses .25, .40 and .35 for orders one through three. Center the product on its $w$-weighted mean. Integrate the estimated coefficient over three prior widths with the same working variance as in the earlier study. Use the approximate evidence for each representation, order and prior when combining predictions. Give uninformative products zero coefficients and neutral evidence.

The [new estimator](../oci/representation_lab/guided.py) models variation around a constant contrast. Let $B$ be the evidence for one of these products averaged over the whole search versus a common effect, and $D$ the conditional mean predicted contrast variation from the product model. Use $t=\max\{0,(B-1)/(B+9)\}$. This is the positive increase in probability above an initial one-product probability of .1, scaled by its remaining headroom. It is a heuristic strength for combining predictors. There is no claim that the reference estimator is a common-effect predictor.

Move the hybrid contrast toward $D$ by this fraction while keeping each arm's mean fixed on the same 512 reference patients from the context. For outcomes with natural limits, use the constant shift that restores the mean after clipping. This can change the mean contrast among new patients. Retain the original model, uniform, guided and mixture versions, plus a halfway combination with the mixture. The [unit tests](../tests/test_guided_products.py) compare the integral with direct enumeration and check that an unrelated new patient's values cannot affect a prediction.

Compare on all 90 original development studies using the larger text reader. The primary contrast is the prior mixture versus the frozen estimator, with uniform versus guided isolating the soft preference. Report whether gains on interaction problems compensate for false variation in null studies, reduced performance on simpler effects, changes in ATE, and error and calibration in each arm. Repeated use of these six populations for model development makes this a diagnostic. It cannot justify deployment or inclusion in the fixed new-patient representation comparison.

~~~bash
dest=lab/reader_work/guided
python -m scripts.estimator_lab.guided_panel "$dest" {0..5}
python -m scripts.estimator_lab.guided_panel "$dest" {0..5} --report
~~~
