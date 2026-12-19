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

## Development results

For each endpoint there were 30 studies, six per effect pattern. RMSE below is in percentage points of binary probability, noise standard deviations, or percentage points of the restricted time horizon. ATE error is the RMSE for the average effect in each query sample. The arm error pools the two conditional means. The final two columns show grouped calibration error separately in the control and treatment arms.

| Outcome | Rule | Patient effect | Average effect | Arm error | Control calibration | Treatment calibration |
|---|---|---:|---:|---:|---:|---:|
| Binary | Reference | 7.000 | 1.998 | 10.224 | 2.302 | 2.146 |
| | Mixture | 7.007 | 1.998 | 10.226 | 2.304 | 2.148 |
| | Halfway | 6.987 | 1.998 | 10.222 | 2.310 | 2.142 |
| Continuous | Reference | .228 | .063 | .464 | .082 | .079 |
| | Mixture | .226 | .064 | .463 | .082 | .080 |
| | Halfway | .223 | .064 | .463 | .083 | .081 |
| RMST | Reference | 7.559 | 1.636 | 9.092 | 2.354 | 2.365 |
| | Mixture | 7.817 | 1.669 | 9.151 | 2.348 | 2.468 |
| | Halfway | 7.587 | 1.652 | 9.100 | 2.341 | 2.417 |

**An interaction search can help with some interactions and displace useful information elsewhere.** Compare the reduction in within-study mean squared error relative to predicting the true study mean for everyone. A negative value means the variation introduced by the model made predictions worse.

| Endpoint | One finding, reference → mixture | Three factors, reference → mixture | Three factors with guided prior alone |
|---|---:|---:|---:|
| Binary | 45.0% → 43.4% | −0.8% → −1.0% | −0.9% |
| Continuous | 52.6% → 40.3% | 4.0% → 18.5% | 21.9% |
| RMST | 54.3% → 41.9% | 7.1% → 11.8% | 12.2% |

In the six null studies per endpoint, the reference and mixture had the same spread of predicted differences to three decimals, .334, .008 and .246 respectively. The continuous result suggests that some recoverable information remained in the features. It does not establish a general advantage. The guided rule alone reached 46.2% gain over all continuous cases and the uniform rule reached 42.8%, against 44.6% for the existing estimator. Neither consistently improved the other endpoints.

## Follow-up using just one forecast direction

Suppose a one-product search predicts a pattern $s$ of benefit across patients. Even a strong result offers limited evidence against effects in other directions. Let $t$ be the reference contrast, center both forecasts on the context anchors, and use mean products on those patients for inner products. The part of $t$ that shares this direction is $P_s t = s \langle s,t\rangle/\langle s,s\rangle$. Changing only that part gives

$$
 t' = t+\lambda (s-P_s t).
$$

For any reference vector orthogonal to $s$, the projection of $t'$ onto that vector equals the projection of $t$. This is the smallest squared change achieving that shift in the coefficient on $s$. For example, if $t$ is a sum of a good prognostic interaction and a weak estimate of a distinct treatment interaction, this lets the method update its estimate of the second without dropping the first. The property holds on the reference patients before the final bounded-outcome correction. It cannot guarantee benefit if the direction is wrong or the population shifts.

The [directional estimator](../oci/representation_lab/directional.py) uses the conditional three-factor forecast for $s$. Let $\lambda$ be the above positive evidence weight times the conditional probability of order three in the product model. This is the primary follow-up. Include the same weight with full replacement, the corresponding projection using the forecast across all orders, and adding only the component of $s$ orthogonal to $t$. A constant $s$ makes no directional change. [Tests](../tests/test_directional_products.py) cover orthogonality, behavior with constant data, unchanged reference predictions and independence from other queries. The [paired driver](../scripts/estimator_lab/directional_panel.py) reconstructs the exact studies and verifies both reference and mixture scores against the earlier run.

~~~bash
dest=lab/reader_work/directional
python -m scripts.estimator_lab.directional_panel "$dest" {0..5}
python -m scripts.estimator_lab.directional_panel "$dest" {0..5} --report
~~~

## Directional results

All 90 development trials used the same patient observations, learned chart representation and reference fit. Errors below use percentage points for binary outcomes, multiples of the noise scale for continuous outcomes and percentage of the horizon for RMST. Gain measures the reduction in mean squared error around each study's mean effect. Grouped calibration measures the root mean squared difference between predicted and true arm means within groups formed using only predictions.

| Outcome | Updated direction | CATE error | Average error | Gain | Arm error | Control calibration | Treated calibration |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | None | 7.001 | 1.998 | 27.0% | 10.224 | 2.302 | 2.146 |
| | Three factors | 7.001 | 1.998 | 27.0% | 10.224 | 2.305 | 2.146 |
| | All orders | 6.978 | 2.001 | 27.5% | 10.221 | 2.291 | 2.142 |
| Continuous | None | .228 | .063 | 44.6% | .464 | .082 | .079 |
| | Three factors | .222 | .064 | 47.6% | .463 | .082 | .079 |
| | All orders | .217 | .062 | 49.8% | .462 | .082 | .079 |
| RMST | None | 7.559 | 1.636 | 46.0% | 9.092 | 2.354 | 2.365 |
| | Three factors | 7.487 | 1.640 | 47.0% | 9.081 | 2.328 | 2.383 |
| | All orders | 7.474 | 1.647 | 47.3% | 9.079 | 2.296 | 2.362 |

Restricting the change to a single three-factor direction raised the gain for the mixed three-factor effects from 4.0% to 19.2% on continuous outcomes and 7.1% to 12.4% on RMST. It preserved the original gain for the single finding within 0.04 percentage points on each endpoint. The corresponding binary result stayed near −0.8%. The average weight assigned to a three-factor correction in those binary studies was .002, compared with .148 and .173 on continuous and RMST studies.

Updating along the forecast across all orders had the lowest aggregate CATE error. It improved continuous and RMST error in five of six populations each. Leaving out any one population preserved both changes. Binary error improved in three of six and the change ranged from −.042 to +.030 percentage points when leaving out each population. There is little evidence yet that the approach solves the binary cases, improves estimation of the study mean or consistently improves calibration. Test it in the [separate transfer analysis](pfn_adjustment_transfer_2026-12-19.md).
