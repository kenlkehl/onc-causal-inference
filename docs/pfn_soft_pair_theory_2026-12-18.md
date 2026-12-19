# Can the PFN search all interactions without a hard first cut?

December 18, 2026 · Derivations and numerical tests of explicit estimators

**Recommendation.** Give every pair a route into adjustment before fitting the treatment-effect regression. Score evidence separately for treatment assignment, prognosis and effect modification. Include a null choice. Estimate the contributions under uncertainty, then compress the prediction to a short list if needed. Preserve the estimated common treatment effect separately.

The clearest result is from an exactly solvable example. At 2,048 patients, looking only at the 20 best individual predictors gave 5.665 percentage points of treatment-effect error. Full probability weighting over 124,750 pairs gave 3.291. Keeping just eight terms of that weighted prediction also gave 3.291. The location of the filter mattered more than its size.

These calculations evaluate explicit statistical algorithms on simulated binary outcomes. [The trained PFN comparison](pfn_estimator_comparison_2026-12-18.md) separately tests the network. The rules below do not require pretraining. They provide a standard for deciding which parts of the task need learning.

## Why a confounder can disappear

Let two independent fair signs be $B,C$ and write $Q=BC$. Treatment probability is $e=0.5+0.30Q$. The probability of a positive outcome under either treatment is $m=0.43+0.135Q$. One can add an independent prognostic term with mean zero without changing the following population argument.

Each variable alone is independent of treatment and outcome. Jointly they determine an important common cause. In treated patients $E[Q\mid A=1]=0.6$. In controls it is $-0.6$. The apparent treatment difference is $0.135(0.6+0.6)=0.162$, despite a true effect of zero.

There is a second obstacle. The residualized treatment-effect regression searches for patterns in the product of residuals. If adjustment omitted $Q$, then under this null

$$
E[(A-0.5)(Y-0.43)\mid Q] = (0.30Q)(0.135Q)=0.0405.
$$

Both signs of $Q$ give the same answer. Dividing by $E[(A-0.5)^2\mid Q]=0.25$ produces the same spurious 16.2 points for everyone. **A perfect downstream search for modifiers has no heterogeneity to find here.** The pair must be available to adjustment. The [residual regression identity](pfn_estimator_theory_2026-12-18.md#5-protect-the-cohort-effect-separately) shows how this extends to imperfect adjustment.

The PFN [adjustment stage](../oci/tabular_pfn/model.py) ranks columns, keeps up to 160 before any designated hints and constructs all products among 20 high-priority variables. At 500 columns that covers 190 of 124,750 pairs. A wider search occurs in the treatment-effect stage. On the first baseline fit the true pair missed both lists in all 12 binary common-cause controls. When all three experimental changes were enabled, adding an [assignment-discovered feature](pfn_assignment_check_design_2026-12-18.md) reduced mean bias from 17.81 to 3.78 points in that first sequence. Shuffling the added feature gave 17.81 points.

## Why ordinary ridge on all pairs can still fail

For independent fair signs, $q_{jk}(x)=x_j x_k$ for $j<k$ are orthonormal under the population distribution. Stack the values in a context matrix $F$ with $n$ rows and $M=P(P-1)/2$ columns. Consider predicting one unknown unit-amplitude product. Its coefficient is a coordinate vector $e_j$. Even with a noiseless response, coefficients from ordinary equally penalized ridge on $F$ lie in the row space of $F$.

The closest possible vector in that space is $\Pi e_j$ where $\Pi=F^\top(FF^\top)^+F$. Its integrated squared prediction error on a new independent patient is $1-\Pi_{jj}$. Averaging over a uniform unknown pair gives

$$
\frac{1}{M}\sum_j\Pi_{jj}=\frac{\operatorname{rank}(F)}{M}\le \frac{n}{M}.
$$

For $n=2,048$ and $P=500$, the expected maximum fraction of signal variance that this row space can explain is 1.642%. The [direct calculation](../scripts/pfn_estimator/dense_pairs.py) on the 12 structural designs gave 1.637% on average for the generating pair. It uses $FF^\top=\{(XX^\top)^{\circ 2}-(X^{\circ 2})(X^{\circ 2})^\top\}/2$, where the superscript denotes elementwise squaring.

This bound applies to the unweighted product basis and the specified query population. Data-dependent shrinkage, subset regression and sparse Bayesian prediction can choose directions outside this row space. A quadratic kernel can make the dense fit cheaper while preserving its statistical limitation.

## What the optimal soft rule looks like

Let $D$ be the observed study, $x$ the visible query information and $U$ the target treatment effect. Under a specified joint distribution, the best predictor for squared error is $m=E[U\mid D,x]$. In fact,

$$
E[(U-f)^2\mid D,x]=\operatorname{Var}(U\mid D,x)+(m-f)^2.
$$

Multiplying by a positive factor known from the observed context leaves the optimum unchanged. This covers a pure MSE normalized by an observed study scale. A mixture with the square root of the study MSE has different gradients. The result is conditional on the prior and what is observed. It does not identify effects from arbitrary observational records.

Suppose $H_0$ is no relevant interaction and $H_j$ is a proposed pair. Let $\pi_j$ be the prior mass, $L_j$ the likelihood integrated over the unknown coefficients, and $m_j$ the conditional prediction. Then

$$
w_j=\operatorname{softmax}_j(\log\pi_j+\log L_j),\qquad
m=\sum_{j\ge0}w_jm_j.
$$

This is a form of attention with statistically defined scores and values. A null candidate gives the model somewhere to allocate mass under weak evidence. The likelihood rewards fit and accounts for uncertainty about coefficients. An ordinary similarity score alone does not supply that likelihood. All posterior predictions are averaged on the target scale. In particular, averaging input gates and then running a nonlinear fit need not reproduce the posterior mean.

### A reusable score for residual regression

Consider a residual response $r$ with known covariance $C$. Conditional on a proposed feature vector $z_j$ suppose $r=z_j b_j+\epsilon$, $\epsilon\sim N(0,C)$ and $b_j\sim N(0,s^2)$. Define $D_j=z_j^\top C^{-1}z_j$ and $h_j=z_j^\top C^{-1}r$. Completing the square gives the log evidence ratio to no feature and the conditional coefficient

$$
\log B_j=\tfrac12\left\{\frac{s^2 h_j^2}{1+s^2D_j}-\log(1+s^2D_j)\right\},\qquad
\bar b_j=\frac{s^2 h_j}{1+s^2D_j}.
$$

Both signs matter. The second term charges for the range of possible coefficients. Allocate a total prior probability to the entire pair family and divide it among $M$ candidates before seeing observations. Multiple coefficient scales can be integrated by a finite mixture. An uncertain lower-order regression with design $Z$ and Gaussian coefficient prior covariance $V$ can be integrated into $C=\sigma^2 I+ZVZ^\top$.

When $C$ is diagonal and $z_j$ includes a product, sufficient statistics reduce to weighted cross-products such as $X^\top\operatorname{diag}(u)X$ and the analogous expression for squared columns. They can be accumulated in tiles. A single dense FP32 matrix with all products for 5,000 rows and 2,000 columns would occupy about 40 GB. A $2,000\times2,000$ matrix of scores occupies 16 MB. Each full $X^\top\operatorname{diag}(u)X$ costs about 40 billion floating-point operations at this size. A complete method needs several such products and support checks. These dimensions are cost estimates, not a throughput benchmark. General non-diagonal covariance needs additional work.

The [standalone comparison](pfn_estimator_classical_design_2026-12-18.md) tests an approximation to this idea with cross-fitted nuisance regressions, empirical variance estimates and uncertain interactions. Those changes break the exact Gaussian posterior interpretation.

### When a short list is sufficient

For orthonormal products and posterior mean $c+\sum_j\beta_j q_j$, keeping a set $S$ with the same intercept and coefficients increases conditional integrated Bayes risk by exactly

$$
\sum_{j\notin S}\beta_j^2.
$$

Here $\beta_j$ already includes posterior weight. To minimize the loss for a fixed budget, retain the largest $|\beta_j|$. This follows directly by squaring, integrating and using orthogonality. It explains how a diffuse tail can have appreciable probability yet make a small prediction. If the goal is uncertainty quantification or discovery, discarding that tail has different consequences.

With correlated terms, the error becomes a quadratic form in the query feature Gram matrix. For a fixed shortlist, project the full posterior prediction onto its span. An extra term whose residual after projection is $u$ reduces squared error by $\langle u,r\rangle^2/\langle u,u\rangle$, where $r$ is the current prediction residual. This gives a greedy rule with an explicit objective. It does not establish that greedy selection finds the globally best list. [Projection predictive inference](https://arxiv.org/abs/1810.02406) develops related reference-model ideas.

For adjustment, preserve treatment probability and each arm's conditional prognosis as separate prediction targets. Ranking by treatment-effect contribution alone would discard the confounder in the opening example.

## Exact soft weighting versus hard selection

This [randomized experiment](pfn_soft_pair_design_2026-12-18.md) assigns a known control risk of 0.5 and allows at most one interaction on treatment. It favors a correctly specified search. Only the $m=n/2$ treated patients carry evidence. For each product compute $S_j=\sum_{i:A_i=1} q_j(x_i)(2y_i-1)$. Under treated risk $0.5+d q_j$, the log likelihood ratio to the null is

$$
\ell_j(d)=\frac m2\log(1-4d^2)+S_j\operatorname{atanh}(2d).
$$

Put half of the prior probability on no effect. Otherwise draw a uniform pair and choose $d$ uniformly from $\pm0.036,\pm0.06,\pm0.08,\pm0.12$. With $B_j$ the average of $\exp(\ell_j)$ over the eight possibilities, the posterior pair probability is $B_j/(M+\sum_k B_k)$. Multiply it by the conditional mean of $d$ for that pair to obtain $\beta_j$. This calculation considers every alternative, including when evidence is weak.

For each of 1,000 independent simulations per strength, integrate squared error analytically over new patients. Combine the strengths using their prior probabilities before taking square roots. Each entry below is an RMSE in risk percentage points.

| Rule | 1,280 patients | 2,048 | 5,000 |
|---|---:|---:|---:|
| Predict zero | 5.667 | 5.667 | 5.667 |
| Keep 20 marginal variables, average over their pairs | 5.663 | 5.665 | 5.667 |
| Search all pairs, threshold and refit the winner | 4.549 | 3.623 | 2.000 |
| Most probable pair or null, conditional mean within winner | 4.312 | 3.439 | 1.797 |
| Full weighting without the null | 4.197 | 3.389 | 1.836 |
| **Full weighting including the null** | **4.135** | **3.291** | **1.710** |
| One largest weighted term | 4.141 | 3.300 | 1.716 |
| Eight largest weighted terms | 4.136 | 3.291 | 1.710 |
| True pair identity supplied, strength unknown | 1.649 | 1.326 | 0.725 |

At 2,048 patients, eight retained terms cost 0.00040 points relative to the full prediction, with a paired 95% population bootstrap interval of 0.00032 to 0.00049. Choosing a single explanation and using its conditional prediction cost 0.149 points (0.111 to 0.187). The distinction is important. For prediction, the top term carries its original share of global evidence, so ambiguous studies shrink toward zero.

With the 32 largest terms, the discarded alternatives still held about 17.6% of posterior probability on average. The true pair appeared in the first 32 only 8.4% of the time with a 3.6-point effect, 57.5% with six points, 92.5% with eight points and 100% with 12 points. Recovery of a biological marker and accuracy of a sparse posterior prediction are different objectives.

This Bayes rule minimizes **average** risk under its specified distribution. At zero effect the conservative threshold achieved 0.29 points of error compared with 1.03 under the posterior. For a 3.6-point interaction the latter gave 3.74 points, slightly worse than predicting zero. At 12 points it gave 1.62 points. When the control risk is also unknown and the pair signal is split across arms, [the information limit changes substantially](pfn_r_learner_theory_2026-12-18.md). The two simulation laws answer different questions.

## Observational evidence and the role of a pair

Suppose a treated patient's chart is more likely to come from one candidate model than another. Predicting the observed outcome conditional on treatment weights the models by their treatment probabilities. Causal prediction under an intervention should preserve the distribution of study hypotheses given the observed context and query covariates. For a new patient and posterior expectations over those hypotheses, write $e$ for the treatment probability and $\mu_a$ for the arm outcome. Then

$$
\frac{E[e\mu_1]}{E[e]}-\frac{E[(1-e)\mu_0]}{1-E[e]}
= E[\mu_1-\mu_0]+\frac{\operatorname{Cov}(e,\mu_1)}{E[e]}
+\frac{\operatorname{Cov}(e,\mu_0)}{1-E[e]} .
$$

The first term on the right is the desired posterior effect under the causal model. Each covariance term can distort it. Training a single conditional outcome model with a factual loss alone need not recover the first term. Treatment assignments from context patients can still carry considerable evidence for choosing among mechanisms. The new patient's realized treatment is excluded from the query.

### When one pair is allowed

The [observational calculation](../scripts/pfn_estimator/joint_pairs.py) integrates over 124,750 pair identities. Treatment can depend on the pair with prior probability 0.30. Outcomes have six possible groupings of the four treatment-by-product cells. These share a single probability, vary by treatment only, vary by product only, vary by product in one arm with a separate probability for the other arm, or have all four probabilities free. In the two one-arm cases the affected arm can be either one. Prior masses are 0.35, 0.20, 0.20, 0.075, 0.075 and 0.10. A group with $s$ successes in $k$ observations contributes $B(2+s,2+k-s)/B(2,2)$ after integrating its probability. A hypothesis with an inactive pair in both parts enters once.

On 300 independent simulated populations with 2,048 patients and 500 binary variables, the strong single-confounder null yielded 16.49 points of patient-effect RMSE unadjusted, 16.36 after the marginal shortlist and **0.74** with full weighting. A true constant eight-point effect under the same confounding gave 5.37 points of error with full weighting. When one pair drove assignment and a separate pair affected prognosis and treatment response, the shared-pair model gave 12.02 points of error. Ignoring assignment in the choice of outcome pair gave 2.76. The assignment signal was strong enough to direct the entire search to the wrong features for response.

### When more pairs are allowed

A [follow-up](../scripts/pfn_estimator/multiple_pairs.py) on 300 fresh populations allowed three alternatives with equal prior mass. The first has one shared product. The second lets treatment and outcome choose independently. The third considers two disjoint products, with four assignment probabilities and either four prognostic or eight arm-specific probabilities. It approximates the evidence for the two-product case using the union of the best eight pairs from each of the assignment, outcome and joint scores. Each retained two-product structure keeps prior mass proportional to $1/(3\binom{P}{4})$. Likelihood contributions from unexamined two-product structures are omitted. This approximation is less reliable than the exact single-product posterior.

| Data law | One shared pair | Independent choices | Mixture including two pairs |
|---|---:|---:|---:|
| No effect, unrelated variables | 0.62 | 0.62 | 0.62 |
| No effect, one strong confounding pair | 0.60 | 0.60 | 0.62 |
| No effect, one moderate confounding pair | 0.63 | 0.63 | 0.70 |
| Separate treatment and outcome pairs | 12.02 | 2.84 | 2.93 |
| Two confounding pairs, zero effect | 3.87 | 3.91 | 0.46 |
| Two confounding pairs, constant eight-point effect | 6.24 | 6.22 | 6.08 |
| Two confounding pairs, ±12-point interaction | 6.51 | 6.51 | 4.69 |

Using 32 candidates per list left the results for the two-pair laws within 0.01 points. The eight-candidate approximation still underestimated the constant benefit by 3.43 points on average. The prior offers the two-pair case a choice between a sharp null and four separate effect parameters. It assigns no dedicated mass to a shared nonzero effect in the presence of strong prognostic variation. This is a plausible explanation for the shrinkage and warrants a separate check. The multiple-pair experiment also has no general guarantee for the large number of discarded models.

## What to carry into a general estimator

1. **Make all three roles searchable.** Include tests for assignment, prognosis and response heterogeneity. Preserve univariate, nonlinear and missingness features. Candidate interactions should be visible to nuisance regression even when the individual inputs have weak marginal scores. Estimate nuisance functions on separate folds for an [R-learner](https://arxiv.org/abs/1712.04912).
2. **Estimate the common treatment effect separately.** Penalize heterogeneity and baseline prognosis independently, an idea related to [Bayesian causal forests](https://arxiv.org/abs/1706.09523). A model can be confident that a predictor explains outcomes and uncertain whether it modifies treatment response. A benefit that is common to the population needs its own path.
3. **Allow several interactions and uncertainty about them.** As a tractable proposal, fit a small number of additive components with an explicit null in each. Update one component given residuals after removing the others, repeating to refine the joint fit. [Sum of single effects regression](https://pmc.ncbi.nlm.nih.gov/articles/PMC10201948/) provides a related algorithm. This is an approximation in correlated observational data. Assess sensitivity to order, correlated substitutes, imbalanced treatment assignment and prior scales.
4. **Measure the value of learning.** A transparent statistical procedure already handles some of the clean cases. Compare the PFN against that procedure and the [per-study MLP](pfn_estimator_mlp_design_2026-12-18.md) with the same patient records and query patients. Keep the trained model only for improvements on predictions that matter. An attention mechanism can learn how to use indirect evidence across candidate models, but cannot recreate information missing from the study.

These calculations concern synthetic binary studies. They do not validate a causal model for EHR data, prove conditional exchangeability, or address informative censoring. Full numerical results are in the theory directory of the [research archive](pfn_estimator_comparison_2026-12-18.zip).
