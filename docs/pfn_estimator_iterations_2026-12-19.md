# Can a neural network learn to fit an unfamiliar study?

This development experiment asks where treatment interactions go missing. Did the model see the right signals? Could it infer the treatment difference from them? Does an improvement carry over when patient characteristics are embedded in text? The answers matter separately. A perfect regression on the wrong inputs cannot find a missing interaction. A more inclusive search can overwhelm a small study with plausible noise.

## An interaction with no marginal evidence

Consider a binary outcome and three independent, equally likely signs $F,G,H$ among 32 or 500 measurements. The [test generator](../scripts/estimator_lab/challenge.py) uses

$$
P(A=1\mid X)=.5+.3FG,\qquad E[Y\mid X,A]=.5+.135GH+d(A-.5)FH.
$$

The patient effect is $dFH$. In the observational population,

$$
E[(2A-1)(Y-.5)\mid X]=(.081+d/2)FH.
$$

The first term comes from multiplying the assignment and baseline risk patterns. For $d=-.162$ it exactly cancels the treatment interaction. More patients cannot turn that particular score into a useful signal. The same test with the sign reversed is much easier. Only the evaluator has these equations.

With $e=E[A\mid X]$ and $m=E[Y\mid X]$, a different score satisfies

$$
E[(A-e)(Y-m)\mid X]=e(1-e)dFH.
$$

Here $e(1-e)=.16$. Fitting only the individual columns misses both nuisance interactions in the population. The [second search](../oci/learned_study/rescreen.py) fits each nuisance on one half of the study, allowing pairs and triples, then constructs additional scores on the other half. It exchanges halves and pools these scores to propose terms. Centering on an estimated constant effect helps when treatment has a large overall effect. With estimated nuisance models the equality above need not hold. The searches and subsequent regressions use the same outcomes, so ordinary inference after selection would be inappropriate.

In 24 settings with 2,048 or 5,000 patients, the first search retained a nearly perfect proxy for the correct pair in **0 of 24** cancellation cases. The additional scores brought that to **21 of 24**. Both recovered it in all 24 cases with the opposite sign. The [diagnostic](../scripts/estimator_lab/rescreen_probe.py) looks for squared correlation above .90 with the simulated effect in 512 new patients. It runs separately from the estimator. Repeating a simulated population with three values of $d$ makes 72 cases, with 24 independent draws.

## What is learned

The study supplies factual outcomes and treatments for its context patients, pretreatment measurements and an endpoint definition. The model estimates both arm means for each query patient. The fitted function for one query has no dependence on which other patients are queried. RMST uses the same [follow-up adjustment](../oci/estimator_lab/censor.py) as the ensemble. Unmeasured confounding or dependent censoring can invalidate a causal interpretation.

The [search](../oci/learned_study/search.py) examines all pairs and all triples of the working coordinates. It retains up to 128 main terms, 32 additional terms such as missingness and curvature, 32 pairs and 32 triples. A triple need not have a promising individual member or pair. It still has to win a competition with the other triples. A dense rotation can spread a true interaction across many products.

The [network input](../oci/learned_study/evidence.py) contains within-arm means, covariance matrices, cross-products with the observed response and measures of imbalance, redundancy and search size. There are no feature names, tags for causal roles or labels of the simulated laws. The order of a candidate term is available. The learned weights are shared across terms and treatment labels. We compare three ways of estimating all the coefficients.

* [Simultaneous updates](../oci/learned_study/network.py) recompute each term's association after subtracting the predictions of the other terms. A neural network chooses shrinkage separately for shared prognosis and differences. A step length based on joint prediction change limits the effect of updating correlated terms at once.
* [A small additive model](../oci/learned_study/posterior.py) uses eight components. In each component many possible terms compete for posterior weight, including the possibility of no contribution. The component can prefer effects common to both arms, effects specific to one arm or effects in opposite directions. The components are updated sequentially.
* [Joint regression](../oci/learned_study/coupling.py) chooses all the penalties together and solves for all coefficients simultaneously. Repeated passes let the network respond to how much evidence for each feature remains after accounting for all the others. This directly addresses multiple clinical measurements carrying the same information.

We compare with the [frozen ensemble](pfn_estimator_training_2026-12-18.md), which combines several more elaborate fits. It uses a different training sample and computational budget. The comparison tests the complete approaches.

## How the joint regression works

Write the slopes as $b_0=m-\delta/2,\ b_1=m+\delta/2$. Within each arm center measurements and responses, then divide by the observed response SD with a variance floor. Call the resulting designs $X_0,X_1$ and stacked responses $y$. Define

$$
Z=\begin{bmatrix} X_0 & -X_0/2 \\ X_1 & X_1/2 \end{bmatrix},
\quad K=L^{-1}Z^\top Z L^{-1},\quad a=L^{-1}Z^\top y.
$$

$L$ is a diagonal matrix of column scales with small variances floored. For a fixed vector of log variances $\ell$, a Gaussian working model on the scaled coefficients gives the mean

$$
z=(K+\operatorname{diag}(e^{-\ell}))^{-1}a.
$$

Here $g=\mathrm{sigmoid}(\ell)$, $D=\operatorname{diag}(\sqrt g)$ and $B=I+D(K-I)D$. The equivalent solve $z=DB^{-1}Da$ stays regular for duplicate columns because $B=I-D^2+DKD$ and every $g_j<1$. We cap $\ell$ at 5, so the smallest eigenvalue is at least $1/(1+e^5)$ in exact arithmetic.

For $s_j=g_j(B^{-1})_{jj}$, the posterior marginal has mean $z_j$ and variance $s_j$. Dividing its density by the prior density leaves a Gaussian likelihood in coordinate $j$ with natural parameters

$$q_j=z_j/s_j,\qquad J_j=1/s_j-e^{-\ell_j}.$$

Thus one factorization gives a conditional score and precision for every term, integrating over the other terms under their current priors. The next pass uses these summaries, with floors for weak directions and a pooled residual scale adjustment. The [tests](../tests/test_estimator_coupling.py) check this result against a direct patient-space calculation integrating out the other coordinates one term at a time. The Gaussian calculation is exact for fixed inputs and penalties. A selected dictionary, inferred variances and binary or censored observations make this a learning algorithm. $s_j$ is unsuitable as a clinical uncertainty estimate.

## Independent factual supervision

For each [synthetic training study](../scripts/estimator_lab/training_data.py) we use one extra randomized observation in each of 1,024 new people. The [randomized loss identity](pfn_estimator_training_2026-12-18.md) applies separately to the midpoint and difference between arms, both individually and in the average of these patients. The extra person supplies one treatment and one outcome, with complete follow-up for RMST. Only the loss can access these observations. The predictor in a new study receives none of them.

The loss uses weights 1 and 1.4 for the individual midpoint and difference, and 1 and 3 for their averages. All are in units of the factual context response SD before squaring. The bounded outcomes have an SD floor of .05 of their range. Training scores can be negative because constants independent of prediction have been dropped. We fit 3,584 study episodes and select an epoch using 512 other episodes. Context sizes range from about 850 to 6,500 and the initial training runs restrict the raw width to at most 128. Width 500 in evaluation tests extrapolation. CATE and both arm means on the development panels are scored separately against simulator means with no use of those means in the fitting loss.
