# When can a neural R-learner recover an interaction?

December 18, 2026 · Statistical analysis of the [MLP comparison design](pfn_estimator_mlp_design_2026-12-18.md). All numbers here come from probability laws, independently of fitted model results.

**Your intuition about an MLP is right under identification, sufficient overlap and consistent training. What matters is how the statistical evidence compares with the log of the number of plausible explanations.** In one precisely specified family it is possible to calculate how much prediction error even a perfect algorithm must incur.

- With **2,048 patients and 500 variables**, a hidden interaction of ±3.6 risk points permits at most **0.228% reduction in mean squared treatment-effect error** relative to predicting zero.
- With **2,048 patients and 5,000 variables**, a ±20-point interaction in that family allows a simple estimator to reduce expected error by **99.57%**.
- Holding the original 500 variables and weak effect fixed, **20,000 patients** make a reduction of at least **53.95%** attainable. In that setting a near-zero estimate warrants investigation.

These are population statements about an unknown pair among independent signs and a known effect magnitude. The signal is symmetrically split across treatment arms. Different mechanisms change the numbers. The derivation below separates the cost of finding an interaction from the cost of learning how to estimate it.

## 1. The proposed two-network estimator

Let $A$ be binary treatment, $X$ pretreatment information, $e(X)=E[A\mid X]$, $m(X)=E[Y\mid X]$ and $\tau(X)$ the conditional mean treatment effect. Assume a well-defined treatment and outcome, consistency, exchangeability given $X$ and sufficient overlap. With true nuisance functions the [R-learner](https://arxiv.org/abs/1712.04912) minimizes

$$
L(g)=E[(Y-m(X)-(A-e(X))g(X))^2],
\qquad L(g)-L(\tau)=E[e(1-e)(g-\tau)^2].
$$

The identity follows by conditioning on $X,A$. The first network can share a representation between $m$ and $e$ if both heads have sufficient capacity and appropriate losses. Neither head needs the observed treatment as an input. A second MLP can fit $g$ directly from out-of-fold residuals. Supply known randomization probabilities where available.

With held-out observations and fixed nuisance fits write $u=\hat e-e$ and $w=\hat m-m$. The corresponding unrestricted population minimizer satisfies

$$
g_*(X)-\tau(X)=\frac{u w-u^2\tau}{e(1-e)+u^2}.
$$

Thus if overlap is bounded below, effects bounded and both nuisance errors tend to zero in fourth mean, the distortion tends to zero in mean square. The second stage still needs vanishing approximation, statistical and optimization errors. Shared bottlenecks, fixed clipping, bad optimization or omitted confounders can defeat this conclusion. For censored restricted mean survival time (RMST), the working outcome must also recover the appropriate arm-conditional means. More data cannot fix a systematically biased imputation. See the [prior analysis](pfn_estimator_theory_2026-12-18.md#6-rmst-needs-a-censoring-model-even-with-a-direct-point-target).

For signs $x_j,x_k\in\{-1,1\}$, **two ReLU units suffice** since $x_jx_k=\operatorname{ReLU}(x_j+x_k)+\operatorname{ReLU}(-x_j-x_k)-1$. Both inputs can have zero marginal association with effect. Representing the correct function is easy after finding the coordinates. General [neural approximation results](https://doi.org/10.1016/0893-6080(89)90020-8) and [estimation rates under compositional assumptions](https://arxiv.org/abs/1708.06633) leave open whether a particular optimizer will find those coordinates.

## 2. A prediction limit for all algorithms under one study design

### A study with no nuisance error

Use the design with iid fair signs, $M=\binom p2$ possible products $Q_j$, one uniform unknown pair $J$, and independent uniform sign $S=\pm1$. Treatment is randomized with probability 0.5. For known magnitude $0<d<1$,

$$
P(Y=1\mid X,A)=\tfrac12+(A-\tfrac12)d S Q_J(X).
$$

Here $e=m=0.5$ for every hypothesis. Set $Z=(2A-1)(2Y-1)$. Then $E[Z\mid X]=\tau(X)=d S Q_J(X)$ and the R-loss per row is $(Z-g(X))^2/4$. The statistical problem survives perfect nuisance learning.

Define gain $G=1-E[(\hat\tau(X)-\tau(X))^2]/d^2$, averaged over training studies, hidden pairs and fresh query patients. The best possible gain is $G_*$. A method can have negative gain. The optimal method can always choose zero.

| Patients | Variables | ±3.6 points | ±8 points | ±12 points | Unknown size, including null |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 32 | 1.27–7.22% | 46.68–70.36% | 91.62–99.08% | 66.71–85.37% |
| 2,048 | 500 | 0.0057–0.228% | 7.31–19.92% | 66.03–83.52% | 37.64–60.22% |
| 5,000 | 32 | 11.90–29.38% | 93.78–99.50% | 99.96–100% | 90.57–95.71% |
| 5,000 | 500 | 0.211–2.74% | 72.77–88.43% | 99.68–100% | 82.27–90.94% |
| 20,000 | 500 | 53.96–73.47% | ≥99.99% | ≥99.99% | 96.49–98.44% |

Each interval brackets the optimum. Its lower end is attained by an explicit estimator, its upper end bounds all estimators. Entries are rounded. They are **not confidence intervals**. For example, the 2,048-by-500 strong case puts optimal root expected MSE between 4.87 and 6.99 percentage points. The weak case puts it between 3.596 and 3.600 points. An observed average across a small number of simulated studies can fall outside these bounds.

The last column uses probability 1/2 for zero and 1/6 for each nonzero magnitude. Its denominator is $E[d^2]=0.00368267$. The exact posterior using this mixture minimizes risk averaged over the mixture. Assess each amplitude separately too. A method that always knows the magnitude has a different information set. The null by itself has zero denominator and should be evaluated with absolute error.

![Lower and upper bounds on the learnable fraction of treatment-effect variation by study size, effect magnitude and number of candidate predictors.](pfn_r_learner_bound_2026-12-18.png)

[Plotting code and exact bounds](../scripts/pfn_estimator/bound_figure.py) use the same signed-pair law. The horizontal axis is logarithmic.

### Proof of the achievable gain

Let $K_j$ count rows with $Z_i=Q_j(X_i)$. Denote the binomial probability masses with $n$ trials and success probabilities $1/2,(1+d)/2,(1-d)/2$ by $b_0,b_+,b_-$ respectively. For the true pair the sign determines $b_+$ or $b_-$. Each wrong product has law $b_0$ even if it shares one input with the right one. Joint independence across all scores is unnecessary.

Use the predictor $d\sum_j h(K_j)Q_j(x)$ with

$$
h(k)=\frac{b_+(k)-b_-(k)}
{b_+(k)+b_-(k)+2(M-1)b_0(k)}.
$$

This is the conditional expectation of $S\,1\{J=j\}$ given the **single** score $K_j=k$. The products are orthonormal in the new patient's covariate distribution, so squared prediction error is the sum of squared coefficient errors. Projection onto each score separately gives achieved gain $\sum_k b_+(k) h(k)$ by sign symmetry. This benchmark requires one weighted matrix multiplication and a lookup per pair. A full posterior also uses the competition among all candidate scores.

### Proof of the upper bound

Let $\pi_{j,s}$ be the posterior probability of signed hypothesis $(j,s)$ given the full context. The conditional mean is optimal for squared error. Orthogonality gives

$$
G_*=E\sum_j(\pi_{j,+}-\pi_{j,-})^2
\ \le\ E\sum_{j,s}\pi_{j,s}^2
=E_P[\pi_{J,S}].
$$

Under a reference law $Q$ with fair independent $Z$ and uniformly sampled hidden hypothesis, $E_Q[\pi_{J,S}]=1/(2M)$. The posterior here is still the same function of the records. It lies in $[0,1]$, so its expectation under the true joint law $P$ cannot exceed the power of the best likelihood-ratio test with size $1/(2M)$. This is a direct testing argument of the kind used in [finite-sample coding converses](https://www.mit.edu/~medard/Itpaperaward/Channel%20Coding%20Rate.pdf). It bounds **prediction gain**, including that of estimators which never select a pair.

For the true signed orientation let $K$ count agreements. The likelihood ratio is $(1+d)^K(1-d)^{n-K}$, increasing in $K$. Compute the upper bound using a right-tail test of $b_0$ against $b_+$, randomizing at the boundary to achieve exact size. No Gaussian or independent-extreme-value approximation is needed.

### The threshold

The information per row in natural log units is

$$
I(d)=\tfrac12[(1+d)\log(1+d)+(1-d)\log(1-d)]\approx d^2/2.
$$

For fixed $d$ the optimal gain tends to 1 if $\log(2M)/n$ stays below $I(d)$ by a positive gap, and to 0 if above by a positive gap. Under the true hypothesis the log likelihood ratio divided by $n$ tends to $I(d)$. Below this complexity threshold the correct likelihood ratio overwhelms $2M$ and $h$ approaches the true sign. Above it, for any $c>0$ we have $E_P\pi_{J,S}\le c/(2M)+P(\mathrm{LR}>c)$. Choosing $c=\exp(n[I(d)+\epsilon])$ inside the gap sends both terms to zero.

For 500 variables the crossover $n\approx\log(2M)/I(d)$ is about **19,174, 3,879 and 1,722** at the three effect magnitudes. The finite-sample table shows how broad the transition is. These are design-specific benchmarks. An unrestricted random lookup table on $p$ binary features has a different limit. If each of its $2^p$ cell effects has an independent fair sign, the unseen-cell probability $(1-2^{-p})^n$ alone lower-bounds the fraction of effect MSE remaining.

### Why the earlier strong binary example is easier

In the [other control](pfn_estimator_theory_2026-12-18.md#3-is-there-enough-information-to-learn-a-pure-interaction) the control arm is free of the product, and the full contrast appears in treated patients. At 2,048 by 500 with $d=0.12$ the stated specialist has population RMSE below 0.67 points when magnitude and presence are supplied, compared with the 4.87-point lower bound in this symmetric example. Even though the CATEs agree, the data laws differ. In the first design, $m(X)=\mu_0(X)+e(X)\tau(X)$ carries information about the pair. Giving an oracle marginal outcome function there would leak extra information. In the symmetric experiment it is genuinely uninformative.


For completeness, a sharper prediction bound than the [earlier pair-identification argument](pfn_estimator_theory_2026-12-18.md#weak-pair-a-finite-sample-lower-bound-on-error) applies to that earlier randomized binary design. Supply the sign, magnitude, prognostic column and control risk $b\in\{.25,.51\}$, but hide the pair among $M'=\binom{499}{2}$. The same testing proof gives $G_*\le c/M'+E_Q[(L-c)_+]$ for any $c>0$, with $Q$ the null and $L$ the product likelihood ratio. Cauchy–Schwarz alone gives

$$
G_*\le\sqrt{\frac{(1+\tfrac{d^2}4\sum_b 1/[b(1-b)])^n}{M'}}.
$$

At $d=.036$ this is 6.25%. Evaluating the positive-part bound at $\log c=7.6363$ gives **3.41%** numerically. To reproduce, under $Q$ each row has ratio 1 with probability 0.5. For each $b$ and sign $s=\pm1$, ratios $1+sd/b$ and $1-sd/(1-b)$ have masses $b/8$ and $(1-b)/8$. Independently split each ratio between adjacent points of $\exp(.005k)$ preserving its mean. This is conservative by convexity in each factor. Multiply the rounded masses by their respective ratios and convolve this tilted integer-index law $n$ times. Average $(1-c\exp(-.005k))_+$ under the result and add $c/M'$. The two bounds differ because the treatment arms encode different information about the hidden pair.

### How a pair scan relates to an MLP

Consider a single hidden layer with the two ReLU units given above for each pair. In that basis let $g_b(x)=\sum_j b_j Q_j(x)$. Under the symmetric law the gradient of the empirical R-loss at $b=0$ is

$$
\frac{\partial L_n}{\partial b_j}(0)=-\frac{1}{2n}\sum_i Z_iQ_j(X_i).
$$

All scores are entries of $X^\top\operatorname{diag}(Z)X$. With a given signed coefficient $a$, the log likelihood ratio to zero is

$$
\frac n2\log(1-a^2)+\left(\sum_i Z_i Q_j(X_i)\right)\operatorname{atanh}(a).
$$

Consequently, **one gradient evaluated at zero, a fixed transformation of the scores and a softmax including the null suffice for exact Bayesian prediction** in this family. Put prior mass on each explanation in the softmax, and average $aQ_j(x)$ at the new patient. There is no need to learn these weights from simulated data if the likelihood and prior are fully specified. A general MLP starting with diffuse random weights must also find useful hidden directions. This example separates a good representation, good optimization and adequate data. [Barak and colleagues](https://arxiv.org/abs/2207.08799) study the optimization question for sparse parity under different assumptions.

The [soft weighting calculations](pfn_soft_pair_theory_2026-12-18.md) show why one can retain a very small number of terms *after* scoring the alternatives. In a wider problem it can be useful to learn which additional nonlinear features to propose, how to use variable meaning and how to shrink estimates when the simple likelihood assumptions fail.

### Extending the calculation to unequally allocated studies

Here is a local measure of information that applies beyond independent fair signs. Suppose the marginal outcome $m$, propensity $e$ and candidate shape $q$ are given. Keep $m$ fixed as we vary the effect $d q$, so binary risks are $m-e d q$ and $m+(1-e)d q$. Write $\operatorname{kl}(a,b)$ for the Bernoulli relative entropy. The information in one observation about this alternative versus a null with the same $m$ and $e$ is

$$
(1-e)\operatorname{kl}(m-e d q,m)+e\operatorname{kl}(m+(1-e)d q,m)
=\frac{e(1-e)d^2q^2}{2m(1-m)}+O(|dq|^3).
$$

This is a Taylor expansion around zero with risks away from the boundaries. For a Gaussian outcome with known common residual variance $\sigma^2$, replacing $m(1-m)$ by $\sigma^2$ makes the expression exact without the remainder. In both cases the amount of evidence depends on overlap *where the modifier varies*. A rare subgroup, a strongly imbalanced assignment rule or an unmeasured modifier can make a large cohort uninformative. In survival studies the event and censoring models determine information. Treating the observed censored time as a fully observed RMST outcome would give the wrong calculation.

A useful descriptive measure of the curvature of R-loss for a sign is $4\sum_i e_i(1-e_i)$. It equals $n$ under 50/50 allocation. In each of the three randomized product cases in the first [incomplete-record comparison](pfn_estimator_comparison_design_2026-12-18.md), 1,280 patients and allocation probabilities of 0.057 or 0.943 yield 277 on this scale. Restricting the sum to patients with both inputs recorded yields a median of 213. This describes residual treatment variation. An effective sample size for pair detection would require more assumptions. Prognostic information in the marginal outcome, varying outcome noise and the number of plausible interactions can all change difficulty.

### What missing query features cost even with unlimited training

In the [incomplete-record generator](../oci/tabular_pfn/unified_challenge.py) the binary group and its possible partner are independently shuffled signs, exactly balanced among the 128 queries. Their masks depend on other covariates. For the sign-reversal law we can integrate over missing signs while revealing all other covariates and the true outcome mechanism. This gives the estimator extra information, so its conditional squared error lower-bounds the expected error of an estimator with less information.

For $h$ unobserved signs within a balanced column, their conditional mean $b$ is minus the sum of the observed signs divided by $h$. The off-diagonal conditional covariance for two missing entries is $-(1-b^2)/(h-1)$ when $h>1$. For a product of two independent columns, multiply their conditional first and second moments elementwise. The two possible effect values for each query patient are known by evaluating opposite treatment signs in the simulator. Thus even on a nonlinear outcome scale the effect is affine in the missing sign or product. Denote its conditional covariance matrix over query patients by $V$. For $k$ patients, the unavoidable centered MSE is $\operatorname{tr}(V)/k-\mathbf1^\top V\mathbf1/k^2$.

| Panel of sign-reversing studies | Binary | Continuous | RMST |
|---|---:|---:|---:|
| Original 24 fresh populations | 87.3% | 86.6% | 86.0% |
| Three original product populations | 76.6% | 76.8% | 73.4% |
| New 24 balanced populations | 85.5% | 83.8% | 78.0% |
| Six new product populations | 79.9% | 76.8% | 75.0% |

These are ceilings on the fraction of **expected** true within-study variance recoverable given this privileged information. They condition on the observed records and average over possible hidden sign assignments. They do not imply that a real estimator can attain the ceiling. Only the missing signs are treated as unknown. Even knowing the exact mechanism would still leave one quarter of the variation in some groups unpredictable. The [calculation](../scripts/pfn_estimator/mask_bound.py) verifies the assignment draws, covariate order and case fingerprints. A richer clinical record could help by supplying information about otherwise missing modifiers.

## 3. What pretraining can buy

Let $F$ denote the true distribution of downstream studies and $f_F(D,x)=E_F[\tau(x)\mid D,x]$. A population risk decomposition for any fitted estimator is

$$
R_F(f)=E_F[\operatorname{Var}_F(\tau(X)\mid D,X)]+E_F[(f(D,X)-f_F(D,X))^2].
$$

More independent simulated studies can improve approximation to the simulator's Bayes rule. A better simulator can reduce the gap to $f_F$. More patients in **this** study can reduce the first term. If the relevant pair is drawn afresh without side information, knowing the entire prior leaves the identity uncertain. If a genuinely shared mechanism, validated marker panel or useful text representation narrows the alternatives, pretraining can alter the effective difficulty. [Schuessler, Sverdrup and Tibshirani](https://arxiv.org/abs/2505.00310) study transfer of prognostic evidence into R-learning. The pure pairs here deliberately lack that shortcut.

Given a broad realistic domain, compare three gaps.

1. **Information.** Evaluate the best applicable posterior or bounds in controlled families. Measure the remaining risk when the active pair is revealed.
2. **Search and representation.** Compare the MLP with all inputs, with only the active columns, and with the correct product supplied. The last two receive privileged information. Failure after supplying the product implicates fitting, shrinkage or tuning as well as signal strength.
3. **Prior mismatch.** Compare the PFN and the per-study learner on held-out mechanism families and varying study sizes. On identifiable problems, a consistent per-study learner eventually beats a fixed estimator whose bias persists. A PFN that approximates a consistent estimator can improve with the same data. There is no universal crossover.

### What a clinical prior might buy

A separate [simulation with an external list](pfn_estimator_mlp_design_2026-12-18.md#can-a-prior-over-clinical-variables-narrow-the-search) holds the entire symmetric study law fixed and adds a cue. Imagine a colleague who nominates 20 plausible variables out of 500 before seeing treatment assignment or outcomes. Let $r$ be the probability the list includes **both** members of the unknown pair when one exists. When the list is equally likely among qualifying lists, the prior mass per pair is $r/190$ inside and $(1-r)/124560$ outside. A uniform list has $r=190/124750$.

In 512 independent blocks the [exact posterior calculation](../scripts/pfn_estimator/side_information.py) gave the following risk percentage point errors averaged over the half-null mixture. The two candidate lists in each block represent inclusion and exclusion. Their risks are combined at the stated probability before taking the square root.

| Patients | True inclusion rate | Ignore list | Require both on list | Assume 80% | Correct weight |
|---|---:|---:|---:|---:|---:|
| 2,048 | Chance | 4.74 | 6.23 | 5.03 | 4.74 |
| 2,048 | 20% | 4.74 | 5.75 | 4.72 | 4.56 |
| 2,048 | 80% | 4.74 | 3.97 | 3.64 | 3.64 |
| 2,048 | 100% | 4.74 | 3.16 | 3.20 | 3.16 |
| 5,000 | Chance | 2.49 | 6.12 | 2.67 | 2.49 |
| 5,000 | 20% | 2.49 | 5.53 | 2.52 | 2.42 |
| 5,000 | 80% | 2.49 | 3.16 | 1.99 | 1.99 |
| 5,000 | 100% | 2.49 | 1.75 | 1.77 | 1.75 |

With 5,000 patients and a correct list 80% of the time, soft weighting reduced RMSE relative to a hard list by 1.17 points (paired 95% block bootstrap interval 1.13 to 1.21). The advantage relative to ignoring the list was 0.51 (0.44 to 0.58). Enough context data can overcome a misleading hint only when the unlisted alternatives still have some probability. The penalty for an incorrect hard list grew as a larger study made a search outside the list more productive.

In this design the informative list is independent of realized treatments and outcomes given the true pair. A reliability estimate of 80% is hypothetical. Study metadata, curated biomarkers or a representation learned from pretreatment text would have to demonstrate useful transfer on genuinely new settings. A shortlist computed from outcome associations on the same data does not supply independent prior evidence.

## 4. A practical rule for choosing or combining models

On synthetic studies compare paired squared errors against the oracle, clustering by independently drawn law or study. Report errors in study means and in centered effects. Include the constant-effect fit. On real data with credible identification, fix candidates before evaluating them on independent patients or genuinely held-out folds.

Let $f$ be the PFN, $g$ the fitted MLP R-learner, $h=g-f$. Use a validation signal $\Gamma$ with $E[\Gamma\mid X]=\tau(X)$. One choice for observed outcomes is

$$
\Gamma=\hat\mu_1-\hat\mu_0+
\frac{A(Y-\hat\mu_1)}{\hat e}
-\frac{(1-A)(Y-\hat\mu_0)}{1-\hat e}.
$$

Use known probabilities for randomized studies. In observational studies estimate validation nuisances independently of scored rows. Conditional bias is $(\hat e-e)[(\hat\mu_1-\mu_1)/\hat e+(\hat\mu_0-\mu_0)/(1-\hat e)]$. This needs overlap and adequate nuisance quality, as in [doubly robust CATE estimation](https://arxiv.org/abs/2004.14497). Survival needs a censoring-adjusted validation signal too. A raw residual-loss comparison targets overlap-weighted prediction error.

Write $A_h=E[h^2]$, $B_h=E[h(\Gamma-f)]$. Under the conditional-mean assumption the MLP wins on squared CATE error exactly when **$2B_h>A_h$**. The best convex blend $f+\lambda h$ uses $\lambda=\operatorname{clip}(B_h/A_h,0,1)$ if $A_h>0$. These follow by expanding a quadratic. Estimate the paired advantage with its uncertainty. A validation signal bias $b(X)$ can move that advantage by at most $2\sqrt{A_h}\|b\|_2$. If tuning a blend or selecting a winner, use separate data to report its performance. Do not interpret overlapped training folds as independent validation studies.

Even a true improvement may be hard to validate. In the symmetric randomized example $\Gamma=Z$ is valid. Comparing a hypothetical perfect predictor with zero, the paired advantage has mean $d^2$ and standard error $2d\sqrt{(1-d^2)/n_{\rm val}}$. At $d=.036$ and 2,048 independent validation patients the mean is only **0.82 standard errors**. Uncertainty in **evaluation** can persist even if training succeeds.

## Reproduce the symmetric prediction bounds

For the mixture, each score's predictor is its own conditional mean coefficient under the actual amplitude prior. The upper bound gives the estimator the true magnitude and weights the resulting bounds by prior times squared amplitude. These finite sums use ordinary floating-point arithmetic.

```python
import numpy as np
from scipy.stats import binom

def bounds(n, p, sizes, masses):
    # Equal signs. Any remaining probability is assigned to the null.
    M = p * (p - 1) // 2
    d, w = np.asarray(sizes), np.asarray(masses)
    k = np.arange(n+1)
    null = binom(n, .5)
    prob = binom.pmf(k, n, (1+d[:, None])/2)
    num = (w*d/2) @ (prob - prob[:, ::-1])
    den = (M - w.sum()) * null.pmf(k) + (w/2) @ (prob + prob[:, ::-1])
    h = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    size = 1/(2*M)
    t = int(null.isf(size))
    mix = (size - null.sf(t))/null.pmf(t)
    power = prob[:, t+1:].sum(axis=1) + mix*prob[:, t]
    energy = w @ d**2
    return num @ h / energy, (w*d**2) @ power / energy

for n, p in [(2048, 32), (2048, 500), (5000, 32), (5000, 500), (20000, 500)]:
    for d in [.036, .08, .12]:
        print(n, p, d, bounds(n, p, [d], [1.]))
    print(n, p, "mixture", bounds(n, p, [.036, .08, .12], [1/6]*3))
print(2048, 5000, .20, bounds(2048, 5000, [.20], [1.]))
```
