# Which treatment effects should the PFN be able to learn?

**December 18, 2026 · Mathematical analysis for the v5 pilot**

I derived these predictions from the [pilot design](../scripts/pfn_v5_pilot.py), its [scoring design](../scripts/evaluate_pfn_v5_pilot.py) and the [earlier frozen-model diagnostics](pfn_v5_mechanism_review_2026-12-18.md). I have not inspected the pilot outputs. The percentages below come from calculations on the stated probability laws.

## The decision

**Separate the evidence for an interaction from the prior probability that it exists. Predict the two adjusted means directly and constrain the uncertainty model to agree with them.** I would keep the joint binary, continuous and RMST model and test these changes to its statistical operations before increasing its size.

There are three distinct reasons for a small estimate.

- **The observations do not distinguish the possibilities.** In a precise version of the 500-variable pilot, even an estimator given the control equation and the effect sign has at least a **67.6%** chance of naming the wrong pair for a 3.6 percentage point interaction.
- **The estimator discards information.** At 12 points in the same design, one matrix multiplication and a discrete threshold can find the correct pair and sign with probability **at least 99.03%**, while controlling false detections at 1% on its corresponding null. This bound holds under both treatment assignment rules in the clean controls. Its assumptions matter enormously.
- **The training objective rewards shrinkage.** In a worked example the posterior mean of a normalized effect is 0.025. The active effect loss alone prefers 0.00217, even for an infinitely powerful model. The other losses also matter.

The first case calls for more information or appropriately wide uncertainty. The second calls for a different estimator. The third calls for a choice of scientific target and a loss consistent with it. A single aggregate validation number cannot diagnose which occurred.

[Loss and targets](#1-specify-what-optimal-means) · [Arm readout](#2-how-an-adjusted-solver-can-produce-confounded-final-risks) · [Pair bounds and specialist](#3-is-there-enough-information-to-learn-a-pure-interaction) · [Gate predictions](#predictions-for-the-ongoing-design-made-without-its-results) · [Decisions](#experiment-order-after-the-pilot)

## 1. Specify what optimal means

Let $D$ be the context study, $X$ the visible pretreatment record, $A$ the binary treatment and $Y$ the endpoint. For survival, use $Y=\min(T,H)/H$ at the declared horizon $H$ and multiply by $H$ to report days. The target laws for a study $\theta$ are

$$
\mu_a(x)=E_\theta[Y^a\mid X=x],\qquad
\tau(x)=\mu_1(x)-\mu_0(x),\qquad
\Delta=E_{X\sim F_*}[\tau(X)].
$$

$F_*$ is the target population. A patient's contrast is a difference between two conditional expectations. A contrast for a patient with a particular chart can differ from what we could estimate with the complete underlying state. For an adverse outcome, a negative difference favors treatment 1. For days alive the sign reverses in the interpretation.

**Bayes result.** Let $O$ contain only information the model may actually use at prediction time. Under a joint law for studies and observations, stack the desired arm means, average and patient deviations in a vector $U$. For any positive definite weight matrix $W(O)$, conditional squared-error risk splits as

$$
E[\|U-d\|_W^2\mid O]
=\operatorname{tr}\{W\operatorname{Cov}(U\mid O)\}
 + \|E[U\mid O]-d\|_W^2.
$$

The cross term vanishes by conditioning. The unique optimum is the posterior mean and it commutes with known linear contrasts, including subtraction of arms. Its in-distribution calibration follows from $E[\tau\mid E[\tau\mid O]]=E[\tau\mid O]$. A network approximates this result only to the extent that its information, loss, training distribution, capacity and optimization permit. This is the decision-theoretic part of [prior-data fitted networks](https://arxiv.org/abs/2112.10510). A model can rank effects accurately after a monotone rescaling and still miss their magnitudes.

If a simulator generates a latent full-record mean, the squared-error optimum averages over its hidden state given $O$. It recovers the corresponding visible-record estimand when the input and simulation sampling scheme condition on the right information. It can inherit a wrong distribution of the missing facts. For a visible-record benchmark, integrate hidden states conditional on the visible record and fixed study law. Report full-state error separately. Generate the study parameters before sampling the test patients. A different query batch should not change a given patient's truth.

**Identification boundary.** In observational data, identifying these arm means by outcome regression needs a well-defined treatment and index date, consistency, exchangeability given an appropriate adjustment set, and positive probability of both treatments there. A smaller adjustment set can differ from the set of features defining a subgroup. Censoring adds a further requirement in Section 6. Supplying a known randomized design, known allocation probabilities and reliable measurement metadata to the PFN can change what it can infer.

In the [two observationally identical populations](../reports/pfn_foundations_audit_2026-12-18.md#why-more-context-alone-cannot-settle-this), the conditional contrasts are $+0.10s$ and $-0.10s$ for the same measured $s=\pm1$. With the design hidden, every algorithm produces the same distribution of predictions $d$ in the two worlds. Average their squared errors and get $E[d^2]+0.01$. The worst-case RMSE is therefore at least ten points, attained by zero. With prior mass $p$ on the first world, the Bayes answer is $(2p-1)0.10s$ at every sample size. A small answer here is entirely rational. Report sensitivity to plausible confounding assumptions.

### Average effects versus personalization

For a fixed, equally weighted target panel, take $e_i=\hat\tau_i-\tau_i$. The identity

$$
\frac1m\sum_i e_i^2=\bar e^2+\frac1m\sum_i(e_i-\bar e)^2
$$

explains how an apparent improvement can consist entirely of study mean accuracy. Use a weighted version for a specified target population. The centered deviation is defined relative to that reference population, never an arbitrary minibatch of downstream requests.

For training, let $\delta_i=\tau_i-\Delta$, and define $\hat\mu_a,\hat\Delta,\hat\delta$ coherently from the same output. Use positive, separately reported terms for arm MSE, average effect MSE and deviation MSE. Normalize by fixed units or a scale available from the context. A larger coefficient on the deviation term trades off finite-capacity errors without changing the unrestricted Bayes target when the reference panel and weights are part of $O$. If queries are processed one at a time, a paired squared difference of errors from two independent queries estimates twice the within-study error variance. Keep the mean term too. If the unseen study or other queries reveal additional information about the law, a restricted pointwise architecture need not attain the joint Bayes optimum.

Do not divide by the oracle study's effect variance simply to make weak signals matter. A hidden label-dependent weight $w$ generally changes the target to $E[wU\mid O]/E[w\mid O]$. In binary studies, a fixed log odds ratio $\gamma$ yields absolute contrast $\operatorname{expit}(\operatorname{logit}p+\gamma)-p$. The baseline risk $p$ is essential for the absolute prediction even if it does not modify $\gamma$. Keep that distinction in feature supervision.

### A source of suppression in the loss itself

The [active CATE and auxiliary ridge losses](../oci/tabular_pfn/model.py#L2645) each include $R+0.5\sqrt{R+10^{-4}}$ for episode-level normalized MSE $R$. Its derivative with respect to $R$ peaks at 26 near zero. This gives easy, nearly correct episodes greater marginal weight per unit squared error.

**Exact example for this loss component.** Suppose every plausible effect on a query panel equals a scalar $B$ times one known pattern of unit root mean square. Conditional on the observed data, $P(B=0)=0.9$ and $P(B=0.25)=0.1$. For a proposed amplitude $b$, $R=(B-b)^2$. Differentiation gives

$$
0=0.9 f(b)+0.1 f(b-0.25),\quad
f(t)=t\left(2+\frac{0.5}{\sqrt{t^2+10^{-4}}}\right).
$$

The unique root is **0.0021743**, compared with **0.025** under squared error. The square root moves the decision toward a geometric median. The reverse direction is possible with a different posterior. This example isolates the effect term. Histogram likelihood and shared parameters influence the actual model, so 91% attenuation is not a forecast for the whole network.

**Test.** Compare pure normalized MSE on both CATE terms with the current loss at comparable initial gradient scales. Report calibration conditional on evidence strength, false deviations under exact nulls and average effect bias. Fixing gate sensitivity alone leaves this optimization incentive in place.

## 2. How an adjusted solver can produce confounded final risks

For binary outcomes, write $h$ for the logit of the crude arm rate and $p$ for the fully adjusted probability. Set learned shift and attention to zero. The [arm grid](../oci/longitudinal/model.py#L111) and [solver head](../oci/tabular_pfn/model.py#L2488) give, at interior centers,

$$
s_j=6\sinh(2u_j)/\sinh(2),\quad c=\operatorname{logit}(p)-h,\quad
w_j\propto \exp[-(s_j-c)^2/(2\sigma^2)],\quad
v_j=\operatorname{expit}(h+s_j).
$$

The predicted risk is $\bar v=\sum_j w_j v_j$ for normalized weights. Differentiating while holding $p,\sigma$ fixed gives the exact sensitivity

$$
\frac{d\bar v}{dh}=E_w[v(1-v)]-\operatorname{Cov}_w(v,s)/\sigma^2 .
$$

There is no general cancellation. Grid points are concentrated near $s=0$, which tracks the crude risk. A continuous approximation puts density proportional to $(a^2+s^2)^{-1/2}$ on offsets, with $a=6/\sinh(2)$. Taylor expansion away from the boundaries for widths large relative to bin spacing but small relative to the curvature scale gives

$$
\bar v-p \ \approx\ \sigma^2p(1-p)
\left(\frac{1-2p}{2}-\frac{c}{a^2+c^2}\right).
$$

The first term is inverse-logit curvature. The second pulls toward the crude arm risk. Weighting by spacing addresses only the second effect.

**Exact finite-grid illustration.** In the clean null, equal strata have risks 0.25 and 0.50, assignment is 0.20 or 0.80, and crude arm risks are 0.30 and 0.45. Use perfect solver inputs and 129 equally spaced $u_j$ on $[-1,1]$. The same width in both arms gives the following by summation.

| Width | Predicted control risk | Predicted treated risk | False effect in percentage points |
|---:|---:|---:|---:|
| 0.2 | 0.37506 | 0.37650 | 0.145 |
| 0.6 | 0.37605 | 0.38673 | 1.069 |
| 0.8 | 0.37733 | 0.39356 | 1.623 |
| 1.0 | 0.37911 | 0.40047 | 2.136 |

Reversing assignment reverses the sign. These are assumed widths and an isolated calculation. The pilot uses learned widths.

### The constraint should hold at the last operation

The pilot tilts the probabilities by $\exp(\eta s_j)$ until $E[v]$ equals the shifted solver target. Since $\partial_\eta E[v]=\operatorname{Cov}(v,s)>0$ on a nondegenerate ordered grid, the root is unique when the requested mean is in the interior of its support. The finite search range, numerical clamps and possible support truncation matter. Then attention adds residual logits $r_j$. Its exact change to the mean is

$$
E_{w_1}[v]-E_{w_0}[v]=\int_0^1\operatorname{Cov}_{w_t}(v,r)\,dt,\qquad
w_{t,j}\propto w_{0,j}\exp(t r_j).
$$

Thus the pilot fixes one pathway. The final prediction can still undo adjustment.

**Proposed design.** Predict an explicit adjusted point estimate with an explicit learned deviation. Use separate shape logits $\ell_j$ after all attention. Given feasible target mean $m$, choose

$$
p_j^\star\propto \exp(\ell_j+\lambda v_j),\qquad \sum_j p_j^\star v_j=m.
$$

The Lagrange equations show this is the unique minimum of $D_{\rm KL}(p\,\|\,\operatorname{softmax}\ell)$ under the mean constraint. The root derivative is $\operatorname{Var}(v)$. A tilt by the outcome value $v$ gives this minimum, whereas the pilot tilts by offset $s$. Near a support endpoint the derivative becomes small. Handle exact endpoints as point masses. A simpler initial comparator trains the point estimate alone.

Make the likelihood labels coherent too. The [present targets](../oci/tabular_pfn/model.py#L2626) are smoothed around a latent-grid location. Cross-entropy recovers the conditional expectation of that smoothed label vector in the unrestricted limit. Its implied mean need not equal the conditional mean of the oracle. Instead split an in-range target between its two neighboring **outcome** values with linear interpolation weights. The bin expectation then equals the target exactly, including after conditioning. A separate uncertainty loss must be checked for coverage. Two arm marginals alone cannot recover the covariance needed for a CATE interval.

For binary risk and normalized RMST, use support covering $[0,1]$ including both endpoints. The current binary logit grid has finite reach. At a crude rate of 0.001 its upper edge is only about 0.288. Check clipping rates and tails by endpoint. For continuous means, specify how mass outside the finite grid is handled.

To preserve a chosen absolute contrast, set the midpoint $b$ and output $b-\tau/2,b+\tau/2$. With bounded endpoints constrain $|\tau|\le1$ and $|\tau|/2\le b\le1-|\tau|/2$. Separate clipping of the two arms can silently change the contrast. Enforce exact treatment recoding symmetry by averaging predictions from the original and label-swapped study after mapping both back to the same orientation, provided all arm metadata and priors are recoded too. By convexity this cannot increase **average** squared risk on a swap-symmetric benchmark. It need not improve a single study.

## 3. Is there enough information to learn a pure interaction?

Consider the [independent pair controls](../scripts/evaluate_pfn_v5_pilot.py#L16) as probability laws with fresh iid context patients. Assume independent fair signs $X_j$, a prognostic sign $L$, a distinct pair $q_*=X_jX_k$, and sign $\xi\in\{-1,1\}$. The binary endpoint obeys

$$
P(Y=1\mid X,A)=0.38+0.13L + A\,d\,\xi q_*.
$$

Treatment probability is either 0.5 or $0.5+0.3L$. Neither treatment nor prognosis singles out a member of the active pair. The evaluator knows the identity of the relevant columns to calculate truth. The estimator gets no such identity, seed, label or hint.

### Strong pair. A finite-sample upper bound on error

Among the $m$ treated rows, count the matches $K_j$ between each candidate sign product $q_j$ and $2Y-1$. Test both signs by also considering $m-K_j$. Pick the pair and orientation with the largest count. The counts for all $M=P(P-1)/2$ pairs require just the off-diagonal entries of $X^\top\operatorname{diag}(A(2Y-1))X$ and the treated count.

**Why this works.** The correct signed count $K$ is binomial with parameters $m,0.5+d$. The baseline cancels on averaging over the two equally likely product signs. For every wrong pair, its product is a fair sign independent of the true product and $Y$ conditional on treatment. This holds even if the candidate shares one modifier or includes $L$. Condition on $L$ and the true product and there is still a free fair sign in the wrong product. Thus each wrong-pair count is $\operatorname{Bin}(m,0.5)$ independently of $K$. Different wrong counts can be dependent.

Let $B_m(k)=P(\operatorname{Bin}(m,0.5)\ge k)$. Conditional on $m,K$, count ties as failures. Error is bounded by 1 if $K\le m/2$, otherwise by $\min\{1,2(M-1)B_m(K)\}$ by a union bound. To protect nulls require $2M B_m(K_{\rm winner})\le\alpha$ to declare a pair. Under the clean null, every tested product is fair conditional on the treated outcome, so the probability of any declaration is at most $\alpha$. For the strong alternative allow error 1 whenever $2M B_m(K)>\alpha$ too.

Averaging over $m\sim\operatorname{Bin}(2048,0.5)$ and the correct signed $K$ for $P=500,d=0.12$ gives

| Rule | Upper bound on wrong pair, wrong sign or failure to detect |
|---|---:|
| Always choose a pair | 0.1526% |
| Allow no declaration, 1% familywise null threshold | 0.9654% |

These bounds apply to both assignment rules. They concern recovery in repeated iid contexts, independent of how the evaluation queries are ordered. They do not establish perfect amplitude estimation. If the magnitude is supplied, the first bound plus orthogonality of distinct products implies population prediction RMSE under 0.67 points, with the extra opposite-sign error probability bounded by $P(K\le m/2)<5\times10^{-15}$.

**Do not deploy the treated-only scan as a general causal estimator.** It would treat a prognostic pair as an effect modifier. Correlated covariates, prognostic products, treatment selection on the pair or informative chart capture can invalidate the calculation. Its purpose is to prove that the strongest clean test is learnable. A negative control with the same pair in both arm prognoses and zero treatment effect should be mandatory for any shortcut using this structure.

**A specific trap in the pilot's main-effect case.** Let the modifier be a single sign $B$ with treatment coefficient $dB$, and retain observational assignment $P(A=1\mid L)=0.5+0.3L$. In treated patients $E[L\mid A=1]=0.6$. Consequently $E[(2Y-1)LB\mid A=1]=1.2d=0.144$ at $d=0.12$, even though there is no causal pair. The product of the prognostic variable and the modifier now looks active. Here the ideal residual numerator instead contains $E[e(1-e)LB\,dB]=0$, since $e(1-e)=0.16$ is constant. Include single-variable alternatives and compare their support explicitly.

The specialist below receives **context rows only** with complete binary covariates. It returns the winning columns and sign or no declaration. The matrix multiplication uses a floating-point accumulator to avoid integer overflow.

```python
import numpy as np
from scipy.stats import binom

def pair_specialist(X, treatment, y, alpha=.01):
    keep = np.asarray(treatment) == 1
    z = 2 * np.asarray(X, dtype=float)[keep] - 1
    response = 2 * np.asarray(y, dtype=float)[keep] - 1
    m, p = z.shape
    if not m or p < 2:
        return None
    i, j = np.triu_indices(p, k=1)
    score = (z.T @ (response[:, None] * z))[i, j]
    winner = np.argmax(abs(score))
    k = int(round((m + abs(score[winner])) / 2))
    if p * (p - 1) * binom.sf(k - 1, m, .5) > alpha:
        return None
    return i[winner], j[winner], np.sign(score[winner])
```

### Weak pair. A finite-sample lower bound on error

Now even tell the estimator the prognostic column, the baseline equation, assignment probabilities, sign and magnitude. Choose the unknown pair uniformly among $M'=\binom{499}{2}$ products on the remaining columns. Use fresh independent test patients without leaking which features were balanced to build a query panel.

With randomized treatment, average KL divergence of the context from the no-effect law equals

$$
K_0=\frac{n}{2}\frac14\sum_{p\in\{0.25,0.51\}}\sum_{s=\pm 1}
 D_{\rm KL}(\operatorname{Bern}(p+sd)\,\|\,\operatorname{Bern}(p)).
$$

This upper-bounds mutual information between pair identity and data because the mixture of pair laws minimizes average divergence to a common reference. [Fano's inequality](https://arxiv.org/abs/1901.00555) gives $P(\text{wrong pair})\ge1-(K_0+\log2)/\log M'$. At $d=0.036,n=2048$ we get $K_0=3.1031$ nats and a **67.64%** lower bound.

Orthogonality gives distance $\sqrt{2}d$ between any two candidate effect functions in population $L^2$. Map any estimated function to its nearest candidate. A wrong choice implies distance from truth at least $d/\sqrt{2}$ by the triangle inequality. Consequently any estimator has root expected integrated squared error at least $d\sqrt{0.6764/2}$, or **2.09 percentage points** under this prior. This applies to prediction of the entire effect function on fresh patients. It is not a lower bound on the reported RMSE of twelve fixed seeds. At $d=0.12$ the Fano bound becomes vacuous, consistent with the strong-pair analysis.

### What an optimal benchmark looks like under a specified pure-pair law

If baseline, effect size and likelihood are known, a uniform prior over signed pairs yields a closed-form posterior. On treated rows let $f_{i,+},f_{i,-}$ be the likelihoods for the two product orientations. Set $w_i=\tfrac12\log(f_{i,+}/f_{i,-})$, and put $w_i=0$ on control rows. For each product compute $r_j=\sum_i q_{ij}w_i$. The pair-independent terms cancel. Its posterior signed weight is

$$
h_j=P(j,+\mid D)-P(j,-\mid D)=\frac{\sinh r_j}{\sum_k\cosh r_k}.
$$

Use log-sum-exp in software. The conditional mean of the contrast is $\tfrac12(d_+(x)+d_-(x))+\tfrac12(d_+(x)-d_-(x))\sum_j h_j q_j(x)$, where $d_\pm$ are the two possible arm differences. This benchmark integrates uncertainty about the pair instead of picking a winner.

| Pilot outcome | Treated-row weight |
|---|---|
| Binary with baseline $p_i$ | $\tfrac12\log[f_{\rm Bern}(Y_i;p_i+d)/f_{\rm Bern}(Y_i;p_i-d)]$ |
| Gaussian with variance 1 and baseline $m_i$ | $d(Y_i-m_i)$ |
| Exponential survival with rates $r_i^0\exp(\mp k)$ | $r_i^0 U_i\sinh k-k\Delta_i^{\rm event}$ |

The survival formula follows by subtracting log likelihoods $\Delta_i^{\rm event}\log r-rU_i$ for observed time $U_i$ and event indicator. Independent censoring conditional on recorded treatment and covariates contributes identical factors under the two orientations. This is a diagnostic comparator restricted to the stated law. General RMST estimation need not assume exponential or proportional hazards.

## 4. Why the learned gate can erase a correctly identified pair

Write $e(X)=P(A=1\mid X)$, $m(X)=E[Y\mid X]$ and $q$ for a standardized product. Under the identification assumptions,

$$
Y-m(X)=(A-e(X))\tau(X)+\epsilon,\quad E[\epsilon\mid X,A]=0 .
$$

This is the foundation of the [R-learner](https://arxiv.org/abs/1712.04912). The population residual loss in excess of truth is $E[e(1-e)(\hat\tau-\tau)^2]$. When the fitted function class is restricted it favors regions of good overlap, which can differ from the clinical target distribution.

For one orthogonal pair with $D_q=\sum_i (A_i-\hat e_i)^2 q_i^2$, multiplying the column by $g$ before ridge regression retains the fraction

$$
R_g=\frac{D_qg^2}{D_qg^2+\lambda}
$$

of its ordinary least squares coefficient on the original scale. In the [actual solver](../oci/tabular_pfn/model.py#L2232) this calculation describes one penalty and an isolated column. Other features and the learned blend of penalties matter. At $n=2048$ under randomization, $D_q\approx512$. With $\lambda=1.29$ from the frozen diagnostics, $g=0.001$ retains **0.040%**, $g=0.05$ retains **49.8%**, and $g=1$ retains **99.75%**. Also $\partial R_g/\partial\log g=2R_g(1-R_g)$. Learning through this route can be very slow even after replacing the hard clamp by a smooth one.

### Predictions for the ongoing design, made without its results

The [second-stage descriptor](../oci/tabular_pfn/model.py#L1667) is a normalized residual inner product, after a [separate all-pairs search](../oci/tabular_pfn/model.py#L886). With ideal nuisance functions and a unit product, replace sample moments by their population counterparts to obtain

$$
|z|\ \approx\ \frac{\sqrt n\,|E[v(X)q(X)\tau(X)]|}
{\sqrt{E[v(X)q(X)^2]\,E[(Y-m)^2]}},\qquad v=e(1-e).
$$

For the randomized binary control, $v=0.25$, $E[(Y-m)^2]=0.38(0.62)-0.13^2-0.12^2/4=0.2151$, yielding $\sqrt{512}(0.12)/\sqrt{0.2151}=5.85$. Observational assignment gives $v=0.16$. The pilot evidence path has midpoint $\sqrt{2\log(500\cdot499/0.05)}=5.554$. When the old neural logit is very negative the one-column 50% ridge retention point is around **5.18** under the above penalty. A gate midpoint is different from a coefficient's half-retention point.

| Population plug-in, 2,048 patients | Strong randomized | Strong observational | 30%-strength randomized |
|---|---:|---:|---:|
| Binary | 5.85 | 4.70 | 1.74 |
| Continuous | 13.00 | 10.56 | 4.06 |
| RMST, complete follow-up reference only | 8.94 | 7.26 | 2.74 |

The continuous residual variance is $1+v d^2$. For the RMST reference use the exponential moments $(1-e^{-r})/r$ and $2[1-e^{-r}(1+r)]/r^2$ for the first and second moments of time truncated at one, then average over prognosis, treatment and pair signs. Actual censoring and the imputation score change those numbers. The descriptor has no guaranteed standard normal null distribution. These are neither measured scores nor statistical power calculations.

I expect the evidence gate to help strong continuous pairs most consistently. Binary randomized pairs should be more variable, observational binary should benefit less and the weak binary signal should remain difficult. The mean head should lower sensitivity to assignment on average in the exact nulls, with no guarantee for the final attention correction. The short v5 continuation by itself may leave previously clamped gates suppressed.

### A principled alternative to the gate

**Exact under a working model.** Suppose a residual vector $r$ has covariance $C\succ0$ under no additional pair. Let the alternatives add one candidate column $b_j$ times a Gaussian coefficient with variance $s^2$. Assume Gaussian residuals, a fixed design, known $C$, and prior probabilities $\pi_0,\pi_1,\ldots,\pi_M$ for null and mutually exclusive alternatives. Completing the square gives

$$
D_j=b_j^\top C^{-1}b_j,\qquad z_j=b_j^\top C^{-1}r/\sqrt{D_j},\qquad
S_j=\frac{s^2D_j}{1+s^2D_j},
$$

$$
B_j=\frac{\exp(S_j z_j^2/2)}{\sqrt{1+s^2D_j}},\quad
p_j=\frac{\pi_j B_j}{\pi_0+\sum_k\pi_k B_k},\quad
E[\beta_j\mid r]=p_j S_j\frac{b_j^\top C^{-1}r}{D_j}.
$$

This separates multiplicity ($p_j$) from conditional amplitude shrinkage ($S_j$). It holds for correlated alternative columns because only one can be active in this calculation. With uniform mass among alternatives $\pi_j=(1-\pi_0)/M$, the log prior odds against the null contain a $-\log M$ term. [Scott and Berger](https://arxiv.org/abs/1011.2333) discuss how multiplicity depends on the variable selection prior.

There is a direct bridge to a PFN. Learn prior mass on null, main, pair and higher-order models and distributions of effect sizes from synthetic tasks, preferably using design metadata and covariates. Let observed treatment and outcome evidence update those odds. Avoid using the same outcome score to set a prior and to compute a Bayes factor unless modeling that dependence explicitly. Multiple simultaneous effects need a larger model space or an approximation. A mixture over a small grid of effect sizes can replace a single slab variance.

A top-32 outcome-based screen followed by renormalization on just those 32 terms generally drops posterior mass. Keep an explicit remainder, or calculate the normalizer in blocks across all pairs. With diagonal weights, sufficient statistics for product terms can use matrix multiplications of $X$ and its elementwise square. Exact full posterior prediction for every pair is more expensive. Benchmark the approximation on small widths first. A learned summary of correlated products is not automatically an independent sample of scores.

### How much prior structure should the solver exploit?

The clean scan uses all treated information. The residual score subtracts much of the same signal to protect against an arbitrary prognostic product. This difference is a choice about the nuisance function.

Consider one fixed product $q$ after other prognostic terms have been removed. Use $r=\gamma q+\beta A q+\epsilon$, $\epsilon\sim N(0,\sigma^2 I)$ and $\gamma\sim N(0,\omega^2)$ independent of $\beta$. Integrate out $\gamma$. The previous formula has $C=\sigma^2 I+\omega^2 q q^\top$. With $N_q=\sum q_i^2$, $\bar e_q=\sum A_iq_i^2/N_q$ and $\rho=\omega^2N_q/(\sigma^2+\omega^2N_q)$, direct inversion gives

$$
b^\top C^{-1}r=\frac{\sum_i(A_i-\rho\bar e_q) q_i r_i}{\sigma^2},
\qquad D=\frac{N_q\bar e_q(1-\rho\bar e_q)}{\sigma^2}.
$$

At $\rho=0$ this is a treated-only score. At $\rho\to1$ it removes the entire fitted prognostic pair. In balanced randomization the first has twice the information **if the no-prognostic-pair assumption holds**. For a fixed nonzero prognostic coefficient, the unshrunk partial estimate has bias $\gamma(1-\rho)/(1-\rho\bar e_q)$. This calculation exhibits both sides of the trade-off. A scalar centering term cannot by itself handle general confounding.

**Design candidate.** Average over prognostic-only, treatment-only, shared and null hypotheses for each proposed feature. Use their full likelihoods, including the likelihood of a prognostic signal under the null of no effect. Retain a flexible nuisance-adjusted alternative. An independent propensity model and distinct prognosis and effect regularization have precedent in [Bayesian causal forests](https://arxiv.org/abs/1706.09523). A prognostic-only pair, an instrument-only pair, a pure modifier, a shared pair and correlated proxies should all face the same algorithm. This is more informative than evaluating only pure pairs.

## 5. Protect the cohort effect separately

For binary and continuous outcomes, fit nuisances on folds excluding the patient being scored. Let $\hat e,\hat m$ denote estimated propensity and marginal conditional mean with errors $u=\hat e-e,w=\hat m-m$. At fixed $X$ and fixed nuisance estimates, the unrestricted residual regression solves

$$
\tau_R=\frac{e(1-e)\tau+uw}{e(1-e)+u^2}.
$$

Expand the numerator and denominator of the conditional least squares solution to verify this. There is second-order error near the truth, potentially large at poor overlap. A correct marginal outcome alone leaves attenuation if propensity is wrong. In the PFN, leave-one-out ridge conditional on selected features does not ensure that the patient's label was omitted from feature construction, screening or tuning.

An alternative uses arm regressions $\hat\mu_a$ and the augmented inverse probability score

$$
Z_a=\hat\mu_a(X)+\frac{1\{A=a\}}{\hat e_a(X)}[Y-\hat\mu_a(X)].
$$

Conditional bias is $(1-e_a/\hat e_a)(\hat\mu_a-\mu_a)$, zero if either nuisance is correct. Average $Z_1-Z_0$ to estimate the context population's effect. With sufficient overlap, cross-fitting, consistent nuisances and an error product smaller than $n^{-1/2}$ in order, this supports efficient estimation of a population average under standard iid regularity conditions. Regressing the score on $X$ to estimate patient effects is harder and can have high variance. See [Kennedy's analysis of doubly robust CATE estimation](https://arxiv.org/abs/2004.14497).

For experiments, compare a cross-fitted average plus the PFN's centered deviations with the unconstrained model on the **same target population**. To shift a panel to a given average, the minimum squared change to predicted effects is a common additive shift. With box constraints, clip the shifted values and solve for the common shift achieving the desired mean. This follows from the Lagrange multiplier on the average constraint. A noisy anchor can hurt. Measure its error, the centered component and overlap separately. A different target population requires explicit standardization or transport assumptions.

## 6. RMST needs a censoring model even with a direct point target

The [current working time](../oci/tabular_pfn/outcomes.py#L863) uses a proportional-hazards approximation to fill in early censoring, followed by a direct RMST predictor. If the imputation model misses the active pair, it can suppress the very residual interaction being screened.

For continuous time, condition on $X,A$. Assume independent censoring and sufficient follow-up through $H$. Let $S,G$ be event and censor survival, $h$ the event hazard, $N$ the observed failure counting process and $R$ the at-risk indicator. A candidate pseudo-outcome is the average over $0\le t\le H$ of

$$
\hat S(t)\left[1-\int_0^t
\frac{dN(u)-R(u)\hat h(u)du}{\hat S(u)\hat G(u)}\right].
$$

Use compatible positive $\hat S,\hat h$ on the interval. For fixed nuisance functions, the expected numerator is $SG(h-\hat h)du$. It vanishes if the event hazard is correct. If $\hat G=G$, the expected integrand is $-d(S/\hat S)$, again giving $S(t)$ in expectation. This yields a direct normalized RMST signal suitable for the preceding treatment score. It needs its own diagnostics for small denominators, censoring by treatment, competing risks and tied day-level times. Discrete time needs the corresponding product-limit derivation. See [Cui et al. on estimating heterogeneous effects with censoring](https://arxiv.org/abs/2001.09887). This construction does not require a survival-curve output from the final PFN.

## 7. A principled role for a generator that challenges the model

Suppose the plausible study families have joint laws $P_k$ on observations and targets. Write $f_k(O)=E_k[U\mid O]$ and $R_k(d)$ for squared risk. For weights $w$ on families, the exact mixture solution under common observation densities $p_k$ is

$$
d_w(O)=\frac{\sum_k w_k p_k(O) f_k(O)}
{\sum_k w_k p_k(O)}.
$$

The weights after seeing the data depend on how well the observed study fits each family. For a finite family with common support, bounded targets, unique Bayes actions and differentiable mixture risk, maximize

$$
V(w)=\inf_d\sum_k w_k\{R_k(d)-R_k(f_k)\}.
$$

This function is concave as the infimum of linear functions. At a maximizing mixture, the derivative toward any single family is nonpositive. By the envelope identity this means that family's excess risk at $d_w$ is at most $V(w)$. No estimator can beat the maximal mixture lower bound on its own worst-case excess risk. Thus this ideal solution minimizes worst-case **regret** over the specified families. The subtraction prevents inherently noisy families from winning just because their irreducible errors are large.

This gives a reason to revisit the teacher with paired excess-risk feedback against strong per-family specialists on independent studies. A specialist is an imperfect surrogate for $f_k$. Short SGD updates, restricted architectures and finite panels break the exact guarantee. Keep an independent evaluation distribution, preserve null controls and distinguish recoverable cases from observationally identical alternatives. Worst-case absolute risk alone can rationally drive the model to zero.

## Experiment order after the pilot

1. **Point targets.** Compare normalized MSE on both effect terms and an explicit coherent arm mean against the current objective. Test the final head for assignment sensitivity after attention. Keep nonzero controls and calibration slopes alongside null results.
2. **Interaction information.** Run the specialist below, then a posterior model with uncertainty about prognostic versus treatment roles. Record selection, posterior mass, ridge attenuation and final amplitude separately. Require tests with prognostic pairs, treatment selection and missing records.
3. **Causal safeguards.** Test cross-fitted average anchoring and censoring adjustment separately. Measure transfer to a different mechanism family before changing the generator weights again.

## Reproduce the strong-pair probability bound

This CPU calculation sums the binomial law. It has no model or pilot outputs as inputs. The two calls give approximately 0.001526 and 0.009654.

```python
import numpy as np
from scipy.stats import binom

def miss_bound(n=2048, p=500, d=.12, alpha=None):
    pairs = p * (p - 1) // 2
    ans = 0.
    for m, prob in enumerate(binom.pmf(np.arange(n+1), n, .5)):
        if prob < 1e-20:
            ans += prob
            continue
        k = np.arange(m+1)
        tail = binom.sf(k-1, m, .5)
        fail = 2*k <= m
        if alpha is not None:
            fail |= 2*pairs*tail > alpha
        bound = np.where(fail, 1., np.minimum(1., 2*(pairs-1)*tail))
        ans += prob * (binom.pmf(k, m, .5+d) @ bound)
    return ans

print(miss_bound(), miss_bound(alpha=.01))
```
