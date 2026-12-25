# What dated encounters can tell us about treatment effects

**Round 8 · Public theory note.** The four modes change what a fitted model can use. Keep one population, one treatment contrast, one outcome horizon and one query target for a paired comparison. A gain in population adjustment need not imply any predictable treatment-effect variation. A gain in predicting factual outcomes can occur with a worse causal estimate.

This note uses the public input contract and the [V3.5 research estimator](../../../oci/swarm_pipeline/unified_v3.py) at `60fe614d`. All numerical examples are constructed here. The checks exercise mathematical identities and three fixed-input estimator components in isolation.

## Read the comparison in steps

A *mark* here means an observed diagnosis code, procedure code or encounter setting. The bag retains pooled marks. The sequence can associate them with service dates.

| Paired change | What becomes available | What the change alone cannot isolate |
|---|---|---|
| `off` → `presence` | Feed availability, field availability, dates and utilization | Missingness alone. Earlier measurements and notes may already reveal observation intensity. |
| `presence` → `bag` | Pooled diagnoses, procedures and settings | A particular code system, diagnosis effect or setting effect |
| `bag` → `sequence` | Associations of marks with dates, recency and order | Direction of order separately from time since service or a different fitted model |
| `off` → `sequence` | The combined change | The contribution of a particular intermediate step |

Use the same rows, folds, seeds and non-encounter settings. Record active feature counts. Report paired changes on common releases **and** the disposition of every request, including cases where just one method withheld a result. A patient warning can accompany a released estimate. Splitting results by warnings or conditioning on release changes the population being described.

## One population effect and several conditional targets

Write $P$ for the context population and $Q$ for the intended query distribution. Let $D=Y^1-Y^0$ with $Y^a=\min(T^a,H)$ for restricted mean survival time (RMST) at horizon $H$. The population average treatment effect (ATE) is $\psi_P=E_P D$. The corresponding empirical standardization uses the context patient mix. Averaging predictions over a different query mix need not reproduce $\psi_P$.

Let $W$ be all observable pre-assignment history. Let $\mathcal F_j$ represent the raw information admitted by mode $j$, from the old inputs through the dated encounters. A conditional average treatment effect (CATE) available to that mode is $\tau_j=E_Q[D\mid\mathcal F_j]$. The full observed target is $\tau=E_Q[D\mid W]$. Neither target reveals the two potential outcomes of a particular patient.

For nested information $\mathcal F\subseteq\mathcal G\subseteq\sigma(W)$, squared loss and finite second moments, condition on an independently fitted rule $f_{\mathcal F}$ that uses only $\mathcal F$ at prediction time. Orthogonality of conditional expectations gives

$$
\begin{aligned}
E_Q[(f_{\mathcal F}-\tau)^2]
&=E_Q[(f_{\mathcal F}-\tau_{\mathcal F})^2]+E_Q[(\tau_{\mathcal F}-\tau)^2],\\
E_Q[(\tau_{\mathcal F}-\tau)^2]-E_Q[(\tau_{\mathcal G}-\tau)^2]
&=E_Q[(\tau_{\mathcal G}-\tau_{\mathcal F})^2].
\end{aligned}
$$

The second line compares the minimum risks achievable at the two information levels. The fitted gain adds the difference of the two models' errors against their own projections. It can be negative. Train-dependent vocabulary caps, feature screening and changes to regularization can alter those errors even when the original feature columns are preserved. These identities apply before taking square roots. Scoring different modes against different projected truths removes the information loss from the comparison. Scoring against a latent individual contrast adds its irreducible conditional variance in expectation.

For a common query target, decompose mean squared error into **squared query mean error** plus **mean squared error after centering prediction and truth separately**. The latter checks the predicted pattern. A method's own flat predictor $\hat\psi_P$ incurs $(\hat\psi_P-E_Q\tau)^2+\mathrm{Var}_Q(\tau)$. Report that comparison separately. Neither query mean error nor improvement over the flat predictor measures context ATE error.

## What must be true for adjustment

For the factual contrast to identify a causal effect, one sufficient set of assumptions includes well-defined treatments, consistency ($Y=Y^A$), no interference, conditional mean exchangeability $E_P[Y^a\mid A=a,W]=E_P[Y^a\mid W]$, and both treatment probabilities positive wherever the target requires them. RMST also requires assumptions on follow-up. For query prediction, require support in the context and transport of the relevant conditional means. Adjustment variables and reported strata can differ. One can adjust with a sufficiently rich history and then average over that history within a coarser reporting stratum.

Even if full-history effects transport, coarser effects can change when the mix of hidden histories changes. For example, if $U$ indicates one of two mark orders and $D=2U-1$, changing $P(U=1)=1/2$ to $Q(U=1)=3/4$ changes the pooled conditional mean from 0 to $1/2$ without changing either order-specific effect.

**A coarsening identity.** Suppose adjustment with $W$ suffices. Write $e=P(A=1\mid W)$, $\mu_a=E_P[Y^a\mid W]$ and $p=E_P[e\mid\mathcal F]$. In this section expectations use $P$. The difference between the factual arm contrast given $\mathcal F$ and the causal contrast $E_P[D\mid\mathcal F]$ is

$$
B(\mathcal F)=\frac{\mathrm{Cov}(e,\mu_1\mid\mathcal F)}{p}
             +\frac{\mathrm{Cov}(e,\mu_0\mid\mathcal F)}{1-p}.
$$

The treated mean is $E[e\mu_1\mid\mathcal F]/p$ and the untreated mean uses $1-e$. Subtraction gives the two **plus** signs. The standardized ATE distortion is $E[B(\mathcal F)]$. If conditional standard deviations are $s_e,s_1,s_0$, then $|B|\le s_e(s_1/p+s_0/(1-p))$. A time pattern helps with confounding when it resolves residual co-variation of treatment and prognosis. Variation in the treatment contrast can be zero throughout. Unmeasured causes and cancellation across strata limit what this bound can establish from observed data.

### Small exact examples

Each row below defines a separate thought experiment. All bits are fair unless otherwise specified. Assume both entries are available before assignment and other recorded covariates are constant.

| Information | Construction | Consequence |
|---|---|---|
| Order as a confounder | Two distinct marks occur on days −2 and −1. $U$ indicates which is latest. Assignment matches $U$ with probability $3/4$. Both outcomes equal $U$. | Dates and pooled marks coincide. The pooled factual gap is $1/2$. Within each order the gap is zero. True CATE and ATE are zero. |
| Order as a modifier | Same visits, randomized treatment, $Y^1=U$ and $Y^0=1-U$ | ATE is zero. The pooled best predictor is zero. The order-specific CATE is $2U-1$, reducing optimal squared error by 1. |
| Informative availability | In the confounding example only feed status $M$ is seen. It matches $U$ with probability $3/4$ independently of assignment given $U$. | Standardizing within $M$ changes the factual gap from $1/2$ to $2/5$. A useful proxy leaves bias. |
| Independent missingness | Instead an independent coin reveals $U$ for half the people. Everyone else has a missing flag. | The observed-history standardized gap is $1/4$, all from the missing half. Even completely random recording does not establish exchangeability in the missing stratum. |
| Observation as a collider | Independent bits $U,V$ cause a visit indicator $M=U\lor V$. Assignment matches $V$ with probability $3/4$. Both outcomes equal $U$. | Ignoring $M$ gives zero. Given a visit, treated and untreated means are $4/7$ and $4/5$. Without a visit both are zero. Standardization creates a gap of $-6/35$ despite overlap. |

The first example also shows nonidentification from the bag. With fair randomized treatment independent of the potential outcomes and binary arm means $3/4$ and $1/4$ for arms 1 and 0, the same pooled joint distribution of treatment and outcome would have ATE $1/2$. No test of the pooled records alone distinguishes these explanations.

An unavailable feed (`None`), an observed feed with no encounters (`()`), an unavailable code system and an observed empty code list convey different information. None establishes absence of the underlying condition. Restricting to people with visits can change the target and open the same collider path. A model that predicts visits well cannot decide which causal story generated them.

## Precision, support and the population correction

With complete outcomes and sufficient adjustment, the variance of the ideal influence value for the population contrast is

$$
\mathrm{Var}_P(\mu_1-\mu_0)
+E_P\!\left[\frac{\sigma_1^2}{e}+\frac{\sigma_0^2}{1-e}\right],
\qquad \sigma_a^2=\mathrm{Var}_P(Y\mid A=a,W).
$$

This follows by conditioning the augmented score below on $W$ using the true functions. If a new variable improves prognosis while leaving $e$ unchanged, let $\delta_a$ denote the change in the conditional mean prediction for arm $a$ from coarse to rich history. By total variance, the reduction in influence variance is

$$
E_P\!\left[\frac{((1-e)\delta_1+e\delta_0)^2}{e(1-e)}\right].
$$

It can vanish for a strong modifier. Conversely a fair variable predicting only assignment with $e=0.05$ or $0.95$, constant arm means and unit residual variance raises this variance by a factor $100/19$ relative to using the marginal $e=0.5$. Both adjustment sets suffice in that example because the potential outcomes are independent of the assignment predictor and the random draw assigning treatment.

**Lost support.** Let $A=U$ and the observed binary outcome equal $A$. Marginally both arms occur. Within $U$, one counterfactual mean in each stratum is unconstrained. Completing them at their endpoints gives the sharp ATE range $[0,1]$. For outcomes in $[0,B]$, a region of mass $q$ missing one arm contributes width $qB$ if its other arm is identified. Missing both contributes $2qB$. Continuous outcomes without known bounds have no such finite guarantee. Clipping an assignment probability cannot fill the gap. A small empirical cell alone cannot establish a population probability of zero.

### Orthogonality has conditions

Fix the fitted functions when evaluating a fresh row. Let $\pi_a=P(A=a\mid W)$, $q_a$ be an arm regression and $w_a$ an arm weight. Use $Z=Y$ for a complete outcome and a censoring-adjusted response for RMST. Set $b_a=E_P[Z\mid A=a,W]-\mu_a$. The augmented score and its exact conditional error are

$$
\begin{aligned}
S_a &= q_a+1\{A=a\}w_a(Z-q_a),\\
E_P[S_a\mid W]-\mu_a &=(1-\pi_aw_a)(q_a-\mu_a)+\pi_aw_ab_a.
\end{aligned}
$$

When $b_a=0$, either a correct regression or correct inverse probability removes the first term. Its mean is bounded in magnitude by $\|1-\pi_aw_a\|_2\|q_a-\mu_a\|_2$. This product can be small if encounters improve either factor. Residual confounding or biased pseudo-outcomes enter directly through $b_a$. Sample splitting alone does not eliminate them.

In `_honest_tmle_ate_and_ci`, V3.5 uses clipped, separately calibrated Riesz weights when available, with an inverse propensity fallback. A continuous arm target adds a normalized weighted residual. Bounded targets use a logit update. At a solved empirical score, the mean of the updated predictions equals the empirical mean of the corresponding augmented score. The pooled update uses the context outcomes, so the fresh-row identity alone gives no finite-sample unbiasedness or coverage guarantee. Inspect `tmle_score_residual`, boundary flags, `riesz_ess_arm0` and `riesz_ess_arm1`. General inverse-propensity balance diagnostics need not describe the weights that performed the update.

For the order-confounding example, a fixed continuous arm update with both predictions and fitted propensity set to 0.5 returns the biased gap of 0.5. Supplying either the exact arm regressions, the exact assignment probabilities, or the exact inverse arm weights separately recovers zero. The empirical targeting score is solved in all four cases. Its residual diagnoses the numerical update. It cannot verify the causal assumptions.

### Follow-up is a separate observation process

For one arm and history, let $L=\min(T,H)$ and $C$ be the censoring time. Suppose $C$ and $L$ are conditionally independent and follow-up is positive through every needed risk set. For discrete censoring on a finite grid of jumps $u<H$ use the following quantities.

- $G_u^-=P(C\ge u)$, $G_u^+=P(C>u)$ and $g_u=1-G_u^+/G_u^-$.
- $m_u=E[L\mid L>u]$, $R_u=1\{L>u,C\ge u\}$ and $J_u=1\{L>u,C=u\}$.

Events win ties. A person followed to $H$ contributes a completed restricted time. For positive fitted survival $\hat G$ use compatible jumps $\hat g_u=1-\hat G_u^+/\hat G_u^-$, including after flooring. The discrete analogue of `_ExactTimeRMSTArmModel._predict_mu_and_pseudo_chunk` obeys

$$
\begin{aligned}
Z &= \frac{1\{L\le C\}L}{\hat G_L^-}
    +\sum_{u<H}\frac{(J_u-R_u\hat g_u)\hat m_u}{\hat G_u^+},\\
E[Z]-E[L] &= \sum_{u<H}P(L>u)\frac{G_u^-}{\hat G_u^+}
   (g_u-\hat g_u)(\hat m_u-m_u).
\end{aligned}
$$

Use the union of actual and fitted jumps, with zero hazard for absent jumps. For the first term, expand the ratio $G/\hat G$ as a telescoping sum over $u<L$. Its increment is $G_u^-(\hat g_u-g_u)/\hat G_u^+$. Taking the expectation of the second term gives the product error. If an unmeasured cause drives both withdrawal and prognosis, conditional independence can fail even with detailed histories. Continuous censoring components approximated on a grid also incur discretization error.

For $H=1$, let $L,C$ be independent and each equally likely to be $1/2$ or 1. Then $m_{1/2}=1$. Choosing $\hat g=1/4$ and $\hat m=3/4$ gives $E[Z]=17/24$ instead of $3/4$, with one possible $Z=13/12$. Correcting either nuisance removes this bias. Pseudo-outcomes can exceed the horizon. A floor limits inverse weights and can change the effective censoring model. In this example, flooring a correctly fitted censoring survival of $1/2$ at $3/4$ gives the same effective hazard $1/4$. Inspect `rmst_g_floor_rate`, follow-up warnings and withholding separately. A person censored before $H$ at time $c$ has restricted outcome in $[c,H]$ up to endpoint conventions. A completion range carries no nominal confidence level.

## What the V3.5 heterogeneity gate can detect

The population correction precedes selection of the effect pattern. `_select_deployed_rule_oof` compares candidate contrasts with a flat path using held-out factual and residualized losses. It also checks arm-specific harm in sufficiently large arms and whether any fitted fold exhibits variation. The gate uses candidates at fractions 0, 0.25, 0.5, 0.75 and 1 of the proposed direction. It reuses the same context for selection. Its margins do not supply a causal hypothesis test.

Write $q_A^0$ for the flat path's factual prediction, $t_0=q_1^0-q_0^0$, $d$ for a candidate change to the contrast, $r=E[Z-q_A^0\mid W]$ and $\tilde t=E[Z\mid A=1,W]-E[Z\mid A=0,W]$. In common outcome units, the residualized loss change is $(Z-q_A^0-(A-\hat e)d)^2-(Z-q_A^0)^2$. With $v=e(1-e)$, its conditional expectation is

$$
(v+(e-\hat e)^2)d^2
 -2d\{v(\tilde t-t_0)+(e-\hat e)r\}.
$$

With correct $e$ and $\tilde t=\tau$, this compares squared CATE errors weighted by $v$. Even then, weak overlap receives little weight. The optimal projection onto a coarser $\mathcal F$ for this loss is $E_P[v\tau\mid\mathcal F]/E_P[v\mid\mathcal F]$. For a transported full-history effect, density ratio $dQ_W/dP_W\le M$ and $e\in[\epsilon,1-\epsilon]$ with $0<\epsilon\le1/2$,

$$
E_Q[(f-\tau)^2]\le
\frac{M}{\epsilon(1-\epsilon)}E_P[v(f-\tau)^2].
$$

The right side involves excess risk over the unknown truth. A better comparison with the fitted flat path does not certify this bound is small. With estimated propensity, the product $(e-\hat e)r$ can reward a spurious effect.

**A gate that opens under a true null.** Let $X,V$ be independent fair signs, $e=0.5+0.25V$ and $Y^0=Y^1=0.5+0.2X$ on the continuous scale. Take flat predictions of 0.5 for both arms, $\hat e=0.5$ and candidate arms $0.5\pm0.1XV$ with the plus sign for treatment. Arm means are preserved. The marginal propensity is correct. Each arm's factual mean squared error falls from 0.04 to 0.03, as does the residualized loss. The candidate CATE has squared error 0.04 versus zero for the flat rule. Supplying the correct $e$ instead increases residualized loss by 0.0075 over the flat rule.

The [executable check](theory_checks.py) supplies the complete 16-row probability table twice per fold for five folds, with those predictions fixed. The public V3.5 selector chooses `selected_alpha=1` using 0.5 and `selected_alpha=0` using the correct propensity. This isolates a failure mechanism. It says nothing about the frequency with which fitted learners produce these candidates.

## What a chronology summary preserves

Use service time for the care sequence and availability time to establish that the input could have been known. The contract allows `day <= available_day <= 0`. An omitted availability day attests availability at service. Day zero still needs a verified pre-assignment ordering. A delayed code, a copied entry or an action taken after the decision can invalidate baseline status. Tied service times define no within-day order. Keep separate same-day encounters distinct and deduplicate repeated marks within each encounter and coding system.

**A useful within-patient control.** Within visits with the same field availability, let $b_i$ indicate a mark, $s_i$ be its visit age and $k_i=k(s_i)$ a recency weight. For $n>1$, $T=n^{-1}\sum_i (b_i-\bar b)k_i$ has mean zero and variance $\mathrm{Var}_n(b)\mathrm{Var}_n(k)/(n-1)$ under uniformly permuting marks across fixed dates. Both variances use divisor $n$. Ties at a single date give zero. This separates mark timing from count in a diagnostic. Actual marks need not be exchangeable. Permute compatible encounter contents as a unit to preserve within-visit associations.

**A tractable approximation bound.** Suppose the full-history effect depends on a bag summary and $z=n^{-1}\sum_i b_i\exp(-s_i/\lambda)$, where $|b_i|\le B$, $\lambda>0$ and $z=0$ for an empty history. Assume the effect is $L$-Lipschitz in $z$ at fixed bag summary. Keep that summary, round nonnegative ages with error at most $h$, drop ages above $T$ and omit at most fraction $\rho$ of marks, retaining the original denominator. Since the exponential has derivative bounded by $1/\lambda$ in magnitude,

$$
|z-\hat z|\le B(h/\lambda+\exp(-T/\lambda)+\rho).
$$

The best predictor using the bag and $\hat z$ has squared approximation error bounded by $L^2$ times the square of this bound. This is an existence result for smooth recency effects. It gives no control for an abrupt transition. For ages 1 through 10, place mark A at ages $\{1,3,6,10\}$ or $\{1,4,5,10\}$ and B elsewhere. Each mark's count, first age, last age and mean age agree. Only the second history has adjacent A marks. Those summaries cannot recover an effect depending on adjacency.

## Stability and falsifiable checks

Irrelevant columns can change finite-sample predictions even with no leakage. For a fixed centered noise design $Z^\top Z=nI_p$, independent mean-zero training residuals of variance $\sigma^2$, and a fresh feature vector with second moment $I_p$, ridge regression onto that block alone adds expected squared prediction $pn\sigma^2/(n+\lambda)^2$ when the penalty is $\lambda\|\beta\|^2$. At zero penalty the cost is $p\sigma^2/n$.

One possible safeguard for a ridge learner is to preserve the old features and give the new block its own penalty. Write $K$ for the old positive semidefinite ridge kernel and $D=ZZ^\top/\lambda_{\rm new}$ for the increment. The training smoother is $S(K)=I-(I+K)^{-1}$. If $0\preceq D\preceq dI$, inverse order gives

$$
0\preceq S(K+D)-S(K)\preceq (I+K)^{-1}-(I+K+dI)^{-1}
 \preceq \frac{d}{1+d}I.
$$

For example $d=\|Z\|_F^2/\lambda_{\rm new}$ suffices. This bounds the change in training predictions by $d/(1+d)$ times the response norm. It assumes fixed old preprocessing and penalties. Query leverage, trees, screening, support rules and the final selector require separate checks. This safeguard is a design option, with no blanket stability claim for V3.5.

- **Feature isolation.** With all training feeds absent, encounter columns should disappear even for populated queries. Permuting encounter tuple order, exchanging tied entries or repeating a code within an encounter should preserve features. Changing an unrelated query should leave other predictions alone. An unseen code must not create a new fitted column.
- **What each mode can see.** Swap distinct marks between unequal dates while holding field masks, visit sizes and the pooled contents fixed. The first three maps should agree across the swap. A date-sensitive feature can change. The final CATE may stay flat if the gate closes. Separately contrast unavailable and observed empty feeds with variation present in training.
- **Noise and selection.** Append independent columns with fixed rows and folds. Record changes in arm means, ATE, interval, centered CATE spread, gate scores and release status. Repeat with an irrelevant encounter block. Check which old columns survive. `_modality_balanced_screen_cols` can change old caps and reserve slots for a newly active compact block. Multiplying features by a small constant alone may leave tree splits and normalized rankings unchanged.
- **Fitting boundaries.** Fit learned vocabularies, pruning and scales on the declared training partition. Distinguish outer-fold isolation from inner isolation. The reference can slice an outer training bundle in `_get_inner_bundles`. An unsupervised dictionary fitted before such slicing can use inner validation covariates. To guarantee isolation at each split, refit on that split or use fixed row-wise encodings. Pooled targeting and gate selection intentionally use context outcomes.
- **Support.** Inspect both warnings and actual withholding. A false `query_positivity_supported` entry or a true `followup_unsupported_query_mask` entry flags a query. Missing diagnostics give no assurance. A flat released CATE, a patient warning and a withheld study have different meanings.

## Reproduce the examples

From the repository root, the first command uses only Python's standard library. The second also loads the local V3.5 population update, RMST pseudo-outcome routine and selector. It needs the project dependencies. Neither command fits a study or reads study files.

```bash
python -B docs/swarm/round8/theory_checks.py
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -B docs/swarm/round8/theory_checks.py --v35
```
