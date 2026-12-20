# Can we estimate confounding without finding which combination of features caused it?

December 20, 2026 · Method and development experiment

Suppose treatment choice and prognosis depend on the same interaction. A text encoder has spread the measurements involved over many of its coordinates. Fitting the relevant interaction may require an impractically large study. If the immediate question concerns the **average** treatment effect, we might need less information. It may suffice to estimate how strongly the differences between patients that predict treatment are aligned with those that predict prognosis.

This test deliberately limits its target to average effects and the mean under each treatment. All inputs for inference in a study are pretreatment measurements, assignments and a single factual response per patient. The [moment estimator](../oci/representation_lab/moment_balance.py) has no access to the treatment probabilities, response formulas or measurement identities.

## Main comparison

Use the exact simulations of [confounding in 500-dimensional vectors](pfn_interaction_adjustment_2026-12-20.md) and [confounding in synthetic oncology studies](pfn_adjusting_text_predictions_2026-12-20.md). Independent data-generation code creates the observations. This is an exploratory follow-up motivated by earlier errors in those populations.

The primary comparison is **Guarded versus Linear on average-effect RMSE for 20,000 patients when two latent variables jointly affect both assignment and prognosis** in the vector experiment. Also report the unguarded quadratic estimator, the existing hybrid, the effect of adding cubic terms, arm mean errors, protection under randomization, three-way selection, two weak measurements and transfer to the clinical histories. Use the smaller 5,000-patient studies to assess dependence on sample size. Keep null, constant, modified and common-relative-effect settings identifiable in the results.

The larger experiment has 12 simulated populations and the history experiment six. Multiple assignments and endpoints are repeated measurements on those people. The clinical comparison uses a 224-coordinate representation from text and numeric attention, then repeats the study on 78 documented variables in shuffled order. The histories include 4,096 patients to fit the treatment model and 512 to score. The 500-dimensional experiment has 768 prediction patients in each population.

Use the estimates of the two arm means from the study to predict means among the new patients. Compare with the mean of the existing hybrid's individual predictions. For a simple combination, average each arm mean from the two estimators with equal weights. A difference in the patient mix could favor the method that makes individual predictions. No individual response surface or individualized treatment recommendation is implied by the new estimates.

Survival uses the [observed Kaplan–Meier pseudo-outcomes](../oci/estimator_lab/pseudo.py), computed separately by treatment up to the study horizon. Require marginal support in both arms. Independent censoring within arm and adequate follow-up are important assumptions. Patient-dependent censoring in some clinical conditions can violate them. Compare survival effects as a percentage of the restriction horizon, binary effects in percentage points and continuous effects in units of residual noise. These outcome scales are used only in scoring. Treatment effects are signed as treatment one minus treatment zero.

The [experimental design](../scripts/estimator_lab/interaction_moments.py) has digest `8baafce41721cba81536af8e4fde9ee85e0e3de6cd4e499e0818455df269d3b7`. The two earlier protocols and measurement files must also agree. Each distinct observed study is fitted independently. Batched calculations share only the matrices derived from patient measurements. The [tests](../tests/test_moment_balance.py) verify that a single analysis gives the same predictions in isolation and that changing the held-out arm means moves errors only by the resulting change in target.

## The statistical idea

Suppose first that everyone has the same additive treatment effect $\theta$. Write $A$ for the vector of treatment indicators, $Y$ for the factual outcomes, $X$ for pretreatment measurements, and $U=Y-\theta A$. In the absence of confounding, the centered treatment and response to treatment zero would have zero covariance. The usual difference in group means estimates the coefficient

$$
\frac{A^\top P Y}{A^\top P A},\qquad P=I-\mathbf1\mathbf1^\top/n.
$$

When treatment and baseline response share predictors, the numerator includes $A^\top P U$. A conventional regression can remove components of $A$ and $Y$ predicted by a specified set of features. What if we have many more possible interactions than patients?

Consider a working model in which the coefficients of the shared predictors vary across treatment problems. Let $\Phi$ be a matrix of $d$ candidate features. If assignment and baseline response depend on linear combinations with random coefficients $\alpha$ and $\beta$, a cross-moment $E[\alpha\beta^\top]=(\gamma/d)I$ contributes $\gamma K$ to $E[AU^\top\mid X]$ where $K=\Phi\Phi^\top/d$. Even one active column chosen uniformly at random can produce this second moment. It is a model for the alignment of signals averaged over problems. Nonuniformity of important features, nonlinear response functions and dependence among coefficients can break that model.

With different groups of features, the assumption used for the following calculation is

$$
E[AU^\top\mid X]=\sum_j\gamma_j K_j + \mathbf1 v^\top + w\mathbf1^\top .
$$

Each $K_j$ measures similarity between patients. This is a statement about second moments in a collection of problems. It need not hold within a specific observational study just because conditional exchangeability holds. An omitted diagonal cross-covariance between assignment and outcome errors would also violate the model.

### Estimating just the part needed for the mean effect

Write $\langle C,D\rangle$ for the sum of entrywise products. We seek a symmetric matrix $M$ with $M\mathbf1=0$, diagonal equal to that of $P$, and small $\langle M,K_j\rangle$. Under the displayed assumption,

$$
E[A^\top M(Y-\theta A)\mid X]=\sum_j\gamma_j\langle M,K_j\rangle .
$$

The diagonal restriction preserves the contribution of independent variation in treatment when estimating $A^\top M A$. With a diagonal conditional covariance of assignment noise, this contribution is unchanged even when the variance differs across patients.

For a proposed kernel $K$, set $s_i=\sum_{j\ne i}K_{ij}$ and $s=\sum_i s_i$. Define a symmetric matrix $B$ with zero diagonal by

$$
B_{ij}=K_{ij}-\frac{s_i+s_j}{n-2}+\frac{s}{(n-1)(n-2)}\quad(i\ne j).
$$

Its row sums vanish. Any symmetric matrix with zero diagonal and row sums has inner product zero with $K-B$, since its off-diagonal entries have only row and column offsets to multiply. Thus $B$ is the orthogonal projection onto the space of allowable changes in $P$.

Scale each kernel so $\langle P,K_j\rangle=n-1$. Put $G_{jk}=\langle B_j,B_k\rangle$ and $t_j=n-1$. Use $M=P-\sum b_j B_j$. Then the remaining inner products are $t-Gb$. A full-rank $G$ allows complete cancellation by solving $Gb=t$. This can be extremely noisy. In particular, if a kernel approaches a multiple of the identity, $B$ approaches zero, and canceling its contribution requires large weights.

Instead minimize a penalty on both noise and the possible bias of the estimating equation,

$$
\|M\|_F^2+\lambda^2\|t-Gb\|_2^2.
$$

The first term is proportional to the variance of a bilinear form in two independent, centered, isotropic noise vectors. The second bounds the squared mean under the working assumption when the norm of the $\gamma$ vector is at most $\lambda$ in the corresponding noise units. This motivates the relative penalty. It is not the exact sampling variance in our simulations. Because $\|M\|_F^2=\|P\|_F^2+b^\top G b$, a solution is

$$
b=(G+\lambda^{-2}I)^{-1}t.
$$

We fix $\lambda=.05$. The estimator is $A^\top M Y/(A^\top M A)$. If the denominator would fall below 20% of $A^\top P A$, scale the change in $P$ down to reach that floor. The two estimated arm means are $\bar Y-\bar A\hat\theta$ and $\bar Y+(1-\bar A)\hat\theta$, with clipping to feasible ranges. A zero-mean estimating equation does not make a finite-sample ratio unbiased. Regularization, clipping, guarding and the variance floor introduce additional approximation. When the effect varies among patients the target of the equation can differ from the average effect.

## Which interactions are included?

After imputation, add missingness indicators for partially observed columns. Center all features. For the two clinical views, standardize the individual input columns first. In the 500-dimensional vectors preserve the original relative scales. Retain principal directions with variance above $10^{-6}$ times the largest variance and above $10^{-12}$. The first 24 directions, or half if fewer are available, form one group. The rest form another. Scale directions to unit variance and limit each patient's root mean square to 2.5 within each group.

Let $H$ and $L$ be dot products for patients in those groups divided by the number of features in the respective group. Linear uses $H,L$. Pair adds $H^2,HL,L^2$. Triple adds $H^3,H^2L,HL^2,L^3$. All these are **entrywise** products. For example $H_{ij}L_{ij}$ is the average of the products of each high-by-low pair of features in patients $i$ and $j$. This includes all such pairs, wherever the latent factors point. Powers include repeated coordinates. The calculation is unchanged by rotating the axes within a principal subspace. Eigenvalue ties at the boundary, missing observations and differences in preprocessing can complicate this invariance.

For perspective, consider $d$ independent, centered, unit-variance features and $K=\Phi\Phi^\top/d$. For different patients $E[K_{ij}^2]=1/d$. Before subtracting row offsets the expected sum of squared off-diagonal entries is $n(n-1)/d$. The ability to measure an aggregate covariance can therefore persist above $d=n$, but declines with $d$ at fixed $n$. For hundreds of input axes a cubic kernel can still be nearly uninformative.

## Protection against needless adjustment

For each additional order, let $C$ be the difference between the two fitted matrices $M_{\rm lower}-M_{\rm higher}$ before applying the variance floor. It is symmetric with zero diagonal and row sums. Under simple randomization conditional on $m$ people treated,

$$
E[A^\top C A]=0,\qquad
\operatorname{Var}(A^\top C A)=
2\|C\|_F^2\frac{m(m-1)(n-m)(n-m-1)}{n(n-1)(n-2)(n-3)}.
$$

In the squared sum, two ordered pairs can share two, one or zero patients. The sums of products of the corresponding entries of $C$ in the three classes are respectively $2,-4,2$ times $\|C\|_F^2$ by the row-sum and diagonal constraints. Multiplying by the probabilities of treating two, three and four distinct patients gives the expression above. The [tests](../tests/test_moment_balance.py) also check it by enumerating every assignment in a small study.

Divide the observed quadratic form by this reference standard deviation. Use weight zero up to three and $1-9/z^2$ for larger positive scores $z$. Guarded starts with Linear, adds the change from Linear to Pair multiplied by the larger of the two weights, then adds the change from Pair to Triple multiplied by the third-order weight. This decision uses treatment assignments alone. The scale is an exact reference under the stated randomization model. Neither a normal distribution of the score nor a particular false activation rate follows.

## What happened?

**The primary correction had little effect.** When treatment and prognosis depended on a shared pair in a 500-dimensional vector, estimating their common variation directly helped substantially. The rule for deciding when to use that estimate missed most of the opportunities. Applying the correction more broadly did serious harm on some clinical histories. I would keep the hybrid for those studies.

All 2,736 conditions passed the follow-up checks. The table gives root mean squared error in the **average** treatment effect, in binary percentage points, noise standard deviations for continuous outcomes and percent of the RMST horizon. Each row includes the 12 simulated populations with selective treatment based on the shared pair. Half uses equal weights on the original hybrid and Pair, averaging each estimated arm mean before scoring.

| Patients | Outcome | Unadjusted | Hybrid | Linear | Pair | Triple | Guarded | Half |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | Binary | 10.84 | 9.04 | 10.26 | 6.53 | 7.47 | 10.26 | 7.59 |
| 5,000 | Continuous | .511 | .460 | .491 | .291 | .318 | .491 | .371 |
| 5,000 | RMST | 7.49 | 6.58 | 7.32 | 4.86 | 5.03 | 7.32 | 5.64 |
| 20,000 | Binary | 11.02 | 9.50 | 10.36 | 4.80 | 5.76 | 10.08 | 7.00 |
| 20,000 | Continuous | .501 | .448 | .472 | .254 | .265 | .463 | .344 |
| 20,000 | RMST | 7.58 | 6.83 | 7.26 | 3.90 | 5.67 | 7.05 | 5.21 |

At 20,000 patients, Guarded used an interaction in only 3 of the 12 studies. The average pair score was 1.86 against a threshold of 3. At 5,000 it used none. Dropping one population at a time at 20,000, the improvement over Linear for binary outcomes ranged from .07 to .33 points for Guarded and 5.04 to 5.82 points for Pair. All three outcomes share the same treatment decisions.

The improvement from Pair appeared in both arm averages as well. At 20,000, the binary errors in the control and treated means fell from 6.38 and 4.68 points with Linear to 3.00 and 2.22. The corresponding changes for continuous outcomes were .265 and .236 to .153 and .122. For RMST they were 4.65 and 3.07 to 2.58 and 1.76.

### How dependent was the result on the mechanism?

At 20,000 patients the unguarded Pair reduced binary average-effect error from 8.56 to 5.30 when both factors were weak. When treatment and prognosis depended on different pairs, it increased error from .99 to 1.97. With a shared triple, Linear gave 8.28, Pair 8.35 and Triple 6.27. In all 84 randomized designs at that size the pooled errors were .79, 1.68 and 3.61, respectively. Guarded left Linear unchanged throughout that randomized comparison.

### What happened with clinical histories?

Each row here contains 144 selectively treated studies, covering all six treatment questions in the six development populations at 4,096 patients. Recorded uses the shuffled table of 78 measurements. The same patient records appear in the two input conditions.

| Input | Outcome | Unadjusted | Hybrid | Linear | Pair | Triple | Guarded | Half |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Notes | Binary | 10.61 | 6.17 | 9.03 | 16.56 | 11.29 | 16.25 | 9.63 |
| Notes | Continuous | .639 | .376 | .541 | 1.182 | .680 | 1.147 | .679 |
| Notes | RMST | 10.92 | 7.17 | 9.33 | 18.12 | 12.12 | 17.75 | 10.81 |
| Recorded | Binary | 10.61 | 3.56 | 9.03 | 9.08 | 8.73 | 8.69 | 5.87 |
| Recorded | Continuous | .639 | .204 | .544 | .547 | .530 | .526 | .336 |
| Recorded | RMST | 10.92 | 3.35 | 9.27 | 9.24 | 8.76 | 8.85 | 5.80 |

The average over notes hides an unstable calculation. For three of the 144 conditions, the pair adjustment reached the lower limit on residual treatment variance. They came from **the same population and draw**, under three different questions. Guarded still gave the pair correction a weight of .986. These three conditions accounted for 64% of its squared binary error, 66% for continuous outcomes and 60% for RMST. In one binary case the estimated treatment difference missed by 96 points. Even excluding those three conditions after inspection, the binary error remained 9.81 points. The main table keeps all of them.

The reason for concern is mathematical. Evidence that some features jointly predict treatment can coexist with an inaccurate estimate of how much they predict prognosis. Dividing by a small residual variance can amplify that error. A check that the first association is strong provides little protection against this failure. In the [independent fit comparison](pfn_repeated_directions_2026-12-20.md) I checked whether evidence from more than one patient sample would help.

The [scoring code](../scripts/estimator_lab/interaction_report.py) checks the squared average errors against the signed arm errors from the two reference experiments. Once their saved fits and the moment fits are available, run the following.

~~~bash
python -m scripts.estimator_lab.interaction_report lab/reader_work/moments \
  --frozen 8baafce41721cba81536af8e4fde9ee85e0e3de6cd4e499e0818455df269d3b7 --scope final
~~~
