# Can agreement across independent fits help find confounding?

December 20, 2026 · Estimation of study means in simulation

A common cause of treatment and outcome may consist of an interaction. The features involved could be spread across a large patient vector. The [shared-variation estimator](pfn_shared_variation_2026-12-20.md) did poorly in the clinical development studies. It assumed a particular distribution of contributions across *all* combinations of coordinates. This experiment asks whether we can find a few relevant directions **by learning a nonlinear predictor on separate groups of patients**, and whether their agreement is informative. It compares estimates of the study mean. It makes no claim about ranking individual patients.

## Locating the variables without naming them

Here is a stylized calculation. Suppose the coordinates of $X$ are independent standard normals. Let $u,v$ be orthogonal unit vectors, and let $g,h$ be centered nonlinear functions. If a centered observable $R$ has conditional mean $c\,g(X^\top u)h(X^\top v)$, then

$$
E[R XX^\top] = c\, E[Zg(Z)]\,E[Zh(Z)] (uv^\top+vu^\top)
$$

for $Z$ standard normal. To see it, write $X$ as its two projections plus an independent remainder. Terms involving just one direction vanish because the other function is centered. The two cross terms remain. If the constant multiplying the matrix is nonzero, its extreme eigenvectors are the normalized sum and difference of the two directions, up to signs. Adding and subtracting those eigenvectors recovers both variables, allowing changes of sign and order. Relabeling or rotating the original measurements makes no difference to this argument.

A similar calculation with three orthogonal directions gives $E[R X^{\otimes3}]$ proportional to the sum of the six permutations of $u\otimes v\otimes w$. In the special case where two directions are in a leading subspace and one is in its complement, keep only entries with that pattern. The resulting array, with its first two indices joined, has rank one. A singular vector finds the third direction and the remaining matrix is the two-direction problem.

These identities explain how to **initialize** a small network. They do not say that an arbitrary nonlinear interaction will be visible. A centered square has zero linear moment under a normal law. A pure three-way product can have zero second moment. Truncation to two subspaces can discard a triple. Departures from normality, misspecified main effects and finite sample noise can dominate these matrices. For example, the sum of independent noise contributions to a fixed entry has standard deviation of order $1/\sqrt{n}$ under bounded second moments, but a data-dependent direction can collect noise from many entries.

## Training and replication

Use pretreatment inputs and factual observations in the study. Fit principal directions on the context features alone and split patients randomly in thirds. For discovery in a third, remove the linear dependence of treatment on features and the linear dependence of the observed response on features and treatment. Try the sum and the difference of the scaled residuals as the supervision $R$. This allows treatment and prognosis to depend on a factor with the same sign or opposite signs. There is no simulated coefficient or treatment-policy label in the fit.

For each candidate order, start with the matrix calculation above, then refine the directions to increase squared correlation with $R$. The hidden units are hyperbolic tangents of learned linear projections. Their product is a scalar feature. The nonlinear search may move outside the initial subspaces. Apply the fitted maps to other patients. This produces two scores on a held-out third, each learned on a different group. Refit on each of the three groups in turn. No clinical variable names are required.

## What would two replicas tell us?

After linear adjustment, suppose the two held-out scores are $G_j=\lambda_j H+\epsilon_j$. Here $H$ is one unobserved interaction. Suppose the errors are uncorrelated with each other and with $H$, treatment $A$ and outcome $Y$. Write $c(U,V)$ for the covariance of residuals. Then

$$
D(U,V) = \frac{c(U,G_1)c(V,G_2)+c(U,G_2)c(V,G_1)}{2\,c(G_1,G_2)}
       = \frac{c(U,H)c(V,H)}{c(H,H)},\qquad U,V\in\{A,Y\}.
$$

In particular, under $Y=\theta A+\beta H+\eta$ where the remaining error is orthogonal to $A,H$, we get

$$
\theta=\frac{c(A,Y)-D(A,Y)}{c(A,A)-D(A,A)}.
$$

Under the stated assumptions the adjustment removes the component explained by $H$, even when neither score is a perfect measurement. Regression on both noisy scores generally leaves some of that component. **Fitting the scores on different people does not imply independent measurement errors.** The two fits can learn the same incomplete approximation or make similar mistakes on a new patient. Unknown additional factors or errors in the pretreatment record can also violate the assumptions. A small denominator makes the calculation unstable. Both considerations require an empirical comparison with regular regression.

The algorithm aims at the common additive effect in this calculation. With varying benefits it can give a different weighting of patients from a population average. Estimated arm means also extrapolate the adjusted level from context to new people. The score for survival is a Kaplan–Meier pseudo outcome calculated separately in each treatment arm within each third. As elsewhere in this study, that approximation relies on adequate follow-up and independent censoring within arm.

## Comparison to run

Use the same 12 synthetic vector populations at 5,000 and 20,000 context patients and the same six synthetic oncology populations at 4,096 as in the [shared variation experiment](pfn_shared_variation_2026-12-20.md). This follow-up was designed with knowledge of that experiment. The central question is whether adjustment with replicated pairs reduces average-effect error at 20,000 patients under treatment selection on an interaction of two latent quantities. Compare it with regression using the two proxy scores directly and with adjustment for the original main effects only. Then check treatment selection on two weak directions, three directions and unrelated quantities, as well as randomized assignment. The signed errors of the existing hybrid and the original moment method serve as additional paired references.

* For discovery, use mean filling, flags for varying presence, scaling for the clinical columns and whitening in context. Designate at most the first 20 principal axes as leading. Limit the root mean square of each patient's coordinates to 2.5 within each block. After removing main effects scale the residuals, cap them at three standard deviations and center again.
* Compute the extreme eigenvectors for the pair using all retained directions. For the triple, initialize from two leading directions and one in the remaining space. Retain the best iterate through eight normalized gradient steps on the sphere for each supervision sign. Use unit directions with arguments scaled by 1.2 before the hyperbolic tangent. The two or three directions may all change during fitting. Scores are learned without access to the responses in the scored third. Unsupervised feature transforms use all context covariates and no query patients.
* For estimation within each third remove the linear projection onto features and an intercept. Compare ordinary regression with both scores against the repeated-score correction. If $r$ is the residual correlation of the two scores and $d$ the residual dimension, multiply the correction by $\max(0,1-9/((d-1)r^2))$, taking zero at $r=0$. Bound the size of the removed treatment variance to 70% of its unadjusted value. This heuristic limits unstable corrections and has no formal significance guarantee. The adaptive version uses the order with the larger absolute correlation within each evaluation group.
* Sum adjusted numerators and denominators across the three groups before taking the ratio. Estimate mean outcomes as $\bar Y+(a-\bar A)\hat\theta$ with bounds enforced when appropriate. Require follow-up support in both arms of every third. Report exclusions and keep the same patients across methods. Use the original hybrid and moment results only for scoring. All arms and treatment contrasts are scored against means for new patients in the same study.

## Reproducing the calculation

Run after preparing the two parent comparisons and the [moment experiment](pfn_shared_variation_2026-12-20.md). The [discovery model](../oci/representation_lab/repeated_directions.py) accepts only patient features, treatment and observed responses. The [experiment driver](../scripts/estimator_lab/repeated_directions.py) checks hashes from the earlier studies. The comparison used the CUDA protocol `4a486f0e8d09d357c086ac55501de87f8b77dfbd4487e2cf864ed1ddcf902d1c`. The [tests](../tests/test_repeated_directions.py) check the statistical identities, gradients, scoring splits, independent fit for each study, support for follow-up, and reproducibility on CPU and GPU.

~~~bash
out=lab/reader_work/repeated_directions
fit=(python -m scripts.estimator_lab.repeated_directions "$out")
key=$("${fit[@]}")
"${fit[@]}" --frozen "$key" --panel histories --indices {0..5}
"${fit[@]}" --frozen "$key" --panel vectors --indices {0..11}
python -m scripts.estimator_lab.direction_report "$out" --frozen "$key"
~~~

## What did we learn?

**At 20,000 patients, two separately trained scores sometimes distinguished a shared interaction from noise.** The correction helped most for continuous responses. At 5,000 patients, the fitted scores rarely agreed enough to support the correction. On the synthetic clinical notes the original hybrid was more accurate.

The tables give root mean squared error in the **average treatment effect**. Binary errors are in percentage points, continuous errors in noise standard deviations and RMST errors in percent of the requested horizon. All 2,736 conditions had adequate observed follow-up for this comparison. Some records recur under many treatment questions.

The primary comparison concerns selective treatment that depends on the same two latent quantities as prognosis. Each row below summarizes 12 populations. Direct fits a linear regression with both learned pair scores. Corrected pair uses the covariance between the scores. Corrected triple repeats that calculation with products of three directions. Adaptive chooses the order with closer agreement in each evaluation group. Moment pair is the [separate quadratic estimate](pfn_shared_variation_2026-12-20.md) of shared variation.

| Patients | Outcome | Hybrid | Linear | Direct | Corrected pair | Corrected triple | Adaptive | Moment pair |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | Binary | 9.04 | 10.53 | 10.55 | 10.53 | 10.53 | 10.53 | 6.53 |
| 5,000 | Continuous | .460 | .486 | .485 | .486 | .486 | .486 | .291 |
| 5,000 | RMST | 6.58 | 7.56 | 7.56 | 7.56 | 7.56 | 7.56 | 4.86 |
| 20,000 | Binary | 9.50 | 10.47 | 9.49 | 8.62 | 10.47 | 8.62 | 4.80 |
| 20,000 | Continuous | .448 | .475 | .314 | .229 | .475 | .229 | .254 |
| 20,000 | RMST | 6.83 | 7.35 | 6.72 | 6.18 | 7.35 | 6.18 | 3.90 |

At 20,000, allowing for imperfect measurement reduced binary average-effect error from 9.49 with Direct to 8.62. The corresponding errors fell from .314 to .229 for continuous outcomes and 6.72 to 6.18 for RMST. For binary outcomes the errors in the two arm means fell from 6.08 and 4.10 to 5.85 and 3.37 points. Across all twelve analyses that omitted one population at a time, Corrected pair beat Linear. The reduction in average-effect error ranged from 1.03 to 2.66 points for binary outcomes, .179 to .273 for continuous responses and .43 to 1.75 for RMST.

**What led to the outcome differences?** In those large studies the mean agreement statistic for pair scores was .060 for binary, .239 for continuous and .049 for RMST. Adaptive used a correction in at least one split in 3, 9 and 4 populations, respectively. At 5,000 patients the counts were 0, 0 and 1. Detecting the same feature twice requires enough signal in each discovery sample. Agreement can also reflect the same mistake in each fit.

The larger studies with two weak directions showed a similar pattern. For binary outcomes the errors were 8.64 with Linear and 7.07 with Corrected pair. With a shared triple, Corrected triple gave 8.16 versus 8.34 with Linear. Its clearest gain there was for the continuous response, .215 versus .326. With different pairs affecting assignment and response, binary errors were .97 for both Linear and Adaptive. Across all randomized mechanisms at 20,000 the two gave .80 each.

### Repeating the comparison with clinical histories

These results average across 144 selective-treatment conditions per input and outcome in six synthetic oncology populations. Each study has 4,096 observed patients and 512 new patients. The same records underlie both representations.

| Input | Outcome | Hybrid | Linear | Direct | Corrected pair | Corrected triple | Adaptive | Moment pair |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Notes | Binary | 6.17 | 8.90 | 8.89 | 8.90 | 8.90 | 8.90 | 16.56 |
| Notes | Continuous | .376 | .534 | .532 | .534 | .534 | .534 | 1.182 |
| Notes | RMST | 7.17 | 9.32 | 9.30 | 9.32 | 9.32 | 9.32 | 18.12 |
| Recorded | Binary | 3.56 | 8.90 | 7.86 | 7.69 | 8.88 | 7.69 | 9.08 |
| Recorded | Continuous | .204 | .539 | .403 | .368 | .529 | .367 | .547 |
| Recorded | RMST | 3.35 | 9.23 | 7.34 | 6.81 | 9.07 | 6.80 | 9.24 |

With notes, Adaptive changed at least one split in only 6 of 144 binary conditions, 9 continuous and 9 RMST conditions. Averaging its estimates equally with the hybrid made all three outcomes worse than the hybrid alone. Recorded measurements enabled more useful adjustment. The gap to the hybrid remained substantial. I would use the repeated fits to study what can be discovered in large datasets and retain the original estimator for these clinical inputs.
