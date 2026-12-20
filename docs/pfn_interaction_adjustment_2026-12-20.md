# When treatment choice depends on a product of hidden features

December 20, 2026 · Research study on anonymous patient vectors

Suppose a clinician's choice of therapy depends jointly on a patient's disease severity and ability to tolerate treatment. A measure of one of these could be clear in a learned representation. The other might be scattered across hundreds of coordinates with low variance. Fitting both as individual predictors may still leave much of the relationship between treatment and prognosis unexplained.

In a [study of 500-dimensional embeddings](pfn_hidden_adjustment_2026-12-20.md), the true average effect was zero whenever an interaction drove treatment choice and prognosis. Error on binary outcomes remained at 5.95 percentage points after the proposed adjustment for weak measurements. This motivates a different question. **Before using any outcomes, can we identify an interaction that predicts assignment and deserves special attention in the outcome model?**

## Treatment as a source of information

Write $H$ for the prominent directions in the study records and $Z$ for the remaining $p$ columns, after removing their linear projection onto $H$. Estimate the directions from context records and apply the same map to new records. Work in centered coordinates with $Z^T Z=nI_p$, where $n$ is the number of context patients. We do not know what these coordinates mean clinically.

First regress treatment $A$ on the constant and $H$ and let $r$ denote the residual. For one proposed function $h$ of the prominent directions, multiply each residual by that patient's $h$. Remove the least-squares fit on the constant, $H$ and $r$ itself and call the result $u$. This last step makes adding a constant to $h$ immaterial. Measure the fraction of that signal aligned with the remaining measurements,

$$
J(h)=\frac{\lVert Z^T u\rVert^2}{n\lVert u\rVert^2}.
$$

A large value means some linear combination of the weaker measurements tracks treatment particularly well when multiplied by $h$. We look at four collections of candidates.

* Each standardized coordinate and every product of two different coordinates.
* The same collection after retaining only the sign of each coordinate.
* All linear combinations of the standardized coordinates.
* All linear combinations of their signs.

These include interactions of two or three variables. Searching the last two collections also permits an important measurement to lie between the observed axes. Let $U$ have one residual column per candidate in the linear span, and let $Q$ be an orthonormal basis for its columns. Maximizing $J$ over the span gives the largest eigenvalue of $Q^T Z Z^T Q/n$. The [implementation](../oci/representation_lab/selection_product.py) works with the smaller matrix $Z^T Q$ and maps the maximizing direction back to a function of the leading coordinates.

### A reference for accidental alignment

Suppose that conditional on $H$ and treatment, the span of $Z$ is uniform in the $D$-dimensional complement of the constant and $H$. For fixed $u$ of unit length, the squared projection onto $Z$ has the distribution of the first $p$ squared coordinates of a uniform point on the sphere, summed together. One can construct that point by normalizing independent standard normals. Thus the reference is $\operatorname{Beta}(p/2,(D-p)/2)$. We multiply its upper tail at the observed maximum by the number of directions in the finite collection.

For an entire $k$-dimensional span, take a $D$ by $k$ standard normal matrix and orthonormalize its columns. By rotation invariance, projecting this random basis onto the first $p$ directions gives the required reference. The two sums of outer products of the first $p$ and last $D-p$ rows give independent Wishart matrices $W_1,W_2$. The largest generalized eigenvalue of $(W_1,W_1+W_2)$ therefore has the desired distribution. Draw 511 such pairs with a fixed seed using triangular Gaussian factors. Estimate the upper tail as the fraction of simulated maxima at least as large, including the observation in both numerator and denominator.

Select the collection with the smallest upper tail. Multiply by four and use a threshold of .05 to activate the correction. **This is a modeling choice.** Learned principal directions, non-Gaussian measurements, nonlinear transformations and relationships between treatment and weak main effects can violate the uniform orientation assumption. We measure behavior in randomized studies directly. The score does not justify a clinical hypothesis test.

## How much of the estimated treatment difference might the interaction explain?

For the selected $h$, form a block by multiplying every row of $Z$ by the corresponding value of $h$. Remove its linear projection on $L=[1,H,Z]$. Denote an orthonormal basis of the resulting columns by $G$ and apply every fitted transformation to the query patients. Let $a$ and $y$ be the residuals of treatment and factual response on $L$. For survival, the response is the estimator's existing estimate of restricted time as a fraction of the horizon. Define

$$
v=G^Ta,\qquad w=G^Ty,\qquad S=a^Ta,\qquad D_1=S-v^Tv.
$$

The fitted treatment coefficient before adding $G$ is $c_0=a^Ty/S$. After adding $G$ the least-squares normal equations give

$$
c_1=(a^Ty-v^Tw)/D_1,\qquad b=w-vc_1,
\qquad \Delta=c_1-c_0=-v^Tb/S.
$$

Even though the added block may have hundreds of columns, the change in the average depends on its projection onto **one direction**. With independent homoscedastic errors of variance $\sigma^2$ given the design, the conditional variance of the change is $\sigma^2(1/D_1-1/S)$. We use residual variance from the larger regression as a working scale. The variance formula can fail under treatment heterogeneity, binary noise, censoring, or misspecification.

* **Joint** is the previous estimator using both strong and weak measurements.
* **Ungated** changes the predicted treatment difference by $\Delta$ in every study.
* **Shift** activates the correction only when the treatment criterion is met. Shrink $\Delta$ by $[1-\widehat{\operatorname{Var}}(\Delta)/\Delta^2]_+$, taking zero at a zero estimate. Add $(j-\bar A)$ times the result to each arm $j$. This preserves the mix of predictions weighted by the study's treatment rate before bounding.
* **Prognosis** adds the same patient-specific prediction from $G$ to both arms in activated studies. Shrink the component of $b$ parallel to $v$ as for the mean. Shrink its orthogonal remainder with a positive-part James–Stein style factor using the residual variance and dimension.

Bound binary predictions to the unit interval and survival predictions to the restriction horizon. A common shift can then affect the treatment difference. The correction is exact for the **change between two linear regressions**. Adding it to a learned estimate is an approximation. The learned estimate may already capture part of the same adjustment, and an interaction with assignment might be unrelated to prognosis. This motivates controls with different sources of treatment choice and outcome, as well as randomized treatment.

[Tests](../tests/test_selection_product.py) compare the change and its working variance with full least-squares fits, check a known shared interaction, verify the rank-one null distribution and exercise rotation, query isolation and time scaling.

## Check on previously studied patients

We revisited three of the [earlier vector populations](pfn_hidden_adjustment_2026-12-20.md), each with 5,000 and 20,000 observations, two assignment policies and three binary-outcome questions. This diagnostic added the estimated offset to the previous estimate of the mean treatment difference, before bounding individual predictions. The criterion activated in all six cases where a strong and a weak signal jointly determined both treatment choice and prognosis. The root mean squared error of the average treatment effect in those cases fell from 5.88 to 3.86 percentage points at 5,000 observations and from 4.88 to 1.44 points at 20,000. There were two more activations among the 30 other cases. We used this small retrospective comparison to decide to proceed.

## New test on full predictions

The [generator](../scripts/estimator_lab/selection_population.py) creates twelve new populations, four with smooth Gaussian measurements, four with a mixture of continuous and nearly binary signals and heavier tails, and four with correlations, saturation and noise. In each population a random rotation distributes the information among 500 coordinates. Twelve to 24 directions have increased variance before distortion. The estimator must find useful directions from the study. The input does not identify the population, the rotation, the number of important traits, the assignment policy, the response mechanism or the effect.

For each population we use the same 768 new people with 5,000 and 20,000 prior patients. The smaller study is the first quarter of the larger one. Each assignment rule has a randomized counterpart with the same planned mean treatment probability over the full population and the same random draws. Both are scored on exactly the same conditional means for the same people. Treatment choice is based on baseline characteristics only. In observational studies the probability is bounded between .055 and .945. Direction, intensity and prevalence vary. The locations of thresholds, slopes and use of discrete steps vary by study.

There are seven questions in each population.

* **Pair** is the primary case. A strong and a weak direction jointly influence treatment selection and prognosis. There is no treatment effect.
* **Triple** adds a second strong component to the interaction. This is the secondary case.
* **Two weak** uses a product involving only low-variance directions.
* **Single** uses a shared weak measurement and constant treatment benefit or harm.
* **Separate** uses different pairs for the main interaction in treatment assignment and prognosis. Other sources of confounding remain.
* **Mixture** combines two products and a main effect. A common shift on the logit scale yields variable differences on the probability scale.
* **Modifier** has both a nonzero mean and a varying effect, with two- and three-factor terms.

Each question yields a binary response, a continuous response with varying scale and heteroscedastic errors, and a survival outcome. In the survival studies, early failures have a beta distribution within the follow-up interval with a common mean and patient- and treatment-dependent concentration. Remaining patients live beyond the restriction horizon. This gives exact arm means without a proportional hazards assumption. Censoring before the horizon varies by arm and is independent of event time within arm. Horizons range from 180 to 1,825 days.

**What to check first.** Compare Shift with Joint on error of the mean treatment difference under selective assignment for Pair. Then repeat for Triple. Evaluate the effect of Prognosis on both arm means and their grouped calibration. Check for harm with randomized treatment, the other five questions and patient-level CATE, including variation after removing each study mean. Removing one population at a time tests sensitivity to a single simulation. The 1,008 study conditions reuse twelve sets of people. Treating them as independent replications would give misleading precision.

The [scoring script](../scripts/estimator_lab/selection_experiment.py) saves a code fingerprint before fitting and a fingerprint of each completed study. It validates the score decomposition and unchanged forecasts in inactive studies. The same search decision has to be used across all outcomes with the same treatments. For example, in a checkout with the research model and dependencies, one can run all the conditions serially on one GPU.

```bash
out=lab/reader_work/selection
key=$(python -m scripts.estimator_lab.selection_experiment "$out")
python -m scripts.estimator_lab.selection_experiment "$out" --frozen "$key" --indices {0..11}
python -m scripts.estimator_lab.selection_experiment "$out" --frozen "$key" --report
```

The prospective CUDA protocol digest is `0f33e5c120c5c6594d5167f3a41642c0094887f92965ee6927116da8cd3e2845`. All 24 feature-only fits passed before forecasting, retaining 12 to 25 leading directions. The smallest treatment arm had 1,045 patients at the smaller size.

## Results with complete patient predictions

**The change in the average treatment effect helped when the shared cause involved two factors. Substantial confounding remained.** For a shared triple, the improvement was small. These results cover all 1,008 conditions and seven fits per condition.

This table gives average-effect root mean squared error under selective treatment, where the true effect is zero. The primary comparison is Shift against Joint. Hybrid uses the original treatment estimator. The units are percentage points for binary outcomes, noise standard deviations for continuous responses and percent of the horizon for RMST. Each entry summarizes twelve populations.

| Shared cause | Patients | Outcome | Hybrid | Joint | Shift | Prognosis |
|---|---:|---|---:|---:|---:|---:|
| Pair | 5,000 | Binary | 9.04 | 9.45 | 6.31 | 6.31 |
| Pair | 5,000 | Continuous | .460 | .464 | .284 | .284 |
| Pair | 5,000 | RMST | 6.58 | 6.81 | 4.56 | 4.56 |
| Pair | 20,000 | Binary | 9.50 | 9.76 | 8.24 | 8.23 |
| Pair | 20,000 | Continuous | .448 | .449 | .375 | .375 |
| Pair | 20,000 | RMST | 6.83 | 6.97 | 5.76 | 5.76 |
| Triple | 5,000 | Binary | 7.70 | 7.67 | 7.67 | 7.67 |
| Triple | 5,000 | Continuous | .319 | .326 | .326 | .326 |
| Triple | 5,000 | RMST | 4.90 | 5.21 | 5.21 | 5.21 |
| Triple | 20,000 | Binary | 7.75 | 7.88 | 7.61 | 7.61 |
| Triple | 20,000 | Continuous | .307 | .311 | .297 | .297 |
| Triple | 20,000 | RMST | 5.01 | 5.20 | 5.02 | 5.02 |

Pooling both sizes, Shift reduced binary error for Pair from 9.61 to 7.34 points. The reduction ranged from 1.72 to 2.45 points when omitting one population at a time. For continuous outcomes error dropped from .457 to .333, and for RMST from 6.89 to 5.19. Selection activated in 7 of 12 smaller and 12 of 12 larger Pair studies. For Triple, the corresponding numbers were 1 and 4. The correction moved the average for binary Pair studies but left 1.60 points of spurious within-study variation in benefit.

Prognosis primarily improved the two arm predictions. For Pair the binary arm error dropped from 16.09 with Joint to 15.76 with Shift and 14.47 with Prognosis. Pooled grouped calibration error fell from 5.82 to 4.83 and 4.62. The analogous arm errors were .743, .724 and .648 for continuous outcomes, and 11.32, 11.07 and 10.10 for RMST.

### Other treatment questions

* With selective assignment, binary average-effect error fell from 7.69 to 5.63 for Modifier and from 10.78 to 9.48 for Mixture. For Two weak it barely moved, from 8.16 to 8.08.
* Separate triggered the correction in 20 of 24 studies. The treatment interaction was present, but a different combination of measurements predicted prognosis. Binary average-effect error was .75 points with both Joint and Shift. Detecting an assignment interaction does not establish that it causes bias.
* Across 168 randomized settings per outcome, Shift activated five times. Binary average-effect error went from 1.10 to 1.11 points. Both had patient-level error of 3.96. The original hybrid had lower patient-level error of 3.74. Across the selective settings the three CATE errors were 8.82 with Joint, 8.01 with Shift and 10.07 with the hybrid. These comparisons support retaining the randomized and observational settings separately.

The [average-only comparison](pfn_shared_variation_2026-12-20.md) evaluates a different way to adjust for all pairs simultaneously. A [second comparison](pfn_repeated_directions_2026-12-20.md) tries to learn the same interaction independently on different patients.

## Why was Pair worse with more patients?

Part of the answer was how the algorithm chose between a single principal component and a learned combination. One search used a beta tail and could return arbitrarily small values. The other drew 511 reference maxima, so its smallest possible tail was 1/512. As evidence strengthened, the first method could win purely because the other had reached the limit of its numerical resolution.

I checked this explanation in a [retrospective calculation](../scripts/estimator_lab/selection_resolution.py). I kept the decision to apply a correction fixed. When two or more candidate tails were at or below 1/512 before the fourfold adjustment, I used the candidate that explained more of the treatment signal, as measured by $J$. This respects the common resolution limit. Favoring the largest raw alignment can itself favor a more flexible model. It is a heuristic to evaluate prospectively.

The recalculation uses the signed error of the original Joint mean and recomputes the change in its average contrast. It omits the clipping of individual predictions to the allowable outcome range. For the original corrections the largest absolute difference due to clipping was below .00006 in the reporting units. This does not guarantee that the revised corrections behave identically. I did not recompute patient-specific errors or calibration.

| Pair with selective prescribing | Binary | Continuous | RMST |
|---|---:|---:|---:|
| 5,000 patients, original choice | 6.314 | .284 | 4.564 |
| 5,000 patients, common resolution | 6.012 | .270 | 4.531 |
| 20,000 patients, original choice | 8.237 | .375 | 5.756 |
| 20,000 patients, common resolution | **5.675** | **.235** | **4.378** |

At 20,000 patients the revised comparison picked a different direction in eight of the twelve Pair studies. Binary error improved in seven of the eight. The improvement in the root mean squared error across populations ranged from 1.91 to 2.94 points when leaving out one at a time. One population still had 16.60 points of error. At that study size none of the Triple or Single choices changed. For Separate, continuous error rose from .022 to .026 and RMST error from .445 to .480. None of the randomized settings reached the resolution limit.

The [tests](../tests/test_selection_resolution.py) check the activation rule, complete crossing of conditions, agreement with the original projection and agreement of the new unregularized shift with direct least squares. This calculation leaves the original fits and the offline reader unchanged. To reproduce it, use the saved comparison above and the same simulation inputs.

~~~bash
d=lab/reader_work/selection_resolution
python -m scripts.estimator_lab.selection_resolution "$d" --indices {0..11}
python -m scripts.estimator_lab.selection_resolution "$d" --report
~~~
