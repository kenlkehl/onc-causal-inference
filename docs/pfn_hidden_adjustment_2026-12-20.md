# When a weak measurement affects treatment choice and outcome

December 20, 2026 · Matched synthetic study · Research branch

An embedding often has a few directions with high variance. Other dimensions might look like noise because they vary less. A small signal can still represent a decisive test result. We need to ask two different questions.

1. Can the model correct bias if people who receive one treatment are more likely to have a particular pattern in the weak measurements?
2. Can the weak measurements help identify which individual patients benefit, especially when a value matters only in the presence of another characteristic?

The [preliminary study](pfn_weak_directions_2026-12-20.md) found a way to recover part of a single effect distributed across many weak directions. This study uses **new populations, new treatment mechanisms and nested study sizes**. It also addresses both arm means.

## Prospective comparisons

For each endpoint compare **Joint** to **Core** under selective assignment. The main adjustment result is ATE error on the common-effect case with a weak confounder. The main personalization result is CATE error on one exposed factor interacting with one weak measurement, and two exposed factors interacting with one weak measurement. Also report average gain from predicting variation around the study mean. Error for each arm, calibration, spurious treatment variation under exact nulls, and performance under randomization guard against apparent improvements that sacrifice other objectives. Assess sensitivity to excluding each population.

The following comparisons separate possible sources of a change. Inputs, fitted weights in the starting estimator, treatment allocations, factual outcomes and the query patients are paired.

| Method | What reaches the treatment estimator |
|---|---|
| Reference | The [hybrid](pfn_estimator_training_2026-12-18.md) with automatic dimension reduction and its own feature search |
| Integrated | Reference with an [uncertain orientation](pfn_weak_directions_2026-12-20.md) update to personal benefit |
| Combined | Integrated with the earlier linear residual model |
| Core | The [fraction](pfn_embedding_geometry_2026-12-19.md) weighted mean of reference and principal component fits |
| Plain | Core and an unregularized adjustment to the two arm averages |
| Regularized | Core and a shrunk version of that adjustment |
| Arms | Regularized with patient-specific linear corrections in the weak directions |
| Arms plain | The same patient corrections with the unregularized means |
| Interaction | Core plus a search for one weaker direction interacting with one or two exposed directions |
| Joint | Arms plus the interaction search |
| All | Joint with the uncertain orientation update applied to Core before adding the weak measurements |

## Study design

The [simulation](../scripts/estimator_lab/mixed_vectors.py) generates 12 patient populations. Each has 500 measurements per patient with 14–23 concentrated directions. A fixed random orthogonal transformation within each population distributes these features across the columns. Four populations have normally distributed traits. In four more, about half the leading variables are noisy binary measurements. In the final four, some original measurements are correlated, and the leading factors mix before as well as after unequal scaling. The latter populations violate simple assumptions of independence and identification by covariance. The estimator must choose its own dimension and coordinates.

There are two samples of 5,000 and 20,000 context patients, with the former being the first quarter of the latter. The same 768 new patients are evaluated across all conditions per population. Outcomes, assignments and censoring are identical on shared patients at the two sample sizes under the same policy. Randomized assignment uses a constant probability equal to the average selection probability among all 20,000 source patients. The two policies share uniform random draws. The selected policy has probabilities between .045 and .955. The selection effect may reinforce or oppose a true average treatment difference.

| Scenario | Sources of treatment differences |
|---|---|
| Empty | No treatment effect and no weak factor in treatment choice or prognosis |
| Confounded | Constant nonzero effect. A weak factor affects treatment and prognosis |
| Main | One additional weak measurement modifies treatment |
| Cross | A leading factor and a weak measurement jointly modify treatment |
| Cross3 | Two leading factors and a weak measurement jointly modify treatment |
| Hidden pair | Two weak measurements interact, beyond the proposed search |
| Selected cross | Exact zero effect. A leading factor and a weak measurement jointly affect prognosis and treatment choice |
| Visible | Three leading factors modify treatment. All relevant factors are concentrated |
| Link | The two conditional means on a probability scale have a common odds ratio. The absolute treatment difference varies with prognosis |

The mechanisms vary the baseline, size, sign, threshold sharpness and assignment. Changes in a response probability translate into a change in a binary risk, a continuous mean with either Gaussian or scaled Student noise, and a restricted mean survival time (RMST). Survival draws use a mixture of early and late events. Some patients survive beyond the restriction time, which varies from 180 to 1,825 days. Independent right censoring within each treatment can have different rates in the two arms. RMST expectations integrate both components analytically. A common odds ratio for the mixing probability does not imply a common hazard ratio.

Together these give **1,296 conditions**. They share twelve sets of patients and 108 mechanisms. The [comparison driver](../scripts/estimator_lab/mixed_vector_check.py) computes all predictions with the observed study, including only the treatment and outcome each context patient actually had. It uses neither clinical labels, source types, mechanisms nor true arm means during fitting. It verifies pairing before calculating performance and selection sensitivity. A positive selection slope means that a shift in the estimate when moving from randomized to selective assignment tends to follow the expected unadjusted selection bias. The [exact definition](pfn_reserved_histories_2026-12-19.md#how-much-of-the-unadjusted-selection-effect-is-left) uses the same context population and two policies.

This is a study of what the treatment estimator can extract from anonymous measurements. It does not demonstrate that an actual EHR encoder provides comparable measurements.

~~~bash
d=lab/reader_work/mixed_vectors
python -m scripts.estimator_lab.mixed_vector_check "$d" {0..11}
python -m scripts.estimator_lab.mixed_vector_check "$d" --report "$d/summary"
~~~

## Why adjustments for average and individual effects can differ

Consider a study in which a few retained directions are supplemented by a block $Z$ of $d$ weaker inputs. Subtract their linear predictions from the retained directions, fitted on context data. Whiten this residual block in the same sample and call its rows $z_i$. This gives $\sum_i z_i=0$. Whitening changes the units of a regression coefficient. It gives no assurance about unmeasured confounding.

Suppose an existing model predicts the two arm means based on the retained features. Use regressions fitted outside the patient's fold to get an initial prediction under their observed treatment. For RMST, the response is an estimated restricted-time signal on the unit interval. Write the residual under treatment $a$ as

$$
e_i=\alpha_a+z_i^\top b_a+\epsilon_i.
$$

For now, assume the model for these residuals is correct, with centered independent noise given measured covariates and assignment. Let $\bar z_a$ denote the sample mean of the residual block in the arm. A forecast calibrated to that arm's observed responses incorporates the shift $\bar z_a^\top b_a$. But in the pooled population that term has mean zero. Recovering the arm mean requires only the **one-dimensional projection** $\bar z_a^\top b_a$. Recovering the conditional outcome requires estimating $z_i^\top b_a$ in new patients. The distinction can be substantial. If prognosis and treatment share an important direction, its association with assignment can focus the regression for the average despite the many remaining directions.

For each arm independently fit least squares with an intercept. Write $G_a$ for the Gram matrix after centering the measurements **within arm**. If the noise has common variance $\sigma_a^2$ in that arm, the linear mean adjustment is $-\bar z_a^\top\hat b_a$ with conditional variance

$$
\sigma_a^2\,\bar z_a^\top G_a^{-1}\bar z_a.
$$

This remains an extra source of noise even in a randomized trial. For illustration, assume independent Gaussian measurements without the retained block, randomized treatment and fixed group sizes. Because the offset is invariant to nonsingular linear reparameterizations, use the original coordinates with identity covariance. The arm mean minus the pooled mean is independent of the centered within-arm Gram matrix. Its covariance is $(1/n_a-1/n)I$. The diagonal elements of the inverse Gram matrix are reciprocals of residual sums of squares from regressing each Gaussian column on the others and an intercept. They have expectation $1/(n_a-d-2)$ by integrating the inverse of a chi-square with $n_a-d$ degrees of freedom. The expected added variance relative to $\sigma_a^2/n_a$ is therefore

$$
\frac{d(1-n_a/n)}{n_a-d-2}.
$$

For $d=480$ and balanced treatment, this is approximately 12% at 5,000 patients and 2.5% at 20,000. It can be much worse in the smaller arm if assignment is very uneven. The [implementation](../oci/representation_lab/residual_block.py) rejects regressions near saturation or with unstable inverses. This experiment focuses on settings with more patients than remaining coordinates within each arm.

### Regularization and mixed interactions

* The two arm means in the residual block lie on one line because their weighted sum is zero. Estimate the two coefficients on that line. Work in noise-standardized common and contrast coordinates. Shrink each coordinate using a zero-centered normal mixture that includes a point mass at zero and allows occasional large signals.
* In the orthogonal complement, standardize each vector of estimated coefficients by its expected noise length. Estimate the two principal directions **across arms** from this two-column matrix. Apply a similar variance mixture to each squared singular value. Use the smaller covariance participation ratio of the two arms as a working dimension. Rotate back and add the estimate on the imbalance line. Using the outcome data to find and shrink these directions makes this an empirical rule. The working Gaussian likelihood neglects correlations from the shared context fits and, for RMST, the estimation of a censoring model.
* For interaction search, consider each sign and each clipped standardized leading value, and each pairwise product within these two sets. Let $r_i$ be assignment minus an out-of-fold propensity estimate. Let $s_i$ be $r_i$ times the out-of-fold factual outcome residual, centered by subtracting $r_i^2\sum_j s_j/\sum_j r_j^2$. For each candidate $h_i$, center and standardize it using weights $r_i^2$. The interaction score is the vector $\sum_i z_i s_i h_i$. Estimate its noise energy from the diagonal terms $\sum_i\|z_i\|^2s_i^2 h_i^2$. The [previous mixture calculation](pfn_weak_directions_2026-12-20.md#use-weak-directions-collectively) is now applied jointly over alternatives for $h$ and strength, with 80% prior mass on no additional interaction. Split the other 20% equally among the four groups. Subtract the context mean of this prediction and add half to arm one and subtract half from arm zero.
* Bound the resulting risks and restricted times. Bounding, moving to different query patients, or an imperfect initial fit can change an arm average. In particular, a model already adjusted for correlations with the weak measurements through other features need not have absorbed the proposed shift. A shared, unmeasured interaction affecting both assignment and outcome can still look like a treatment effect. Neither the regression nor the working posterior protects against that failure.

[Estimator tests](../tests/test_residual_block.py) check the sign of the mean correction, a sample with no true residual variation, invariance to rotations within the residual block, recovery of mixed interactions, time units and query isolation. [Study tests](../tests/test_mixed_vectors.py) verify the nested patients, paired potential means, exact reuse of earlier estimates, RMST scoring and invariance to removing oracle information.

## Results

**Keeping the weak directions substantially improved adjustment for a single hidden confounder. It failed when the confounder was an interaction.** The table shows errors under selective treatment assignment. Every entry is the root mean squared error of the study's average treatment effect. There are 24 comparisons per cell, representing 12 populations at two nested sizes. Binary errors are percentage points, continuous errors are in simulation noise units and survival errors are percent of the restriction horizon.

| Cause of confounding | Endpoint | Core | Joint | Selection slope, Core → Joint |
|---|---|---:|---:|---:|
| One weak measurement | Binary | 7.81 | 1.71 | .96 → .14 |
| | Continuous | .378 | .068 | .96 → .14 |
| | RMST | 5.13 | .83 | .93 → .12 |
| Interaction of weak and strong measurements | Binary | 5.95 | 5.95 | .85 → .85 |
| | Continuous | .294 | .294 | .92 → .92 |
| | RMST | 4.10 | 4.13 | .86 → .86 |

In the second case, **treatment has zero benefit for everyone**. A working model can miss the difference between two groups of treated patients who differ jointly on a strong and a weak characteristic. Adjustment for either measurement separately can leave the whole difference in outcomes attributed to treatment.

A useful distinction is what the interaction search was asking. It looked for interactions that **change the difference between treatments**. Adjustment here needs an interaction that **changes both treatment selection and background risk**. It need not change response to treatment at all. We investigate this in a [separate comparison](pfn_interaction_adjustment_2026-12-20.md).

### Did the estimator learn individual differences?

Here we keep selective assignment and let an interaction change treatment benefit. The three-factor term involves two leading measurements and one weak measurement. The centered gain measures improvement in predicting deviations around the average, compared with predicting no deviation. The table uses 24 study conditions per row and gives CATE error over the 768 query patients in each.

| Endpoint | Interaction | Core CATE error | Joint CATE error | Core gain | Joint gain |
|---|---|---:|---:|---:|---:|
| Binary | Two factors | 10.30 | 8.84 | −0.1% | 2.2% |
| | Three | 9.63 | 7.14 | −0.2% | 5.8% |
| Continuous | Two | .425 | .341 | 0.1% | 18.4% |
| | Three | .474 | .330 | −0.1% | 22.5% |
| RMST | Two | 7.35 | 6.33 | −0.1% | 2.2% |
| | Three | 7.22 | 5.52 | −0.2% | 4.8% |

Most of the binary and RMST improvement came from correcting the **mean**. When both policies were pooled, the joint procedure's gains for three factors were −2.9%, 10.6% and −7.9% with 5,000 people. They rose to 12.5%, 35.8% and 15.1% with 20,000. Effect functions and scales differ between the two- and three-factor cases. Their relative performance does not measure the cost of adding one more factor. With an interaction involving two weak measurements, centered gains were negative across all three endpoints under selection.

### Both arms and possible harm

Here the three entries in each cell are binary, continuous and RMST errors. Each comparison spans nine mechanisms in twelve populations with 5,000 and 20,000 patients, giving 216 conditions per endpoint and policy.

| Assignment | Method | CATE | ATE | Both arm means | Grouped calibration |
|---|---|---|---|---|---|
| Selective | Core | 8.75 / .405 / 6.40 | 5.59 / .255 / 4.02 | 9.20 / .426 / 6.84 | 3.32 / .147 / 2.45 |
| | Joint | 6.95 / .287 / 5.13 | 2.52 / .112 / 1.83 | 6.99 / .292 / 5.23 | 2.24 / .097 / 1.70 |
| Randomized | Core | 6.81 / .315 / 5.06 | 1.10 / .027 / .83 | 8.76 / .406 / 6.52 | 1.76 / .069 / 1.35 |
| | Joint | 6.58 / .265 / 4.94 | 1.11 / .027 / .82 | 7.71 / .301 / 5.82 | 1.81 / .078 / 1.39 |

Under selection in the single confounder case, binary arm errors fell from 10.71 and 10.74 to 6.39 and 6.33. Under the confounded interaction both stayed near 11. Across both policies combined, leaving out any one population preserved the pooled improvements on all four errors for all endpoints.

The aggregate improvement comes with costs. In randomized studies the grouped arm errors rose slightly. With selective assignment under the simple null with no hidden confounder, the standard deviation of predicted binary effects increased from .77 to 1.27 points. The joint procedure can add spurious variation even if weak directions are present in the embedding. These results support retaining weak information when studying confounding. They give limited reassurance about the ability to personalize treatment across unfamiliar mechanisms.
