# Can differences between patient populations identify hidden measurements?

December 20, 2026 · Unsupervised orientation of patient vectors

Suppose a neural encoder spreads lab results, disease burden and other characteristics over hundreds of coordinates. A treatment model might have to find three unknown directions **and** their interaction. That is a demanding statistical problem even if the vector contains everything we need. In one [mathematical example](pfn_estimator_geometry_2026-12-18.md), a randomized trial with 20,000 participants could recover at most 4.44% of the true variation in benefit on average, although the same study was highly informative when given the original coordinates.

Here is an additional source of information that does not require treatment labels. A measurement may have little dispersion among patients in one study, and much more in another. Some quantities might vary together in one hospital and others in another. If the same encoder is used everywhere, these differences provide information about the directions corresponding to each quantity. We can test this idea using data available before treatment assignment.

## An identification result for an idealized case

Assume each site's centered observation is $X=A S$, where $A$ is a common invertible matrix. The conditional covariance of $S$ in group $g$ is diagonal, $\Lambda_g$. The variances may all be equal when pooled. After rescaling the unobserved factors, take their average covariance across sites to be $I$. Therefore the average observed within-site covariance is $C=AA^\top$. Whitening by $C^{-1/2}$ gives $U=C^{-1/2}A$, an orthogonal matrix. The resulting covariance differences from the average have the form

$$
D_g=U(\Lambda_g-I)U^\top.
$$

Let $R$ be an orthogonal set of proposed directions and $J(R)$ the mean over groups of the sum of squares of the diagonal entries of $R^\top D_gR$. Set $p_{ji}=(U^\top R)_{ji}^2$ and let $v_j$ be the vector of variances for the $j$th factor across the $G$ sites. Then

$$
J(U)-J(R)=\sum_i\sum_{j<k} p_{ji}p_{ki}\frac{\|v_j-v_k\|^2}{G}.
$$

To see this, for each column write the squared diagonal entry as the square of a weighted average of variance shifts. Subtract that from the corresponding weighted average of the squares. The result is a weighted variance, which equals the sum over pairs above. Both rows and columns of $p$ sum to one, so summing the first terms gives $J(U)$.

Three implications follow.

* If all the variance profiles differ, the maximizer must put every column's mass on a single factor. The axes are identified up to signs and permutations, even for Gaussian factors.
* Identical profiles leave directions interchangeable within their common subspace. More unlabeled people in the same populations cannot resolve that particular ambiguity by this statistic.
* Write $\gamma$ for the smallest squared profile distance divided by $G$. If $\gamma>0$, the mean over columns of $1-\max_j p_{ji}$ is bounded above by $2[J(U)-J(R)]/(d\gamma)$ in $d$ dimensions. This follows from $\sum_j p_{ji}^2\le\max_j p_{ji}$. Nearly matching profiles make the bound weak.

This is a population result about a specific observation model. Sampling error, a different coding scheme in the next study, treatment by indication, nonlinear embeddings, or changes in correlation can all matter in practice. It does not prove a clinical feature was recovered merely because the covariance objective increased.

## Estimator

Split the historical patients within each site. Compute two estimates of each centered covariance difference. Use the product of the diagonal entries from the two halves as the objective, to avoid rewarding the variance of one sample's estimated changes. Whitening and any initial dimension selection share both halves, so the noise correction is approximate. When the requested output is narrower than the input, first keep the leading eigenvectors of the average symmetrized product of those matrices. These eigenvalues measure second moments of the variance changes under the stated model.

The [coordinate algorithm](../oci/representation_lab/variance_axes.py) rotates two columns at a time. In each half, write $a$ for half the difference between the two diagonal elements and $b$ for the off-diagonal element. Rotating the columns by $\theta$ changes $a$ into $a\cos(2\theta)+b\sin(2\theta)$. The optimal update uses

$$
4\theta=\operatorname{atan2}\!\left(\sum_g a_{g1}b_{g2}+b_{g1}a_{g2},
\sum_g a_{g1}a_{g2}-b_{g1}b_{g2}\right).
$$

Each sum is over the complete expression for a group. Pairs with no column in common can be updated simultaneously. Each sweep covers every pair once, with a limit of 14 sweeps. Local convergence need not imply global optimality. [Tests](../tests/test_variance_axes.py) check the population identity, optimization on exact covariance matrices, recovery under an invertible nonorthogonal map and invariance of a fitted projection to additional query patients.

## Two tests

### Binary trials

The [controlled experiment](../scripts/estimator_lab/variance_trial.py) uses 16 populations of 1,024 unlabeled patients each. There are 32 independent normal measurements, randomly mixed. Factor variances across the 16 sites have mean one for every factor. The treatment study receives a separate population whose factors all have unit variance. Thus no orientation is favored by their distribution when the mixing matrix is orthogonal.

* **Same** uses no shift between historical sites.
* **Subtle** and **Varying** draw log variances with standard deviations .11 and .55 before normalizing the mean variances.
* **Ties** uses the larger shifts, but shares each profile across a pair of factors.
* **Drift** uses the larger shifts with a different random rotation in the treatment study.
* **Oblique** uses the larger shifts and a common but nonorthogonal mixing matrix.

Fit on 5,000 or 20,000 randomized patients, 2,048 new patients, 16 independent repetitions. Within a repetition, vary the observation process while keeping the same true factors, treatment draws and responses. Individual benefits are zero or equal to an unknown sign times 2.5, 5 or 10 percentage points, with the sign determined by a product of three thresholded traits. Half the populations have 50% baseline risk and a 50% probability of treatment, matching the assumptions in the opening example. In the remainder both probabilities vary by repetition.

All versions fit the same outcome model. It estimates the treatment and response averages and searches products of one to three distinct features using the [earlier mixture](pfn_weak_directions_2026-12-20.md), with clipped and thresholded features. The identity of the true measurements, their thresholds, the magnitude and the actual number involved are unavailable to the fit. The test focuses on within-study variation at 5 points of benefit and 20,000 patients. Measure source alignment after fitting and check performance under no effect. The reference with the directly measured variables illustrates how much easier the task can become. [Tests](../tests/test_variance_trial.py) verify equal outcomes across representations and independence of the estimator from scoring information.

### Synthetic clinical histories

The [clinical comparison](../scripts/estimator_lab/variance_text.py) starts with the [80 learned coordinates](pfn_rotation_control_2026-12-19.md) and their first random rotation. Use the same rotation for historical and development patients. Fit the proposed change of coordinates on the historical training patients alone, grouped by 21 cohorts. Measure the change in the covariance criterion on the historical validation patients. This criterion does not use treatment or clinical labels. Compare it to a version that randomly permutes the population labels before diagonalization while retaining the same whitening step. Try partial whitening with 15% weight on a common variance and 85% on the pooled covariance.

In two additional experiments apply the technique to the 128 hidden coordinates from either the original text reader or the reader trained without historical treatment responses. Use partial whitening, selecting 80 dimensions. Use the standard 64 local word features with every representation except the latter, which uses [64 locally learned features without treatment supervision](pfn_unlabeled_words_2026-12-19.md). The orientation procedure itself has no treatment labels. The representation we deliberately rotated had strong historical treatment supervision. None of the six study populations enters this historical fitting step.

As elsewhere, use the frozen hybrid treatment estimator on the 90 standard development conditions and compare CATE, ATE, arm prediction and calibration. Paired comparisons of mixture-based assignments and clinical coverage are separate tests. These outcomes have already informed development. The reader study on new patients keeps its own prespecified candidates.

~~~bash
w=lab/reader_work
python -m scripts.estimator_lab.variance_trial "$w/variance_lab" {0..15}
python -m scripts.estimator_lab.variance_trial "$w/variance_lab" --report "$w/variance_lab/summary"

d="$w/environment"
python -m scripts.estimator_lab.variance_text "$d"
study=(python -m scripts.estimator_lab.reader_panel "$d/develop" {0..5})
views=(view_env_{site,partial,shuffle,hidden}+view_local view_env_none+view_unlabeled_phrase)
paths=(--paths "$d/values/develop" "$w/recorded/develop" "$w/foreground/develop")
"${study[@]}" --views "${views[@]}" "${paths[@]}"
"${study[@]}" --views "${views[@]}" --report "$d/summary"
~~~

## What happened in the rotated trials?

**Population variation made a large difference under the assumptions of the calculation.** The table summarizes 20,000-patient randomized trials with an absolute risk difference of plus or minus five percentage points. The interaction changes sign when any one of three latent quantities crosses zero. Benefit and harm are equally likely in the population. The model must learn which quantities matter, the sign and how large an effect to predict.

The percentages measure the fraction of true within-trial variation recovered by the estimated effects. Centering the effects in each trial separates this calculation from the error of estimating their average. Zero means that the estimator matched the personalization error of assigning everyone the same effect. Alignment measures the average squared correlation of each latent quantity with its closest estimated coordinate. We can check this only in simulation.

| Variances in 16 historical populations | Alignment | Balanced trials | Other trials | All trials | CATE error, points |
|---|---:|---:|---:|---:|---:|
| Same everywhere | .176 | 0% | 0% | 0% | 5.05 |
| Slight variations | .786 | 0.3% | 2.4% | 1.3% | 5.01 |
| Distinct patterns | .994 | **71.5%** | 62.4% | **67.0%** | 2.96 |
| Same pattern for each pair | .810 | 3.0% | 6.8% | 4.9% | 4.93 |
| Distinct, encoder changes at deployment | .171 | 0% | 0% | 0% | 5.05 |
| Distinct, nonorthogonal mixing | .994 | 71.5% | 62.4% | 67.0% | 2.96 |
| Reference with original measurements | 1.000 | 95.5% | 94.1% | 94.8% | 1.32 |

Eight draws contribute to each of the two trial groups. Within a draw the same patients and responses are used throughout. For the same patients with distinct patterns, using the original dense embedding, its principal components or randomly reassigning historical population labels recovered at most 0.1% each. ATE error changed little with the orientation, from .69 points for identical profiles to .69 points for distinct ones. Under zero effects, estimated benefits had a within-trial standard deviation of .065 points with distinct profiles and .147 with identical profiles.

The 5,000-patient subset was much harder. Gains averaged only 3.1% with distinct variance patterns, and 3.9% even with original measurements. Increasing the effect to plus or minus ten points at 20,000 patients raised gains to 73.0% with distinct profiles and 16.4% with tied profiles. The 3,840 scored combinations reuse treatment responses and include identical controls.

These results identify two separate sample-size questions. More historical patients can help resolve differences between feature directions. More treatment observations can distinguish real effect modification from the many apparent interactions that arise by chance. With tied variance patterns the best historical coordinate had an average sign agreement of 87.0%. Multiplying three estimated signs can turn even moderate measurement error into a poor prediction. A follow-up can use information in a whole group of indistinguishable axes to ask if any direction **inside** it modifies treatment.

## What happened with patient histories?

**The population information was insufficient to recover the directions used by the learned reader.** Even among the historical patients kept out of fitting, diagonalization increased the variance criterion from .156 to 2.113. Permuting the population labels in training gave a final value of .004 on that same criterion. This shows reproducible shifts with population. They did not identify the axes most useful for treatment estimation.

Here are the results from the same six development populations with 30 conditions per endpoint. The first two rows per outcome use the original trial-based projection and the first fixed random rotation. The next rows attempt to recover useful directions from that rotation using the actual cohort assignments, partial whitening or randomly shuffled assignments. All keep the local 64 features. Entries are RMSE for the treatment difference, its study mean, individual outcomes in each arm pooled, and agreement of predicted and true arm means in groups. The final column is the reduction in centered squared effect error compared with a constant prediction.

| Endpoint | Shared representation | CATE | ATE | Arm error | Grouped error | Variation recovered |
|---|---|---:|---:|---:|---:|---:|
| Binary | Original | 7.00 | 2.00 | 10.22 | 2.23 | 27.0% |
| | Rotated | 7.84 | 2.41 | 13.14 | 2.88 | 9.7% |
| | Population | 7.88 | 2.57 | 13.59 | 4.09 | 10.1% |
| | Partial whitening | 7.85 | 2.59 | 13.47 | 3.68 | 10.8% |
| | Shuffled | 7.99 | 2.69 | 13.76 | 4.07 | 8.2% |
| Continuous | Original | .228 | .063 | .464 | .081 | 44.6% |
| | Rotated | .293 | .093 | .562 | .116 | 10.3% |
| | Population | .295 | .101 | .584 | .149 | 11.0% |
| | Partial whitening | .294 | .098 | .578 | .136 | 11.0% |
| | Shuffled | .298 | .106 | .578 | .163 | 10.1% |
| RMST | Original | 7.56 | 1.64 | 9.09 | 2.36 | 46.0% |
| | Rotated | 9.60 | 2.34 | 11.35 | 3.05 | 13.9% |
| | Population | 9.74 | 2.78 | 11.73 | 3.77 | 13.6% |
| | Partial whitening | 9.70 | 2.57 | 11.67 | 3.47 | 13.2% |
| | Shuffled | 9.93 | 3.03 | 11.79 | 3.96 | 11.3% |

Units are percentage points for binary risk and fraction of the restriction horizon, and standard deviations of noise for continuous outcomes. Starting from the shared encoder's hidden layer without the original projection yielded 9.5%, 11.1% and 13.3% of variation recovered. Without any trial supervision of the encoder or local word selection these figures were 4.8%, 6.4% and 6.1%.

The informative measurements remained distributed over the coordinates. For the laboratory interaction, a diagnostic with the advantage of knowing which variables were relevant reconstructed the effect from all features with R² of .849 originally, .848 after rotation and .847 after using population information. Restricting each factor to one coordinate gave .674, .099 and .039. For the timing interaction the corresponding single-coordinate results were .542, .021 and −.050. The mathematical result requires simultaneous diagonalization of the population covariances in the relevant coordinates. Chart features can shift together, and even isolated shifts can reflect documentation practices. The data give no assurance that this assumption is appropriate for a clinical reader.

## Can a change to a phrase identify a feature?

A different source of variation is the reader's reaction to a change in its input. Suppose the representation of a patient is $z=Ax$ for an unknown invertible map $A$. If a single intervention changes only the $j$th characteristic, the change in representation is a scalar multiple of column $j$ of $A$. This can be true even with correlated characteristics or a completely Gaussian distribution of patients.

Write $D$ for the second moment of changes in the unobserved features. With isolated changes, $D$ is diagonal, regardless of how often each feature occurs or how it is associated with the others. With every feature perturbed and some nonzero changes to each, whitening the observable changes by $(ADA^T)^{-1/2}$ makes the columns of $A$ orthogonal up to their length. Let $v$ be the resulting normalized change. The maximum of $\sum_i v_i^4$ is one, attained when only one element is nonzero. Rotating to maximize the average of this objective identifies the axes up to sign and permutation at a global optimum in this idealized setting. The argument applies to the span of the responses if the features occupy a smaller linear space.

The important assumption is isolation. Deleting text can erase multiple details or make the remaining prose incoherent. Learned embeddings can also be nonlinear or highly sensitive to patterns of formatting. Even a stable direction can represent documentation rather than a meaningful trait. We evaluate both the orientation objective and its value to the treatment estimator.

### Empirical test

The [experiment](../scripts/estimator_lab/perturb_reader.py) uses 128 training and 32 other patients per historical cohort. The 21 groups contribute 2,688 and 672 people respectively. Only the existing encoders, dates and text enter the transformation.

* In one condition, set the tokens in eight consecutive positions to padding, maintaining all other positions. Partition each note into such spans, leaving its final span shorter when needed. Skip an empty span or a change that would remove the entire note.
* In a second, remove one entire note from a chart containing two or more, preserving the dates and content of the others.
* For comparison, calculate the difference from another person in the same auxiliary population, matched to the same number of phrase changes per person.

Take the 32 largest changes per patient for each of the two deletion strategies, or all changes if fewer exist. For the 80 coordinates that were deliberately rotated, calculate magnitudes **after** this rotation. The two further tests start with the unprojected 128 hidden units of the main reader and a reader trained entirely on pretreatment records. Append the same 64 local features to each version, with unlabeled local words for the last reader.

The [implementation](../oci/representation_lab/evidence_direction.py) recomputes the affected part of a convolution, updates the contributions of that note and then computes the new patient vector. It needs the equivalent of twice the convolution's radius in each direction at the boundary. [Checks](../tests/test_evidence_direction.py) compare every change to full recomputation on test records, including short notes and spans at tile edges. They also check a planted oblique mixture and predictions after rotating the features.

For whitening, limit the length of each change to the training 90th percentile, leave its direction unchanged and shrink the estimate of its uncentered second moment 5% toward a multiple of the identity. Compare with skipping the whitening step on the scrambled reader. Divide each whitened change by the square root of its squared length plus a floor squared. The floor is .3 times the median whitened length. Apply 60 orthogonal updates. Each update maximizes the linearization of the sum of fourth powers using the orthogonal polar factor of its gradient. Convexity in the matrix entries guarantees a nondecreasing objective, though the orthogonality constraint means the algorithm can miss the global optimum.

~~~bash
w=lab/reader_work
d=$w/edits
score=(python -m scripts.estimator_lab.reader_panel "$d/develop")
inputs=(--paths "$d/values/develop" "$w/recorded/develop" "$w/foreground/develop" "$w/no_trials/values/develop" lab/neural/parallel/values/develop)
views=(--views view_edit_rotated_{span,note,patient,orthogonal}+view_local view_edit_full_{span,note}+view_local view_edit_unlabeled_{span,note}+view_unlabeled_phrase learned_sequence+view_local view_latent+view_unlabeled_phrase)
for stage in parallel no_trials fit; do
  python -m scripts.estimator_lab.perturb_reader "$d" "$stage"
done
"${score[@]}" {0..5} "${inputs[@]}" "${views[@]}"
"${score[@]}" {0..5} "${views[@]}" --report "$d/summary"
~~~

An independent set of 672 people from the same historical populations yielded these scores for concentrating changes. Each score is the mean sum of fourth powers. The values in the first column use the specified scaling before fitting an orientation. The second uses the same normalization after the final rotation. Compare within rows since whitening changes the criterion.

| Reader | Source of change | Before | After |
|---|---|---:|---:|
| Rotated features | Span | .029 | .363 |
| | Whole note | .028 | .296 |
| | Different person | .031 | .044 |
| | Span without whitening | .029 | .516 |
| Hidden layer | Span | .018 | .368 |
| | Whole note | .018 | .302 |
| Pretreatment supervision | Span | .018 | .310 |
| | Whole note | .015 | .191 |

### Which changes helped estimate benefit?

The comparison below keeps all 90 treatment studies fixed. For each pair of rows, the observed trials have the same patient splits, treatment and outcome data and underlying effects. As above, the units are percentage points for binary outcomes, residual standard deviations for continuous outcomes and percent of the time horizon for restricted mean survival. The shared reader was trained on other synthetic trials. The step that chooses directions sees only changes in its output on historical patient records.

| Source of changes to the 80 scrambled coordinates | Binary CATE | Continuous CATE | RMST CATE | Variation recovered, binary / continuous / RMST |
|---|---:|---:|---:|---:|
| None | 7.84 | .293 | 9.60 | 9.7 / 10.3 / 13.9% |
| Difference between people | 8.00 | .297 | 9.86 | 8.0 / 11.3 / 13.3% |
| Eight tokens | 7.71 | .279 | 9.21 | 13.0 / 18.5 / 20.8% |
| A note | 7.64 | .263 | 8.60 | 14.1 / 27.0 / 30.2% |
| Eight tokens without whitening | **7.38** | **.257** | **8.59** | **20.1 / 30.0 / 30.1%** |
| For reference, before scrambling | 7.00 | .228 | 7.56 | 27.0 / 44.6 / 46.0% |

In this experiment, we know that an orthogonal rotation can undo the change. Adding a whitening step can distort a solution that is already orthogonal. The best version for CATE reduced squared error in all six populations on each endpoint. For binary outcomes the reductions ranged from 3% to 24%, for continuous from 15% to 31% and for RMST from 7% to 30%. ATE errors fell from 2.41 to 2.26, .093 to .073 and 2.34 to 1.82. Arm errors fell from 13.14 to 11.47, .562 to .506 and 11.35 to 10.13. Grouped errors fell from 2.88 to 2.49, .116 to .096 and 3.05 to 2.62. These are repeated comparisons on the development set.

The next test starts with the 128 hidden units themselves. There are no deliberately scrambled directions to undo. In the table each triplet gives errors for binary, continuous and RMST outcomes in order.

| Historical training | Orientation | CATE | ATE | Arm error | Grouped error |
|---|---|---|---|---|---|
| Includes response data | As learned | 7.94 / .296 / 9.83 | 2.56 / .102 / 2.65 | 13.51 / .571 / 11.53 | 3.35 / .136 / 3.45 |
| | Delete note | 7.72 / .275 / 8.79 | 2.36 / .083 / 2.12 | 11.89 / .524 / 10.55 | 2.73 / .097 / 2.78 |
| Pretreatment records alone | As learned | 8.16 / .304 / 10.33 | 2.78 / .107 / 3.45 | 15.94 / .705 / 14.03 | 4.97 / .186 / 4.53 |
| | Delete note | 8.12 / .303 / 10.17 | 2.59 / .105 / 3.02 | 15.16 / .671 / 13.31 | 3.63 / .138 / 3.78 |

Changes to a record can reveal directions relevant to prognosis. This helped even the reader trained on pretreatment data alone. Its treatment-effect estimates barely improved. If a reader has already discarded useful details, a change of basis cannot bring them back. The experiment relies on being able to run an encoder on altered auxiliary records. Once the directions have been fitted, prediction on a new patient requires just one encoding and a fixed linear transformation.

## A change to a single number

The phrase experiment can affect an entire concept, a date, a unit or the grammar of a sentence. The [numeric branch](pfn_numeric_transfer_2026-12-19.md) of the PFN gives us a more specific experiment. Keep the context vector, date, note and position of every number fixed. Ask which hidden patient features respond to a **small change to one of the amounts**.

For a frozen reader $h$ and a nonzero numeric mention $v_i$, consider the derivative

$$
g_i=(1+|v_i|)\frac{\partial h}{\partial v_i}.
$$

This is the derivative with respect to the signed $\log(1+|v_i|)$, the scale on which the PFN reads a number. A change of one in a large platelet count and a change of one in a small lab result can have very different significance. This scaling compares changes more like a proportion when numbers are large. It does not solve the problem of mixed units or irrelevant numerical references.

We can compute these vectors efficiently. Every patient-level output in the minibatch can depend on many mentions, but only on mentions for that person. The derivative of a **sum** of one output feature across patients with respect to any mention is exactly the derivative for the relevant patient. The [gradient code](../oci/representation_lab/number_direction.py) evaluates this sum for all 128 outputs in blocks of eight, using one forward pass. It never differentiates through a treatment or an outcome. The implementation omits zeroes and values at the magnitude limit from this diagnostic because its sign and clipping operations can have uninformative derivatives there. Ordinary prediction still includes them. The [tests](../tests/test_number_direction.py) compare against finite differences and confirm that other patients' predictions remain fixed.

Use the same 2,688 and 672 auxiliary patients as for phrases. Keep the 32 largest derivative norms per person in the representation being studied. We do not label the measurement each change belongs to. The [comparison](../scripts/estimator_lab/value_derivatives.py) has three parts.

1. Take the 80 feature projection of the [historical trial reader](pfn_numeric_scale_2026-12-19.md), apply the first fixed random rotation, and try to recover a useful set of axes. For each original axis we can also measure the greatest squared cosine with any recovered one. This comparison of axes occurs after fitting. The rotation, its inverse and the original axes are unavailable to the fitter.
2. Repeat from the 128-dimensional state of the same neural encoder without any trial projection. Compare against the identical raw hidden units. All these treatment estimates include the original 64 local word features.
3. Repeat with a [PFN trained to recover pretreatment records](pfn_cross_record_learning_2026-12-19.md#can-the-pfn-learn-to-read-numbers-without-any-treatment-studies). Use local features learned from words alone. This comparison includes no prior treatment outcomes when training or orienting the reader.

Use the same concentration criterion as for the phrase study with and without whitening. In all cases the patient-level input to the treatment estimator is the ordinary history embedding expressed in a new coordinate system. The estimates require no gradients from the treatment studies. High concentration can result even if a model is sensitive to the wrong numbers. The responses of a treatment estimator in new patients address a different question.

~~~bash
w=lab/reader_work
d=$w/differences
cache=/path/to/numeric_cache
for tag in trial paired; do
    python -m scripts.estimator_lab.value_derivatives "$cache" "$d" "$tag"
    location="$d/$tag"
    trial=(python -m scripts.estimator_lab.reader_panel "$location/develop" {0..5})
    if [[ "$tag" == trial ]]; then
        views=(view_diff_{rotate,changes,spin,hidden,features,turn}+view_local)
    else
        views=(view_diff_{history,history_turn}+view_unlabeled_phrase)
    fi
    "${trial[@]}" --paths "$location/values/develop" "$w"/{recorded,foreground}/develop --views "${views[@]}"
    "${trial[@]}" --views "${views[@]}" --report "$location/summary"
done
~~~

Of the 3,153,392 numeric mentions in these historical patients, 3,143,406 were eligible for the gradient calculation. In a GPU check using 24 histories and 21,261 mentions, taking eight outputs at a time gave a root mean squared change in the derivative of about 0.00000012 compared with differentiating one output at a time. The typical size, measured by root mean square, was .130.

For the reader trained on simulated trials, scrambling the 80 coordinates left a mean best squared cosine of .093 with their previous directions. Rotating on the basis of how the reader responds to an amount recovered **.697** of this axis alignment measure. Whitening the gradients first gave .575. The mean sum of fourth powers on independent histories went from .029 to .375 and .029 to .144 respectively. These are averages over axes or changes. They say nothing by themselves about which direction matters for a particular patient's outcome.

### Does orienting each axis help with treatment estimation?

Giving the estimator better axes improved patient effects across all six cancers and all three outcomes in two comparisons. This was true when starting from a rotation of the trial projection and when starting from raw hidden units. **The original trial projection remained better than its recovered version in all 18 comparisons.** Recovering the geometry of an encoder is useful but does not recover all of the information a set of trial responses can supply about which directions matter.

These are the errors across 30 conditions per outcome, including the zero-effect control, on the six development cohorts. Values use percentage points for binary outcomes, noise standard deviations for continuous outcomes and percentages of follow-up for RMST. Arm error combines both arms. Calibration errors are separate for arms 0 and 1. The local word features are the same in every row.

| Outcome | Representation | CATE | ATE | Arms | Calibration 0 | Calibration 1 | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Original trial projection | 6.92 | 2.12 | 10.00 | 2.36 | 2.06 | 29.6% |
| | Scrambled | 7.73 | 2.41 | 12.69 | 2.85 | 2.65 | 12.6% |
| | Scrambled then reoriented | 7.25 | 2.19 | 10.92 | 2.74 | 2.33 | 22.5% |
| | Hidden units | 7.93 | 2.57 | 13.61 | 3.58 | 3.42 | 8.7% |
| | Reoriented hidden units | 7.72 | 2.31 | 12.05 | 2.76 | 2.44 | 12.0% |
| Continuous | Original trial projection | .228 | .059 | .457 | .081 | .068 | 44.1% |
| | Scrambled | .285 | .081 | .548 | .109 | .103 | 13.8% |
| | Scrambled then reoriented | .254 | .073 | .495 | .102 | .080 | 31.3% |
| | Hidden units | .296 | .102 | .580 | .150 | .139 | 10.7% |
| | Reoriented hidden units | .282 | .085 | .527 | .124 | .102 | 16.1% |
| RMST | Original trial projection | 7.61 | 1.64 | 8.98 | 2.35 | 2.27 | 45.1% |
| | Scrambled | 9.58 | 2.10 | 11.11 | 2.88 | 2.80 | 13.4% |
| | Scrambled then reoriented | 8.25 | 1.85 | 9.74 | 2.64 | 2.45 | 35.9% |
| | Hidden units | 9.90 | 3.01 | 11.57 | 3.68 | 3.91 | 11.7% |
| | Reoriented hidden units | 9.09 | 2.19 | 10.77 | 2.87 | 2.95 | 22.8% |

The reoriented rows use a rotation up to a common scale. Whitening the gradients led to higher patient-effect error in these comparisons. For example, on the scrambled projection binary error was 7.505 points with whitening and 7.25 without. The full set of results, including alternative transforms, is in the evidence archive.

### What if the reader has never seen treatment tasks?

Repeat the hidden-unit experiment with the [reader trained on paired text and structured measurements](pfn_cross_record_learning_2026-12-19.md) and the same local vocabulary learned without trial responses. The outcome estimator still has its usual historical training. A reorientation based on numerical gradients improved patient effect error in 17 of 18 comparisons. The largest gains were in prediction of each arm and calibration. These are the same response draws used above.

| Outcome | CATE before → after | ATE | Arms | Calibration 0 | Calibration 1 | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 8.17 → 8.07 | 2.77 → 2.58 | 15.96 → 14.38 | 5.15 → 3.12 | 4.96 → 2.99 | 4.2 → 5.1% |
| Continuous | .305 → .302 | .108 → .102 | .715 → .642 | .188 → .133 | .177 → .120 | 6.2 → 6.5% |
| RMST | 10.32 → 10.10 | 3.44 → 2.84 | 14.07 → 12.85 | 4.50 → 3.11 | 4.56 → 3.24 | 6.1 → 6.7% |

The percentage gain compares centered patient effect error to using a constant treatment effect. Its small change here matters. Orienting features by their numerical sensitivity seems to help describe prognostic information, but it still leaves very little variation in benefit that the system can recover. Several things differ from the reader trained on trial tasks, including its pretraining target and local vocabulary. The comparison between readers cannot identify how much each difference contributed.
