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
