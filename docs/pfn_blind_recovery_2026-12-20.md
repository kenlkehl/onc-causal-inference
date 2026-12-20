# Can a study recover measurements that an encoder has mixed together?

December 20, 2026 · Unsupervised measurement experiment in the research worktree

A patient vector can contain enough information to reproduce the chart and still be difficult to use for treatment decisions. In the [uncommon response experiment](pfn_uncommon_benefit_2026-12-20.md), permuting 78 measurements preserved the treatment signal. Mixing those same measurements with an orthogonal matrix made the affected group hard to find. This comparison gives the estimator access to the mixed coordinates, without the mixing matrix or a list of important factors. It asks which directions it can learn from the pattern of variation among patients *before* seeing any assignments or outcomes.

## What would make this possible?

Consider a binary trait $B$ observed through a projection $v=Xu$ of the patient vector. If every observation is exactly at one of two levels, the least-squares error of a two-level model is zero. It is still small in the presence of a little noise. A linear combination of many unrelated measurements can look quite different. If the projection has a standard normal distribution, splitting at zero and replacing observations by their two conditional means leaves a fraction $1-2/\pi$, about .36, of its variance unexplained. Jointly Gaussian, standardized and independent measurements give the same distribution under every orthogonal change of coordinates. Covariates alone cannot tell which of those axes matter.

For independent, standardized latent features $S_j$, the third moment of a projection onto unit vector $u$ is

$$
E[(u^\top S)^3]=\sum_j u_j^3 E[S_j^3].
$$

Terms involving a singleton vanish by independence and centering. The magnitude cannot exceed $\max_j |E[S_j^3]|$, since $\sum |u_j|^3 \le \sum u_j^2=1$. The bound is attained at an axis. A standardized binary trait with prevalence $p$ has skewness $(1-2p)/\sqrt{p(1-p)}$. This gives a strong signal for uncommon traits. For an evenly divided trait the skewness vanishes. An estimate of a different feature of the distribution can then help, such as whether the values cluster at two levels. The actual experiments include correlated features. None of these observations proves that the algorithm recovers the original axes.

## Three ways to learn a coordinate system

All versions preserve interpatient distances, apart from an optional merge of numerical ties. The reconstruction [code](../oci/representation_lab/level_axes.py) accepts a matrix of context patients only. It learns an offset and a rotation that apply unchanged to new patients.

**Start.** Whiten the observations and use the existing [independent component procedure](../oci/estimator_lab/basis.py). To avoid changing the relative distances between patients, use the orthogonal transformation that brings the original centered matrix closest to these independent component scores in squared error. For scores $U$ and input matrix $X$, the optimizer is the orthogonal polar factor of $X^\top U$. Indeed minimizing $\|XR-U\|_F^2$ for $R^\top R=I$ maximizes $\mathrm{tr}(R^\top X^\top U)$ by expansion. For an SVD $X^\top U=L D V^\top$, the trace is at most $\sum D_{jj}$ and $R=L V^\top$ attains it.

**Rotate.** With this initialization, alternate two exact minimizations. For each column of $XR$, sort the observations and choose the split minimizing residual variance around the two group means. Then update $R$ by replacing $U$ above with the fitted group means. Stop after 20 iterations or an improvement of at most $10^{-9}$ of total input variation. The loss cannot increase, but a local optimum can be poor. A disadvantage of fitting every coordinate is that the algorithm may distort useful axes to make continuous noise look more binary.

**Check.** Use three quarters of the context to propose two sets of directions, using the original tanh nonlinearity and another update based on squared projections to emphasize skewness. Separately refine each direction six times. For whitened centered observations $Z$ and standardized projection $v$, find the best two-level predictor $b$ of $v$. The best split maximizes absolute correlation over binary vectors. Then take the normalized direction $Z^\top b$. This maximizes correlation with $b$ among all projections of $Z$, since $Z^\top Z/n=I$. Thus each direction can improve its own objective without having to fit all the others.

In the remaining quarter, require the training split and levels to explain at least 80% of the variance. Keep the most concentrated directions first, requiring at least 80% of each unit vector's squared length to remain after projection away from earlier choices. Refit these directions on the full context, check for duplicates again, orthogonalize and fill the remaining dimensions from Start. The thresholds are heuristics. No use of the holdout as a test of statistical significance is justified. When two levels fit within $10^{-9}$ of the variance, allow the final treatment estimator to use those levels to restore ties caused by finite precision. Keep all other values continuous.

## What counts as recovery?

First measure how closely the recovered directions agree with the original inputs. Use a one-to-one matching that maximizes total absolute correlation on context patients. Measure the resulting absolute correlations on separate patients. The matching is *only a diagnostic*. Changing the ordering or identities of the reference measurements cannot change a study prediction. A useful prognostic direction might be different from any single original feature.

* Use both sizes of the [78-variable experiment](pfn_uncommon_benefit_2026-12-20.md). Measure recovery separately on the 40 binary and 38 continuous measurements. I inspected two of these twelve populations when developing the algorithm.
* Use the 216 learned signs and confidence scores from the [randomized trial experiment](pfn_interactions_in_notes_2026-12-20.md). Contrast a rotation of hard decisions, the existing rotation of confidence scores, and that rotation with independent Gaussian noise at one quarter the root mean square of the context features. These scores were learned from language and measurements. They provide a check on recovery of a learned feature before considering whether the feature is useful.
* As a harder check, mix the 144 language features and 80 neural numeric features directly in each of six development cancers, after standardization based on the context. These coordinates need not be concentrated at two levels. Recovering them would only mean that a method can learn the earlier reader's orientation.

The main treatment check uses the **rotated confidence scores**, 20,480 patients and three-way effects. Compare Check against the rotated input without any orientation step. Compare both with Start, Rotate and the original confidence scores. Use every paired randomized binary study from the [trial search](pfn_interactions_in_notes_2026-12-20.md), including 4,096-patient fits, null effects and changed mechanisms. The trial outcomes are repeated simulations in the same six synthetic populations. All configurations fit the same pooled prognosis and differ only in the input to the contrast regression. The pooled regression uses percentiles and an isotropic ridge penalty. It gives identical predictions under a common orthogonal rotation of its context and query inputs, up to arithmetic precision.

For the uncommon-response check, use all 12 simulated populations at 16,384 patients. Examine the stronger effects in one-, two- and three-condition groups first, and the zero effect, sign product and smooth effect as controls. Include random and selective treatment and all three outcomes. Compare Check with the ordinary hybrid on the original and mixed variables, and with the hybrid told only that the whole input is a dense representation. Its internal independent component and supervised searches make this a useful alternative. Report both ordinary and guarded estimates for Check. These analyses follow inspection of the earlier experiments and are exploratory. A successful result in the two-level setting need not extend to a dense neural representation.

## Running the comparison

Use the prepared [trial measurements](pfn_interactions_in_notes_2026-12-20.md) and the [reference study](pfn_uncommon_benefit_2026-12-20.md) in `lab/reader_work`. The orientation and outcome plans verify the input records, code and model for the exact comparisons. The [diagnostic](../scripts/estimator_lab/blind_axes.py) saves the mapping before matching it. The [treatment procedure](../scripts/estimator_lab/blind_outcomes.py) reads only the transformations from the new estimates. The [paired report](../scripts/estimator_lab/blind_summary.py) checks that trial draws and measured properties of the targets agree. Resampling intervals for the randomized studies use the same 4,000 paired resamples of study designs as the main product study. They hold the patients and the fitted rotations fixed.

~~~bash
d=lab/reader_work/blind
axes=(python -m scripts.estimator_lab.blind_axes "$d")
fit=(python -m scripts.estimator_lab.blind_outcomes "$d")
key=$("${axes[@]}")
stamp=$("${fit[@]}")
"${axes[@]}" --frozen "$key" --indices {0..35}
"${axes[@]}" --frozen "$key" --report
"${fit[@]}" --frozen "$stamp" --trials start rotate check
"${fit[@]}" --frozen "$stamp" --groups {0..11}
for panel in trials groups; do
    python -m scripts.estimator_lab.blind_summary "$d" --frozen "$stamp" --panel "$panel"
done
~~~

The recorded plan identifiers are `69b0489d3bf2869bf76ca2cd8ac369bcb487c3a71b85f75efaefe3a2727ec1fa` for measurements and `cf4128a46b35f213e2d698345cfa9f750c0df3a22479cd03c66e344076732d57` for outcomes.

## Can the old measurements be recovered?

**The result depended strongly on the kind of measurement.** At 16,384 patients, Check recovered every binary variable from the 12 rotated artificial tables with absolute correlation above .9999999 on new patients. On the learned measurements, much of the original information was still distributed across many coordinates after reorientation.

The table gives the mean absolute correlation with each original variable on separate patients. The last column counts how many matched correlations exceeded .90 for Check. The scores summarize a one-to-one assignment determined without outcomes, with the original axes available to the scorer alone. A high correlation does not imply that the axis is important for treatment.

| Source | Context patients | As mixed | Start | Rotate | Check | Above .90 with Check |
|---|---:|---:|---:|---:|---:|---:|
| Binary table variables | 4,096 | .292 | .766 | .782 | .993 | 475 / 480 |
| Binary table variables | 16,384 | .295 | .915 | .921 | 1.000 | 480 / 480 |
| Continuous table variables | 16,384 | .295 | .362 | .364 | .378 | 0 / 456 |
| Hard measurement signs | 20,480 | .226 | .235 | .247 | .243 | 3 / 216 |
| Confidence scores | 4,096 | .223 | .233 | .249 | .233 | 0 / 216 |
| Confidence scores | 20,480 | .227 | .290 | .358 | .291 | 6 / 216 |
| Confidence scores plus noise | 20,480 | .221 | .228 | .254 | .228 | 0 / 216 |
| Neural word features | 4,096 | .313 | .490 | .462 | .527 | 156 / 864 |
| Neural number features | 4,096 | .372 | .507 | .553 | .536 | 55 / 480 |

The contrast between binary table variables and hard measurement decisions is striking. Both have only two levels per variable before rotation. The experiments also differ in number of variables, prevalence, dependencies and population. Two-level structure by itself is insufficient grounds to expect this procedure to recover the original features. In particular, the fact that the best possible rotation has low error does not mean an algorithm starting at a different set of directions will find it.
