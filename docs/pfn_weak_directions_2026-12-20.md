# Detecting treatment variation after dimension reduction

December 20, 2026 · Exploratory statistical experiment

The [embedding experiment](pfn_embedding_geometry_2026-12-19.md) found two different problems when a patient's measurements were mixed in 500 input coordinates. A factor kept in the leading subspace could be distributed across several of its coordinates. A factor in a direction of ordinary rather than elevated variance could be lost entirely. Retaining principal components helped with the first problem in populations of normally distributed traits of different variances. This study asks what can be done about both.

## Keep or mix the leading directions

Take the same reduced vectors estimated from study patients' pretreatment records. Keep independent components with evidence that the marginal density differs from a normal distribution under the earlier held-out histogram rule. Use principal components of the residual to span the remainder. Standardize all these measurements. The conditional treatment model still has to find which features are relevant, how they interact, and the magnitude and direction of the effect.

For independent normal coordinates of variances $\lambda_j$ and $\lambda_k$, the sample cross-covariance has variance approximately $\lambda_j\lambda_k/n$. A first-order expansion of the eigenvector equation gives a mixing angle with approximate variance

$$
\frac{\lambda_j\lambda_k}{n(\lambda_j-\lambda_k)^2}.
$$

This argument requires separated eigenvalues. At a tie, a direction within the tied subspace cannot be identified by covariance. Use sample variances and add $4\lambda_j\lambda_k$ to the denominator as a working cap on angular variance. Call the result $v_{jk}$, set its diagonal to zero and exclude previously chosen independent components from these perturbations.

The predictor considers the following alternatives.

* **Fixed.** Search the standardized values clipped at 2.5 standard deviations and separately their signs. Average with equal prior weights.
* **Soft.** Take half of the sign weight and give it to a smoothed sign. If $z_j$ denotes a standardized measurement, its perturbed value under a first-order Gaussian approximation has variance $u_j=\sum_k z_k^2 v_{kj}\lambda_k/\lambda_j$. Its expected sign is $\operatorname{erf}(z_j/\sqrt{2u_j})$. Products of smoothed signs neglect dependence between perturbations.
* **Integrated.** Give half the weight to the soft mixture and half to a set of ten alternative orientations. For each upper-triangular entry draw an independent normal with variance $v_{jk}$. Use skew-symmetric completion to obtain $A$. The matrix $(I-A/2)^{-1}(I+A/2)$ is orthogonal because the factors commute and are transposes. Take five draws and their inverses. Rotate before standardizing, then use signs.

For each proposal, the [product estimator](pfn_soft_prior_2026-12-19.md) uses cross-fitted treatment and outcome residuals. Every product of one, two or three distinct coordinates is considered with a uniform prior within order. The three orders receive prior masses .25, .40 and .35. The fitted score averages across alternative effect scales and measures evidence against no variation. These are working Gaussian likelihood scores. They cannot confer the true probability of finding a modifying characteristic.

Start from the original dense-input hybrid. As in the earlier experiment, shrink the movement toward the proposed variation when there is little evidence. Also multiply it by the fraction of retained coordinates for which source recovery was uncertain. This leaves the reference unchanged for the first three proposals when all independent directions were supported. It is a heuristic motivated by the earlier results on these same populations. Each adjustment uses the original fit's fixed sample of context patients for centering, with the mean of component predictions taken before clipping. The final arm estimates respect outcome bounds. Their averages can change after clipping and on patients with different characteristics.

## Use weak directions collectively

A search over all the discarded directions is costly even if we consider just one order of interaction. Instead use one additional **linear** predictor on the complete residual vector. Let $P$ contain the retained principal directions. Remove their projections using $I-PP^\top$ and rescale the residual block to have average variance one in its nonzero directions. Write $b_i$ for a row. This step does not need to identify a particular residual axis.

Write $r_i$ for the treatment residual, $u_i$ for the outcome residual and $d_i$ for the treatment contrast from a preliminary two-arm model. All of these are based on held-fold treatment and outcome regressions on the retained coordinates. Set $w_i=r_i^2$ and $s_i=r_i(u_i-r_i d_i)$. Remove a constant contrast by subtracting $w_i\sum_j s_j/\sum_j w_j$ from each score. The working estimate is

$$
m=\sum_i b_i s_i,\qquad \widehat d(b)=\alpha b^\top m/\sum_i w_i.
$$

If the $s_i$ are independent and centered given $b_i$, the cross terms in $\|m\|^2$ have expectation zero. Estimate background noise by $V=\sum_i s_i^2\|b_i\|^2$. For an approximately spherical Gaussian coefficient estimate in $d$ dimensions consider an isotropic prior with coordinate variance $g$ times the noise variance. The log marginal likelihood relative to $g=0$ is

$$
\frac d2\left[\frac{\|m\|^2}{V}\frac{g}{1+g}-\log(1+g)\right].
$$

Use the covariance participation ratio, squared trace divided by the sum of squared eigenvalues, in place of $d$. Average $g/(1+g)$ over this working likelihood for $g=0,.1,.3,1,3$ with masses .8,.05,.05,.05,.05 to obtain $\alpha$. Both the prediction and the shrinkage are invariant to rotations of the remaining coordinates. Neither the centering nor the variance formula accounts perfectly for nuisance estimation, reused training folds or non-spherical designs. Most importantly, this construction does not address uncontrolled confounding through a discarded coordinate.

## Design

Use the [same 32 synthetic populations](pfn_estimator_dense500_2026-12-19.md) and compare the original hybrid with the three leading-direction proposals, the residual update alone and both together. Predict both arms for 512 query patients per study. The treatment estimators have observed patient covariates, treatment and factual response only. The [scoring driver](../scripts/estimator_lab/uncertain_directions.py) regenerates the 500-dimensional vectors, checks that the projections match and verifies the earlier predictions and target variances, including their units.

The primary comparisons are recovery of three-factor effects among normally distributed traits, and recovery of a single background effect across both measurement types. Also check ATE, CATE and prediction and calibration in both arms, non-modified cases, and the cost for simpler effects. The goal is to learn which ideas merit a fresh comparison. These results cannot by themselves validate a new estimator.

~~~bash
d=lab/reader_work/axes
python -m scripts.estimator_lab.uncertain_directions "$d" {0..31}
python -m scripts.estimator_lab.uncertain_directions "$d" --report "$d/summary"
~~~

The [model tests](../tests/test_uncertain_axes.py) include an angular calculation, rotation invariance of the residual correction, a bounded-outcome check and insensitivity to adding other query patients. The [replay tests](../tests/test_uncertain_directions.py) cover recovery of the original inputs, paired scores and the equivalence of compact and uncompressed averages in the prediction archive.

## What the study found

All 576 original study conditions passed the replay checks. **Both problems proved partly addressable.** The cost was some extra variation in settings where everyone had the same treatment effect. These observations come from 32 populations that helped motivate the statistical changes.

### Recovery of individual variation

Each entry measures the percentage reduction in squared error relative to assigning everyone the same benefit, after subtracting each study's mean from the true effects and the predictions. The three numbers in a cell refer to binary, continuous and RMST outcomes.

| Measurement and mechanism | Original | Fixed | Soft | Integrated | Integrated with residual block |
|---|---|---|---|---|---|
| Normal, three variables | −.2 / 12.8 / −.1 | 9.6 / 16.9 / 10.9 | 15.5 / 23.6 / 17.2 | 14.3 / 23.5 / 17.4 | 14.2 / 23.5 / 17.4 |
| Noisy binary, three variables | 93.6 / 99.7 / 90.3 | 93.6 / 99.7 / 90.3 | 93.6 / 99.7 / 90.3 | 93.6 / 99.7 / 90.3 | 93.5 / 99.7 / 90.3 |
| Both types, one leading variable | 65.3 / 75.7 / 62.9 | 69.6 / 72.6 / 68.2 | 72.0 / 75.9 / 71.7 | 75.5 / 79.5 / 75.2 | 75.5 / 79.5 / 75.2 |
| Both types, two leading variables | 58.2 / 69.8 / 57.1 | 62.4 / 67.2 / 61.7 | 66.1 / 70.2 / 66.1 | 67.6 / 71.3 / 66.9 | 67.4 / 71.3 / 66.9 |
| Both types, one background variable | −.3 / .0 / −.1 | −.3 / .0 / −.1 | −.3 / .0 / −.1 | −2.8 / .0 / −.1 | 8.4 / 31.8 / 12.6 |

The residual model alone recovered **10.9%, 31.8% and 12.6%** in the last row. The integrated version sometimes added spurious variation in the leading dimensions. It also raised the typical spread under a common nonzero effect from .003 to .017 units in continuous outcomes. Under exact nulls the combined method had predicted spreads of .54 binary points, .014 continuous units and .30 RMST points. The original values were .34, .003 and .19.

The amount of information about each axis mattered. For binary three-way effects among normal variables, the integrated version recovered 11.7% and approximately 0% at 5,000 context patients with 16 and 40 leading directions. At 20,000, the figures were 54.5% and 16.0%. Only four draws contribute to each cell and the patients and effects differ by size. A study with nested patients is needed to isolate the role of sample size. Given the unmixed coordinates the original treatment estimator reached 75.4% over these conditions. The remaining gap is large.

### Overall estimation

The table summarizes root mean squared errors over 192 conditions per outcome. Binary units are probability points out of 100, continuous errors are in noise standard deviations and RMST units are percentage points of the horizon. The last column uses up to ten groups per arm.

| Outcome | Fit | CATE | ATE | Arm 0 / 1 | Calibration 0 / 1 |
|---|---|---:|---:|---:|---:|
| Binary | Original | 7.27 | 2.10 | 5.79 / 5.83 | 2.07 / 2.09 |
| | Combined | 6.73 | 2.10 | 5.62 / 5.66 | 2.04 / 2.07 |
| Continuous | Original | .335 | .093 | .259 / .261 | .084 / .082 |
| | Combined | .301 | .091 | .249 / .250 | .078 / .076 |
| RMST | Original | 5.69 | 1.72 | 4.57 / 4.61 | 1.69 / 1.68 |
| | Combined | 5.16 | 1.70 | 4.42 / 4.45 | 1.61 / 1.61 |

Leaving the starting arm averages largely alone limited ATE improvements. Feeding alternative coordinates into the entire estimator in the [earlier study](pfn_embedding_geometry_2026-12-19.md) gave better average-effect accuracy and usually better arm calibration. Here a background direction could modify treatment without being a common cause of treatment assignment and prognosis. A practically useful remedy should also address the case in which discarding a direction causes confounding.
