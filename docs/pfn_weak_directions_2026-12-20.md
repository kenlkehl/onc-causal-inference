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
