# Should a dense patient vector be whitened before searching for interactions?

December 19, 2026 · Exploratory follow-up with fixed patients and mechanisms

In the [500-variable experiment](pfn_estimator_dense500_2026-12-19.md), the estimator found sign interactions when each factor was a noisy binary value. It struggled with the same form of effect among continuous normally distributed factors. The difference was clear after mixing the factors across many dimensions. It was much smaller when we supplied them directly.

This experiment asks whether a useful direction was obscured during **estimation**. It uses exactly the retained dimensions of the dense input in the earlier experiment. It cannot recover information lost in the initial compression. The model sees no factor definitions, distribution names or instructions about which effect to try.

## When the scales of features carry information

Suppose each patient has independent measurements with variances $\lambda_1,\ldots,\lambda_d$ and the observed row vector is the original measurement vector multiplied by an orthogonal matrix $Q$. The population covariance is $Q^\top \operatorname{diag}(\lambda) Q$. When all variances are distinct, its eigenvectors give the original directions up to signs and ordering. Near ties make estimation unstable. After whitening a Gaussian vector, no preferred orientation remains in its distribution. An independent component search can then rotate away useful information. For other latent distributions the search can help, for instance when normalized values form two tight groups. Neither example implies that principal components have a clinical interpretation in general.

## Comparisons

Keep the treatment estimator and treatment weights fixed. Reuse the original scoring patients and verify all archived input and prediction fingerprints. The [estimator](../oci/representation_lab/geometry.py) handles one dense block with any preceding ordinary table columns untouched.

* **Reference** uses the retained embedding as a dense block with independent component analysis and supervised projection search. It is the original rotated condition.
* **Principal** uses the same retained principal components as individual coordinates.
* **Partial**, the primary new rule, keeps independent directions with evidence of departure from normality, then takes the principal components of the residual. Give these columns to the estimator as ordinary measurements.
* **Union** gives the treatment estimator both the principal components as individual coordinates and a copy of the original dense block. This increases the number of columns.
* **Fraction** averages the reference and principal arm estimates, giving the reference weight equal to the fraction of accepted independent directions.
* **Measured** reuses the original 500 direct measurements for context about the scale of the problem.

For the partial rule, partition the context using a fixed random permutation. Learn the mean, covariance and independent components on two thirds. For each standardized independent component, partition the line into 16 bins of equal standard normal probability. Let $a_j$ and $b_j$ be the numbers of observations in bin $j$ in the fitting and remaining portions. The smoothed histogram's held-out log score relative to a standard normal is

$$
 L=\sum_{j=1}^{16} b_j \log\frac{16(a_j+1/2)}{\sum_k a_k + 8}.
$$

Keep directions with $L>\log(20d)$. This is a predictive heuristic. Fitting the mean and scale and the earlier choice of the retained subspace are among the reasons it is not a formal hypothesis test. On the full context subtract the linear predictions of the embedding from the chosen directions. Take principal components of the residual to fill the original width. Apply the same centered map to all query rows. The [tests](../tests/test_geometry_study.py) verify rank, reconstruction of the inputs, behavior on mixtures and independence from outcomes and other query patients.

## Evaluation

The primary diagnostic is change in gain for three-factor effects in normal populations. Also report error in patient benefit, average benefit and each arm, with grouped calibration and spurious variation under no effect. Assess the cost to non-Gaussian inputs and the low-variance factor. Any improvement on these populations requires a fresh test before drawing broader conclusions.

Run after the dense challenge using its unchanged prediction files. Separate workers may process disjoint blocks.

~~~bash
d=lab/reader_work/geometry
python -m scripts.estimator_lab.shape_study "$d" {0..31}
python -m scripts.estimator_lab.shape_study "$d" --report
~~~
