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

## Results on 32 populations

The distinction between the two kinds of variables mattered. The diagnostic kept every independent direction in all 16 populations of noisy binary traits, and none in the 16 populations of normal traits. Consequently **Fraction** chose the original estimator in the former and principal components in the latter. Its performance says little about partially mixed populations.

The main question concerned three-variable effects among the normal traits. The following entries are percentage reductions in within-study squared error relative to a common treatment effect. Each number summarizes 16 conditions for one endpoint, input family and method.

| Method | Normal binary outcome | Normal continuous | Normal RMST | Two-level binary outcome | Two-level continuous | Two-level RMST |
|---|---:|---:|---:|---:|---:|---:|
| Reference | −.2 | 12.8 | −.1 | 93.6 | 99.7 | 90.3 |
| Principal | 8.4 | 19.3 | 10.4 | 52.4 | 65.8 | 51.9 |
| Partial | 8.4 | 19.3 | 10.4 | 86.6 | 93.1 | 84.8 |
| Union | 7.9 | 22.0 | 8.2 | 90.2 | 99.6 | 88.5 |
| Fraction | 8.4 | 19.3 | 10.4 | 93.6 | 99.7 | 90.3 |
| Direct measurements | 75.4 | 93.3 | 83.5 | 78.5 | 95.0 | 75.4 |

Preserving principal directions gave a measurable advantage for the normal traits but still missed most of the treatment heterogeneity. In binary studies with 16 higher-variance directions, Partial recovered .5% with 5,000 patients and 40.5% with 20,000. With 40 such directions it recovered .1% and 11.0%. The reference recovered essentially none in any of the four groups. **There are only four populations per cell.** The study sizes and latent dimensions used separate patient and parameter draws. Differences across sizes can reflect which directions happened to be active, their population variances, the effect size or treatment allocation.

In the noisy binary setting Partial still performed less well than the reference. It estimates source directions on two thirds of the patients and changes how the estimator processes them. It does not automatically preserve the supervised projection search of the reference. These comparisons measure the entire change of inputs and estimation procedure.

### Overall error including the no-effect and low-variance cases

Each row uses 192 conditions. Units are binary risk points, continuous noise standard deviations and percentage points of the RMST horizon.

| Endpoint | Method | CATE | ATE | Arm 0 / 1 | Calibration 0 / 1 |
|---|---|---:|---:|---:|---:|
| Binary | Reference | 7.27 | 2.10 | 5.79 / 5.83 | 2.07 / 2.09 |
| | Partial | 7.01 | 1.81 | 5.55 / 5.60 | 1.85 / 1.88 |
| | Fraction | 6.93 | 1.84 | 5.48 / 5.53 | 1.88 / 1.91 |
| | Union | 6.93 | 1.78 | 5.51 / 5.54 | 1.92 / 1.93 |
| Continuous | Reference | .335 | .093 | .259 / .261 | .084 / .082 |
| | Partial | .332 | .080 | .252 / .253 | .070 / .069 |
| | Fraction | .327 | .081 | .249 / .250 | .070 / .069 |
| | Union | .319 | .078 | .243 / .244 | .069 / .066 |
| RMST | Reference | 5.69 | 1.72 | 4.57 / 4.61 | 1.69 / 1.68 |
| | Partial | 5.43 | 1.49 | 4.35 / 4.37 | 1.48 / 1.46 |
| | Fraction | 5.35 | 1.49 | 4.31 / 4.33 | 1.49 / 1.49 |
| | Union | 5.39 | 1.44 | 4.35 / 4.38 | 1.56 / 1.57 |

All methods using the reduced embedding recovered essentially none of a single modifying effect in a background direction of ordinary variance. The direct measurements recovered 86–97% in that condition. On exact nulls the largest spurious spread for any embedded method in either family was .46 binary points, under .02 continuous units or .37 horizon points. Failure to retain low-variance measurements and failure to find a product in the retained space are separate problems.
