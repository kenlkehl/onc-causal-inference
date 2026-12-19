# Can a reader expose measurements that matter only in an interaction?

December 19, 2026 · Development experiment

**There is a way to find such measurements in an idealized setting. Moving to clinical notes breaks important assumptions.** In synthetic notes, the variables needed to reconstruct a laboratory interaction were still there after changing coordinates. The new treatment estimator would have had to find a complicated combination of them. The older reader made those same measurements much easier to find.

## Why a pair can help identify its members

Consider a randomized trial with one factual outcome per person. With a fair treatment coin $A$, there are two useful observations per patient, $Y$ and $(2A-1)Y$. Their conditional means are the outcome midpoint and half the treatment difference. These two observations share noise. Keep them in the same study whenever splitting studies.

Suppose a frozen reader returns a vector $X$, a rotation of independent standard normal measurements. In one historical trial, suppose a working response has conditional mean proportional to the product of two of these measurements, $(u^T X)(v^T X)$. The unknown unit directions $u$ and $v$ are orthogonal. In this example no linear projection of $X$ is correlated with the response.

A second moment sees the interaction. Writing $W$ for the centered working response and $b$ for the coefficient, the normal fourth-moment identity gives

$$
Q=E[XX^T W]=b(uv^T+vu^T),\qquad Q^2=b^2(uu^T+vv^T).
$$

The square tells us the plane in which those two measurements lie. Suppose another trial uses $u$ with a third direction $w$. The two planes intersect in the line through $u$. Generalizing, jointly diagonalizing all of the $Q^2$ matrices identifies the axes up to sign and order when their sequences of diagonal entries distinguish them. If two factors always occur together with identical weights, these squared matrices cannot resolve the ambiguity. We also need the true directions to survive the initial dimension reduction.

## What the experiment measures

Start from the [larger reader](pfn_estimator_parallel_2026-12-19.md), with or without the separate encoder for [numerical histories](pfn_estimator_series_2026-12-19.md). Use a separate set of 3,072 randomized historical trials. Keep the first 2,048 trials to estimate directions. Use only the 72,203 auxiliary training patients to fit them, with a separate reference set for centering. The 8,494 auxiliary validation patients already participated in earlier model choices. This is an exploratory check.

* Remove population means and whiten the hidden state. Retain an 80-dimensional subspace using associations with the observed responses. This first step can miss a direction with no linear evidence in the entire historical panel.
* Split historical training patients in half within each population. For each trial, separately fit the linear associations and use their residuals for $Q$. Symmetrize the product of the estimates of $Q$ from the two halves. Under independence of the moment estimates, multiplying this way avoids the noise variance term that squaring a single estimate adds. In practice a shared learned representation and pooled preprocessing make independence approximate.
* Compare the initial rotation with three alternatives. One rewards large, repeatable linear coefficients. One jointly diagonalizes the cross-products of linear associations and the quadratic matrices. The last starts from this joint fit and rewards repeatable sparse coefficients on both linear and quadratic terms. For two estimates $a,b$ of the same coefficient, a soft-thresholded estimate $h(a)$ earns $2b h(a)-h(a)^2$ in one direction. Average over both directions. This mimics improvement in squared error with orthogonal features. A real validation check is needed for dependent measurements.
* Use the other 1,024 trials to check whether fitting a sparse prediction in 4,096 patients helps predict factual responses on the validation patients. Repeat with three separate sets of 4,096. Each set uses the same validation patients. This checks an intermediate prediction problem under random treatment. It does not estimate treatment performance under confounding.

The [implementation](../oci/representation_lab/response_axes.py) keeps each update orthogonal. [Tests](../tests/test_response_axes.py) cover the analytic identities and a five-variable example with ten pair products, no true linear effects and an arbitrary initial rotation. A thresholded objective alone got stuck in that example. Joint diagonalization recovered all five directions with absolute dot product above .96.

## Result on the clinical histories

Project six separate development populations. Add the same 64 study-specific text features to every representation. For the [diagnostic only](pfn_estimator_correlated_2026-12-19.md), give a scoring program the identities and recorded values of the factors that form a treatment modifier. It can either choose one coordinate per factor or fit all coordinates by ridge. Apply those fitted regressions in new patients, reconstruct the interaction and calculate its coefficient of determination. The following numbers are averages over six cancer cohorts.

| Text coordinates | Lab pair, one each | Lab pair, fit all | Three factors, one each | Three factors, fit all |
|---|---:|---:|---:|---:|
| Previously selected, correlated | .674 | .849 | .336 | .601 |
| Initial orthogonal rotation | .045 | .902 | .098 | .600 |
| Stable linear coefficients | .166 | .902 | .065 | .601 |
| Joint diagonalization | .077 | .904 | .112 | .599 |
| Joint fit then thresholding | .015 | .902 | .132 | .600 |

With dates and measured values in addition to text, the best of the four new rotations reached .122 on the lab pair using one coordinate per measurement. The side-by-side readers reached .658. These models have different total widths. The earlier text reader also used a different set of historical trials and a different way of selecting directions.

There is little reason to promote the new rotations. In the additional historical trial check, adding thresholded pair predictions to a linear fit actually raised the error of the working treatment response for text alone. The presumption that product features have unit variance and are nearly orthogonal was too strong. The next test should allow correlated measurements and use actual predictive error on the observations when fitting products. These results concern the input representation. The diagnostic's knowledge of the factors is never available to the treatment algorithm.

## Reproduction

Use the historical arrays from the [joint reader experiment](pfn_estimator_joined_2026-12-19.md) and the [matched reader inputs](pfn_representation_study_2026-12-19.md). All four rotations within a modality use exactly the same subspace.

~~~bash
for mode in text joined; do
    dest=lab/reader_work/axes_$mode
    python -m scripts.estimator_lab.response_axes "$dest" "$mode"
    python -m scripts.estimator_lab.reader_panel lab/reader_work/dev {0..5} \
      --paths lab/reader_work/recorded/develop "$dest/values/develop" --probes \
      --views view_${mode}_{mixture,linear,diagonal,curvature}+view_local
    python -m scripts.estimator_lab.reader_panel lab/reader_work/dev {0..5} \
      --views learned_fusion learned_fusion+view_series \
      view_${mode}_{mixture,linear,diagonal,curvature}+view_local --probes --report "$dest/panel"
done
~~~
