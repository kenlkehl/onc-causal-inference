# Can searching every triplet of features recover an interaction?

December 19, 2026 · Prospective development comparison

In six populations the larger text reader retains appreciable information about a three-way interaction between a cancer finding, note frequency and hemoglobin. A diagnostic regression told which three variables to reconstruct recovers about 60% of the variation in the nonlinear product among new patients. Using the single most informative coordinate for each factor recovers about 34%. The selected estimator learns from 4,096 observed treatments and outcomes without factor labels. It recovers −0.8%, 4.0% and 7.1% of within-study variation in benefit for binary, continuous and RMST outcomes in those scenarios. These are different tasks and scales. The diagnostic is an indication of what information survives the reader. It gives the estimator no labels or help in choosing coordinates.

The study estimator already tests all pairs and includes a fast scan over signs of all triplets when there are many columns. It limits which triplets receive continuous product scores. This experiment measures the incremental value of a dense search using real-valued, residualized scores. The cost of searching matters even if computation is free.

## A falsifiable prediction

Suppose treatment is randomized with probability \(e\). Suppose the variance of the factual outcome around the conditional mean is \(\sigma^2\), and the treatment difference varies with standard deviation \(s\). A known standardized feature correlated at \(\rho\) with the centered difference approximately yields a squared signal-to-noise ratio \(n e(1-e) s^2 \rho^2/\sigma^2\) for a linear contrast score. With 4,096 patients, equal assignment, \(s=.08\), \(\sigma^2=.20\), and \(\rho^2=.34\), that ratio is about 11. A search over the 487,344 triples of 144 coordinates has \(2\log M\) about 26. This latter number gives a scale for the largest squared score among independent standard normal draws. Correlated features, estimated nuisances, variable precision and non-Gaussian tails all complicate this analogy. The expectation is that an all-triples search will help on strong effects more often than on weak ones. It should abstain on constant effects.

## Design

Fit the existing context-only two-arm regression, restricted to main effects and pairs, with its held-fold counterpart on three partitions. Estimate the treatment probabilities using the same restrictions. Write \(r_i=A_i-\hat e_i\), \(w_i=r_i^2\) and \(s_i=r_i(Y_i-\hat\mu_{A_i,i})\) using held-fold values. Remove a remaining constant contrast by replacing \(s_i\) with \(s_i-w_i\sum s/\sum w\). RMST uses the existing censoring adjustment. Censoring estimation can couple the held-fold residuals and these scores have no inferential coverage guarantee.

For each product \(h_i\) subtract its weighted mean under \(w\). For this centered feature compute

\[
T=\sum_i s_i h_i,\quad J=\sum_i w_i h_i^2,\quad V=\sum_i s_i^2 h_i^2 .
\]

Floor \(V\) at .65 times \(J \sum s_i^2/\sum w_i\) and discard terms with extremely little information. Use \(T/J\) as a working estimate and \(V/J^2\) as its approximate variance. For a zero-centered normal prior on that coefficient with variance \(gV/J^2\), a Gaussian working likelihood gives the following evidence relative to a zero coefficient and the following posterior mean.

\[
B=(1+g)^{-1/2}\exp\left(\frac{g T^2}{2(1+g)V}\right),\qquad
b=\frac{g}{1+g}\frac{T}{J}.
\]

Mix the prior standard deviations 1.5, 4 and 10 in standard error units at 4,096 patients, scaled with the square root of sample size. Average evidence across all terms at that order. Sum the predicted corrections weighted by their *individual* evidence. Give 50% prior probability to no correction. A term with little support contributes neutral evidence and zero change. Both clipped continuous products and products of median signs get prior mass. Allow no more than one extra term per alternative in this calculation. This working model accounts for search volume. It does not address unmeasured confounding, violations of the assumed response model or interactions absent from these representations.

The main comparison is the model limited to pairs versus that same model plus the residual triple mixture. Include the existing selected estimator as the practical reference. Report a sensitivity analysis allowing corrections of all three orders. Preserve the predicted treatment mixture mean when adding the contrast to the two arms, subject to the endpoint's range. Judge it on CATE, ATE, prediction and calibration by arm. Check spurious variation on null effects, the strength of the largest apparent signal, and how much variation the correction predicts. Keep the treatment model blind to the equation, the order of the true interaction, the generating variables and query outcomes. Each method gets the same histories, treatments, and factual outcomes.

Use the six development groups and the 15 matched tasks per group for this diagnostic. Decisions made with these outcomes require additional evaluation with an independently specified mechanism and different patients. The selected estimator remains frozen in the primary representation comparisons.


## What happened

There was considerable apparent evidence for interactions even when the effect was exactly zero. Across the 18 null studies the largest absolute standardized score averaged 4.87, with a maximum of 5.40. The resulting correction was usually small. The average evidence alone cannot tell us which combination is real.

| Endpoint | Estimator | Gain on three-way cases | CATE error overall | ATE error overall | Arm error overall |
|---|---|---:|---:|---:|---:|
| Binary | Pairs | −1.1% | 7.61 | 1.98 | 10.55 |
| | Pairs plus triples | −3.7% | 7.60 | 1.99 | 10.55 |
| | Corrections of orders 1–3 | −4.9% | 7.17 | 2.04 | 10.50 |
| | Existing estimator | −0.8% | 7.00 | 2.00 | 10.22 |
| Continuous | Pairs | −1.7% | .272 | .070 | .492 |
| | Pairs plus triples | 20.1% | .257 | .071 | .491 |
| | Corrections of orders 1–3 | 15.4% | .229 | .072 | .488 |
| | Existing estimator | 4.0% | .228 | .063 | .464 |
| RMST | Pairs | 2.8% | 8.95 | 1.84 | 9.80 |
| | Pairs plus triples | 10.6% | 8.65 | 1.85 | 9.78 |
| | Corrections of orders 1–3 | 9.9% | 8.09 | 1.81 | 9.66 |
| | Existing estimator | 7.1% | 7.56 | 1.64 | 9.09 |

Gain uses six studies per endpoint. It measures the fraction of true within-study variation recovered in squared error relative to a common effect. The last three columns use all 30 studies per endpoint. They are root mean squared errors in percentage points for binary, noise standard deviations for continuous, and percentage points of the time horizon for RMST. Arm error gives both treatment means equal weight.

Most of the continuous improvement came from lung and rectal cancer. For the interaction in those two populations, gain reached 26% and 53% with the triple correction. For liver cancer the binary correction picked a misleading pattern and gain fell to −38%. In studies with exactly zero treatment effect, the existing estimator had lower CATE error on all three endpoints. It remains the reference.

A separate treatment method comparison would have to include this correction *as a candidate* and learn when to use it. Subtracting an outcome model with remaining prognostic and propensity errors can leave systematic residuals. Scanning a large library can find those residuals as well as true treatment differences. A correction to a restricted pair model also has a different starting point from the existing estimator.

## Reproduction

With the original large reader scores prepared by the [development study](pfn_representation_study_2026-12-19.md), run the [comparison](../scripts/estimator_lab/contrast_panel.py) on a local GPU.

~~~bash
python -m scripts.estimator_lab.contrast_panel lab/reader_work/residual {0..5}
python -m scripts.estimator_lab.contrast_panel lab/reader_work/residual {0..5} --report
~~~
