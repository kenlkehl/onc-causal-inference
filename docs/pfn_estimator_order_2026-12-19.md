# Does the estimate change if the records are in another order?

**The issue.** The same observed patients and same treatment labels should lead to the same clinical conclusion. Several estimators split patients into folds for internal validation. A different file order changes fold membership for an unchanged pseudorandom sequence. The choice of an interaction can also depend on the ordering of close competitors. Those differences can propagate through the weights learned by the combination network.

**What we do about it.** Use stable, arbitrary study identifiers and request `--order-repeats 4` in the [prediction interface](../scripts/estimator_lab/README.md). The software establishes a deterministic order by hashing the context identifiers, learns the reader using that order, orders columns using their values in the context, and averages the predictions from four independently shuffled fits. These use the same histories, feature representation, observations and query patients. The predictor gets no identifier as a feature. Changing the identifiers can change the answer. Ties in the context columns can still matter if the columns differ for future patients.

The per-patient output includes the variability of both expected outcomes and of their difference. The observed minimum and maximum differences help identify patients for whom a sign would depend on a numerical choice. These ranges have **no coverage probability**. They cannot describe possible bias, uncertainty from studying different patients or the uncertainty due to a missing clinical factor.

## How large are the changes?

The [development comparison](../scripts/estimator_lab/order_study.py) uses 54 studies per endpoint with four orders each. There are 18 groups of simulation settings. Context size ranges from 1,280 to 4,096 patients, with 48 or 80 columns. There are directly measured, distributed and noisy versions of the features. The study designs include null effects, common treatment coefficients and interactions involving up to three patient characteristics. No query examples are used to select a model or its order. This evaluates the effect of reordering the numerical inputs to the study estimator. It holds any upstream feature extraction fixed.

For fixed patient outcome means and fitted predictions, averaging cannot increase the mean squared error compared with selecting one of the fits uniformly at random. For $m$ orders, fixed target $t$, individual predictions $y_j$ and average prediction $\bar y$,

$$
 \frac{1}{m}\sum_j(y_j-t)^2=(\bar y-t)^2+\frac{1}{m}\sum_j(y_j-\bar y)^2.
$$

This identity applies separately to either arm mean, the difference, and its study average. It says nothing about the size of the shared bias. We compare a randomly chosen order against their average using this exact expression. Report the mean of each study's 95th percentile for the patient ranges, as well as the largest observed range. We also count sign switches across orders. For a second count we require the two extremes to extend beyond ±1 percentage point for a binary endpoint, ±1% of the horizon for survival, and ±0.05 noise standard deviations for a continuous endpoint. These are fixed reporting scales for the audit, with no implied clinical importance.


The following estimates use the full fit of 18,494 supported training studies and the binary overlap adjustment. The two error columns compare a single random order with the average of all four. The range and sign changes describe the four separate fits. Percentage points are the unit for binary responses and percentage of the horizon for survival. Continuous errors use the noise SD.

| Outcome | Individual error, one order | Individual error, four-order mean | Average effect error, one to four | Mean 95th percentile of range | Largest range | Sign switch | Larger switch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Binary | 8.832 | 8.811 | 4.471 to 4.448 | 1.38 | 12.68 | 3.06% | 0.46% |
| Continuous | 0.303 | 0.302 | 0.182 to 0.182 | 0.058 | 0.732 | 5.31% | 0.14% |
| Survival | 7.776 | 7.725 | 3.899 to 3.855 | 2.31 | 13.90 | 9.98% | 1.26% |

Most switches were close to zero. Some individual changes were large even though the gain in overall prediction accuracy from averaging was small. The four-order mean modestly improved arm RMSE for every endpoint. It did not improve the grouped arm calibration statistic. For example this rose from 4.24 to 4.30 points for binary outcomes. Each version reorders patients into its own calibration groups.

## Which part moves?

[Separate the contributions](../scripts/estimator_lab/order_sources.py) of the changing fits from the changing weights. For one context order $i$, write the proposed estimate for a patient as $y_i=d_i^\top w_i+r_i$. Here $d_i$ contains all candidate predictions after expressing them in the coordinates of the requested estimate. For instance, the untreated mean uses the midpoint minus half the contrast. The vector $w_i$ contains the learned weights. The remainder $r_i$ accounts for forcing the arm means back into their allowed range. For two orders,

$$
 y_i-y_j = (d_i-d_j)^\top\frac{w_i+w_j}{2}
       +\frac{(d_i+d_j)^\top}{2}(w_i-w_j)+(r_i-r_j).
$$

Multiply each term on the right by $y_i-y_j$, sum over $i<j$, and divide by $m^2$. The three contributions add to the variance across the $m$ orders (with denominator $m$). Average these contributions over patients, then over studies. The calculation needs no reference outcome or causal truth. Repeat it after aggregating over patients to study the average treatment effect.

This is an exact accounting under the stated coordinates. The contributions can be negative when the changes compensate one another. These percentages describe where variation enters. Removing an estimator or freezing its weight would change the fit and could worsen prediction.


| Outcome | Patient effect variance from the fits | From the weights | Study average variance from the fits | From the weights |
|---|---:|---:|---:|---:|
| Binary | 63.1% | 36.9% | 35.7% | 64.3% |
| Continuous | 87.5% | 12.5% | 67.3% | 32.7% |
| Survival | 87.7% | 12.3% | 83.4% | 16.6% |

In these simulations clipping contributed less than 0.1% in absolute terms. Changes in the component using learned projections accounted for 44%, 54% and 28% of total variance of the individualized effect in the three rows. Replacing a weighting rule alone is unlikely to resolve this sensitivity. Prediction for one patient should be checked under changes in order, particularly when the predicted benefit is near zero.


## Does it matter how the treatments and outcomes are coded?

An [independent rerun](../scripts/estimator_lab/invariance.py) compared one version of each study with four changes made separately. Swap the treatment labels, reverse the response coding or change its units, shuffle predictor columns within their blocks, or shuffle context rows. In every case put predictions back on their original scales and in the original treatment order, then compute the root mean square change in individual treatment effect.

| Outcome | Swap arms | Change response coding | Reorder columns | Reorder context patients |
|---|---:|---:|---:|---:|
| Binary | 0.0109 | 0.0033 | 0.442 | 0.799 |
| Continuous | 0.0002 | 0.0012 | 0.055 | 0.062 |
| Survival | 0.0025 | <0.0001 | 0.833 | 2.413 |

The outcome transformations were complementing the binary event, replacing a continuous outcome $y$ with $12.3-3.1y$, and converting times and horizon from days to years. Coding had much less influence than the order of the study rows or features. This experiment compares one reshuffle with one reference fit. An extreme comparison can therefore matter more than it does in the average over four orders above.

## Reproduction

Use the exported weights and the public synthetic simulation code for this branch. No clinical data are required. Keep the output under a new directory.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MODEL=research_models/study_effects
python -m scripts.estimator_lab.order_study 0
python -m scripts.estimator_lab.order_study 0 --model "$MODEL/regression.npz" --out lab/order_final
python -m scripts.estimator_lab.order_sources "$MODEL/regression.npz" lab/sources_final
python -m scripts.estimator_lab.invariance 0 --model "$MODEL/regression.npz" --out lab/invariance_final
~~~
