# Can linked records teach a reader which combinations of numbers matter?

December 20, 2026 · Anonymous patient vectors in synthetic development studies

A [rotation experiment](pfn_interactions_in_notes_2026-12-20.md) spread each recovered measurement over many patient features. All of the information remained in the vector. A search that could identify interactions among the measurements then recovered almost none of the differences between patients. This comparison tests a practical way of learning the coordinates *before* a treatment study.

## What is available

Use the same six development cohorts and notes. A [reader](pfn_trajectory_confidence_2026-12-20.md) trained on other patients gives 216 estimates per person, each corresponding to one summary of the course of one measurement. For example, a person's series might give 80% probability of above-median variability. Code this as $2(0.8)-1=0.6$. Apply a common random rotation to the 216 estimates. A separate experiment starts with a 128-dimensional hidden vector from a [neural reader of the full text](pfn_cross_record_learning_2026-12-19.md) trained with or without numerical amounts on historical charts.

Of 24,576 people available before the trial, 20,480 enter the trial, leaving 4,096 people with no trial assignment or response. For those 4,096 allow linkage of the vector to a separate **data source** for the same patient, the structured record. The sources can be highly dependent statistically. Some measurements in the synthetic text are copies. The targets are 216 anonymous signs in the structured record, one for each above- or below-median summary. Assign a neutral zero to an absent summary. Linkage assumes the same set of recorded measurements across sites.

The aligned records and the 3,072 people receiving treatment predictions are disjoint from each other and from trial participants. The histories of all 24,576 people are used to establish the site-specific percentiles as in the earlier experiment. The model never sees any treatment response in this step. The separate structured record used as a training label for the linked group is unavailable at prediction time. The [preparation](../scripts/estimator_lab/recovery_inputs.py) checks that we reproduce both the rotated and original vectors for trial and prediction patients exactly.

## Learning a map

Take $m$ people with paired historical records. Center the $m\times p$ matrix of patient vectors $X$ and the $m\times216$ matrix of measured signs $Y$ on those individuals. Estimate the coefficient matrix

$$
B=(X^\top X+\lambda I)^{-1}X^\top Y.
$$

The [fit](../oci/representation_lab/recover_readings.py) uses one penalty for all outputs, chosen by generalized cross-validation on the linked patients. Include the intercept when calculating degrees of freedom. Clip predicted scores to the interval from −1 to 1. Orthogonal transformations of the input preserve the fitted predictions. Indeed rotating $X$ to $XQ$ sends $B$ to $Q^\top B$ and leaves both the residual sum of squares and degrees of freedom unchanged. The mapping code never gets the rotation matrix.

Compare $m=128$, 512, 2,048 and 4,096, nested in random order. As a control, break patient identity by permuting the 4,096 label rows within each cohort. Also try the mixed representation with no map, and the original scores as a reference. For the two whole-text vectors use 4,096 links or the raw representation centered and divided by one overall standard deviation. All these readers had historical pretraining before this additional linkage step. This is a way to measure the **incremental** value of paired data.

## Scoring

Repeat the [randomized studies](pfn_interactions_in_notes_2026-12-20.md) with the same 96 draws, nine mechanisms per draw and patients. They include zero and constant effects, one through three sign products, shifted thresholds, alternative temporal summaries, smooth transitions and multiple active terms. Treatment assignment is independent and balanced in expectation. In every condition use the same [search over all products of one to three coordinates](../oci/representation_lab/trial_products.py) with the adjusted response score and unknown effect scale. The regression of pooled prognosis uses the raw rotated embedding throughout the rotation comparison and the corresponding hidden vector throughout each whole-text comparison. This keeps the prognosis information fixed when adding labels within each comparison.

The primary comparison is how much three-way sign variation the model recovers after learning from all 4,096 historical pairs, relative to using the mixed vector directly. The source of the signs in the aligned training data is also the source of the variables underlying these matched mechanisms. The estimator has to find their identities, order, sign, amplitude and the overall effect from trial outcomes. This is a favorable test of measurement alignment. Changed thresholds and alternative definitions of a trajectory are separate checks of how far that result carries.

The [scorer](../scripts/estimator_lab/linked_summary.py) verifies all assignments, responses, prediction targets and inputs across comparisons. Risk errors are RMSEs in percentage points. Treatment gain is the reduction in centered squared prediction error relative to assigning the same effect to everyone, as a percentage. A separate measurement gain compares the squared error of reconstructed signs on the prediction group to predicting zero for every measurement. Resampling ranges use 4,000 paired draws of study designs within the four strength groups. The same underlying people appear throughout.

## Reproduction

Prepare the [trajectory scores](pfn_trajectory_confidence_2026-12-20.md), [paired-text representations](pfn_cross_record_learning_2026-12-19.md) and the [original trial inputs](pfn_interactions_in_notes_2026-12-20.md). The study digest was `e02dc002b9e5d472d8a120e6d88aba85819f07316d857665e8eeaa84e6c0e4f1`.

~~~bash
d=lab/reader_work/linked_directions
python -m scripts.estimator_lab.recovery_inputs "$d"
run=(python -m scripts.estimator_lab.linked_directions "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..95} --methods \
    rotated original link128 link512 link2048 link4096 sham \
    amount masked learn_amount learn_masked
python -m scripts.estimator_lab.linked_summary "$d" --frozen "$key"
python -m pytest -q tests/test_recover_readings.py tests/test_trial_products.py
~~~

## What changed on the randomized binary studies?

A hidden measurement can be mixed into the wrong coordinates or it can be missing. The paired data were very useful in the first situation. The same method recovered little three-way benefit information from the whole-text vectors.

All rows use 20,480 context patients. The sign column measures the reduction in squared error for the 216 measurements on new patients, compared with predicting zero. The next three columns give the percentage of patient effect variation recovered in one-, two- and three-factor studies. The remaining columns give individual effect, average effect and combined arm RMSE in percentage points for the three-factor case. “Original” means the time-series reader's estimates from the notes. The true structured values are unavailable to the prediction algorithm.

| Representation and number of linked histories | Sign | Single | Pair | Triple | CATE | ATE | Arms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 74.7% | 76.4% | 54.1% | 39.3% | 6.62 | .61 | 9.14 |
| Rotated, no links | — | 4.1% | −.2% | −.1% | 8.49 | .62 | 9.53 |
| Rotated, 128 | 36.9% | 42.5% | 12.5% | 3.4% | 8.34 | .62 | 9.49 |
| Rotated, 512 | 66.4% | 69.6% | 43.0% | 26.5% | 7.28 | .61 | 9.27 |
| Rotated, 2,048 | 73.8% | 75.2% | 52.2% | 36.7% | 6.76 | .61 | 9.17 |
| Rotated, 4,096 | 74.8% | 76.0% | 53.6% | 38.4% | 6.67 | .62 | 9.15 |
| Rotated, 4,096 shuffled | .0% | .0% | .0% | .0% | 8.48 | .62 | 9.53 |
| Whole text with amounts, 4,096 | 14.3% | 20.2% | 2.4% | .0% | 8.49 | .66 | 13.69 |
| Whole text with amounts masked, 4,096 | 3.4% | 3.1% | −.1% | .0% | 8.49 | .67 | 14.65 |

The change in three-factor CATE RMSE after adding 4,096 links to the rotation was −1.82 points, with a resampling range from −2.08 to −1.57. Grouped arm calibration errors fell from 2.54 and 2.52 to 2.37 and 2.38. The average effect hardly changed. The same linked estimator recovered only 2.6% of treatment variation when the true thresholds moved and 2.7% with alternative trajectory definitions. The [cutoff comparison](pfn_learning_cutoffs_2026-12-20.md) investigates this sensitivity.

For the whole-text vector with amounts, three-factor gain was −.18% without links and .01% with links. The advantage of the linked vector over its masked counterpart in these three-factor studies was .03 percentage points of gain with a resampling range of −.03 to .09. A linear map may fail to recover information that is still present nonlinearly. Neither condition used the full combination of readers in the main clinical study.

A simple calculation helps explain the size of the gap. If each measured sign were an equally reliable independent conditional prediction, a measurement gain of .748 would yield about $.748^3=.419$ for the product when its identity was known. At .143 it would be about $.143^3=.0029$. These are illustrations. Measurement gains vary, signs and their errors are correlated and their identities are unknown. A useful design goal is to keep measurement-specific information in the output of the encoder and verify its recovery on new patients before asking an estimator to discover interactions.
