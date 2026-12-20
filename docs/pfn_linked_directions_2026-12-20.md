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
