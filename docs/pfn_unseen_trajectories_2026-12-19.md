# Can a reader recognize a new treatment modifier in an irregular series?

Exploratory development test · December 19, 2026

A model can recognize one clinical quantity quite well after learning from many tasks that depend on that same quantity. A stronger test changes what matters. Here the simulator uses only sequences of pretreatment measurements. It has no access to the vector of 78 characteristics used in other simulations. The reader can see all notes or all measured channels according to the comparison. It is never told which channels, summaries or combinations drive any particular study.

This is a new experiment on the **same six development populations**. Keep it separate from the [reserved evaluation](pfn_reserved_histories_2026-12-19.md). The fact that the known weight-change task was sensitive to the order of numbers in notes motivated this test. All six populations have synthetic, unusually regular measurement schedules.

## A data-driven representation of change

Numbers and dates alone can be difficult to compare across patients. Someone has a high reading recently, someone else has just started rising, and another person has fluctuated for the past year. A different visit schedule for each patient complicates a direct comparison. Fit the same random-coefficient model separately to each measurement type with enough repeated values. Select up to 32 types with the most people measured on at least four dates. Use a minimum prevalence of 12%. Make these choices using the 4,096 context patients at the study site. Leave all 512 query patients out of the fit.

Index the dates by their percentile within the channel in the study cohort, transformed to the interval $[-1,1]$. Use the three columns $1,t,(3t^2-1)/2$ in the design matrix $B_i$ for patient $i$. If $b_i$ is a patient-specific set of coefficients with Gaussian mean $m$ and covariance $V$, and observations follow $y_i = B_i b_i + e_i$ with independent Gaussian errors of variance $v$, the posterior covariance and mean are

$$
C_i = (V^{-1} + B_i^T B_i / v)^{-1},\qquad
u_i = C_i (V^{-1}m + B_i^T y_i / v).
$$

The [implementation](../oci/representation_lab/random_curves.py) estimates the three population parameters with ten expectation-maximization updates on context patients. Specifically, update the population mean and covariance using the mean and second moment of these posteriors. Estimate the noise variance by averaging expected squared residuals over observations. The normalized amounts, covariance regularization, lower limit on the noise variance and finite iteration count make this an approximate empirical Bayes procedure.

The three posterior means are optimal under squared error when that observation model and its parameters are correct. A fourth feature summarizes the residual variation on a log scale, with four prior observations at the population variance. For a sparse chart the fitted shape shrinks toward the population pattern. If a person has no measurement of a type, all four entries for it are missing. A single measurement leaves the fourth entry missing. Same-day mentions count once, using the most confident type assignment and averaging ties. These assumptions are working approximations. Visit timing can depend on disease, deviations from a quadratic can be informative, and a new site may record a different subset of measurements.

The [text version](../scripts/estimator_lab/path_inputs.py) starts with the fixed TinyOncBERT masked contexts and the [measurement classifier](pfn_cross_record_learning_2026-12-19.md) trained from historical co-occurrence of dates and amounts in notes and other records. It must reproduce its earlier extraction before any new results are scored. The recorded version uses dates and amounts directly from structured series and fits a separate set of curves. Only the latter receives individual structured observations in the study.

## Treatment studies

Draw raw channels from the series by coverage and variation alone, irrespective of how well the reader recognizes them in text. For each patient and channel, average measurements recorded on the same day. Require six distinct dates for the simulation's path summaries. Rank these summaries relative to the context patients. Patients with fewer dates get the midpoint rank. Use four individual summaries and three further conditions.

* **Level** uses the average of the last two readings.
* **Change** uses that recent average minus the average of the first two readings.
* **Bend** uses the mean of the two middle readings minus the time-weighted interpolation of the early and late averages.
* **Fluctuation** uses the mean absolute change from one date to the next.
* **Pair** multiplies the centered change in one channel by fluctuation in another.
* **Triple** multiplies threshold scores of level, change and bend in separate channels.
* **Common** gives everyone the same additive effect and measures false personalization.

Use separate channels and summaries for the baseline, treatment selection and treatment difference. Share some causes between the first two. Vary the size and sign of effects, selection, baseline risk, censoring and marginal treatment rate. Evaluate the same targets twice, once with randomized assignment and once with selection. The [observation model](../scripts/estimator_lab/reader_trials.py) includes the same bounded binary and restricted-time targets, heavy-tailed or normal continuous outcomes and independent or differential censoring as in the reserved protocol. All channel choices, scales and simulation thresholds use the context data alone.

For each of the 252 studies (six populations, seven cases, two assignment rules, three outcomes) report performance of the original text model with each of the following additions or none. Use a constant arm model as a reference. Retain the identical factual-only treatment estimator. Analyze the constant-effect condition separately. Include ATE error, arm errors, calibration and within-study variation recovered alongside CATE error.

1. The prior PFN text reader with amounts, trained with 21,396 historical patients and projected onto 80 coordinates at penalty .15.
2. Per-channel levels and slopes from text, as previously measured.
3. Random-coefficient features from text.
4. The historical neural reader of structured series.
5. Random-coefficient features from structured series.
6. Both structured series representations.

Learning the type of a measurement through co-occurrence assumes historical access to paired modalities. Only this training step uses paired examples for the text features. The neural readers with trial supervision used factual historical outcomes generated from a more limited collection of patient characteristics. Switching to new outcomes defined from raw paths is intentionally challenging for them. The number of coordinates varies between approaches. This comparison cannot separate an effect of dimensionality from the choice of representation.

As a separate diagnostic after treatment estimation, fit a ridge regression from each representation to every channel summary. Use standardized context features and a penalty of .03 times the context count. Evaluate squared errors on new patients relative to the errors from predicting the context averages. The treatment model receives no information from this diagnostic. It measures how much information a linear decoder can recover **when given the identity and labels of each quantity**. Even excellent decoding would leave the problem of discovering the relevant interaction from factual treatment data.

## Reproduction

~~~bash
w=lab/reader_work
out=$w/pathway
python -m scripts.estimator_lab.path_inputs "$cache" "$out/inputs" {0..5}
run=(python -m scripts.estimator_lab.path_panel "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report "$out/summary"
~~~

The [raw-path simulator](../scripts/estimator_lab/path_study.py) averages same-day observations independently of the [reader](../oci/representation_lab/random_curves.py). The [evaluation](../scripts/estimator_lab/path_panel.py) records the hashes of all arrays, the treatment model and the scoring code before drawing outcomes. A pair of [tests for the representation](../tests/test_random_curves.py) and [study design](../tests/test_path_trial.py) covers transformations of units, event order, coincident observations, query isolation, observed-only inputs and common query means across the assignment rules.

As in the reserved protocol, report any study for which an arm lacks adequate support at the survival horizon. The code sets all methods aside for that study. One path of each type is drawn per population with the two assignments using the same outcome model and the same hidden uniform draws. Three populations receive smaller effects and three larger for each mechanism, alternating between mechanisms. The resulting comparison is exploratory. Its 252 conditions do not represent 252 independent patient samples.
