# How much of the sequence should a model keep?

December 20, 2026 · Development comparison on synthetic pre-index histories

The [curve reader](pfn_unseen_trajectories_2026-12-19.md) improved treatment estimates but preserved little information about some [combinations of measurements](pfn_composing_measurements_2026-12-20.md). There are two distinct questions. Could an estimator recover more of each person's history if the reader preserved more of the path? If so, do those extra measurements help infer treatment response when there is only one observed outcome per patient?

## Learn how trajectories vary in an unlabeled cohort

For each measurement type, consider the paths in the context patients alone. Represent each patient with a step function of time. One version puts measurements on a clock that advances uniformly with visits. Another also represents the same observations on the elapsed time between that person's first and last measurements. Each observation covers the interval nearest to it. A lone observation defines a constant path. Integrate over sixteen equal bins on each clock. An observation can contribute to more than one bin and every observation contributes even if the patient has hundreds of visits.

Learn principal components of these vectors separately for each channel. Each observed patient contributes one row, regardless of measurement frequency. The leading directions minimize the mean squared reconstruction error among all linear projections of the same dimension on these context vectors. This criterion uses no treatment labels or clinical rules. It favors patterns common in the cohort. A rare but decisive pattern could be lost.

* The compact representation keeps three learned components plus the root mean squared successive change, transformed by the inverse hyperbolic sine. It matches the four numbers used for each [previous curve](../oci/representation_lab/random_curves.py).
* The expanded representation keeps six components, the same measure of short-term volatility and the log of one plus the number of dates with a measurement.

Use the same measurement types in the same order as the previous curves for each source. All six cohorts had 27 eligible types from notes and 32 from the recorded series. Including the 144 text features gives widths of 252 and 360 for the compact and expanded note representations, and 272 and 400 for the recorded versions. Use the same clipping, day-level tie resolution and numerical tagger. [Preprocessing](../scripts/estimator_lab/sequence_inputs.py) verifies the earlier predictions and features before preparing either representation. For text, patient measurements are inferred from the numbers and surrounding words. The tagger learned correspondence between text and measurement records in a separate historical population. For the recorded version the model has the measurements directly. Both versions also have the same 144 text coordinates. [Tests](../tests/test_irregular_basis.py) compare separate query calls, changed or absent measurements, exact integration and patient alignment.

## Separate reconstruction from treatment prediction

1. [Measure what the features retain](../scripts/estimator_lab/sequence_probe.py). Use all combinations of measurement types and thresholds from the original reconstruction study. Fit the same diagnostic ridge regressions. In a second diagnostic, learn a monotone calibration map for each threshold indicator from leave-one-out fitted scores on the context patients. The latter helps distinguish missing information from loss due to approximating an indicator by a linear function. Use the same linear predictions for the remaining summaries. These are supervised diagnostics with access to pretreatment measurement summaries. No diagnostic predictions, labels, selected channels or fitted weights go into the treatment estimator.
2. Compare treatment estimates on the same 252 conditions across six development populations. Use the two-clock representations at both widths for both sources. Keep the study model and regularization fixed. Compare every study to its earlier prediction using four curve coordinates per channel. Prespecify error in the patient contrast, study mean contrast, both potential outcomes, grouped calibration and spurious variation in common-effect studies. Check each outcome type and cancer as well as the pooled results. Visit-only representations serve as diagnostics of whether elapsed time adds information.
3. Check generalization separately. The six development populations and trajectory equations have been studied repeatedly. An improvement here motivates a separate evaluation on other relationships and populations. No sealed benchmark cases are used.

## Reproduction

Start with the same local development cache and [trajectory inputs](pfn_unseen_trajectories_2026-12-19.md) as the curve comparison. Run the [measurement diagnostics](pfn_composing_measurements_2026-12-20.md) once to provide the reference scores.

~~~bash
out=lab/reader_work/sequence
python -m scripts.estimator_lab.sequence_inputs "$cache" "$out" {0..5}
python -m scripts.estimator_lab.sequence_probe "$out"
~~~

The [treatment comparison](../scripts/estimator_lab/sequence_studies.py) uses the isolated [regression solver](pfn_arm_solver_2026-12-20.md) for all four new readers. It compares each treatment, response, follow-up record and expected outcome with the original comparison using the study fingerprint. The comparison also repeats earlier predictions under the two treatment policies for the level and triple studies at all three endpoints in the first cohort. A discrepancy above 0.0000001 in any stored score stops the comparison. The study digest for this run is `de09bafc38e26e4375f5df85661cda2a1c692c6f6b9e8793788cbfb7f42080eb`.

~~~bash
trial=(python -m scripts.estimator_lab.sequence_studies "$out")
key=$("${trial[@]}")
"${trial[@]}" --frozen "$key" --indices {0..5}
"${trial[@]}" --frozen "$key" --report
~~~

## How much of each trajectory survived?

A larger representation made several quantities much easier to recover. Short-term variability benefited even at the same width. Simple population curves were better at estimating recent level and change than three principal components of the two-clock paths.

The entries below are mean percentages of variance recovered across six cohorts. The first five columns use the same diagnostic linear regression. The last two columns show how well the product of three threshold indicators could be reconstructed, first using linear estimates of the indicators and then using a learned monotone calibration of each. Each product uses a recent level, change and bend in three different measurement types.

| Source and path representation | Recent level | Change | Bend | Variability | Change × variability | Three indicators, linear | Three indicators, calibrated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Notes, original curves | 77.9 | 56.5 | 32.2 | 55.9 | 30.5 | 2.5 | 5.5 |
| Notes, two clocks, 4 features | 68.8 | 49.4 | 24.5 | 68.7 | 34.7 | 1.6 | 3.0 |
| Notes, two clocks, 8 features | 77.0 | 64.8 | 47.5 | 68.2 | 44.3 | 5.3 | 9.8 |
| Notes, visits, 4 features | 71.7 | 53.6 | 42.0 | 68.7 | 37.2 | 3.7 | 6.3 |
| Notes, visits, 8 features | 78.0 | 67.3 | 53.8 | 68.2 | 45.7 | 6.2 | 12.0 |
| Recorded, original curves | 79.0 | 57.0 | 34.7 | 60.7 | 33.2 | 2.8 | 6.1 |
| Recorded, two clocks, 4 features | 69.6 | 49.6 | 27.1 | 75.7 | 37.9 | 1.8 | 3.5 |
| Recorded, two clocks, 8 features | 78.0 | 65.9 | 52.6 | 75.3 | 49.2 | 5.9 | 11.4 |
| Recorded, visits, 4 features | 72.5 | 52.4 | 48.9 | 75.6 | 39.8 | 4.2 | 7.4 |
| Recorded, visits, 8 features | 79.1 | 68.8 | 60.9 | 75.3 | 51.0 | 7.2 | 14.6 |

Several errors compound. With eight features per measurement and both clocks, the calibrated note readout recovered 60.2%, 47.6% and 32.4% of the variation in the three separate indicators. Multiplying these would give 9.3% if the factors and their measurement errors behaved independently. The actual average was 9.8%. The bend in this particular simulation depends heavily on two observations in the middle of the visit sequence. That favors visit position as a clock. In a different study, elapsed time relative to the treatment decision might matter more.

The nonlinear diagnostic approximately doubled recovery of the three-way product for the original curves. Even the best diagnostic in this table left over 85% of the variation unresolved. The treatment learner has the harder task of working with one response per patient, without even knowing the measurements or thresholds involved.

### Units and patient isolation

A [separate test](../tests/test_irregular_units.py) rescaled time and changed measurement units and offsets consistently in a synthetic panel. The learned features agreed within numerical tolerance. Changing units in the prediction sample alone changed predictions of the path coordinates. A site that switches reporting units without identifying the conversion still presents a problem. These checks apply to the sequence model after grouping observations. They do not demonstrate that the text classifier recognizes new unit conventions.

## What the treatment estimates gained

The richer note history lowered patient-level effect error in 15 of the 18 cancer and endpoint pairs. It also lowered the pooled arm prediction error in 12 of 18. **Average treatment effects and calibration were less consistent.** Error fell in only 8 pairs for the average effect and 6 for the calibration of the arms pooled together. On RMST the richer history worsened grouped calibration in all six cancers. The two comparisons on which we would most hesitate to replace the original features are RMST calibration and three-way effect modification.

The table uses 84 study conditions per endpoint, with the same simulated patients for each reader. Binary quantities are percentage points, continuous quantities are in units of outcome noise, and restricted mean survival time (RMST) quantities are percentages of follow-up. The first four columns give root mean square errors. For the next two, compare prediction and truth within groups of similar predictions and average squared differences by the size of each group. All six are better when smaller. The last column gives the percentage reduction in mean squared error of patient effects after centering within each study. Its reference assigns everyone the same effect. Negative values mean the predictions made the individual differences harder to estimate.

| Endpoint and representation | Patient effect | Mean effect | Arm 0 | Arm 1 | Calibration 0 | Calibration 1 | Within-study gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Binary, original | 6.42 | 2.30 | 9.14 | 8.49 | 2.58 | 2.46 | 25.9% |
| Binary, compact | 6.15 | 2.37 | 9.23 | 8.69 | 2.43 | 2.42 | 33.5% |
| Binary, expanded | 6.11 | 2.20 | 9.07 | 8.51 | 2.53 | 2.46 | 33.0% |
| Continuous, original | .339 | .109 | .636 | .660 | .135 | .130 | 38.4% |
| Continuous, compact | .335 | .124 | .660 | .682 | .139 | .131 | 41.9% |
| Continuous, expanded | .314 | .109 | .610 | .630 | .132 | .126 | 47.9% |
| RMST, original | 5.89 | 1.90 | 8.34 | 8.45 | 2.34 | 2.32 | 30.1% |
| RMST, compact | 5.77 | 2.05 | 8.54 | 8.62 | 2.41 | 2.26 | 34.7% |
| RMST, expanded | 5.74 | 1.98 | 8.22 | 8.32 | 2.51 | 2.35 | 34.8% |

* Removing any one cancer left all three overall patient-effect improvements intact. The corresponding improvement on the mean binary effect ranged from 0.01 to 0.15 points. Mean RMST effect error increased by 0.04 to 0.13 points across those same omissions. These six populations share the process used to create their notes, so omissions only check sensitivity to the mix of cancers.
* On three-way effects the expanded representation lost 0.6%, 0.03% and 1.4% against a constant effect after centering, in table order. On pairs it gained 32.7%, 43.9% and 30.7%. Recovering a little information about a product with direct measurement labels did not suffice to learn it from outcomes.
* In the 12 conditions per endpoint with no individual variation in effect, the standard deviation of predicted effects changed from 1.36 to 1.43 points, .026 to .011 noise units and .64 to .62 points of follow-up, respectively. The improved mean binary estimate explains the improvement in its overall error in these conditions.
* Giving the expanded representation the original dated structured measurements changed patient-effect error to 6.12, .305 and 5.78. This comparison suggests the downstream estimator warrants at least as much scrutiny as errors reading the text. It also changes the eligible channels and feature count.
* [The GPU solver check](../scripts/estimator_lab/sequence_studies.py) covered 12 reference conditions including all endpoint types, both treatment policies and two mechanisms. The largest absolute difference across saved score components was below 2.3 × 10⁻¹³.

These comparisons reuse development data. Keep the two-clock representation as a candidate for independent testing with new histories and mechanisms. A reader that preserves more individual variation can also make the population average less precise. A treatment estimator that lets different representations contribute to the two tasks can test that tradeoff directly.
