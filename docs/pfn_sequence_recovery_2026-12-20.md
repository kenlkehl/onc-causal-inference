# How much of the sequence should a model keep?

December 20, 2026 · Development comparison on synthetic pre-index histories

The [curve reader](pfn_unseen_trajectories_2026-12-19.md) improved treatment estimates but preserved little information about some [combinations of measurements](pfn_composing_measurements_2026-12-20.md). There are two distinct questions. Could an estimator recover more of each person's history if the reader preserved more of the path? If so, do those extra measurements help infer treatment response when there is only one observed outcome per patient?

## Learn how trajectories vary in an unlabeled cohort

For each measurement type, consider the paths in the context patients alone. Represent each patient with a step function of time. One version puts measurements on a clock that advances uniformly with visits. Another also represents the same observations on the elapsed time between that person's first and last measurements. Each observation covers the interval nearest to it. A lone observation defines a constant path. Integrate over sixteen equal bins on each clock. An observation can contribute to more than one bin and every observation contributes even if the patient has hundreds of visits.

Learn principal components of these vectors separately for each channel. Each observed patient contributes one row, regardless of measurement frequency. The leading directions minimize the mean squared reconstruction error among all linear projections of the same dimension on these context vectors. This criterion uses no treatment labels or clinical rules. It favors patterns common in the cohort. A rare but decisive pattern could be lost.

* The compact representation keeps three learned components plus the root mean squared successive change, transformed by the inverse hyperbolic sine. It matches the four numbers used for each [previous curve](../oci/representation_lab/random_curves.py).
* The expanded representation keeps six components, the same measure of short-term volatility and the log of one plus the number of dates with a measurement.

Use the same 32 measurement types as the previous curves for each source, in the same order. Use the same clipping, day-level tie resolution and numerical tagger. [Preprocessing](../scripts/estimator_lab/sequence_inputs.py) verifies the earlier predictions and features before preparing either representation. For text, patient measurements are inferred from the numbers and surrounding words. The tagger learned correspondence between text and measurement records in a separate historical population. For the recorded version the model has the measurements directly. Both versions also have the same 144 text coordinates. [Tests](../tests/test_irregular_basis.py) compare separate query calls, changed or absent measurements, exact integration and patient alignment.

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
