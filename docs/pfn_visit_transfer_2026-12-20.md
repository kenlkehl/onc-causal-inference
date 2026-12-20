# Do visit histories help at another site?

## What will be compared

The [six-cohort experiment](./pfn_trajectory_confidence_2026-12-20.md) suggested that continuous descriptions of visit history can be more useful for predicting treatment effects than a few smoothed time trends. That experiment reused development patients and the simulated outcomes depended on particular summaries of their histories. We want to know whether the gain carries over to new patients whose measurements, encounters and reasons for receiving treatment differ.

We will reuse the exact inputs and factual studies of the [transfer experiment](./pfn_transporting_curves_2026-12-20.md) and the [time-window stress test](./pfn_temporal_transfer_2026-12-20.md). We have seen development results and some results on these populations already. This is an exploratory comparison. The separate, locked evaluation of the reader will stay closed through both draws. The sealed benchmark plays no part in this comparison.

The primary comparison replaces four smooth curve features per measurement with eight centered percentiles, while holding the background representation and the treatment estimator fixed. Both choices use the same context patients, the same 0.80 cutoff for linking numbers in text to a measurement type, the same duplicate resolution and the same channel inventory. The two background representations are notes alone, and notes with a separately recorded measurement history. In the latter case, use the recorded numbers for both trajectory methods. Include the background alone as a reference and evaluate a 50/50 mean of each expanded prediction with the background on studies with saved reference predictions. Prediction always receives observed treatment and response only in context, plus unlabeled patient inputs in shuffled order.

Each measurement must have four distinct dates for at least 12% of context patients. Use at most 32 measurements. Replace readings with their normal scores from ranks in that context, interpolate onto 16 visits in order, and calculate six cosine coefficients, variability and the root mean square of successive changes. Rank each summary against the patients with adequate history in context. Use zero for no evidence on the scale from −1 to 1. This retains a continuous description of level and fluctuations without assigning specific clinical interpretations to axes. Absolute time intervals and absolute measurement scales are lost in this addition. The background retains its original information.

## What counts as useful

1. Compare CATE root mean square error on external patients for each endpoint and input source, separately for effects driven by baseline characteristics, by measurement trajectories and by both. Use the full change to eight percentiles as the primary contrast. Check the same contrasts on independently drawn time windows, where the mechanism can depend on events at specific distances from the index date.
2. Check the same predictions for ATE error, arm-specific error, calibration in the large by arm and spurious variation when effects are zero. Retain the paired randomized and confounded versions. Internal predictions provide a check for a shift on transfer. The 50/50 mixtures are a secondary sensitivity analysis.
3. Report results by cancer group as well as averages. Individual simulation results share patients, treatment assignments or mechanisms, so the number of study rows would overstate the independent sample size. A gain restricted to one kind of mechanism is evidence for a specialized option. Recommend a default change only if the gains transfer to both time-based families without an important cost elsewhere.

We lock the code and materialized inputs before fitting treatment models. Recreate observed draws and verify targets, patients and recorded comparison outputs before aggregating. Check at least one full contrast per cancer group against earlier four-coordinate forecasts with a tolerance of 10⁻⁷. Report failed support checks and keep both methods on the same denominators.

## Reproduction

Start from the earlier transfer and time-window artifacts. Use the same frozen caches of masked text states. The numerical replay on all six development cohorts reproduced each of the 216 ranks for every patient exactly. There are 27 types of measurement in these note features.

~~~bash
w=lab/reader_work
d="$w/visit_shapes"
python -m scripts.estimator_lab.percentile_inputs "$cache" "$d"
fit=(python -m scripts.estimator_lab.percentile_transfer "$d")
key=$("${fit[@]}")
"${fit[@]}" --frozen "$key" --indices {0..5}
python -m scripts.estimator_lab.percentile_report "$d" --frozen "$key"
~~~

The forecast and scoring commands may run separately. The scorer requires both parent comparisons to be complete.
