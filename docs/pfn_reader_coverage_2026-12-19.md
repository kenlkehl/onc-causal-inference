# Can a text reader adapt to incomplete histories without paired records at the new site?

December 19, 2026 · Development experiment

If a facility transfers an incomplete history, one option is to collect pairs of sparse and richer charts at that facility and [calibrate estimated outcomes directly](pfn_incomplete_histories_2026-12-19.md). Here we ask what can be achieved using only previous patients to train a single adjustment. A clinic might have no paired records.

## What the reader learns

Keep the [original neural encoder](../oci/note_learning/inference.py) frozen. Split the 84,945 historical records across 21 populations as for the earlier readers. For this experiment use 72,203 for training, 8,494 for model selection and leave the other 4,248 out. These patients are disjoint from the six development cohorts. The original encoder has already trained on historical data, so the model selection split is internal to that encoder's historical pool.

Generate two versions of each training patient's chart. One keeps all available pre-index notes. For the other, draw one of four rules with equal probability for that patient at each epoch.

* Keep all the notes.
* Keep the most recent 35 to 300 days, drawing the cutoff uniformly.
* Exclude the last 3 to 60 days, drawing the lag uniformly.
* Include each note independently with probability drawn uniformly from .08 to .82 for that patient.

[Pool the retained notes](../oci/representation_lab/each_visit.py) through the fixed neural network. The target is the original 80-dimensional reading from the richer chart. [Two small networks](../oci/representation_lab/coarsening.py) learn a residual correction by squared error. Both see the partial reading and five summaries of how many notes are available and when. One also receives a learned attention-weighted summary of the individual retained notes. Neither receives the applied rule, any omitted dates or counts, the privileged clinical variables or outcomes. Select the epoch for each network by its coordinate error on the fixed model selection sample. Charts with no visible notes stay missing.

An ideal reconstruction of the coordinates is their conditional mean given the reduced history. A linear response model would commute with that averaging operation. A treatment model that searches for products and thresholds generally will not. For example, the mean of two measurements' product depends on their conditional covariance as well as their two conditional means. Reconstruction quality is therefore a diagnostic. The primary question is what happens to treatment predictions.

## Study comparison fixed before treatment scoring

Use the same six development cohorts, 90 generated studies, first 3,072 study labels and 512 query patients per cohort as in the paired calibration study. The local word map is fit on 4,096 source histories with no outcomes. Keep its 64 coordinates unchanged for every comparison under a given visibility rule. It cannot draw on suppressed notes from new patients. Estimate all methods with the same treatment procedure on the unaltered source inputs. Test direct use of the original reader, the adjustment using aggregate summaries, and the adjustment with individual note attention. Check the cost when coverage is already complete, where a universal adjustment may hurt.

Use the same recent 90 days, 14-day lag and 20% random retention as before. Add a fourth partial coverage rule absent from training. Sample notes independently with probability \(1/[1+(L/128)^{1.5}]\), where \(L\) is the token count. This preferentially retains short documents. The applications receive just the selected notes. Balance against the earlier comparison by replaying the original inputs and validating prediction agreement.

Report error for individual and average treatment effects, expected outcomes by arm and their grouped calibration. Show the change when each population is omitted in turn. The synthetic histories and repeated use of the same development populations make this evidence exploratory. The separate reserved comparison is unaffected.

## Historical model selection

On 8,492 internal patients with at least one retained visit, the root mean squared discrepancy over the 80 original coordinates was .814 without correction, .403 using aggregate summaries and .367 with additional attention to individual notes. Both models selected epoch 30 of 30. Two patients had no retained visits and supplied no reconstruction target to the validation loss. We retain empty charts for treatment comparisons.

## Reproduction

Prepare the [unadjusted histories](pfn_incomplete_histories_2026-12-19.md) and generate its treatment forecasts before requesting the final comparison report. The report verifies the replayed predictions, the source files used to generate them and the list of patients.

~~~bash
w=lab/reader_work
python -m scripts.estimator_lab.visit_archive "$w/visits" auxiliary develop
python -m scripts.estimator_lab.history_adapter "$w/visits" "$w/coverage"
inputs=("$w/visits" "$w/coverage" "$w/coverage_read")
python -m scripts.estimator_lab.partial_export "${inputs[@]}"
fit=(python -m scripts.estimator_lab.partial_compare "${inputs[@]}" "$w/coverage_cases")
"${fit[@]}" --indices {0..5}
"${fit[@]}" --report "$w/coverage_cases/summary"
~~~

## Recovery of the complete reading in development

For the 3,072 prediction patients, compare the corrected coordinates with those of the original neural reader given the full history. The new sites and patients never supplied labels to these correction networks. Errors below are root mean squared discrepancies over the 80 shared coordinates for people with at least one retained note. The complete reference is the original reader, including any errors in what it measured.

| Available history | Notes | Empty charts | Original | Aggregate adjustment | Adjustment with note attention |
|---|---:|---:|---:|---:|---:|
| Full | 127,154 | 0 | 0 | .060 | .050 |
| Last 90 days | 59,745 | 0 | 1.235 | .482 | .453 |
| Older than 14 days | 114,036 | 0 | .382 | .308 | .294 |
| Independent 20% sample | 25,355 | 8 | 1.376 | .703 | .645 |
| Prefer short notes | 37,767 | 1 | 1.403 | .852 | .818 |

Most of the recovery came from adjusting the existing summary for the visible dates and counts. Attention to the notes helped further in all four incomplete settings. The rule favoring shorter notes was the hardest to correct despite retaining more visits than uniform thinning. A change of .050 on intact charts measures the cost of applying the same learned rule unconditionally.
