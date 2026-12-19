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

## Treatment outcomes in the six development cohorts

A reader trained to compensate for missing history improved **arm prediction** for every incomplete scenario. Its effect on **patient treatment benefit** depended on which notes were available. With a random 20% of notes the model recovered only 3.2% of the variation in binary treatment effects. This compares with 20.5% when all notes were visible. The same correction recovered 13.2% for continuous outcomes and 13.3% for restricted survival, both down substantially from 41.9% and 44.3% with complete notes.

The table uses 30 settings per outcome. Each cell gives root mean squared errors for **patient effect / average effect / arm outcome / grouped arm calibration**. Units are percentage points of risk, noise standard deviations or percentage points of the restricted time horizon. The direct predictions reproduce the corresponding predictions in the [paired study](pfn_incomplete_histories_2026-12-19.md).

| Outcome and available notes | Direct | Aggregate adjustment | Adjustment with note attention |
|---|---|---|---|
| Binary, all | 7.30 / 2.07 / 10.58 / 2.43 | 7.30 / 2.06 / 10.70 / 2.41 | 7.30 / 2.07 / 10.71 / 2.48 |
| Binary, recent | 8.21 / 2.51 / 19.26 / 11.31 | 7.74 / 2.26 / 13.51 / 4.27 | 8.02 / 2.71 / 13.89 / 5.20 |
| Binary, delayed | 7.75 / 2.11 / 11.96 / 2.83 | 7.58 / 2.08 / 11.85 / 2.69 | 7.51 / 2.07 / 11.84 / 2.80 |
| Binary, fragments | 8.44 / 2.65 / 21.15 / 11.24 | 8.02 / 2.44 / 17.17 / 6.80 | 8.07 / 2.32 / 16.61 / 6.29 |
| Binary, short preferred | 8.45 / 2.75 / 22.71 / 11.89 | 8.25 / 2.73 / 20.80 / 10.04 | 8.25 / 2.50 / 19.98 / 9.29 |
| Continuous, all | .234 / .069 / .471 / .083 | .235 / .069 / .480 / .090 | .235 / .069 / .481 / .096 |
| Continuous, recent | .298 / .085 / 1.030 / .658 | .263 / .074 / .663 / .223 | .266 / .075 / .691 / .291 |
| Continuous, delayed | .264 / .076 / .550 / .128 | .254 / .072 / .547 / .114 | .251 / .072 / .548 / .127 |
| Continuous, fragments | .313 / .090 / 1.105 / .631 | .288 / .083 / .863 / .370 | .284 / .075 / .839 / .353 |
| Continuous, short preferred | .313 / .095 / 1.197 / .691 | .301 / .087 / 1.045 / .520 | .298 / .080 / .999 / .472 |
| Restricted time, all | 7.72 / 1.88 / 9.27 / 2.50 | 7.75 / 1.87 / 9.41 / 2.56 | 7.73 / 1.88 / 9.42 / 2.61 |
| Restricted time, recent | 10.99 / 4.59 / 18.94 / 12.44 | 9.60 / 3.79 / 12.60 / 5.02 | 9.56 / 3.81 / 12.56 / 5.23 |
| Restricted time, delayed | 8.74 / 2.11 / 10.62 / 2.98 | 8.44 / 1.99 / 10.51 / 2.78 | 8.33 / 1.97 / 10.50 / 2.87 |
| Restricted time, fragments | 11.62 / 4.73 / 19.95 / 11.71 | 10.72 / 5.07 / 15.94 / 7.33 | 10.47 / 4.71 / 15.41 / 7.00 |
| Restricted time, short preferred | 11.72 / 4.86 / 21.42 / 12.31 | 11.25 / 5.42 / 19.00 / 9.57 | 11.17 / 5.39 / 18.29 / 9.05 |

Omitting each cohort in turn preserved the advantage of note attention over direct prediction in patient-effect error for 11 of the 12 incomplete conditions. Binary outcomes with recent notes were the exception. The aggregate adjustment did better there, even though it predicted the complete neural coordinates less accurately. Supplying attention to individual notes also worsened average-effect error for recent binary outcomes and for survival when short notes were favored. Pairing locally simulated copies with intact charts was substantially more reliable for average effects and calibration when the local rule was known.

The priority for an implementation is to record the observation window and source of each history. Applying a universal reader correction to all patients costs some arm accuracy on complete histories. Better reconstruction of the earlier neural representation is insufficient evidence to justify it.
