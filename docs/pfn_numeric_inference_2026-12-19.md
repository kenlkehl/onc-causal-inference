# Using the numeric reader on new histories

December 19, 2026 · Offline research interface

This optional reader adds information about amounts found in free text to the [learned history model](pfn_estimator_portable_2026-12-19.md). The [trained numeric head and projection](../research_models/learned_numbers/README.md) are available in the research branch. The matched six-layer TinyOncBERT language weights must be supplied locally. All evaluations are synthetic and cannot establish suitability for treatment decisions. Keep data and predictions on the approved system for any study.

## Inputs and outputs

Use the [same study format](../scripts/estimator_lab/predict.py) as the other estimators. Each line is one person with a unique string ID. Study patients have a binary treatment and the observed response. For restricted mean survival time (RMST), supply follow-up time in `y`, an event indicator in `event` and a study horizon in the same units. The prediction file excludes treatment, outcome and event status. The two sets of IDs must be disjoint. Here is an example study row for a binary endpoint.

~~~json
{"id":"study-009","treatment":1,"y":0,"notes":[{"day_from_index":-8,"text":"Weight increased from 68 to 70 kg."}]}
~~~

A new patient row might look like this.

~~~json
{"id":"new-031","notes":[{"day_from_index":-21,"text":"No change in weight. Appetite improving."}]}
~~~

The reader expects a `notes` field for every row. A history may contain no numeric values. Missing or empty text produces missing text coordinates. At least one study patient needs a note. The code accepts day zero. In a real analysis the caller must ensure that any same-day material was available before the treatment decision. Exclude retrospective information about treatment, outcomes and post-index visits. Other optional inputs are a consistent table of numeric entries in `x`, aligned vector sequences in `streams` and named measurements in `series`.

The output contains a mean outcome under arm zero (`mu0`) and arm one (`mu1`), their difference (`cate`) and its average over the requested patients (`ate`). A positive effect means that arm one has a higher mean. The preferred direction depends on the endpoint. The models predict expected responses. A patient's two realized outcomes cannot both be observed. Observational studies require additional causal assumptions including control for confounding, treatment overlap and, for RMST, adequate and conditionally independent follow-up.

## What the reader computes

The [numeric branch](../oci/representation_lab/number_inference.py) uses the same token representation as the historical study, then decodes the note for the frozen six-layer TinyOncBERT. It pools contextualized chunks and combines eight attention summaries of the numeric mentions with the text of each note. The amount and its surrounding context are separate inputs. The exact magnitude of a number may be useful even when the terminology is unfamiliar. The encoder sees dates, gaps and whether a note was the first. Its two-layer temporal transformer produces a 128-dimensional summary, projected to 80 features. All parameters of this path are fixed before a study. The only adaptation in the text reader is the word map in the parallel history branch, which uses context notes only.

The extra 80 coordinates give 224 text features when all 64 local features are present. The numeric branch does not require structured measurements. Its learned features are not standardized lab values. Negations, reference ranges, old results and units can all be ambiguous. The maximum of 2,048 language chunks per person applies to this branch. Inspect the counts of mentions, missing records and truncated charts in `numeric_context` and `numeric_query`.

## Running locally

Run directly with the [full historical fit](pfn_numeric_scale_2026-12-19.md). The original backbone directory must hold the matched local model and tokenizer.

~~~bash
bert=artifacts/tinyoncbert_6l_384d
python -m scripts.estimator_lab.numeric_patient predict \
    research_models/learned_history_large research_models/learned_numbers "$bert" \
    context.jsonl query.jsonl predictions.json --endpoint binary
~~~

To run outside this repository, `python -m scripts.estimator_lab.portable_numbers study-numbers.zip` assembles a [portable prediction package](pfn_numeric_archive_2026-12-20.md).

If you fitted the readers yourself, export once using the matching trained head and fitted axes. The [smaller .15 projection](pfn_numeric_transfer_2026-12-19.md) and the full model fitted with `--stride 1` have different paths. The exported files contain weights, the fitted coordinates and integrity information. They exclude historical examples and the training heads.

~~~bash
w=lab/reader_work
bert=artifacts/tinyoncbert_6l_384d
python -m scripts.estimator_lab.numeric_patient export \
    "$w/pfn/best.pt" "$w/width15/pfn/basis.npz" "$bert" "$w/direct/quarter"
python -m scripts.estimator_lab.numeric_patient export \
    "$w/whole/pfn/best.pt" "$w/whole/pfn/projection/axes.npz" "$bert" "$w/direct/whole"

python -m scripts.estimator_lab.numeric_patient predict \
    research_models/learned_history_large "$w/direct/quarter" "$bert" \
    context.jsonl query.jsonl predictions.json --endpoint binary
~~~

Use `--endpoint continuous` for ordinary real-valued outcomes or `--endpoint rmst --horizon 730` for restricted mean time up to 730 time units. Add `--device cuda` for local GPU execution. Adjust `--patients` and `--block` to control the number of patients per group and the language encoder batch size. Include `--series-model research_models/learned_series` when every row also contains a `series` field. Specify `--order-repeats 4` for an optional analysis averaging the treatment estimator over four permutations. Its reported spread describes sensitivity to data order. It has no confidence-level interpretation. Predictions are written to a new file only.

## Choosing a device

To use GPU neural encoders with the study-specific language fit on CPU, pass `--device cuda --cpu-local`. The setting fixes the device used to learn and apply the study vocabulary projection. It preserves the number of candidate features and can be combined with any `--local-fit` setting. CPU memory use and runtime can increase. The output records `local_device` when the option is present. On CPU this setting leaves the computation unchanged.

The treatment regressions still use the CPU. The shared neural readers, including the quantity model, continue to run on the requested device. They can themselves produce slightly different values across hardware or precision settings. Use identical code, model artifacts, processor settings and input ordering for a repeatable analysis. A fixed device alone cannot ensure individual predictions are robust.

See the [paired device study](pfn_local_stability_2026-12-20.md) for the measured size of this effect and the implications for studies with few examples.

## Adding dates and repeated measurements

Two optional settings retain up to four features each for 32 kinds of measurement. Choose one before comparing treatments.

* `--time-features curves` estimates level, trend, curvature and scatter with the same [population curves](pfn_unseen_trajectories_2026-12-19.md) used in the exploratory transport study.
* `--time-features modes` learns the first three [patterns of change over time](pfn_sequence_recovery_2026-12-20.md) using both visit order and elapsed time. It adds the typical size of a change between successive readings.

For notes alone, the [measurement classifier](pfn_cross_record_learning_2026-12-19.md) assigns numbers to anonymous channels using the surrounding words. At inference both the classifier and PFN use the same language model pass. The classifier accepts a channel at a probability of .80 or higher. It can misinterpret units, a historical value or a number in a reference range. With `--series-model`, the additional time features instead use the supplied numeric observations directly. The two existing learned readers still use text and the supplied series.

~~~bash
bert=artifacts/tinyoncbert_6l_384d
run=(python -m scripts.estimator_lab.numeric_patient predict
     research_models/learned_history_large research_models/learned_numbers "$bert")
"${run[@]}" study.jsonl new.jsonl with_time.json --endpoint continuous \
    --time-features curves --tagger research_models/learned_mentions
"${run[@]}" study_with_series.jsonl new_with_series.jsonl observed_time.json \
    --endpoint rmst --horizon 730 --time-features modes \
    --series-model research_models/learned_series
~~~

Selection and fitting use only the study histories. A channel has to vary and have measurements on four or more dates for at least 12% of study patients. Same-day mentions are combined, giving priority to the most confident classification. For a recorded series, use consistent names and units across the study and prediction samples. The extra features can retain channels that the original fixed series reader does not recognize. That reader still needs at least one recognized study observation.

The `time_features` object shows how many channels and patients contributed. Count `readings` before collapsing repeats. `with_data` counts people with at least one reading on a selected channel. If no channel qualifies, the estimator adds zero columns and reports `insufficient_repeats`. These options change the research model. Their clinical validity is unknown.

## Checks

[Tests](../tests/test_research_numbers.py) compare the new in-memory batches with the training archive, verify the model hashes, exercise missing histories and check the study and query schema. A separate smoke test ran the three endpoint types on both CPU and GPU. On twelve synthetic development histories the new GPU features had a root mean squared difference of 0.00016 relative to the archived features, whose standard deviation was 1.01. The analogous CPU check on two histories gave 0.0018. Reducing the GPU patient batch from six to one changed features by 0.000073 RMS.

Hardware and batch size can change floating-point results. On a tiny artificial study with repeated phrases, the continuous average effect changed from 6.86 to 7.16 across devices in the outcome's own units. Feature agreement alone cannot guarantee agreement of treatment estimates. In a separate 64-patient CPU exercise with numeric series, missing histories and three order repetitions, reversing the input study produced the identical JSON result. Each of these is a software check. Reader selection uses paired studies with new patients.

## A replay using the original words

The [replay](../scripts/estimator_lab/numeric_replay.py) starts from 183,966 decoded pre-index notes and 2,272,041 dated observations from one synthetic breast cancer cohort. It runs all three readers for 4,096 context patients and 512 prediction patients. The vocabulary branch learns only on context records. The same individual treatment assignments and factual responses are then used twice, once with the original archived features and once with the new features. There are 15 development conditions and two input choices, notes alone and notes with a separate series. No forecasts from the replay are used to train a reader.

The smaller numeric fit processed 3,462,662 numeric mentions. Six of 4,608 patients exceeded the per-patient limit on chunks. Of 1,707,824 chunks, 1,705,964 were retained. The series reader recognized 2,227,230 of the individual observations. The language reader processed visits even when a separate recorded measurement was unavailable. On an RTX A6000 using batches of 16 patients and 384 language chunks, the combined reader stage took 55.8 minutes while other local work was running. Peak GPU memory allocated by PyTorch was 3.60 GiB, with 6.88 GiB reserved. This excludes time and memory for the separate treatment fits and any additional memory used outside the PyTorch allocator.

The root mean squared changes in the 80 shared convolutional coordinates, 64 local word coordinates, 80 PFN number coordinates and 64 series coordinates were .02165, 0, .000131 and .0000034 respectively. Their original standard deviations ranged from .95 to .99. Correlated sources of floating-point variation can interact when the next step selects features.

The [precision comparison](../scripts/estimator_lab/reader_precision.py) tests the full numeric fit. It verifies the identity of the shared model and recreates the earlier projection from the saved historical features. It also starts from the original token arrays and runs the same neural convolution with and without BF16. To separate sources of variation in treatment prediction, it replaces just the first 80 coordinates in each direction, keeping the other coordinates fixed. These fits provide a diagnostic on the software path. This small set of conditions was previously used for development.

~~~bash
w=lab/reader_work
bert=artifacts/tinyoncbert_6l_384d
python -m scripts.estimator_lab.numeric_replay "$w/direct/quarter" \
    "$w/width15/pfn/values/develop" "$bert" "$w/replay/quarter"
python -m scripts.estimator_lab.numeric_replay "$w/direct/whole" \
    "$w/whole/pfn/values/develop" "$bert" "$w/replay/whole" \
    --precision lab/neural/parallel/values/develop
~~~

### Full-reader results

On the identical histories the full fit used 3.60 GiB of allocated GPU memory, with 6.88 GiB reserved, for its reader stage. This took 82.4 minutes on the shared RTX A6000. The timings include other work on the system. They do not measure the relative speeds of the two models.

The following entries measure the root mean squared **change in predictions** when moving from saved measurements to inference from the original records. Arm changes pool the two potential means. The next two columns compare changing the 80 convolutional coordinates alone or all remaining coordinates alone. Both comparisons start at the saved features. These are separate perturbations, so their effects need not add up. Units are binary percentage points, continuous noise units and percent of the RMST horizon.

| Outcome | Input | Arm change | CATE change | ATE change | CATE change from convolution | CATE change from other features |
|---|---|---:|---:|---:|---:|---:|
| Binary | Notes | .110 | .0290 | .0208 | .0268 | .0077 |
| | With series | .089 | .0295 | .0184 | .0293 | .0093 |
| Continuous | Notes | .0067 | .00266 | .00233 | .00267 | .00010 |
| | With series | .0209 | .00372 | .00099 | .00380 | .00008 |
| RMST | Notes | .134 | .1161 | .0416 | .1170 | .0095 |
| | With series | .091 | .0797 | .0202 | .0795 | .0097 |

**The largest source of change was the ordinary text convolution.** The archived features were identical to projecting the original BF16 hidden states again. Starting with the tokens and using BF16 gave an RMS difference of .00221 from the archive, compared with .02165 for FP32. The FP32 result reproduced the live reader to .0000013 RMS. In the other branches, the live reader changed the learned numeric features by .000267 RMS and the series features by .0000033. Word features matched exactly.

The small differences in forecast accuracy can run in either direction. For example, on text alone binary CATE error moved from 5.376 to 5.373 points, while the RMST arm error moved from 7.917 to 7.931 percent of the horizon. Individual predictions need not be interchangeable across precision settings. These are implementation checks on one synthetic cohort. The comparison does not measure external validity.
