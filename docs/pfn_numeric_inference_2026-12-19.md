# Using the numeric reader on new histories

December 19, 2026 · Offline research interface

This optional reader adds information about amounts found in free text to the [learned history model](pfn_estimator_portable_2026-12-19.md). It requires locally trained weights. All evaluations are synthetic and cannot establish suitability for treatment decisions. Keep data and predictions on the approved system for any study.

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

Export once using the matching trained head and fitted axes. For example, the smaller [.15 projection](pfn_numeric_transfer_2026-12-19.md) uses this command. The original backbone directory must hold the matched local model and tokenizer. The exported files contain weights, the fitted coordinates and integrity information. They exclude historical examples and the training heads.

~~~bash
w=lab/reader_work
bert=artifacts/tinyoncbert_6l_384d
python -m scripts.estimator_lab.numeric_patient export \
    "$w/pfn/best.pt" "$w/width15/pfn/basis.npz" "$bert" "$w/direct/quarter"

python -m scripts.estimator_lab.numeric_patient predict \
    research_models/learned_history_large "$w/direct/quarter" "$bert" \
    context.jsonl query.jsonl predictions.json --endpoint binary
~~~

Use `--endpoint continuous` for ordinary real-valued outcomes or `--endpoint rmst --horizon 730` for restricted mean time up to 730 time units. Add `--device cuda` for local GPU execution. Adjust `--patients` and `--block` to control the number of patients per group and the language encoder batch size. Include `--series-model research_models/learned_series` when every row also contains a `series` field. Specify `--order-repeats 4` for an optional analysis averaging the treatment estimator over four permutations. Its reported spread describes sensitivity to data order. It has no confidence-level interpretation. Predictions are written to a new file only.

## Checks

[Tests](../tests/test_research_numbers.py) compare the new in-memory batches with the training archive, verify the model hashes, exercise missing histories and check the study and query schema. A separate smoke test ran the three endpoint types on both CPU and GPU. On twelve synthetic development histories the new GPU features had a root mean squared difference of 0.00016 relative to the archived features, whose standard deviation was 1.01. The analogous CPU check on two histories gave 0.0018. Reducing the GPU patient batch from six to one changed features by 0.000073 RMS.

Hardware and batch size can change floating-point results. On a tiny artificial study with repeated phrases, the continuous average effect changed from 6.86 to 7.16 across devices in the outcome's own units. Feature agreement alone cannot guarantee agreement of treatment estimates. In a separate 64-patient CPU exercise with numeric series, missing histories and three order repetitions, reversing the input study produced the identical JSON result. Each of these is a software check. Reader selection uses paired studies with new patients.
