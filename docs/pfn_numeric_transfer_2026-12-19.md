# How well did the PFN read the numbers in a medical history?

December 19, 2026 · Six synthetic development populations

**Keep the number and the language around it together.** The older PFN had two ways of using an amount. Its neural encoder could learn which numbers to attend to. Its clustering step compressed repeated numbers into one value per feature. The second approach frequently put different measurements into the same feature. A new reader learned to recognize many measurements from the text alone by comparing notes and dated records in a separate historical population. It improved prediction of expected outcomes, but it also raised average treatment-effect error.

## What went into the test

The [protocol](pfn_representation_study_2026-12-19.md) uses the same 4,096 study and 512 query patients per cancer population. Remove the standard summary from each note and keep dates relative to the treatment index. This comparison does not supply source note types. The old [PFN preprocessing](../scripts/estimator_lab/pfn_values.py) uses its frozen six-layer TinyOncBERT with 384-dimensional states. It reads chunks of up to 64 tokens, with a maximum of 2,048 chunks per patient. For numeric mentions it keeps the amount plus the vector at a masked position in the surrounding text. We saved the contextual vectors in half precision. These results concern the PFN's **reading components** connected to the frozen hybrid treatment estimator. They do not measure the full multimodal PFN.

There were 27,648 histories with 1,149,238 notes. The cap affected 60 patients. We retained 10,797,901 of 10,827,439 chunks (99.73%) and detected 22,042,406 numerical mentions. The small loss in aggregate can still be extensive for a particular long record.

## Why a feature can have the wrong meaning

For each cohort the PFN builds 128 clusters of masked contexts using only the study patients. It uses up to 8,192 distinct anchors, weighted by log support, and 12 spherical k-means iterations. Each mention goes to the nearest cluster if cosine similarity is at least 0.70. This accepted 99.92% of mentions. Within each patient and cluster the score is cosine similarity plus 0.15 times the relative note position. Highest score wins, with near ties averaged. This does not guarantee the latest reading. The PFN orders clusters by coverage and fits its robust scaling on study patients.

An empty feature, two readings of the same test on different dates and a collision between two tests are different events. The [audit](../scripts/estimator_lab/numeric_overlap.py) checks both missingness and competition. It also tests that the reconstructed choices agree with the original projection given the same fitted centroids. The table uses **only the 3,072 query patients**.

| Question | Count | Fraction |
|---|---:|---:|
| Did a slot receive a number? | 278,860 / 393,216 | 70.9% |
| Did a filled slot have multiple distinct values? | 222,466 / 278,860 | 79.8% |
| Did a filled slot have different values on the same date? | 78,890 / 278,860 | 28.3% |
| Did the winner come from an earlier date than another eligible mention? | 48,617 / 278,860 | 17.4% |
| Did a slot with a verified measurement include two distinct verified measurement types? | 44,925 / 160,918 | 27.9% |

**Verification** requires a separate classifier trained on other people to identify the measurement from its masked context with at least 80% confidence. The same patient, date and amount must then occur in exactly one of the 38 candidate channels in the separate dated record, and the channel must agree with the classifier. The dated record enters this diagnostic only. A repeated test on the same patient cannot satisfy the two-type criterion by itself. A matching date and value can sometimes be a coincidence. Slots without a verified event are unclassified. Of **all** filled slots, 16.1% had at least two verified types. Across the six populations the fraction of slots with a verified event that contained more than one type ranged from 27.5% to 28.7% among query patients and from 27.4% to 28.7% in the context sample.

For example, absolute lymphocyte and neutrophil counts competed in 9,521 slots, chloride and CO₂ in 8,871, and creatinine and glucose in 6,947. These counts can overlap. A measurement can also appear in multiple slots. Across 82,937 query patient–measurement combinations with verified eligible mentions, a mention of that measurement won at least one slot 87.0% of the time. The latest eligible day survived in 68.9%. We credit all winners in a tie.

An independent re-fit of the original GPU clustering changed 2 of 3,538,944 entries versus the stored matrix across all patients. The diagnostic replay using another fit differed in 2 entries versus the archive, with a maximum absolute change of 88. The two fresh fits differed in 4. No missingness changed. We compared with absolute tolerance 0.0001 and relative tolerance 0.00001. The centroid routine uses parallel floating-point sums and the winner is a discrete choice. The empirical differences are rare but can matter for individual values. We kept the original stored matrix for evaluating predictions.

## Learning the identity of a measurement

We trained the [cross-record reader](pfn_cross_record_learning_2026-12-19.md) to classify the masked context using the coincidence of patient, date and amount between two historical inputs. This required neither a curated list of names in the text nor any treatment labels. On the six development populations we counted **unique** patient, day, amount and channel combinations before selecting the most confident reading per day. Each comparison is limited to the channels available to this classifier. These figures measure agreement with another simulated source of the same event.

| Type | Channels | Predicted events | In dated record | Exact matches | Matches / predictions | Matches / dated events |
|---|---:|---:|---:|---:|---:|---:|
| Labs | 20 | 6,120,916 | 7,110,514 | 6,116,231 | 99.92% | 86.02% |
| Vitals | 7 | 2,862,225 | 2,872,359 | 2,862,221 | 99.9999% | 99.65% |
| Patient reports | 11 | 0 | 1,677,247 | 0 | Undefined | 0% |

These histories often repeat laboratory results verbatim. The notes do not offer the same access to patient reports. The [separate transfer check](pfn_cohort_transfer_results_2026-12-19.md) examines what information about reports was actually available.

## Did better measurement help treatment predictions?

The treatment estimator learned from observed treatment and response only. The references are the learned neural text representation with local vocabulary and that representation plus the separate dated series. The other rows add features derived from **the same notes**. The classifier contributes a time-weighted level and a change for each of 38 channels. The sparse columns count toward the displayed widths even if an individual study has no observations for a particular measurement.

Entries are RMSE for **CATE / ATE / arm outcomes**. Lower is better. Binary and RMST units are percentage points of risk and of the follow-up horizon. Continuous uses units of outcome noise. There are five study mechanisms in each of six cohorts per endpoint. All comparisons use the same patients and treatment draws.

| Inputs | Width | Binary | Continuous | RMST |
|---|---:|---:|---:|---:|
| PFN numeric clusters alone | 128 | 8.33 / 2.84 / 17.16 | .310 / .111 / .851 | 10.22 / 3.20 / 15.53 |
| Text reference | 144 | 7.00 / 2.00 / 10.22 | .228 / .063 / .464 | 7.56 / 1.64 / 9.09 |
| Add cluster presence | 272 | 7.38 / 2.06 / 10.41 | .246 / .068 / .470 | 8.00 / 1.85 / 9.26 |
| Add cluster values | 272 | 7.26 / 2.37 / 10.34 | .236 / .075 / .465 | 7.76 / 2.21 / 9.15 |
| Add identified levels and changes | 220 | 7.04 / 2.29 / 9.75 | .225 / .068 / .431 | 7.45 / 1.96 / 8.63 |
| Add separate dated series | 208 | 6.74 / 2.01 / 9.57 | .222 / .063 / .425 | 7.30 / 1.70 / 8.49 |

Adding identified measurements improved arm prediction error in five of six cancers for binary outcomes and six of six for the other two endpoints. ATE error rose in the pooled comparison for every endpoint and in every leave-one-cancer-out version of that comparison. Grouping and feature width both changed. These results cannot isolate the effect of the collisions. They argue for testing the value channel within a model of fixed width.

## The neural path

The [matched comparison](../oci/representation_lab/readers.py) uses the PFN's within-note pooling, eight numerical attention queries and two-layer temporal transformer. One version receives the exact amounts. Another receives zero in the numerical input channel, with mention locations, text vectors and dates intact. A third neural network learns soft groups of numerical mentions and calculates weighted amounts, spread and changes over time. It pools chunk vectors for the remaining information. This changes the architecture.

All three use the same 21,396 historical records from 21 other cohorts. We took every fourth block of 64 records in each cohort. Of these people, 18,160 were used for fitting, 2,155 for choosing the epoch and 1,081 for reference. The 96 historical supervision directions were estimated ahead of time on the full historical training panel. This provides extra supervision beyond the subsample. None of the development patients contributed. In each case a separate historical panel of randomized trials determines an 80-feature projection. The 64 features from vocabulary learned locally in the study remain identical. We used a common sparsity penalty of 0.15 to retain all 80 directions. Larger penalties left some unused in at least one reader.

For a separate diagnostic we fitted regressions in the 4,096 context patients to reconstruct creatinine and performance status. Those are the two factors in the simulated lab interaction. Applying the known interaction formula to those reconstructions in new patients gave mean R² of .34 with zeroed values, .83 with exact values and .86 using the time-weighted neural summaries. The original larger reader gave .85. The diagnostic knows which variables and function to reconstruct. The treatment model never receives that information.

### Effect of providing the amounts

The following comparison keeps all 144 columns, the fixed vocabulary representation and the same number of shared features. Averaging within outcome over 30 studies gives these errors.

| Outcome | Reader | CATE | ATE | Arm 0 | Arm 1 | Calibration 0 / 1 | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | PFN without amounts | 7.81 | 2.35 | 15.94 | 15.73 | 3.08 / 2.75 | 10.1% |
| | PFN with amounts | 7.04 | 2.06 | 11.67 | 11.21 | 2.65 / 2.38 | 26.5% |
| | Weighted summaries | 7.08 | 2.27 | 12.36 | 11.80 | 2.70 / 2.36 | 27.0% |
| Continuous | PFN without amounts | .285 | .091 | .762 | .748 | .131 / .120 | 15.8% |
| | PFN with amounts | .241 | .067 | .533 | .508 | .107 / .098 | 38.0% |
| | Weighted summaries | .249 | .088 | .569 | .544 | .107 / .095 | 37.5% |
| RMST | PFN without amounts | 9.42 | 2.45 | 14.26 | 14.11 | 2.95 / 2.99 | 17.9% |
| | PFN with amounts | 7.81 | 1.76 | 10.05 | 10.32 | 2.75 / 2.69 | 42.5% |
| | Weighted summaries | 7.99 | 1.99 | 10.64 | 10.83 | 2.58 / 2.45 | 40.5% |

**Using the actual amount had practical consequences for this reader.** Individual-effect error and pooled arm error were lower in each of the six populations on each endpoint with the explicit amounts. Mean effect error was lower in five of six binary cases and all six for the other endpoints, comparing results aggregated by population. The masked reader still saw the text embeddings. This comparison identifies the value of the explicit numeric input over whatever information those embeddings retained. It does not imply a particular strength of number handling in other language models.

### Did one reader simply have more examples?

We [retrained the convolutional reader](../scripts/estimator_lab/shared_patients.py) on the same people as the PFN. This held fixed the row order, historical targets, batch size of 48, 24-epoch budget, learning rates and split for selecting a checkpoint. The networks have different sizes, optimizers use weight decay .05 and .04, and the PFN starts from a pretrained contextual encoder. Identical patient exposure during this phase does not imply identical total training resources. We [reduced the outputs](../scripts/estimator_lab/reader_complements.py) from each architecture and three combinations to the same 80 shared directions using the same historical people and sparsity penalty. The vocabulary component is fixed throughout.

Each entry is a diagnostic R² on the query patients, averaged equally across populations. The timing example combines triage call frequency and weight change. The triple combines a cancer-specific measurement, note count and hemoglobin. In every column the evaluator has to be told which factors to reconstruct.

| Reader | Lab and performance status | Timing | One cancer-specific factor | Triple |
|---|---:|---:|---:|---:|
| PFN with zeroed amounts | .344 | .154 | .423 | .387 |
| PFN with amounts | .828 | .681 | .424 | .591 |
| Learned weighted summaries | .858 | .598 | .437 | .388 |
| Convolutional reader | .814 | .532 | .437 | .570 |
| Convolution and PFN with zeroed amounts | .778 | .530 | .433 | .550 |
| Convolution and PFN with amounts | .856 | .698 | .437 | .586 |
| Convolution and weighted summaries | .865 | .605 | .432 | .568 |
| Convolution trained on the larger sample, same projection sample | .851 | .618 | .636 | .590 |

Having explicit measurements helped the PFN recover the timing interaction. Increasing the number of histories used to train the convolutional reader helped considerably on the cancer-specific factor. Neither observation establishes how well a new study can learn the effect of these variables from its outcomes.

The treatment results show why the information checks alone cannot decide which reader to use. Each triple is the RMSE for **CATE / ATE / arm outcomes** on the same 90 studies. The arm column here pools both arms before taking the square root. A joint projection compresses both neural vectors to the same 80 shared coordinates.

| Reader | Binary | Continuous | RMST |
|---|---:|---:|---:|
| Convolutional | 7.28 / 1.99 / 11.27 | .243 / .068 / .522 | 8.04 / 1.78 / 10.08 |
| PFN with amounts | 7.04 / 2.06 / 11.44 | .241 / .067 / .521 | 7.81 / 1.76 / 10.19 |
| Joint projection with zeroed PFN | 7.33 / 2.06 / 11.64 | .244 / .067 / .538 | 7.99 / 1.74 / 10.31 |
| Joint projection with PFN amounts | 7.19 / 2.12 / 11.14 | .235 / .063 / .485 | 7.75 / 1.81 / 9.69 |
| Joint projection with weighted summaries | 7.05 / 2.00 / 10.71 | .237 / .064 / .493 | 7.85 / 1.67 / 9.61 |
| Convolution trained on the larger sample, same projection sample | 6.98 / 2.06 / 10.25 | .231 / .066 / .464 | 7.60 / 1.73 / 9.13 |

At equal exposure to the historical response tasks, the PFN reader had lower patient-effect error than convolution alone on each endpoint. Arm errors were close, and the convolutional reader had better grouped calibration in **both arms on all three outcomes**. Increasing the training set size for convolution improved both CATE and arm prediction more than adding the PFN inside the same width. The cleanest way to investigate the relative benefits at larger scale is to also train the PFN on the full panel.

### Adding the historical reader to the existing one

In an exploratory secondary analysis we kept every text feature of the larger convolutional reader and appended 80 more. The PFN and weighted summaries here were both trained on the 18,160-person sample, with penalty .20 in the historical projection. The full convolutional reader uses the larger sample. These variants increase width to 224. The control that zeros the numbers needs a lower penalty to deliver the full 80 directions. We keep those experiments separate.

| Endpoint | Features | CATE | ATE | Arm error | Calibration 0 / 1 | Gain |
|---|---|---:|---:|---:|---:|---:|
| Binary | Original | 7.00 | 2.00 | 10.22 | 2.30 / 2.15 | 27.0% |
| | With weighted summaries | 6.93 | 1.96 | 10.19 | 2.26 / 2.06 | 28.4% |
| | With PFN | 6.74 | 1.97 | 9.82 | 2.23 / 2.06 | 32.5% |
| Continuous | Original | .228 | .063 | .464 | .082 / .079 | 44.6% |
| | With weighted summaries | .225 | .058 | .459 | .083 / .077 | 45.5% |
| | With PFN | .222 | .060 | .442 | .082 / .077 | 47.4% |
| RMST | Original | 7.56 | 1.64 | 9.09 | 2.35 / 2.37 | 46.0% |
| | With weighted summaries | 7.43 | 1.57 | 9.03 | 2.38 / 2.28 | 47.6% |
| | With PFN | 7.32 | 1.66 | 8.74 | 2.34 / 2.33 | 49.5% |

CATE and arm error fell with the added PFN features on all three endpoints after leaving out any one cancer. The number of cancers with lower CATE error was four, five and six respectively. **The effect depended on what made treatment work.** In cases driven by call frequency and weight change, binary personalization gain increased from 8.9% to 30.8%, continuous from 40.4% to 49.1%, and RMST from 44.1% to 58.6%. In the three-way cases the new gains were −0.7%, 3.9% and 5.8%. On RMST studies with exactly zero effect the standard deviation of the predicted benefit increased from 0.25 to 0.43 percentage points, and CATE error increased from 0.52 to 0.67. A separate new-patient assessment has to cover other mechanisms.

## Reproduction

Start with the indexed histories and existing auxiliary trial panel. Place the original model and tokenizer in a local directory named lab/tinyoriginal. Prepare the development records and the indicated historical subsample. Keep the export code fixed while building a cache. It stores a digest of its own source.

~~~bash
work=lab/reader_work
for split in develop auxiliary; do
    names=$(find "lab/raw_notes/$split" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
    if [ "$split" = auxiliary ]; then parts=4; else parts=1; fi
    python -m scripts.estimator_lab.pfn_values "lab/raw_notes/$split" "$CACHE" "$split" $names --parts "$parts"
done
python -m scripts.estimator_lab.pfn_numkm "$CACHE" "$work/numkm" {0..5}
python -m scripts.estimator_lab.match_fit "$CACHE" "$work/matched"
python -m scripts.estimator_lab.match_read "$CACHE" "$work/matched" {0..5} --audit
python -m scripts.estimator_lab.numeric_overlap "$CACHE" "$work/slot_verified" {0..5}
for kind in pfn masked moments; do
    python -m scripts.estimator_lab.pfn_learn "$CACHE" "$work/$kind" "$kind" --bf16
    python -m scripts.estimator_lab.pfn_read "$CACHE" "$work/$kind" {0..5}
done
python -m scripts.estimator_lab.pfn_width "$work/width15" masked pfn moments --penalty .15
~~~

Use the [scoring driver](../scripts/estimator_lab/reader_panel.py) and the common 64 local features for the matched neural comparisons. Use the [collision tests](../tests/test_numeric_overlap.py) to check the handling of time, ties, distinct verified measurements and empty slots. The full-scale quantity experiment is [described separately](pfn_quantity_learning_2026-12-19.md).

For the comparison at fixed training size, run the following additional steps. Use a new results directory when changing a reader that already has stored scores. The scoring script rejects mismatched inputs.

~~~bash
dest="$work/small_cnn"
python -m scripts.estimator_lab.shared_patients "$dest"
python -m scripts.estimator_lab.reader_complements "$dest"
v=(view_{masked,pfn,moments,subcnn,fullcnn,with_masked,with_pfn,with_moments}+view_local)
driver=(python -m scripts.estimator_lab.reader_panel "$work/comparison" {0..5})
src=("$work/width15"/{pfn,masked,moments}/values/develop "$dest/values/develop" "$work/recorded/develop")
"${driver[@]}" --paths "${src[@]}" --views "${v[@]}" --probes
"${driver[@]}" --views "${v[@]}" --probes --report "$dest/probes"
"${driver[@]}" --paths "${src[@]}" --views "${v[@]}"
"${driver[@]}" --views "${v[@]}" --report "$dest/summary"
~~~

For the exploratory additions use the .20 projection and preserve the convolutional reference.

~~~bash
python -m scripts.estimator_lab.pfn_width "$work/width80" pfn moments --penalty .20
python -m scripts.estimator_lab.reader_panel "$work/append" {0..5} \
  --paths lab/neural/dirPaired/values/develop "$work/width80"/{pfn,moments}/values/develop \
  --views learned_fusion learned_fusion+view_{pfn,moments}
python -m scripts.estimator_lab.reader_panel "$work/append" {0..5} \
  --views learned_fusion learned_fusion+view_{pfn,moments} --report "$work/append/summary"
~~~

## Does the extra text encoder help because it sees exact amounts?

A second comparison appends the trained PFN output to the same 144 features as before. Use the same penalty (.15) for every projection. Hold the width at 224 for the two additions. The version with amounts zeroed still sees the masked context embeddings and the rest of the history. The difference tests the availability of exact amounts during both training and prediction.

| Outcome | Additional reader | CATE | ATE | Arm error | Calibration 0 / 1 | Gain | Gain for change over time |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | No addition | 7.00 | 2.00 | 10.22 | 2.30 / 2.15 | 27.0% | 8.9% |
| | Zeroed | 7.04 | 2.00 | 10.31 | 2.30 / 2.10 | 26.1% | 8.6% |
| | Exact | 6.78 | 2.00 | 9.82 | 2.21 / 2.04 | 32.0% | 30.6% |
| Continuous | No addition | .228 | .063 | .464 | .082 / .079 | 44.6% | 40.4% |
| | Zeroed | .228 | .063 | .465 | .082 / .077 | 44.3% | 41.2% |
| | Exact | .223 | .060 | .443 | .085 / .078 | 46.8% | 48.6% |
| RMST | No addition | 7.56 | 1.64 | 9.09 | 2.35 / 2.36 | 46.0% | 44.1% |
| | Zeroed | 7.59 | 1.69 | 9.12 | 2.32 / 2.31 | 45.6% | 44.7% |
| | Exact | 7.32 | 1.65 | 8.74 | 2.32 / 2.33 | 49.5% | 59.2% |

Using the amounts lowered error in **each arm for every cohort and endpoint**. It lowered CATE error relative to the zeroed version in four, five and six cohorts respectively. The pooled CATE improvement held on omitting any one cohort. Gains in the average effect and calibration were less consistent. With no effect, the RMST prediction spread rose from .28 with zeroed values to .44 with exact values. The binary spread rose from .32 to .36. The continuous spread fell from .007 to .005. There are just six such populations per endpoint. The [separate cohort experiment](pfn_numeric_transfer_cohorts_2026-12-19.md) checks transfer under different mechanisms.

~~~bash
views=(view_large+view_{masked,pfn,moments})
driver=(python -m scripts.estimator_lab.reader_panel "$work/dev" {0..5})
"${driver[@]}" --paths "$work"/width15/{masked,pfn,moments}/values/develop \
  "$work/recorded/develop" --views "${views[@]}"
"${driver[@]}" --views learned_fusion "${views[@]}" --report "$work/width15/added"
~~~

## Backbone provenance

The frozen six-layer encoder matches the repository's local TinyOncBERT checkpoint byte for byte. Its weights have SHA-256 `2c05dbfec432ab9ff4f9be76815e109cb9d885ee59c0391094b62f5ecc539f36`. The saved training configuration names the training split of `ksg-dfci/mmai-synthetic-1226/patients/all_synthetic_notes.parquet`, two million sentences and 250,000 windows, with Qwen3-Embedding-0.6B as the teacher. The [backbone objective](../oci/longitudinal/tinyoncbert.py) includes masked language modeling, alignment to the teacher, preservation of sentence similarities and a negation task.

The checkpoint dates to November 22. The mixed Gemma and Nemotron corpus for these experiments was generated in December. This supports treating the rendered notes as new to the checkpoint. It does not establish that every underlying simulated patient, source template or repeated phrase was absent from the earlier corpus. The split checks on the paired readers are stronger than the provenance check on the frozen language model. Holding that model fixed across the amount and zeroed channels controls for shared pretraining in their paired comparison.

## Do changes over time carry the extra information?

The comparison with zeroed amounts tests whether exact quantities have incremental value. It cannot tell us whether that value comes from the amount itself or how it changes. The following test is motivated by the timing result above. It uses the same development people.

Keep both trained readers, the original 144 text measurements, the PFN's 80 directions and all text and dates fixed. In the numerical input channel only, apply [one of three interventions](../oci/representation_lab/number_order.py) using the previously trained [context classifier](pfn_cross_record_learning_2026-12-19.md). Retain only class predictions of at least 80% confidence for this purpose. An unrecognized mention passes through unchanged. Each inferred channel within each person is handled separately.

1. **Reverse** the order of recorded amounts if there are multiple dates. This preserves each person's multiset of numbers within each inferred type. Mentions are sorted by day with ties in their original order. Dates and words stay in the same places.
2. **Flatten** each such sequence to its mean, weighting by mentions. This preserves the average but eliminates within-person variation among those values.
3. **Rescale** positive sequences, including single values, preserving ratios. Set the mean log amount for each patient to the mean of those log averages among the context patients. Require at least 20 eligible context patients per class. Leave sequences with any nonpositive value alone.

Run the same perturbation on the context and query charts. Refit the treatment estimator and the diagnostic regressions for each condition. Thus a reversible recoding can remain usable. In particular, a regression can learn the sign of a backwards trend. This comparison measures information available to the estimator after refitting, not what happens to one patient's benefit prediction at the time of an edit. Compare the timing interaction and recovery of weight change first. Check laboratory and performance status, the other study mechanisms and spurious benefit under zero effect. Use 30 conditions per outcome with the same projection and treatment fitting choices as the explicit amount comparison.

This experiment can change how compatible the amount and the remaining text are. An amount may be duplicated outside the edited positions. Some numerical mentions carry information through their frequency or the timing of measurements. Clinical labels, hypothetical changes to actual health and interventions on care cannot be inferred from this exercise.

Of 22,042,406 numbers, the classifier recognized 9,456,560 across the six development cohorts. These belonged to 746,478 patient and measurement combinations, including 743,217 with multiple dates. Reversal changed 8,064,420 numbers, flattening changed 9,327,238 and rescaling changed 9,456,560.

| Numerical path appended to the note reader | Weight change | Triage calls | Creatinine | Hemoglobin | Timing interaction |
|---|---:|---:|---:|---:|---:|
| None | .668 | .916 | .810 | .907 | .625 |
| Zeroed during training and reading | .662 | .933 | .822 | .907 | .628 |
| Unchanged | .779 | .929 | .875 | .916 | .732 |
| Reversed | .700 | .929 | .868 | .907 | .659 |
| Flattened | .670 | .931 | .874 | .908 | .633 |
| Rescaled | .807 | .933 | .822 | .917 | .764 |

The entries are mean diagnostic R² values. For the final column the diagnostic fits each of the two factors individually with all coordinates and then applies the known function. The timing result mainly depends on retaining changes within a patient. Removing the variation eliminated nearly all the advantage for weight change but preserved the gain on creatinine. Putting patients on a common relative scale improved recovery of weight change at the expense of creatinine. The estimator still has to determine which of these signals matters from the available study alone.

~~~bash
w=lab/reader_work
out="$w/order"
python -m scripts.estimator_lab.order_read "$cache" "$out/data"
program=(python -m scripts.estimator_lab.reader_panel "$out/dev" {0..5})
views=(view_large+view_{reverse,flat,relative})
"${program[@]}" --paths "$w/recorded/develop" "$out/data" --views "${views[@]}"
"${program[@]}" --views "${views[@]}" --report "$out/summary"
~~~

### What happened to treatment prediction?

The benefit of keeping the numerical sequence was concentrated in the mechanism involving weight change and triage calls. The table gives CATE error, first for that interaction alone and then pooled over the five mechanisms. Each row includes the original 144 text coordinates. Units are percentage points for binary risk, noise standard deviations for the continuous endpoint and percentage points of the follow-up horizon for restricted time.

| Numerical path | Timing, binary | Timing, continuous | Timing, restricted time | All, binary | All, continuous | All, restricted time |
|---|---:|---:|---:|---:|---:|---:|
| None | 8.64 | .265 | 8.85 | 7.00 | .228 | 7.56 |
| Zeroed | 8.65 | .263 | 8.81 | 7.04 | .228 | 7.59 |
| Unchanged | 7.58 | .247 | 7.65 | 6.78 | .223 | 7.32 |
| Reversed | 8.55 | .262 | 8.86 | 6.93 | .227 | 7.62 |
| Flattened | 8.54 | .263 | 8.84 | 6.96 | .227 | 7.60 |
| Relative scale | 7.39 | .243 | 7.49 | 6.75 | .224 | 7.30 |

In the timing setting, the untouched sequence beat the reversed sequence in four, five and six of the six cancer populations respectively. The corresponding counts against the flattened sequence were the same. Absolute levels alone were insufficient for this task. Reversing the measurements also makes the numbers disagree with surrounding language about changes, and this test involves one particular change over time.

The same advantage did **not** extend to every setting. For the lab mechanism, binary CATE errors were 7.86 with no extra features, 7.98 with unchanged numbers and 8.05 with rescaling. Under zero effect the restricted-time CATE error rose from .52 to .70 with either unchanged or rescaled numbers. Across all five mechanisms, rescaling versus unchanged numbers barely moved average-effect errors (1.98 vs 2.00, .062 vs .060, 1.62 vs 1.65). Corresponding arm errors fell from 9.82 to 9.67, .443 to .437 and 8.74 to 8.65. The minor differences between those two versions give little reason to discard absolute levels or introduce the additional dependence on a trained measurement classifier.
