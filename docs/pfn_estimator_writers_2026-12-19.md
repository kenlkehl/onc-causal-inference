# How much do treatment predictions depend on who writes the notes?

The same patient population may have records written in different styles. A text model can recognize the style in which it was trained, and struggle to interpret a new one. Or the model may measure the patient well, but the treatment regression may still struggle when the records of the people used to estimate effects and the new patients look different. We can cross these two sources of variation with a third, the writer behind the new patient histories.

## Design

The synthetic Stream C training corpus used Gemma and Nemotron. The [routing code](../scripts/estimator_lab/coverage.py) uses the patient identifier and the run seed to reconstruct which writer was assigned to that person's history. Both writers received instructions from the same system. The assignment was made before the QC process, so retained histories can still differ systematically. The shared byte-pair vocabulary was already fitted on unlabelled auxiliary histories from both writers. This experiment holds out writers **from the supervised encoder training and projection**. It does not withhold all text from one writer from the tokenizer.

### Reader learning

* Match numbers per auxiliary cohort using the smaller writer group, rounded down to an even number. Train three [neural models](../scripts/estimator_lab/writer_fit.py) from the same random initialization. Each sees 42,134 people. One uses Gemma histories, one uses Nemotron histories, and one uses equal numbers of both writers in each cohort. The mixed condition reuses some of the same patients.
* Of the 42,134, set aside 2,105 people for scaling, train on 35,816 and select the epoch on 4,213. Use [parallel trial supervision](pfn_estimator_parallel_2026-12-19.md) from 3,072 fair randomized studies. Compute the standardized responses, paired directions and epoch selection separately for each population. The network receives the subwords and dates of the notes after removal of the repeated summary. Neither the patient ID nor the writer is a model feature.
* Use 1,536 different trials for the [projection](../scripts/estimator_lab/writer_read.py) into sparse coordinates, again using only that reader's historical people. A new patient receives a feature vector from one frozen reader. This comparison omits the local vocabulary adjustment to isolate the learned shared representation.

### Treatment assessment

Use the [same development studies](../scripts/estimator_lab/clean_panel.py) in six other cancer cohorts. Each has a null, a disease-specific modifier, a laboratory interaction, a timing interaction and a three-way interaction for each of three endpoints. The study generator works before the split by writer. All patients of either writer in a given study share its mechanism. We retain 2,000 context and 224 query patients per writer in each cancer, in the original randomized row order.

For each historical reader, the [assessment](../scripts/estimator_lab/writer_eval.py) crosses the writer of the treatment context with the writer of the new patient notes. Give the fixed treatment estimator one context group at a time. Estimate both potential outcome means for the two groups of query patients and score each group separately. Thus one can switch the context writer while keeping the query patients identical. There are two writing conditions. One uses the notes as above. The other deletes prescribed sentences using a separate intervention on the data generation inputs. That intervention can remove the only evidence of a relevant measurement. It is never part of reader training or prediction.

We compare three supervised readers. A fourth condition supplies a shuffled table of recorded variables with no names or roles, showing the results with more direct measurements. A fifth uses the two marginal arm estimates. In each cell the same patients, treatments, responses and censoring apply across the five methods. The three reader fits also differ in the people used to learn them, with a single initialization seed. The comparison describes these two related synthetic sources. It cannot isolate an arbitrary change of hospital, writing conventions or patient population.

## Reproduction

With the [raw tokens](pfn_estimator_sequence_2026-12-19.md), synthetic histories and independent trial arrays prepared, run the following in a fresh working directory.

~~~bash
python -m scripts.estimator_lab.writer_fit "$CORPUS" counts lab/writers
for source in gemma nemotron mixed; do
    python -m scripts.estimator_lab.writer_fit "$CORPUS" "$source" "lab/writers/$source"
    python -m scripts.estimator_lab.writer_read "$CORPUS" "$source" --bf16
done
for group in develop indirect; do
    python -m scripts.estimator_lab.writer_eval "$CORPUS" lab/writers/comparison {0..5} --group "$group"
done
python -m scripts.estimator_lab.writer_eval "$CORPUS" lab/writers/comparison {0..5} --report lab/writers/results
~~~

Use `individual.csv` for each historical reader, context writer and query writer. In `overall.csv` the label `context` means historical training on the same writer as the study context. The label `other` means historical training on the other writer. A `different` shift means the query writer differs from the context writer.

## What changed when the reader or writing source changed?

We repeated all three fits with a different training seed and again with a different matched draw of historical patients. All nine neural fits selected epoch 21, the last epoch offered. The first two repeats share patients. All three use the same downstream test studies. The results therefore describe instability in the learned representation. They are not three independent tests of generalization.

Across the three fits and three neural readers, changing the writer between treatment-study and query patients resulted in relatively small differences on the ordinary development histories. Binary errors are percentage points. Continuous errors use the noise standard deviation. RMST errors are percentage points of the time horizon.

| Endpoint | CATE, same → changed | ATE, same → changed | Pooled arm RMSE, same → changed | Grouped calibration, same → changed |
|---|---:|---:|---:|---:|
| Binary | 7.99 → 8.00 | 2.47 → 2.48 | 14.02 → 14.06 | 3.80 → 3.88 |
| Continuous | .284 → .284 | .087 → .085 | .657 → .663 | .155 → .163 |
| RMST | 9.22 → 9.29 | 2.37 → 2.44 | 12.44 → 12.45 | 3.60 → 3.60 |

The next comparison holds the reader's training size fixed, comparing one writer matched to the context versus a mixture. It averages over both possible context writers and both query writers. Each entry gives arm RMSE for the matched single writer followed by the mixed reader.

| Historical sample | Training seed | Binary | Continuous | RMST |
|---|---:|---:|---:|---:|
| 571903 | 3413703 | 13.55 → 16.20 | .623 → .779 | 11.92 → 14.41 |
| 571903 | 21195061 | 13.36 → 15.65 | .631 → .740 | 11.90 → 13.90 |
| 1942257 | 3413703 | 13.57 → 13.11 | .635 → .618 | 12.03 → 11.66 |

The direction of the difference **reversed on a new draw** of historical patients. In that run the two binary CATE errors were 8.00 versus 7.94, continuous .281 versus .277, and RMST 9.03 versus 9.14. There is no consistent case for restricting the training corpus to one generator on this evidence.

### Where the difference arose

A [diagnostic](../scripts/estimator_lab/writer_retention.py) fits a separate regression to predict known measurements, scoring it on other patients. For 180-day weight change the historical training targets themselves contained a recoverable signal in all three mixed-reader experiments (R² .866, .866 and .860). In the six downstream populations the hidden vectors before projection yielded .167, .242 and .607. After projection those numbers were .176, .260 and .597. The corresponding single-writer projections ranged from .574 to .706. Recomputing in FP32 had little effect on the measurement scores. Recoverability of this specific signal in the learned hidden vector, separate from the average over all 70 common fields, tracked the difference in arm performance. That association does not prove which part of training caused the loss.

For the repeats use the indicated `--seed` and `--partition` in the fit command and pass the same partition to the export. Set `--base` consistently in the export and assessment commands. Run the measurement checks with `python -m scripts.estimator_lab.writer_retention "$CORPUS" measurements base_1 base_2 base_3` using the three output directories. The two generators share source material and instructions. A small writer difference here provides weak assurance about transfer to human-written charts.
