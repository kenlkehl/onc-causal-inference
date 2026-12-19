# Can a model discover what matters when the writer never uses a prescribed phrase?

The context patients in a new study can teach a model to recognize measurements that are missing from its training vocabulary. This experiment asks two different questions.

* How much information about a clinical fact is available in the learned features?
* Does the treatment estimator find and use that information with only one observed outcome per context patient?

The [study model](pfn_estimator_training_2026-12-18.md) requires no chart annotations for either fitting to the new study or predicting for new patients. We use separate labeled diagnostics after feature extraction for the first question. The second question is the test of actual treatment estimation.

## A demanding version of the chart task

Use six development cancer cohorts from the synthetic Stream C training partition, each with 4,096 context patients and 512 other patients. Remove the fixed findings summary from every document. Call this condition **usual wording**. The template still requires some other sentences to include specific wording. For **indirect clues**, delete sentences matching either the positive or the negative wording of any of the cohort's eight disease findings. This removed 426,932 sentences from 1,149,238 notes. All notes retained some text.

The [deletion procedure](../scripts/estimator_lab/residual_notes.py) consults the original writer instructions. The model never sees the strings to delete, the number of deletions, their positions, the names of any measurements or the answers. Removing full sentences also removes neighboring information. The remaining text may still give away the requested wording through paraphrase, repeated phrases elsewhere, or the way a sentence fits into the document. This challenges one source of artificial predictability in a particular synthetic corpus.

## A reader that learns what the usual features miss

The [main encoder](pfn_estimator_note_reader_2026-12-18.md) learns a shared representation of dated histories, then identifies local word contrasts and types of visits. Shared features may miss a distinctive finding in a new population. Learning a second set of features from the same text can spend most of its capacity learning the same things twice.

The optional [local vocabulary extension](../oci/estimator_lab/lexical_axes.py) therefore uses only the part of each word pattern left unexplained by the existing representation. Fit the following transformation on context notes alone.

1. Find up to 2,048 words, word pairs and note openings unusually common in this study. Rank using the prevalence in the study compared with that observed in independent background records, variation between patients, and the frequency with which the term occurs at least twice. The vocabulary is hashed. Rare terms and collisions can be lost.
2. Record which terms appear for each patient. Standardize the columns. Use a ridge regression of these columns on the existing features. Apply the same regression to new patients and retain the residuals. Downweight terms with a low initial rank score.
3. Learn up to 64 orthogonal directions of variation by singular value decomposition and whiten their scores. Rotate them together to concentrate their associations on subsets of words. In this step, an unnamed pattern can reflect multiple correlated clues. Its interpretation and causal role remain unknown.
4. Append those measurements to the existing reader. Learn treatment and response functions in the usual way. A patient asking for a prediction does not change any dictionary, projection, rotation or other patient's features.

More precisely, if the weighted residual matrix for $n$ context patients has truncated decomposition $U S V^\top$, the transformation is $V S^{-1} R\sqrt{n}$, with $R$ an orthogonal rotation chosen to concentrate the values in $V S R$. The context scores then have identity second moment, up to numerical precision. This is decorrelation. It cannot guarantee independent measurements or recovery of the true directions. The regression can also discard useful nonlinear relations with the shared features.

## What was learned

Two cohorts informed the choice of the additional transformation. Compare word presence with frequency, direct selection with greedy selection of distinct columns, and several principal component and rotation variants. At 64 dimensions, rotated loadings from presence indicators gave a mean diagnostic $R^2$ of 0.269 in those two cohorts. A 128-dimensional frequency representation gave 0.278. We favored the smaller representation because the treatment estimator must discover interactions among the supplied columns. We fixed it before inspecting the new representation's results on the other four development cohorts. All six cohorts had previously been used to develop the primary reader.

For each disease finding, fit a separate linear diagnostic on context patients and test its prediction on 512 other patients. Values below are mean $R^2$ across eight findings using **indirect clues**. The last column gives a different diagnostic that uses the known finding labels in selecting words. It is a reference for what may be available in the text. It never enters the estimator and supplies no upper bound.

| Cohort | Primary features | With 64 more | Direct supervised word search |
|---|---:|---:|---:|
| Breast, design | 0.117 | 0.292 | 0.490 |
| Liver, design | 0.059 | 0.246 | 0.364 |
| Lung | 0.204 | 0.435 | 0.556 |
| Ovary | 0.218 | 0.448 | 0.579 |
| Rectum | 0.052 | 0.219 | 0.450 |
| Testis | 0.058 | 0.260 | 0.590 |

For the latter four cohorts the extension improved 31 of 32 measurements. Average $R^2$ went from 0.133 to 0.341. With usual wording it went from 0.945 to 0.982. The reduction in predictability after deletion remains large. Across all six cohorts the average for the available shared measurements with indirect clues changed little, from 0.632 to 0.629. This is a check on the specificity of the stress test.

The primary and expanded diagnostic use the same standardized ridge probe with penalty $0.002 n$ on the unnormalized Gram matrix, evaluated relative to the context mean. The supervised word search picks the number of terms and whether to use counts by a split within the context. Its output is clipped to the probability range. The comparison does not isolate the effect of dimensionality.

## Did better measurement translate into treatment predictions?

The gains were much smaller for prediction. Across all six development cohorts there are 30 response scenarios per outcome. Each row below shows the percentage reduction in within-study squared treatment effect error over assigning a common benefit. Calibration is the root mean squared discrepancy in predicted groups, pooling the two arms. Binary units are percentage points, continuous units are multiples of noise standard deviation and restricted mean units are percent of the horizon.

| Outcome | Usual text | Usual with extension | Indirect clues | Indirect with extension | Calibration on indirect clues, before and after |
|---|---:|---:|---:|---:|---:|
| Binary | 35.19% | 34.81% | 11.59% | 9.07% | 2.59 to 2.67 |
| Continuous | 52.81% | 51.80% | 17.30% | 18.58% | .099 to .100 |
| RMST | 43.34% | 43.22% | 20.74% | 22.10% | 2.61 to 2.71 |

Among the four development cancers held back when selecting the extension, indirect-clue personalization changed from 12.17% to 8.75% for binary outcomes, 18.11% to 18.90% for continuous outcomes and 21.07% to 22.53% for RMST. Average effect errors changed little. The arm mean error on this subset fell from 12.81 to 12.74 points, .584 to .570 units and 11.43 to 11.28 percent of the horizon respectively.

These results show why decoding an individual measurement with supervised probes is a separate question from discovering treatment effect modification. A probe can use thousands of direct examples of that measurement. The study supplies a single, noisy response per patient, driven by several latent features. Extra terms increase the search space. This is why the extension remains optional in the [transfer test](pfn_estimator_confirmation_2026-12-18.md).

## Reproduction

The [feature inputs](pfn_estimator_feature_learning_2026-12-18.md) and [main reader](pfn_estimator_note_reader_2026-12-18.md) setup create the auxiliary vocabulary, `lab/clean`, `lab/text` and the study weights. Supply the folder containing the writers' cohort specifications via `SHEETS`. These commands use the unsealed synthetic development data only. The supplied bundle contributes just the primary reader to the sentence removal step.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.estimator_lab.residual_notes "$MODEL" {0..5} --design "$SHEETS"
python -m scripts.estimator_lab.remaining_probe {0..5} --design "$SHEETS"
python -m scripts.estimator_lab.residual_counts {0..5} --design "$SHEETS"
python -m scripts.estimator_lab.residual_counts {0..5} --intact --out lab/intact_counts
python -m scripts.estimator_lab.lexical_panel {0..5}
python -m scripts.estimator_lab.lexical_panel {0..5} --diagnose lab/lexical_probe.csv
for panel in clean remainder lexical; do
  python -m scripts.estimator_lab.banks 0 --parts 1 --blocks 6 --panel "$panel" --broad
  python -m scripts.estimator_lab.banks --blocks 6 --panel "$panel" --broad --weights "$MODEL/regression.npz" --out "lab/${panel}_bfull"
done
python -m scripts.estimator_lab.lexical_panel --model regression
python -m scripts.estimator_lab.remainder_panel regression lab/remainder_scores
~~~

For the exploratory choice of representation, run the following two commands once to generate data and once again with `--evaluate FILE.csv` using distinct output files. Only the first two development cohorts enter that selection.

~~~bash
python -m scripts.estimator_lab.lexical_dev 1 0
python -m scripts.estimator_lab.lexical_dev 1 0 --out lab/residual_more --policies count_rotated_128_1_1 count_factors_64_1_1 count_factors_96_1_1 count_narrow_64_1_1 presence_factors_64_1_1 count_rotated_64_1_1.6 count_rotated_96_1_1.6 presence_rotated_64_1_1.6 count_rotated_64_1_0.6
~~~

Use `model.with_local_vocabulary()` or `--local-vocabulary` in the [prediction interface](../scripts/estimator_lab/README.md) to request this extension. Always supply only pretreatment data. The sentence deletion procedure belongs to the benchmark. No removal instructions or finding labels are needed in deployment.
