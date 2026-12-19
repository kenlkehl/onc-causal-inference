# Preserving local clues from an unfamiliar cancer

Two patients can differ in a particular clinical finding even if that finding was never relevant during pretraining. A new patient's records may use different vocabulary from the training populations. This development test compares two ways of using patterns learned from the context patients in each new study. Both readers use dates and text. No disease dictionary or instructions about how to identify specific findings enter either reader.

## What changes in the model

Each reader retains the same 64 [shared directions](pfn_estimator_correlated_2026-12-19.md). The [local model](pfn_estimator_additional_2026-12-19.md) learns a representation of a vocabulary unit from the frequency and timing of its use among different patients. This produces many columns in one new study.

* **Compact** projects the columns down to 64 rotated directions fitted in the study.
* **Wider** chooses up to 160 individual measurements using the [residual norms in a pivoted QR decomposition](../oci/note_learning/volume.py). After choosing a coordinate it discounts variation in the other measurements that is already explained by the selection. It smooths the selected values with a ridge fit to the wider vocabulary.

This changes both width and compression. The comparison cannot isolate the effect of one component. Write $Z$ for the centered local measurements with learned scales fitted in the context. With previously selected columns $S$, adding column $z$ increases the Gram determinant by a factor of $\Vert(I-P_S)z\Vert^2$ where $P_S$ projects onto their span, provided the existing columns are independent. This is the Schur complement formula. It gives the greedy selection rule. Large independent variation can represent a new finding, a local writing habit or both.

## What happened on six development cancers

Use the same [five mechanisms per population](../scripts/estimator_lab/clean_panel.py), one with zero effect. There are 30 cases per row with 4,096 context and 512 query patients. The larger value in each gain column indicates a greater reduction in squared error of differences between patients, relative to assigning everyone the same effect. The remaining columns show root mean square errors of CATE, ATE, the two arm means and calibration across predicted groups, pooled over arms. Units are percentage points for binary endpoints, reference noise SD for continuous outcomes and percent of the horizon for RMST.

| Endpoint | Reader | Gain, usual wording | Gain, indirect clues | CATE, usual | ATE, usual | Arm means, usual | Calibration, usual |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Compact | 18.3% | 8.2% | 7.47 | 2.33 | 12.98 | 2.60 |
| | Wider | 24.1% | 8.0% | 7.21 | 2.26 | 11.88 | 2.54 |
| Continuous | Compact | 28.9% | 16.6% | .26 | .09 | .61 | .10 |
| | Wider | 36.9% | 16.2% | .25 | .08 | .54 | .10 |
| RMST | Compact | 34.2% | 23.5% | 8.40 | 2.07 | 11.49 | 2.46 |
| | Wider | 38.7% | 23.6% | 8.06 | 1.77 | 10.61 | 2.51 |

**A single cancer-specific finding explains most of the improvement.** In that scenario the compact reader's gains were 36%, 43% and 43% in the three endpoints. The wider reader achieved 60%, 68% and 64%. On the three-way interaction the wider reader's results were −1.1%, 0.1% and 3.9%. Keeping a better record of a specific measurement does not ensure that a small study has enough evidence for a rare interaction involving several measurements.

For the indirect condition we delete sentences that matched the writer's prescribed phrasing for eight cancer findings. The deletion is an evaluator intervention. It can remove the only documentation. After deletion neither reader gives useful personalization on the single cancer-specific finding. For that mechanism, the wider version achieved −0.1%, 2.5% and 3.0%. On the timing and lab interactions the readers continue to perform similarly. The [independent comparison on new patients](pfn_estimator_new_patients_2026-12-19.md) has a different mixture of mechanisms and smaller samples.

## Reproduction

Prepare the [clinical histories](pfn_estimator_correlated_2026-12-19.md) and local model. From the research artifact directory, with the repository on the Python path, run

~~~bash
python -m scripts.estimator_lab.volume_read {0..5} --groups develop indirect --models additive
base=lab/neural/volumeadditive
python -m scripts.estimator_lab.neural_panel "$base/values" "$base/scores" {0..5} \
  --groups develop indirect --views learned_soft --reference
python -m scripts.estimator_lab.neural_panel "$base/values" "$base/scores" {0..5} \
  --groups develop indirect --views learned_soft --reference --report "$base/six"
~~~

The development feature cache used mixed precision. The portable readers in the separate comparison use FP32.
