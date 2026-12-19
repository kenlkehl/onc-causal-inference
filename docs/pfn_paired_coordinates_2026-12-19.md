# Can historical records recover the useful coordinates of a text embedding?

December 19, 2026 · Exploratory reader experiment

A [rotation of the patient vectors](pfn_rotation_control_2026-12-19.md) left the information in them unchanged while erasing much of the treatment model's performance. Training a better sequence encoder and making it easier for an estimator to use its outputs are different objectives.

## A source of meaning that can be available without randomized trials

Many people have both clinical notes and a separate dated record of encounters and measurements. Suppose a particular projection of a text embedding reliably predicts a measurement, or how quickly it changes. We can try to keep that projection as a coordinate in its own right. There is no need to decide ahead of time whether the measurement has anything to do with treatment, prognosis or benefit. In a new patient we apply the learned projection to **text alone**.

We used the historical records from the same auxiliary cohorts used in [the other reader experiments](pfn_representation_study_2026-12-19.md). For each anonymous series channel recorded in at least 250 historical training patients, compute seven summaries, frequency, recency, average, slope, spread, duration and last value. Include counts and timing summaries from the note dates. Fill unavailable measurements with the corresponding historical within-site training means. The paired record can be very incomplete. The frequency task can still convey a presence or absence. The code uses the channel identifier only to group events.

## Fitting and geometry

Fit all the measurements with a ridge regression on the historical embeddings. Subtract means within each historical cohort. For historical embeddings $X$, historical measurements $H$ and $n$ training patients, define

$$
 C=X^\top X/n,\qquad
 W=(C+.015\,\operatorname{tr}(C)I/p)^{-1}X^\top H/n
$$

where $p$ is the embedding dimension. Measure how well each column prediction $X w_j$ generalizes to a separate group of historical validation patients. Center observations and predictions within site for that check. Set $q_j$ to the positive part of validation $R^2$.

Many of the predictions are redundant. Among the remaining directions, select the one with the highest $q_j$ times the fraction of training variance in $Xw_j$ unexplained by the previously selected directions. Do this until the best product falls below .015 or 80 directions are chosen. This is a greedy choice intended to recover varied and predictable quantities. It can miss a measurement that is hard to recover, correlated with an easier one, or absent from the other record. Keep the original predictions as features, so each can correspond to a single measured quantity. Use principal components of the embedding residuals for the remaining dimensions. The [implementation](../oci/representation_lab/patient_axes.py) checks numerical rank.

For an orthogonal change of basis $X'=XQ$, the fitted weights become $W'=Q^\top W$. Thus the predictions, validation scores and conditional fractions of variance are unchanged. The remaining components are also unchanged up to signs or rotations within tied eigenvalues. This argument requires the **same embedding transformation** for historical and new patients. It will not align an arbitrary unseen encoder that has no paired historical data or known link to the original. [Tests](../tests/test_patient_axes.py) check the calculation with exact duplicates, rotations and excluded patients.

## Matched comparisons

| Representation | Historical outcome data used in the reader | Input to the direction map | Extra 64 local features |
|---|---|---|---|
| Reference | Yes | Historical trials organize the original hidden features | Standard |
| Rotated | Yes | Same 80 columns rotated to scramble their meaning | Standard |
| Recovered | Yes | Scrambled 80, reoriented with paired histories | Standard |
| Full | Yes | All 128 hidden columns, oriented with paired histories | Standard |
| Unlabeled | No | 128 columns from [cross-record prediction](pfn_cross_record_learning_2026-12-19.md) | [Local phrases](pfn_unlabeled_words_2026-12-19.md) |
| Unlabeled with standard local branch | Only in the local branch | Same as unlabeled | Standard |

Every version has 144 input features. The primary test is recovery versus the first random rotation, with the original trial-based features as a reference. The other comparisons investigate whether one can learn useful features without simulating large numbers of historical responses. The downstream model still learns over synthetic studies in every variant. No simulation definitions or per-patient treatment effects participate in fitting the map, and the pairing records never leave the historical population. Linear reconstruction after rotation is evaluated at the population level. Treatment effect, average effect and error and calibration by arm on the six development populations determine whether recovery matters to the estimator.

## Reproduction

Complete [the historical vector exports](pfn_rotation_control_2026-12-19.md) first.

~~~bash
w=lab/reader_work
r="$w/patient_axes"
python -m scripts.estimator_lab.patient_axes fit "$r"
python -m scripts.estimator_lab.patient_axes export "$r"
views=(view_paired_rotated+view_local view_paired_full+view_local
       view_paired_unlabeled+view_unlabeled_phrase view_paired_unlabeled+view_local)
python -m scripts.estimator_lab.reader_panel "$w/dev" {0..5} \
  --paths "$w/recorded/develop" "$w/foreground/develop" "$r/values/develop" --views "${views[@]}"
python -m scripts.estimator_lab.reader_panel "$w/dev" {0..5} \
  --views learned_fusion "${views[@]}" --report "$r/summary"
~~~

## How much did orientation recover?

All the test representations provide 144 coordinates. In the scrambled reader, 44 of the 80 shared features were oriented toward measurements that were distinct and predictable enough to meet the selection threshold. The rest complete the space. No information about the simulated disease mechanisms went into fitting these directions.

| Endpoint | Orientation | Patient effect | Average effect | Arm prediction | Grouped calibration | Variation captured |
|---|---|---:|---:|---:|---:|---:|
| Binary | Scrambled | 7.84 | 2.41 | 13.14 | 2.88 | 9.7% |
| | Recovered from records | 7.47 | 2.22 | 11.17 | 2.44 | 17.4% |
| | Reference | 7.00 | 2.00 | 10.22 | 2.23 | 27.0% |
| Continuous | Scrambled | .293 | .093 | .562 | .116 | 10.3% |
| | Recovered from records | .266 | .075 | .497 | .090 | 24.3% |
| | Reference | .228 | .063 | .464 | .081 | 44.6% |
| RMST | Scrambled | 9.60 | 2.34 | 11.35 | 3.05 | 13.9% |
| | Recovered from records | 8.87 | 1.86 | 10.05 | 2.61 | 25.3% |
| | Reference | 7.56 | 1.64 | 9.09 | 2.36 | 46.0% |

Errors are root mean squares in percentage points for binary risk, noise standard deviations for continuous outcomes or percentage points of the restricted horizon. Variation captured is the percentage reduction in squared error after removing the mean effect in each study, compared with a constant within each study.

The recovery step improved individual treatment effects, pooled arm predictions and grouped calibration in all six populations on each endpoint. The original orientation was still better on individual effects and arm predictions in every population. Predicting common fields with a separately fitted multivariate model remained essentially unchanged (mean test R² .78). The main benefit was making these factors easier to find from treatment data. With just one coordinate per parent of a time-dependent interaction, the recovered representation achieved R² .18 on the interaction, while the original achieved .54. Allowing the diagnostic to combine many coordinates gave .63 in both.

Using all 128 hidden features to find the 80 directions yielded 15.0%, 24.1% and 25.3% personalization gain, respectively. Removing all trial supervision from the reader and local branch yielded only 4.7%, 6.6% and 7.0%. Replacing the local branch alone in that last condition with its standard version raised the gains to 9.5%, 11.8% and 12.0%. The choice of axes can help expose useful information, but improvements in the underlying measurement remain necessary.
