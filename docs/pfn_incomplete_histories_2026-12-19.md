# From more complete histories to patients with partial records

December 19, 2026 · Exploratory measurement study on six simulated oncology populations

The records available at a new clinic may cover a shorter interval or leave out recent visits. The same trained text encoder can then assign very different values to a patient. A visit count of one, for example, may mean that the patient rarely needed care or that the record covers only a week. This study asks how much can be recovered when unlabeled records can be prepared both ways.

## A training sample distinct from a calibration sample

Use the [six development cohorts](../scripts/estimator_lab/clean_panel.py). Each contributes 4,608 patients and five mechanisms for each of three endpoints. A frozen neural reader and study-specific word measurements convert each chart to 144 features. The local word map is learned once using all 4,096 study histories, before consulting treatments or outcomes. The treatment estimator receives the first 3,072 study patients with their factual assignments and responses. For the remaining 1,024, retain only the two versions of each record. Use these for calibration. Predict for 512 other people whose full histories are kept out of the estimation and calibration procedures.

Use three different [recording schemes](../scripts/estimator_lab/visibility.py).

* **Recent** includes notes in the final 90 days, indexed to the treatment decision.
* **Lag** includes only notes older than 14 days. It models a delay in transfer of recent information.
* **Fragment** independently includes each note with probability 0.2, with reproducible sampling by patient. An empty record produces missing values for all text coordinates.

All schemes preserve the recorded dates. A patient with no text stays in the analysis. The same people, underlying mechanism, treatment assignment, observed outcomes and oracle means apply to every scheme. The source records are themselves simulations with unusually regular documentation. This design does not change which kinds of people have missing notes or what clinicians document. No structured factors used by the simulator are passed to the treatment model.

## What can an adjustment estimate?

Write $X$ for the richer record and $Z$ for its coarsened version. If the measured outcome mean under arm $a$ given $X$ is $m_a(X)$, generating $Z$ by discarding information from $X$ independently of the potential outcomes conditional on $X$ gives

$$
 E[Y(a)\mid Z] = E[m_a(X)\mid Z].
$$

If all predictions have to use $Z$, this conditional mean minimizes mean squared error. The result also holds for the contrast by subtraction. There is an unavoidable loss equal to the expected conditional variance of the richer mean given the poorer record, provided the richer mean is correct. An estimated regression on an encoded chart can be biased even with every note. In particular, a summary vector need not retain all the information in $X$. The projection can carry bias forward. It does not identify an unmeasured confounder or solve case-mix shift.

The [calibration step](../oci/representation_lab/partial_history.py) uses four predictions for each paired patient. Run the same frozen treatment model on the full record and the partial record. Each run returns two arm means. Convert each pair into an arm midpoint and a treatment difference. Estimate the two maps from partial to full predictions separately. This allows predicted benefit to shrink even if the mean prognosis does not shrink.

| Method | What it needs |
|---|---|
| Complete reference | Full study and new-patient records. Only used as a benchmark. |
| Means | Within-arm average outcomes in the 3,072 patients, with follow-up adjustment for RMST. |
| Observed | Apply the estimator trained on the rich records directly to partial records. |
| Reduced | Refit on partial versions of the 3,072 study charts, keeping the original word map. |
| Shift | Use the average paired difference to shift each arm prediction. |
| Affine | Fit an intercept and a slope for the midpoint, and another pair for the contrast. |
| Projected | Add a ridge fit on the partial features after removing the intercept and slope directions. |

The projected prediction uses generalized cross-validation on the 1,024 paired patients to choose a penalty, including an option that removes all additional coefficients. Predictions for binary outcomes and restricted survival are bounded after transformation. The main comparisons are projected versus observed, and projected versus reduced. Neither benchmark requires labels in the new population. Fitting the reduced version with more study labels than the other approaches would answer a different question.

Each comparison uses the true conditional means given the simulated baseline state. Low scores require both accurate measurement and accurate estimation. Compare patient contrast RMSE, error in the average contrast, arm errors and grouped calibration. Test whether changes persist on omission of individual cancer cohorts. This is a diagnostic using familiar cases. The [reserved comparison](pfn_reserved_histories_2026-12-19.md) is separate.

## Reproduction

The [study script](../scripts/estimator_lab/visibility_eval.py) archives forecasts and checks hashes before scoring. [Tests of the mapping](../tests/test_partial_history.py) compare with a direct least-squares calculation. [Tests of the study](../tests/test_visibility_eval.py) change calibration labels, full records of test patients, scores used for assessment and other query rows without changing the corresponding partial forecasts.

~~~bash
w=lab/reader_work
python -m scripts.estimator_lab.visibility "$w/visible" {0..5}
python -m scripts.estimator_lab.visibility_eval "$w/support" --indices {0..5}
python -m scripts.estimator_lab.visibility_eval "$w/support" --report "$w/support/summary"
~~~

## What is still measured when the history changes?

We applied the [diagnostic](../scripts/estimator_lab/visibility_probe.py) to all 27,648 histories. They contained 1,149,238 notes, a mean of 41.6 per patient. Recent records kept 47.0% of notes, delayed records kept 89.6% and random fragments kept 19.9%. The last scheme left 75 people with no notes, including eight of the 3,072 query patients across all cohorts.

Fit a separate ridge regression to recover each documented measurement from the resulting coordinates, using up to 4,096 source records and scoring on observed values among the 512 new patients. Compare training that regression on the original inputs with fitting it on similarly coarsened records. No such measurement labels enter the treatment procedure. Values are mean out-of-sample R² across cohorts relative to predicting the source mean. Negative entries mean that the attempted reconstruction did worse than the constant.

| Variable | Full | Recent, unadapted | Recent, refit | Delayed, unadapted | Delayed, refit | Fragments, unadapted | Fragments, refit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Creatinine | .81 | .25 | .70 | .78 | .79 | −.06 | .57 |
| Hemoglobin | .91 | −.04 | .81 | .70 | .72 | −.28 | .54 |
| Performance status | .95 | .45 | .85 | −1.28 | .57 | −.44 | .52 |
| Notes in 180 days | .94 | −1.88 | .81 | .88 | .93 | −.84 | .64 |
| Weight change | .67 | .26 | .47 | .62 | .62 | .09 | .28 |

A delay affecting only about one note in ten produced the largest deterioration in reading performance status. Two problems coexist. Deleting observations removes information, and the remaining data can give the same learned feature a different meaning. An otherwise identical diagnostic learned on similarly delayed inputs recovered some of that information. The [historical-only approach](pfn_reader_coverage_2026-12-19.md) tests a way to adapt without paired charts at the new site.

~~~bash
python -m scripts.estimator_lab.visibility_probe lab/reader_work/support/probes
~~~

## How much did the pairing help treatment prediction?

**The paired calibration restored much of the agreement between predicted and actual arm means. Substantial differences between patients remained hidden.** The contrast is easiest to see for a binary outcome with only 90 days of notes. Average arm calibration error was 2.43 points with complete notes. Applying that model directly to shorter histories produced an error of 11.31 points. Pairing brought it down to 2.92 points. Yet the share of variation in benefit recovered was just 6.8%, compared with 20.5% under full observation.

Each entry below gives **patient effect error / average effect error / pooled arm error / grouped calibration error**. All four are root mean squared errors. Binary units are percentage points of risk. Continuous units are standard deviations of the observational noise. Survival uses percentage points of the restricted time horizon. Each outcome has 30 paired study settings. The table compares direct application to partial charts, refitting on similar charts, and the paired projection. All methods include new patients with no retained notes.

| Outcome and history | Direct application | Refit on similar charts | Paired projection |
|---|---|---|---|
| Binary, recent | 8.21 / 2.51 / 19.26 / 11.31 | 8.18 / 2.47 / 14.94 / 3.37 | 7.86 / 2.06 / 13.78 / 2.92 |
| Binary, delayed | 7.75 / 2.11 / 11.96 / 2.83 | 7.87 / 2.18 / 11.85 / 2.53 | 7.63 / 2.06 / 11.74 / 2.52 |
| Binary, fragments | 8.44 / 2.65 / 21.15 / 11.24 | 8.36 / 2.91 / 17.69 / 4.58 | 8.01 / 2.08 / 16.36 / 3.01 |
| Continuous, recent | .298 / .085 / 1.030 / .658 | .301 / .099 / .688 / .126 | .282 / .069 / .667 / .115 |
| Continuous, delayed | .264 / .076 / .550 / .128 | .272 / .083 / .539 / .096 | .257 / .069 / .538 / .091 |
| Continuous, fragments | .313 / .090 / 1.105 / .631 | .314 / .109 / .834 / .161 | .294 / .070 / .813 / .116 |
| Restricted time, recent | 10.99 / 4.59 / 18.94 / 12.44 | 10.12 / 2.84 / 13.30 / 3.56 | 9.44 / 1.85 / 12.46 / 2.73 |
| Restricted time, delayed | 8.74 / 2.11 / 10.62 / 2.98 | 8.82 / 2.26 / 10.49 / 2.70 | 8.53 / 1.87 / 10.41 / 2.60 |
| Restricted time, fragments | 11.62 / 4.73 / 19.95 / 11.71 | 10.67 / 3.66 / 15.65 / 4.12 | 9.89 / 1.88 / 14.79 / 2.70 |

The paired projection reduced patient-effect error relative to both comparison methods in all nine conditions, including after dropping any one cancer cohort. The average-effect error was close to that obtained with full histories (2.07, .069 and 1.88, respectively). The recovered share of patient-to-patient variation after thinning to 20% was just 3.0%, 5.8% and 6.5% versus 20.5%, 41.9% and 44.3% originally.

These results rely on generating the paired records by the same rule responsible for new patients' missing records. The distribution of patients contributing pairs resembles the distribution of prediction patients. A referral center, for example, might see paired records only for a distinctive subset. The comparison provides no evidence that calibration would transfer unchanged in that case.
