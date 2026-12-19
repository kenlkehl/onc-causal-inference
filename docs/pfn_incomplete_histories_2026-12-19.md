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

## What if the recording rule is unknown?

A hospital may know it receives the last 90 days for every patient. Another may receive different subsets from different providers. The paired experiment above assumes a known rule. A second experiment relaxes this assumption and tests how much calibration data the projection uses.

Keep the same 3,072 patients with labels and the same 512 prediction patients. The other 1,024 histories can be copied and shortened locally. There is no need for additional clinical outcomes to do this. Matching a new provider's process can still be difficult.

1. With the correct rule specified, fit an affine and a projected model to 32, 128, 512 or 1,024 paired records. Use four nested random orderings inside each cohort for the smaller budgets. Score every fit separately and average their squared errors. These repeats measure variation from choosing calibration records. They do not provide additional independent populations.
2. Without the rule, prepare four versions of each of the 1,024 source charts. Keep it intact, use the last 90 days, omit the last 14 days or sample 20% of its notes. An extremely randomized tree classifier uses the dates, number and lengths of **visible** notes to estimate the probability of each version. Average the four predicted arm means using these probabilities. The intact version uses the original prediction. The three other versions use their respective paired projections. Each possible mapping receives only the same visible record. None receives a report of the true rule.
3. Test on every individual rule, on a mixture with equal proportions, and on a mixture in which higher source visit volume increases the chance of partial documentation. Include [preferential retention of short notes](pfn_reader_coverage_2026-12-19.md) as a recording process the classifier has never seen. Only the comparison labeled as knowing the rule may learn that map. Every actual new-patient outcome remains unavailable to the learner.

If $Z$ contains the observed information and $J$ is a hidden recording process, the conditional mean of the richer forecast is a sum of process-specific means, each weighted by $P(J=j\mid Z)$. This follows by conditioning twice. Here the classifier sees only part of $Z$, and the simulated processes determine its prior probabilities. A provider with a different referral pattern can violate both assumptions. If the process depends on omitted visits, even identifying the rule perfectly may leave a biased projection. This experiment tests sensitivity to such violations. It makes no claim that routine metadata identifies all recording processes.

### Results with a limited calibration sample

When the provider supplied the last 90 days, 128 paired histories were enough to recover most of the improvement in the average effect. Patient benefit and arm calibration continued to improve with additional examples. The following results use the projected model with the recording rule known.

| Outcome | Pairs | CATE | ATE | Arms | Calibration | Variation recovered |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 32 | 8.01 | 2.14 | 16.30 | 5.94 | 3.3% |
| | 128 | 7.93 | 2.07 | 15.13 | 4.35 | 4.9% |
| | 512 | 7.89 | 2.06 | 14.08 | 3.17 | 6.0% |
| | 1,024 | 7.86 | 2.06 | 13.78 | 2.92 | 6.8% |
| Continuous | 32 | .294 | .077 | .814 | .282 | 6.5% |
| | 128 | .288 | .070 | .745 | .189 | 9.8% |
| | 512 | .284 | .069 | .685 | .127 | 12.3% |
| | 1,024 | .282 | .069 | .667 | .115 | 13.7% |
| Restricted time | 32 | 9.87 | 2.23 | 14.75 | 5.17 | 8.2% |
| | 128 | 9.65 | 1.93 | 13.73 | 3.90 | 11.2% |
| | 512 | 9.50 | 1.86 | 12.77 | 3.03 | 13.8% |
| | 1,024 | 9.44 | 1.85 | 12.46 | 2.73 | 14.9% |

### When the provider's recording process is unknown

The classifier gave an average weight of 94%, 97%, 94% and 88% to the correct rules for full, recent, delayed and randomly sampled histories. For histories favoring short notes it assigned 77% to random sampling. These are mean predicted probabilities, not classification accuracies. The four known rules leave distinctive signatures in these synthetic notes.

For each endpoint, the first two rows below give every patient a different recording rule drawn from the four familiar choices. “Visit-dependent” uses the volume of notes **before thinning** only to define the simulation. In “short preferred” no chart follows any of the training rules. All entries are **CATE / ATE / pooled arm / grouped calibration** errors, with the same units and 30 study settings per endpoint as above. The last column knows the applicable rule for each patient and can generate paired training examples using it.

| Outcome and setting | Direct | Estimated mixture | Rule supplied |
|---|---|---|---|
| Binary, equal mixture | 7.92 / 2.14 / 16.54 / 7.21 | 7.70 / 2.07 / 13.33 / 2.55 | 7.69 / 2.07 / 13.31 / 2.55 |
| Binary, visit-dependent | 7.93 / 2.16 / 16.06 / 6.61 | 7.69 / 2.06 / 13.28 / 2.71 | 7.68 / 2.07 / 13.21 / 2.69 |
| Binary, short preferred | 8.45 / 2.75 / 22.71 / 11.89 | 8.14 / 2.17 / 18.88 / 4.89 | 8.06 / 2.07 / 18.01 / 3.36 |
| Continuous, equal mixture | .278 / .071 / .846 / .405 | .269 / .069 / .644 / .101 | .268 / .070 / .639 / .098 |
| Continuous, visit-dependent | .281 / .072 / .833 / .387 | .270 / .069 / .642 / .111 | .269 / .070 / .634 / .100 |
| Continuous, short preferred | .313 / .095 / 1.197 / .691 | .300 / .070 / .958 / .279 | .298 / .070 / .901 / .155 |
| Restricted time, equal mixture | 9.89 / 2.79 / 15.56 / 7.83 | 9.00 / 1.88 / 12.01 / 2.48 | 8.96 / 1.88 / 11.93 / 2.50 |
| Restricted time, visit-dependent | 9.98 / 2.79 / 15.35 / 7.47 | 9.07 / 1.89 / 12.04 / 2.76 | 8.98 / 1.89 / 11.92 / 2.62 |
| Restricted time, short preferred | 11.72 / 4.86 / 21.42 / 12.31 | 10.28 / 2.20 / 17.27 / 4.75 | 10.04 / 1.90 / 16.33 / 2.98 |

The advantage over direct application on CATE, arm error and calibration persisted after omitting each of the six cancers, for every row. For **short preferred** the recovery of patient-to-patient variation with the inferred mixture was 0.26%, 1.47% and 0.004%, respectively. Much of the correction in CATE error there comes from improving the average and reducing spurious variation. Even supplying the rule raised these percentages only to 1.68%, 2.68% and 3.55%.

~~~bash
w=lab/reader_work
python -m scripts.estimator_lab.calibration_bank "$w"/{visits,coverage,coverage_read,calibration_bank}
python -m scripts.estimator_lab.history_sensitivity "$w"/{visits,coverage,coverage_read,calibration_bank,sensitivity}
~~~

### Are historical reader training and local calibration complementary?

The [historical adjustment](pfn_reader_coverage_2026-12-19.md) retained more variation on several conditions, especially for continuous outcomes, despite its larger calibration error. Keep the same 1,024 unlabeled histories available for pairing. Change the input to the local correction to the adjusted history and its corresponding two forecasts. The target stays the unadjusted prediction on the complete record. Evaluate a constant shift, an affine fit, and the projection with residual features. For unknown recording rules use the same probabilities as before. The complete-history component takes the original forecast. The partial components take the adjusted one. This keeps both readings of a new history restricted to the notes actually present.

### Result when both adjustments are available

Training the reader on incomplete histories and then fitting a local correction consistently improved both individual benefit and arm error on these simulations. The final projection gave lower CATE error and arm error than either method alone in all 54 comparisons formed by dropping one population at a time (three recording patterns × three outcomes × six omissions). Against the mixture correction alone, grouped calibration improved in 27 of 54, and ATE error in 30 of 54. These overlapping comparisons check sensitivity to which populations were included. They are not independent replications.

| Outcome and setting | CATE | ATE | Arms | Calibration | Variation recovered |
|---|---:|---:|---:|---:|---:|
| Binary, equal mixture | 7.54 | 2.06 | 12.65 | 2.61 | 14.7% |
| Binary, visit-dependent | 7.53 | 2.06 | 12.62 | 2.58 | 15.0% |
| Binary, short preferred | 8.07 | 2.15 | 18.31 | 4.93 | 1.9% |
| Continuous, equal mixture | .256 | .069 | .603 | .107 | 29.3% |
| Continuous, visit-dependent | .257 | .070 | .603 | .106 | 29.3% |
| Continuous, short preferred | .295 | .071 | .924 | .273 | 5.1% |
| Restricted time, equal mixture | 8.57 | 1.86 | 11.31 | 2.58 | 30.6% |
| Restricted time, visit-dependent | 8.60 | 1.89 | 11.36 | 2.67 | 30.1% |
| Restricted time, short preferred | 10.09 | 2.22 | 16.70 | 4.94 | 3.9% |

All entries use the estimated recording rule. Calibration and ATE errors change little between this method and the original local correction. Even with both interventions, the information left in a selection of mostly short notes supports very weak personalization. These comparisons assume the 1,024 pairs can be made reliably and represent the cases for which the method will be used.

~~~bash
w=lab/reader_work
run=(python -m scripts.estimator_lab.paired_adapter "$w"/{visits,coverage,coverage_read,calibrated_reader})
"${run[@]}" --indices {0..5}
"${run[@]}" --report "$w/calibrated_reader/summary"
~~~
