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
