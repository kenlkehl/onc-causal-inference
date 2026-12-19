# Do measurements learned from notes and numerical histories transfer to another cohort?

December 19, 2026 · Supplementary simulation study

A reader can do well within a cancer population by picking up the same phrases, note frequencies or lab patterns each time. This experiment varies which measurements actually matter. It also holds a whole cohort aside when the treatment model learns from actual assignments and responses.

**Primary comparison**. For new patients from the separate cohort, compare both learned inputs together with the larger learned text reader alone. The reverse comparison with the numerical histories alone measures how much text contributes. Keep the preselected readers, fitted regression model, treatment allocations and observed outcomes paired. Score each endpoint separately. The first quantity of interest is patient treatment effect RMSE. Examine error in average effects, error and calibration by treatment arm, and spurious heterogeneity under constant effects alongside it.

## Patients

Use the 22 remaining cohorts in the Stream C synthetic **training partition** from six cancer families that the readers have never trained on. Exclude all cohorts used for development, the original comparison and the earlier new-patient test. No sealed validation or test data enter this experiment. This follow-up uses fresh patients but familiar writers, a familiar source of clinical measurements and the cancer types used for a different comparison. It is a test of a specific distribution shift. Performance in actual hospitals is unknown.

In each family hold out the smallest whole cohort, breaking ties by name. Randomly set aside another 192 patients from the remaining mixture. Fit each treatment estimator on everyone left. Shuffle the two query samples together, make predictions once and then score the two samples separately. Overall there are 18,989 patients, including 2,999 from the held-out cohorts and 1,152 internal queries.

| Population | Treatment fit | Internal queries | External queries | External cohort |
|---|---:|---:|---:|---|
| Cervical | 2,808 | 192 | 500 | cervix_q03 |
| Glioma | 2,804 | 192 | 500 | glioma_q04 |
| Kidney | 1,308 | 192 | 500 | kidney_q01 |
| Melanoma | 1,306 | 192 | 499 | melanoma_q01 |
| Prostate | 3,305 | 192 | 500 | prostate_q01 |
| Thyroid | 3,307 | 192 | 500 | thyroid_q02 |

The [record builder](../scripts/estimator_lab/transport_records.py) reads dated pretreatment notes with their boilerplate structured summaries removed. It also collects dated numeric observations, using common channel identifiers and units across cohorts. The [conversion to model inputs](../scripts/estimator_lab/transport_features.py) uses no clinical response table, assignments, phenotyping labels, study outcomes or causal formulas. Local text adaptation uses only patients in the treatment fit. Compute both learned readers in FP32 and freeze these input matrices before creating the trial outcomes.

## Eight measurement conditions

* A constant prediction in each arm using the observed arm means, with the study estimator's unadjusted survival calculation for RMST.
* Eight routine variables consisting of age, sex, ECOG score, creatinine, hemoglobin, albumin, platelets and diabetes.
* Compact text reader with 64 shared and 64 study-specific coordinates.
* [Larger text reader](pfn_estimator_parallel_2026-12-19.md) with 80 shared and the same 64 local coordinates.
* [Numeric reader](pfn_estimator_series_2026-12-19.md) with 64 learned coordinates.
* The larger text reader and the numeric reader together.
* Both readers and the eight routine variables.
* All 70 common clinical columns in permuted order. This comparison measures what the estimator can do with the measurements themselves. It receives no indication of which columns matter or how.

Use the same [fitted treatment model](pfn_estimator_training_2026-12-18.md) for the seven adjusted conditions. It receives only a matrix of measurements, treatment and outcome in context, the endpoint and any necessary follow-up data, and a query measurement matrix. The readers and treatment model have no access to the study identities, target means, variable roles or the features selected by the simulator. Clinical measurements are only supplied as such in the stated structured conditions.

## Generating effects

The [study simulator](../scripts/estimator_lab/transport_trial.py) uses the first 70 common fields on the clinical table. Eight disease fields change meaning between cohorts and are excluded. A field is eligible for the simulation if every context patient has a recorded value and no single value represents over 78% of the context. That leaves 45 or 46 possible fields per family. This choice favors measurements that are common enough to vary, excluding many rare conditions.

Transform each measurement to its fraction among the context patients, giving half credit to ties. A missing query measurement has value 0.5 on that scale. Every newly drawn component uses one to three measurements. A step function multiplies random signs obtained by splitting the measurements at drawn fractions from 0.35 to 0.65. A continuous surface interpolates random signed heights on a three-knot grid along each axis. The surface can contain both lower-order terms and an interaction. Draw again if a component has SD below 0.28 in context.

Each simulation has its own prognostic function and treatment preference. The arm midpoint combines three components with random weights and a location drawn from 0.22 to 0.78. Selection probabilities combine two components with a location from 0.20 to 0.80. One component affects both functions. Its effect on the two functions can have either the same or opposite sign. Shrink the scales near the boundaries to keep probabilities in range. The two arm means on this bounded scale equal the midpoint plus or minus half the effect.

Use two independent draws of each of eight designs per population.

| Design | Treatment difference on the bounded scale |
|---|---|
| Null | Exactly zero |
| Constant | Either sign, magnitude 0.02 to 0.19 |
| Step function of one, two or three variables | Offset between −0.07 and 0.07 plus a signed step with amplitude 0.05 to 0.17 |
| Continuous surface of one, two or three variables | Same range of offsets and amplitudes, multiplied by the interpolated function for the varying part |

The order describes the number of fields in the generator's term. Those fields can themselves contain summaries of numerous raw observations. Different fields may be correlated. This is a different question from identifying a pure parity interaction among independent bits.

For each draw compare randomized assignment with a random arm fraction in [0.22, 0.78] against confounded assignment with the individual probabilities above. Use the same random uniforms in the two experiments. Treatment propensities stay within [0.055, 0.945]. This gives 96 sets of mean functions, 192 assignments and 576 trials across all three endpoints.

## Outcomes

* Binary outcomes are Bernoulli draws with the appropriate arm mean.
* Continuous outcomes use a random shift, a scale between $e^{-2}$ and $e^4$, a multiplier between 2 and 6 on the centered bounded means, and heteroscedastic Student noise. Scale and shift are hidden from the estimator.
* For survival use a horizon of 1 to 5 years and independent event and censoring draws given the treatment and measurements. To obtain a target fraction $m$ of the horizon in one arm, put probability $km$ on survival beyond the horizon. The other times follow a beta distribution in units of the horizon with mean $q=(m-km)/(1-km)$. Then $km+(1-km)q=m$. The two arms can differ in both $k$ and the beta concentration even under equal RMST. There is no proportional hazards requirement. Exponential censoring varies by arm. For half the designs the rate also depends on the shared risk component. The probability of full follow-up before administrative censoring stays above 0.20. The censoring rates, latent times and true means never go to the predictor.

## Analysis

Score query predictions against both conditional arm means in the simulator. Take square roots after averaging trial mean squared errors. Weight each cancer, design, draw and assignment equally. Use percentage points for binary risk, multiples of the generated scale for continuous outcomes, and percentage of horizon for RMST. Also report RMST errors in days. The ATE estimate is the mean predicted treatment difference for the stated query people. The arm calibration statistic groups predictions within trial and arm by estimated value, retaining ties and using up to ten groups. Even a useful model may have noisier calibration estimates on the smaller internal sample.

Compare internal and external results for exactly the same fit. Check sensitivity to omitting each family and count the families where the direction of change agrees. Tabulate by design, order, assignment and censoring regime. A higher-order term here can be easier or harder than other functions of the same order. A wide difference between cancer populations is a reason for caution. Counting simulations as independent validations would overstate the evidence.

The [driver](../scripts/estimator_lab/transport_eval.py) checks the reader, model, code and input fingerprints. The [tests](../tests/test_estimator_transport.py) cover record alignment, independent cohorts, the oracle RMST identity, invariance of context assignments and outcomes to query measurements, and invariance of inputs and predictions to changes in scoring targets. These are code-level safeguards. No security boundary separates the simulator from the prediction process.

## Reproduction

Use a fresh artifact directory with the same generated synthetic source and the three learned readers. Set `CORPUS` to the directory containing `manifest.json` and `cohorts/`. Use the training arrays in `lab/rich_arrays`. The third command prints the identifier to use for the last two commands.

~~~bash
python -m scripts.estimator_lab.transport_records "$CORPUS" {0..5}
python -m scripts.estimator_lab.transport_features {0..5}
id=$(python -m scripts.estimator_lab.transport_eval)
python -m scripts.estimator_lab.transport_eval --frozen "$id" --indices {0..5}
python -m scripts.estimator_lab.transport_eval --frozen "$id" --report lab/transport/summary
~~~
