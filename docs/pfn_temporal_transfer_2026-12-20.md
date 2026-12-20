# Will the reader transfer to a new kind of history-dependent outcome?

December 20, 2026 · Exploratory transfer across synthetic cohorts

## Question

A history model can look good when the simulator uses summaries similar to those the model computes. This comparison tests other functions of time and value on the [22 transfer cohorts](pfn_transporting_curves_2026-12-20.md). We will fit the same estimator for every study without telling it how a history matters. The 18,989 synthetic people in these cohorts were used in earlier cross-cohort comparisons. They were separate from training the readers and from the six [sequence development cohorts](pfn_sequence_recovery_2026-12-20.md).

The main comparison is between **two four-coordinate representations per type of measurement**. One uses the estimated level, trend, curvature and scatter from the original population curves. One uses three principal components of the history on two clocks and short-term variability. Both use the same measurements, days, channel selection and text inputs. An additional reference omits these trajectory features. We will repeat the comparison for text alone and for text with a separate dated numeric record. The common features include the [full PFN numeric attention](pfn_numeric_scale_2026-12-19.md) in all settings. The expanded eight-coordinate representation is confined to the development study.

## Simulations and interpretation

We draw functions of pretreatment numeric records on **time before treatment**. They can depend on a localized period of unusually high or low values, the difference between burdens at two time scales, or a smooth random function of the measurement and its date. Effects can also depend on two or three measurement types together. Prognosis and treatment assignment share additional time-dependent factors. Some settings allow common drivers of prognosis, selection and treatment response. No encoder learns any of these functions directly.

For each cancer use two draws for each of the five heterogeneous families, one with smaller effects and one with larger effects. Add one zero and one constant effect. Use the original study framework for the three outcomes and two treatment assignment policies. That gives 72 underlying designs and 432 conditions before checks for follow-up. The patients, factual treatments, outcomes and scoring targets are paired across readers within a condition. The treatment estimator has access to one assigned treatment and one recorded outcome per context patient.

The primary evaluation population is the 499–500 patients in a different cohort of the same cancer. Check the additional 192 source patients separately. Report root mean squared error for individual and average treatment effects, both arm outcomes and grouped calibration. Also check variation recovered, false variation on controls, the randomized and selected treatment settings, and sensitivity to omitting each cancer. A study without follow-up support for its horizon in either arm is excluded for every method. No threshold or representation will be selected from the scores.

## How the simulated histories enter the response

For each type of measurement with at least three dates for 40% of the context patients, average values on a given day. Measure how long before treatment each reading occurred using the log of one plus the number of months. Divide by the 75th percentile in the context. Center and scale amounts using the context distribution after trimming extreme values to the 2nd and 98th percentiles. Apply the inverse hyperbolic sine to limit the influence of large values. These transformations belong to the [simulation](../scripts/estimator_lab/lagged_laws.py).

The simulator uses three ways of summarizing a history.

* **Burden in a time window** averages a smooth threshold function of the amounts with Gaussian weights centered on a randomly chosen period. This is a weighted average over observations. The records do not tell us the exact number of days a patient spent above a threshold.
* **Change between periods** compares two such averages in windows separated by a randomly chosen amount of time.
* **Random surface** averages a smooth function of both time and value with exponential downweighting of older measurements. Twelve sinusoidal terms have random directions, frequencies, signs and phases.

Each average is centered using observed values in the context. Add one to the sum of weights in its denominator to reduce the contribution from sparsely observed periods. A patient with no readings of that type gets the population reference. In pair and triple studies multiply centered summaries of different channels. The inputs to [treatment prediction](../scripts/estimator_lab/lagged_transfer.py) include none of the windows, coefficients, functions, channel choices or summaries used by the simulator. The full-sample record preparation checks its feature matrices against the earlier measurements. It can support different numbers of observed channels in different populations.

## Reproduction

Use the locked cross-cohort setup and the original cache of pre-index records. No original result scores are used in the comparison. The command to prepare each representation also recomputes the earlier curves. It stops if the feature values, shape or missingness pattern do not match. All treatment predictions in this comparison use the [same isolated regression solver](pfn_arm_solver_2026-12-20.md). The command can be partitioned across workers by the six cancer indices.

~~~bash
out=lab/reader_work/lagged
python -m scripts.estimator_lab.lagged_inputs "$cache" "$out"
run=(python -m scripts.estimator_lab.lagged_transfer "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report
~~~

## Range of simulated settings

All 432 planned study fingerprints were distinct. Changing the treatment policy preserved the two underlying outcomes for each prediction patient. All six populations supplied 38 candidate measurement types to the simulator. The readers select their own smaller lists using context coverage alone. In the 360 heterogeneous conditions, each combination of smaller or larger effects and shared or separate drivers of selection and effect was represented 90 times.

| Outcome | Context average of the two expected outcomes | Average benefit among prediction patients | SD of benefit when it varied |
|---|---:|---:|---:|
| Binary | 10.2–84.1% | −17.2 to 10.1 points | 1.1–13.3 points |
| Continuous | −2.93 to 3.06 | −.79 to .47 | .064–.846 |
| RMST | 16.5–88.3% | −10.3 to 10.6 points | 1.6–13.8 points |

The ranges use the continuous noise scale and percentage of the RMST horizon. Benefit in this table means the signed contrast of treatment one minus zero. The average treatment probability ranged from .164 to .834. All 144 survival studies met the horizon support check. Half had independent censoring and half had censoring that depended on patient characteristics and treatment. Between 1.5% and 44.0% of outcomes ended early due to censoring. These checks describe the simulated designs, before assessing prediction accuracy.
