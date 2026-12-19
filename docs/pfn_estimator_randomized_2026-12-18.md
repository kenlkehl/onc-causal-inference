# How to check benefit predictions with one outcome per person

A separate randomized study can tell us whether a model's differences between patients are useful, whether the **average** effect is right, and how well the two expected outcomes are calibrated. Each patient contributes just one assigned treatment and its response. Individual treatment effects remain unobserved.

The [validation tool](../scripts/estimator_lab/trial_check.py) is independent of the model and synthetic generators. A different frozen method can supply predictions in the same file format. The test is deliberately narrow.

* Use a new patient sample. Freeze the models, target population, prediction time, outcome, treatment definitions, comparisons and analysis before using these assignments or outcomes. Neither model may have trained or selected thresholds on these evaluation patients. The file checks cannot establish this.
* Supply the **known probability of assignment to treatment 1** under independent Bernoulli randomization. This includes individual probabilities strictly between zero and one. Treatment means assigned treatment. The calculation does not cover cluster randomization, fixed arm totals, response-adaptive designs, or observational propensity scores.
* The point estimate requires complete outcome ascertainment. For restricted mean survival time (RMST), each patient's restricted time must be known through the chosen horizon or the earlier event. A censoring time shorter than the horizon makes this calculation unavailable. Dropping those rows can bias the assessment. With incomplete follow-up use the [range of possible results](pfn_estimator_followup_2026-12-19.md) and include every patient.
* The randomized population may differ from the observational cohort where the estimates will be used. Examine eligibility, availability of the same baseline information and treatment versions separately. The assessment checks the population being scored.

## Worked example

Create a synthetic context cohort and a separate randomized set of 4,096 new patients. Starting from the [prediction guide](../scripts/estimator_lab/README.md), use a fresh output folder. The predictor reads only baseline notes for new patients. A separate process matches their responses by ID and calculates the group-level statistics.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=artifacts/randomized_example
python -m scripts.estimator_lab.example "$d" --trial
python -m scripts.estimator_lab.predict research_models/study_effects \
  "$d/context.jsonl" "$d/trial.jsonl" "$d/predictions.json" --endpoint binary
python -m scripts.estimator_lab.trial_check "$d/predictions.json" \
  "$d/responses.jsonl" "$d/metrics.json" --independent-randomization
~~~

Each line of the response file contains a unique string ID, actual assignment, the design probability of treatment 1, and one observation. Include an event indicator for RMST. An observed event is 1. The time and horizon must have the same units.

~~~json
{"id":"random-0","treatment":0,"probability":0.5,"y":1}
~~~

The IDs must match the prediction file exactly. Add `--reference second_predictions.json` to compare against another estimator frozen on the same trial sample. The output contains aggregate statistics. Small groups can still be sensitive. Apply appropriate controls to all files.

## Reading the results

Each of `mu0`, `mu1` and `effect` has the following statistics.

| Field | Interpretation |
|---|---|
| predicted_mean | Mean model prediction. For the effect, this is the predicted ATE for these patients. |
| observed_mean | Randomization-adjusted estimate from factual trial observations. It can fall outside the outcome range by chance. |
| error | Predicted mean minus the randomized estimate. Zero is desirable. |
| slope | Change in the observed target per unit of predicted variation. One is desirable together with correct average prediction. Undefined if the model predicts a constant. |
| groups | Predicted and adjusted observed averages within groups of similar predictions. Ties stay together. |
| gain_over_constant | Reduction in mean squared error compared with assigning every patient the model's cohort average. A positive value means that the variation helped. |
| gain_over_reference | Reduction in mean squared error relative to the separate frozen reference, including differences in the average. |

Slopes and group averages can hide errors within groups. A flat predictor can have zero average error and give no useful personalization. Error differences are **in squared outcome units**. For a binary endpoint, 0.001 in squared probability units corresponds to 10 squared percentage points. A difference in squared errors is not a difference in RMSE.

## Why this works

For patient $i$ let $a_i$ be assignment, $p_i$ the trial probability, $y_i$ the one outcome and $m_{bi}$ the frozen prediction under arm $b$. Construct

$$
 Z_{bi}=m_{bi}+\frac{1\{a_i=b\}}{P(a_i=b)}(y_i-m_{bi}),\qquad
 Z_{\Delta i}=Z_{1i}-Z_{0i}.
$$

Take expectations conditional on the pretreatment data and predictions. By randomization each $Z_{bi}$ has expectation equal to the arm's true mean, even when the model is badly calibrated. The difference therefore targets conditional benefit. This is a control variate based on the predictions. Predictions in an assigned arm do not count as extra observations.

Let $z$ denote one of those three adjusted observations, $t$ its conditional mean, $m$ its forecast and $r$ another fixed forecast or the average of $m$ in the trial. The difference in squared errors is linear in the unknown target.

$$
 (r-t)^2-(m-t)^2=(m-r)\{m-r+2(t-m)\}.
$$

Substituting $z$ for $t$ on the right gives an unbiased comparison, even though squaring $z-m$ would generally overstate mean squared error. Taking $r=\bar m$ removes the contribution of the model's average bias from the comparison. Use the same principle for a slope with an intercept, regressing $z$ on the frozen prediction. A slope can be noisy when predictions hardly vary. The accompanying tests verify the identities by enumerating every possible assignment in a small trial.

## Uncertainty

The sample standard error describes variability of patient-level contributions. For binary outcomes and complete RMST, the program also reports conservative, two-sided pointwise bounds at 95%. Conditional on the fixed covariates, if the possible values of an independent contribution have range of length at most $w_i$, the half-width for an average of $n$ contributions is

$$
 \frac{\sqrt{\log(40)\sum_i w_i^2/2}}{n}.
$$

This follows from the bounded-sum inequality for independent observations. The code calculates ranges over both possible assignments and endpoint bounds. The intervals can be very wide, especially with a rare treatment. They refer to the averages, gains and slopes for this trial's covariate distribution. They do not provide simultaneous coverage for multiple comparisons, individual confidence intervals, or a guarantee for a different population. Unbounded continuous outcomes receive only standard errors.
