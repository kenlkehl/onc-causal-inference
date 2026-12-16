# How uncertain is a prediction for one patient profile?

A conditional mean describes a group of patients with a particular baseline
profile. A binary outcome gives a probability. A continuous outcome gives a
mean in the original units. A survival study can ask how likely those patients
are to survive to a given time or how much time they are expected to live
through that time. Each comparison subtracts treatment 0 from treatment 1.

Pass `--ci-resamples 1000` to estimate **sampling variability** for both
arm estimates and their difference. The limits describe how the fitted
predictor changes when the labeled patients are resampled within treatment.
They do not correct systematic prediction error. **A nominal 95% interval
can miss the true conditional effect most of the time**, even in a randomized
study. See the [coverage experiment](#coverage-in-a-controlled-simulation).
Use these limits as a sensitivity analysis and avoid interpreting them
as evidence of treatment benefit for one patient.

Consider a patient with estimated one-year survival of 0.70 under treatment 0
and 0.78 under treatment 1. The estimated survival benefit at one year is
**8 percentage points**. The corresponding restricted mean survival time
(RMST) difference is the area between the curves through day 365. It might
be small if the benefit started very late. Each of these four quantities
has its own interval. The patient's realized survival time remains unknown.

## Run a prediction

Use one row per independent patient, with unique IDs and disjoint context and
query cohorts. The context includes treatment and outcome data. Supply only
pretreatment features for the query. Commands without `--ci-resamples` retain
their standard output and cost.

For a tabular binary outcome, use a checkpoint trained on this outcome.

```bash
python -m oci.tabular_pfn.cli predict \
  --run-dir "$TABULAR_RUN" --context labeled.parquet --queries queries.parquet \
  --outcome-type binary --output risks.parquet \
  --ci-resamples 1000 --ci-level 0.95 --ci-seed 42
```

For a continuous outcome pass `--outcome-type continuous --outcome-col score`.
For a direct RMST model pass `--outcome-type rmst --horizon-days 365` with
`event_time` in days and `event_indicator` coded 1 for an event. The direct
model predicts a restricted mean at the selected horizon. The separate
log-hazard checkpoint has no interval option.

With `--context-size K`, the tabular model uses the selected K patients.
With `--cv-folds K`, each patient is evaluated against the other folds,
so a prediction uses about `N × (K−1)/K` labeled patients. The folds are
stratified on treatment alone and fixed across resamples. The split seed
(`--seed`) and bootstrap seed (`--ci-seed`) are separate. The output gives
the zero-based `cv_fold` and, with intervals, the exact `ci_context_size`.
At-risk counts refer to that row's training folds. The limits describe this
reduced sample size, and predictions from different folds share patients.

The multimodal model accepts the same three outcomes and interval options.
For example, to estimate the effect on a continuous score, run

```bash
python -m oci.longitudinal.multimodal_pfn predict \
  --run-dir "$MULTIMODAL_RUN" --context labeled.parquet --queries queries.parquet \
  --outcome-type continuous --outcome-col score --output scores.parquet \
  --device cuda --low-memory --ci-resamples 1000 --ci-level 0.95 --ci-seed 42
```

Each sampled patient brings their entire chart, baseline variables, treatment
and outcome. The multimodal model validates the original patient IDs and note
retention once. It reuses patient-specific text and temporal encodings, then
refits features that depend on the sampled cohort. Independent patients can
have identical records. Identity comes from the input IDs, never from
matching feature values.

### Survival at user-selected times

The [matched curve pilot](matched_survival_comparison.md) accepts any distinct positive
landmarks through 1,825 days, including points between the network's interval
edges. Input units and requested units can differ. The following command
asks for one month, nine months, 18 months and five years, using the study
convention of 365 days per year and 365/12 days per month.

```bash
python -m scripts.predict_survival_curves \
  --checkpoint "$NATIVE_CURVE_CHECKPOINT" \
  --context labeled.parquet --queries queries.parquet --features age stage \
  --time-unit days --landmark-unit months --landmarks 1 9 18 60 \
  --ci-resamples 1000 --ci-level 0.95 --ci-seed 42 --ci-simultaneous \
  --output curves.parquet
```

Use a saved `curve_rmst_only` or `curve_rmst_plus_nll` fit. Both contain
the trained backbone. A standalone [diagnostic head](survival_curve_pilot.md)
also needs its original `--backbone`. Replaying a recognized first-generation
checkpoint requires `--allow-historical` and retains its original limitations.

At 18 months the model integrates through day 547.5, using only the relevant
part of the interval containing that day. The same two curves supply all
requested landmarks in a draw. Adding landmarks preserves the pointwise
calculation. A simultaneous band can change when the time list changes.

Choose the time of interest before inspecting the predicted differences.
For a single prespecified time, read its pointwise limits. For a search
across a set of times, specify the whole set in one call and request
`--ci-simultaneous`. Choosing the largest apparent benefit and reporting
only its pointwise interval can overstate the evidence.

## Read the output

For each field below, the original point estimate remains in the file.
Append `_ci_lower` and `_ci_upper` to find its interval. The optional survival
bands use `_band_lower` and `_band_upper`.

| Target | Treatment 0 | Treatment 1 | Difference |
|---|---|---|---|
| Binary risk | `risk_control` | `risk_treated` | `risk_difference` |
| Continuous mean | `outcome_control` | `outcome_treated` | `treatment_effect` |
| Direct RMST | `rmst_control_days` | `rmst_treated_days` | `rmst_difference_days` |
| Survival at a landmark | `survival_0` | `survival_1` | `survival_difference_pp` |
| RMST through a landmark | `rmst_0_days` | `rmst_1_days` | `rmst_difference_days` |

Binary risks, risk differences and arm survival probabilities are fractions.
The curve's survival difference uses **percentage points**. Both RMST models
report days. For example, `survival_difference_pp_ci_upper` gives the upper
pointwise limit for survival benefit at the row's `horizon_days`.

* `ci_method` is `patient_lopo_stratified_percentile_sampling_variability`.
  The columns `ci_context_size`, `ci_resamples`, `ci_seed` and `ci_level`
  describe the inputs. The `ci_` prefix identifies the nominal interval.
  `band_method` appears when simultaneous bands are requested.
* With zero patients still under observation and event-free just before a
  landmark in one arm, the interval for that arm and both-arm contrasts is
  empty. The other arm can still have an interval. The curve outputs include
  counts and extrapolation flags. Direct RMST includes `ci_at_risk_control`
  and `ci_at_risk_treated`. Check these even when the bounds are present.
  Cohort-wide counts cannot establish support for the query profile.
  Support is assessed on the original cohort. When just one of 400 people
  in an arm remains at risk, about 37% of the resamples omit that person.
  The model then extrapolates in those draws. Treat such limits with caution.
* If both bootstrap percentiles coincide for a supported estimate, its bounds
  stay empty and `ci_degenerate` is true for that row. The other estimates
  keep their own bounds. Each split needs at least two context patients
  per treatment arm. A failed model fit stops the calculation with an error.
* `outside_overlap` in the scalar output signals a treatment propensity outside
  0.05 to 0.95. Investigate overlap, clinical comparability and censoring within
  relevant subgroups. The conditional effect may be poorly identified even
  with a small calculated interval.

## How the intervals are calculated

For each draw, sample patients with replacement separately within each
treatment arm, preserving arm counts. Keep the model weights and query
profiles fixed. Refit the preprocessing on the sampled cohort, condition
the model on those rows and predict both arms together. Calculate the effect inside
each draw. Shared estimation errors can cancel in a difference. Subtracting
the endpoints of two marginal intervals would lose that dependence.

When a patient appears several times in a resample, their frequency
contributes to the fitted model. The internal ridge tuning step leaves
**all copies of that patient** out together. This is leave-one-patient-out
cross-validation. Leaving out only one copy lets that patient's own outcome
predict itself. The change applies to the internal ridge fits. The overall
screening and prediction pipeline still learns from the sampled cohort.
Categorical support and text feature selection distinguish unique patients
from repeated draws of the same patient.

The pointwise limits are the empirical lower and upper tail quantiles of the
replicate estimates. For a nominal 95% level, these are 2.5% and 97.5%.
The histogram SDs exported by scalar models are a separate diagnostic. They
play no part in the bootstrap formula.

With `--ci-simultaneous`, each patient and each of the six curve quantities
gets a separate band over its supported, nondegenerate requested times.
Standardize deviations from the point prediction by the bootstrap SD at
each time. For each draw retain the minimum and maximum over times.
At the nominal 95% level the lower multiplier is the 2.5th percentile of
the minima, the upper multiplier the 97.5th percentile of the maxima.
Transform back at each time and clip to the feasible range. The band
contains the pointwise limits even for asymmetric distributions.
The adjustment covers the selected set of times in the resampling
calculation. It makes no joint claim across patients, quantities or
unrequested times, and cannot remove bias.
[Westling and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC11339859/)
explain the distinction between pointwise and uniform inference for
population survival curves. Their guarantees apply to their estimator.

The procedure conditions on the fitted network, features supplied by the
user and observed treatment counts. It assumes independent patient rows.
Related patients, repeated records and clustered sites can need a different
resampling unit. Model bias, hidden confounding, informative censoring,
unobserved follow-up, simulator mismatch and training instability can all
lead to poor coverage. See the [American Journal of Epidemiology discussion
of machine learning and causal inference](https://academic.oup.com/aje/article/192/9/1536/6322279).
These intervals address uncertainty in conditional averages. They cannot
establish an individual's two realized potential outcomes.

## Coverage in a controlled simulation

We repeated 24 randomized trials with 800 patients and two baseline
profiles. Each trial used the same true conditional means, fresh patients,
and 400 resamples within treatment. All patients who survived had complete
follow-up through five years. Each row shows how often a nominal 95%
interval contained its known target. The last column uses the same draws
with a simple empirical mean in each group and arm. This reference works
here because group membership is the only predictor and treatment is
randomized.

| Target | Profile | Truth | Mean PFN estimate | PFN coverage | Group mean coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Binary effect, percentage points | Higher risk | −25 | −15.2 | 4/24 | 23/24 |
| Binary effect, percentage points | Lower risk | 0 | −5.2 | 12/24 | 21/24 |
| Continuous effect | Higher risk | −6 | −4.15 | 7/24 | 24/24 |
| Continuous effect | Lower risk | 0 | −1.98 | 4/24 | 24/24 |
| Two-year RMST, treatment 0, days | Higher risk | 453.3 | 503.8 | 0/24 | 24/24 |
| Two-year RMST, treatment 1, days | Higher risk | 453.3 | 510.8 | 0/24 | 23/24 |
| Two-year RMST difference, days | Higher risk | 0 | 7.0 | 22/24 | 23/24 |

The average bootstrap standard error for the higher-risk binary effect was
3.8 percentage points. Across new patient samples the actual standard
deviation was 3.6 points. The error in the center was 9.8 points. This is
why a plausible estimate of sampling variability can still give very poor
coverage. For RMST, much of the error canceled on subtraction. Both arm
predictions need their own checks.

These results use the step 1,000 tabular PFN with patient-level deletion
in the ridge fits. With its separately trained diagnostic curve head,
the band for the higher-risk survival difference covered all eight requested
times in 10/24 trials. The group-mean band did so in 22/24. The band
contained every corresponding pointwise interval. Nesting alone gives
no coverage guarantee.

The trial count is small, and all 24 trials share one simple data-generating
mechanism. This check leaves coverage for other checkpoints, multimodal
inputs and clinical data open.

## Computation

Each split needs one original evaluation and one evaluation per resample.
A draw serves all query patients and times together. Increasing the number
of resamples reduces Monte Carlo noise and does not correct model bias.
Use a small run to test inputs. The implementation warns about very few
draws per tail. Check endpoint stability with a different bootstrap seed.

Storage for draws is approximately `8 × resamples × queries × 2` bytes for
a scalar endpoint. For curves multiply by twice the number of landmarks.
Arrays larger than 128 MiB use temporary file storage. Use a secure local
temporary directory with adequate space for sensitive data. Multimodal
runs also need host memory for patient encodings.

Python callers of `predict_tabular` and `predict_multimodal` can pass
`ci=BootstrapCI(resamples=1000, level=0.95, seed=42)` from
`oci.tabular_pfn.intervals`. The curve command uses `curve_intervals`
in `scripts.predict_survival_curves`. With pre-encoded matrices this function
holds the feature representation fixed unless given a context re-encoding
callback. The file-based commands refit their context transformations.
