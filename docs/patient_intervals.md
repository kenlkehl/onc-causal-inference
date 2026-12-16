# How uncertain is a prediction for one patient profile?

A conditional mean describes a group of patients with a particular baseline
profile. A binary outcome gives a probability. A continuous outcome gives a
mean in the original units. A survival study can ask how likely those patients
are to survive to a given time or how much time they are expected to live
through that time. Each comparison subtracts treatment 0 from treatment 1.

Pass `--ci-resamples 1000` to request **approximate, pointwise bootstrap
confidence intervals** for both arm estimates and for their difference. The
intervals describe how much the fitted prediction varies under repeated
sampling of the context cohort. The confidence level is nominal. Coverage
of the true effect depends on the estimator and the population. A narrow
interval can miss the true effect if the model systematically understates it.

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

Both tabular split modes also work. With `--context-size K`, resampling
uses the selected K rows. With `--cv-folds K`, each patient is evaluated
only against the other folds. The folds stay fixed throughout. The split
seed (`--seed`) and bootstrap seed (`--ci-seed`) control separate draws.

The multimodal model accepts the same three outcomes and interval options.
For example, to estimate the effect on a continuous score, run

```bash
python -m oci.longitudinal.multimodal_pfn predict \
  --run-dir "$MULTIMODAL_RUN" --context labeled.parquet --queries queries.parquet \
  --outcome-type continuous --outcome-col score --output scores.parquet \
  --device cuda --low-memory --ci-resamples 1000 --ci-level 0.95 --ci-seed 42
```

Each sampled patient brings their entire chart, baseline variables, treatment
and outcome. Frozen patient encodings are retained in host memory. The model
rebuilds the cohort features, including the structured-variable preprocessing
and any role hints, for each resampled cohort.

### Survival at user-selected times

The [curve pilot](survival_curve_pilot.md) accepts any distinct positive
landmarks through 1,825 days, including points between the network's interval
edges. Input units and requested units can differ. The following command
asks for one month, nine months, 18 months and five years, using the study
convention of 365 days per year and 365/12 days per month.

```bash
python -m scripts.predict_survival_curves \
  --backbone "$MIXED_CHECKPOINT" --checkpoint "$CURVE_HEAD" \
  --context labeled.parquet --queries queries.parquet --features age stage \
  --time-unit days --landmark-unit months --landmarks 1 9 18 60 \
  --ci-resamples 1000 --ci-level 0.95 --ci-seed 42 --ci-simultaneous \
  --output curves.parquet
```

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

* `ci_method`, `ci_resamples`, `ci_seed` and `ci_level` describe the calculation.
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

The pointwise limits are the empirical lower and upper tail quantiles of the
replicate estimates. For a nominal 95% level, these are 2.5% and 97.5%.
The histogram SDs exported by scalar models are a separate diagnostic. They
play no part in the bootstrap formula.

With `--ci-simultaneous`, each patient and each of the six curve quantities
gets a separate band over its supported, nondegenerate requested times. For
each replicate, take the maximum absolute deviation from the original
estimate, divided at each time by the bootstrap SD there. The chosen
quantile of these maxima multiplies each time's SD to give a radius around
the original estimate. Limits respect probability and RMST bounds. The
band targets coverage of the specified finite set of times as a family. It makes no
joint claim across different patients, quantities or unrequested times.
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

Treat the intervals as a sensitivity analysis until coverage has been
checked in the intended setting. In 24 simulated randomized trials with
800 patients each, the nominal 95% binary treatment-effect interval for
a higher-risk group covered its true difference of −25 percentage points
in 4 of 24 trials. The continuous effect was zero in the lower-risk
group, and its interval covered zero in 4 of 24. Resampling patients
reproduced the model’s tendency to shrink the gap between the groups.

Check both treatment arms as well as their difference. In the same trials,
the scalar RMST model overestimated both two-year means in the higher-risk
group on every trial, even with complete follow-up. Neither arm interval
covered the true mean in any trial. The interval for the difference
covered the true null in 22 of 24. For the curve pilot, a simultaneous
band for this group’s survival-probability difference covered the truth
at all eight requested times in 11 of 24 trials.

These checks used the step 1,000 tabular checkpoint, its separately
trained curve head and 400 resamples per study and outcome. The numbers
are specific to one two-profile simulation. Performance on other
checkpoints, multimodal data and clinical records remains unverified.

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
