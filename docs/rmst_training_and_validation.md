# Restricted mean survival time for the oncology PFNs

Each multi-outcome preset trains one model across binary, continuous and time-to-event studies. The model shares learned parameters across studies and uses the outcome type to interpret each cohort.

The experimental survival target is **expected days gained through a prespecified horizon**. For overall survival with treatment initiation as day zero, 20 days at a 365-day horizon means an estimated 20 additional days alive during the first year for patients with this profile. The endpoint must describe one absorbing event. Competing risks, recurrent events and delayed entry need separate designs.

**Does prediction assume proportional hazards?** The network directly predicts two restricted means at the requested horizon and subtracts them. It learns from simulations that include delayed effects, waning effects and crossing survival curves. A single difference in days cannot identify a curve shape or tell us when a benefit occurs. A Cox proportional hazards approximation enters one part of the input processing. When follow-up ends early, the model estimates remaining time using a shared prognostic score and a separate baseline curve in each arm. This can introduce error when a predictor’s effect changes with time or differs by arm. Simulations supply the exact restricted means used as training targets.

The [matched tabular pilot](matched_survival_comparison.md) evaluates survival curves for each treatment over five years and integrates each curve through any requested landmark in that range. One fit adds an event likelihood using recorded follow-up through censoring. The multi-outcome presets described here retain their direct RMST objective.

## Target and observations

For treatment arm `a` and horizon `h`, the oracle computes

```text
m_a(x, h) = E[min(T_a, h) | X = x] = integral of S_a(t | x) from 0 to h
benefit(x, h) = m_1(x, h) − m_0(x, h)
```

Positive benefit favors treatment. The oracle conditions on the simulator's full baseline state. Some settings hide part of that state from the model. The simulator stores both arm means and their difference as `true_y0`, `true_y1` and `true_ite`. It computes them before drawing observed follow-up. Each context patient supplies treatment, observed time `min(T, C, h)` and an event flag equal to one when `T <= C` and `T <= h`. A patient censored at day 60 contributes 60 days of known event-free follow-up. Their remaining survival through the horizon is unknown.

[The simulator](../causal_programs/rmst.py) samples exponential and Weibull proportional hazards and piecewise exponential hazards with delayed, waning or crossing effects. It integrates the piecewise curves analytically and the Weibull curves numerically. Training reuses round 1 pretreatment covariates and assignment, transforming baseline risk and the simulator’s treatment coefficient into bounded log-hazard scores. For a binary source the coefficient comes from the treatment equation before risk clipping. A fixed scale factor converts it to logit-sized units using the derivative at control risk 0.5. This keeps the coefficient independent of a patient’s baseline risk when the source equation specifies a constant treatment effect. Multimodal validation draws its own prognostic and treatment functions. Validation also varies change times and allows the baseline hazard to change at the breakpoint. Both use the same integration and observation code.

For the training prior, programs with exactly equal arm means keep a zero effect. For source studies marked as having a homogeneous effect with a nonzero contrast, a fair coin chooses between an exact zero and a common nonzero log-hazard shift with random sign and magnitude from 0.15 to 0.80. Under exponential and Weibull hazards this gives a constant hazard ratio. Under piecewise laws the same shift applies across patients within each time segment, with the specified temporal pattern. Baseline prognosis can change the number of days gained even when all patients have the same hazard ratio. Each draw measures heterogeneity and the null flag in days. Variable roles describe the equations. A prognostic variable earns a modifier label only if it also enters the treatment coefficient. For a common coefficient, overlapping predictors retain their assignment and prognostic roles.

“Common” describes variation across patients. “Proportional” describes constancy over time for a given patient. In a Round 1 prior check, 96 of 374 simulated survival studies had zero treatment effect. The 278 remaining studies split as follows.

| Hazard ratio between treatments | Constant over time | Varies over time |
|---|---:|---:|
| Common across patients | 12 | 25 |
| Varies across patients | 99 | 142 |

For example, if treatment has no effect before day 120 and halves every patient's hazard thereafter, its hazard ratio is common across patients and varies over time. A common ratio still allows patients to have different baseline hazards. The counts come from the [audit sample](audit_response_2026-12-16.md#checks-on-the-round-1-prior) at three context sizes.

Covariate-dependent dropout uses up to four observed baseline features after centering and scaling, with missing measurements contributing zero. Synthetic training calibrates the scores when constructing the study. Tabular validation calibrates them on 1,024 independent patients from the same program and aligns columns by name. For record-based training, the dropout score uses the log of one plus the retained note count, with zero notes counted as zero. Stream B uses the total number of visible structured events on the same log scale if notes are disabled. Streams B and C can use this fallback when note counts are constant across the context and structured events are visible. All patients in a study share one measure, centered and scaled on the context. A constant measure contributes zero. These rules affect simulated follow-up during sampling. They require no change to the underlying charts.

[The validation design](../benchmarks/rmst_validation.json) crosses 180, 365 and 730 days with the five event patterns and five follow-up processes. These cover complete observation to the horizon, staggered administrative cutoff, independent dropout, arm-dependent dropout and dropout depending on arm and recorded baseline features. Each three-draw block covers all horizons. A complete cycle covers 75 combinations. Shorter schedules sample a subset. Draws at different horizons generally represent different studies.

## Training and saved models

| Preset | Inputs and initialization |
|---|---|
| `SparseTabularCausalPFN` | Round 1 program library with target probabilities of 50% binary, 25% continuous and 25% RMST. Partial role hints are sampled with probability 50%. |
| `MultimodalTabularPFN` | Initializes from `artifacts/SparseTabularCausalPFN`. Applies the endpoint mixture to Streams A, B, C and tabular replay. Stream C expects `artifacts/rich_records_cache_mixed_rmst`. |

The model sees follow-up as a fraction of the horizon, event status and whether follow-up reached the horizon. It uses a pooled Kaplan–Meier summary when screening columns. A ridge model then produces working log-hazard scores using one Cox update with a leave-one-out ridge calculation. The two arms share the score and have separate Breslow baseline curves. For early censoring the model uses the area under the fitted conditional survival curve after the censoring time to estimate the remaining time. Screening, tuning and baseline estimation use the context. The procedure does not cross-fit the full pipeline.

The resulting time is an input feature. Conditional independence of event and censoring times alone cannot guarantee accurate imputation. A shared risk score may miss time-varying effects or treatment interactions. In a [randomized synthetic example](../tests/test_rmst.py) with 100,000 patients, a delayed interaction started at day 90. A score correct for controls missed the interaction. Only 0.02% of one treated subgroup reached day 365 and mean imputed time exceeded the subgroup truth by 89 days. This example measures the working feature before PFN training. For background, see [Modeling restricted mean survival time under general censoring mechanisms](https://pmc.ncbi.nlm.nih.gov/articles/PMC5565738/).

For each arm the RMST histogram retains its central resolution within four logit units of the context estimate. Its two tails extend to at least −7 and +7 logits, so a high-survival arm can still represent a patient with poor prognosis. The checkpoint stores the grid setting.

The calibration head receives each arm’s early censoring rate and fraction at risk at the horizon. The network learns the two oracle means and their contrast in fractions of the horizon. The auxiliary treatment-effect loss also uses the oracle contrast. The output reports both arm means, their difference and arm-level distribution standard deviations in days. The standard deviations describe model spread and have no coverage guarantee. The day count sets the scale. There is no separate calendar-duration token or constraint that predictions across horizons form one survival curve.

A **training checkpoint** saves learned parameters, optimizer state and progress for a run. The round 1 binary checkpoint remains a reference for binary performance. The multi-outcome presets include an RMST outcome embedding and require a fresh training run and output directory. A preset or a file of oracle labels contains no trained weights. Start with fresh optimizer state when training is authorized. The two method lists expect `checkpoint.pt` in the corresponding preset-named run directories.

### Reading training monitors

For a mixed run, compare `norm_cate_rmse` with `norm_zero_cate_rmse` and
`norm_arm_mean_cate_rmse` on the same studies. These pool squared errors after expressing
binary effects as risk differences, continuous effects in context outcome standard deviations
and RMST effects as fractions of each horizon. The raw pooled `cate_rmse` field combines
different units and serves only for log compatibility. Use the endpoint summaries for
clinical interpretation.

When selecting a best checkpoint, the score `macro_relative_cate_rmse` gives each endpoint equal weight. For each endpoint, average the mean squared errors of individual studies equally, then take the square root. Divide this error by the error of a zero-effect predictor calculated the same way. A score below 1 beats zero on average when all denominators are usable. If an entire endpoint has a zero-predictor error of 0.0001 or less, use its normalized absolute RMSE and mark the relative value undefined. The monitor logs the denominator for each endpoint. Resuming a checkpoint retains its original selection rule. The round 1 preset uses the final checkpoint for evaluation.

For RMST, `cate_rmse_days` converts each study's error to days before pooling.
`mean_true_ite_sd_days` and `mean_pred_ite_sd_days` average the within-study standard
deviations of true and predicted benefit across query patients. Look at each horizon
in `by_rmst_horizon_days` because longer horizons can contribute larger absolute errors.
In tabular training logs the corresponding keys start with `eval_by_outcome/rmst/`
and `eval_by_rmst_horizon_days/`. Some checkpoints retain only normalized monitor
values and endpoint summaries. The validation commands report errors in days from
the original exported labels.

For each endpoint and horizon, `varying_effect_studies` counts studies that can
support a within-study correlation. The shared evaluation rules use a true effect
SD above 0.0001 in the endpoint's normalized units. Mean correlation gives equal
weight to each such study. A nearly constant prediction scores zero when the
true effect varies. When no studies qualify, correlation and pooled heterogeneity
skill are undefined. Their values are null in the nested summaries and the
numeric training log omits those keys. `constant_effect_studies` counts the
remaining studies. On these controls, `false_het_sd` measures mean within-study
spread in predicted benefit. `norm_false_het_sd` reports it in normalized units
and `false_het_sd_days` reports RMST spread in days. Smaller values indicate less
spurious variation. Use `measured_within_r` to combine studies with measurable
variation across endpoints. The tabular `within_study_cate_pearson` also
reports the separate structural grouping.

## Generate validation labels

Use a fresh destination for each command. The tabular command reads only already assigned round 1 validation programs through the rounds environment, including `OCI_HELDOUT_ORACLE_ROOT`. It uses an independent validation seed and leaves the ledger and binary bank unchanged.

```bash
python -m oci.evaluation.rmst_validation generate-tabular \
  --round-number 1 --output-root artifacts/round_01_validation_structural_20261216/rmst
```

The multimodal command requires a finalized validation manifest and the matching saved patient worlds. It verifies the source, preserves patient IDs, records and query membership, and writes new assignments, follow-up, oracle labels and manifests. It uses the standard corpus draw schedule, excluding supplemental and program draws. The default design includes prestructured columns and disables role hints. It makes zero calls to note writers. Only pilot and validation arms are supported.

```bash
python -m heldout_bench.rmst \
  --source-root artifacts/heldout_2026-12-09 \
  --output-root artifacts/heldout_rmst --jobs 3 --resume
```

## Score validation

The [tabular](../benchmarks/rmst_tabular_methods.json) and [multimodal](../benchmarks/rmst_multimodal_methods.json) configurations compare the PFN with Kaplan–Meier areas in each arm, exponential regression and Cox regression. The primary comparator (`cox_rmst_t`) fits separate Cox models to the two arms, so the treatment hazard ratio can change over time. Each arm assumes time-constant log hazard coefficients and uses a Breslow baseline. Conditional prediction depends on support, appropriate covariate modeling and conditionally independent censoring.

Both regression comparators clip standardized features to [−10, 10] and tune regularization up to 30,000. A penalty must succeed on every fold. If the best refit fails, the runner tries the other candidates in score order. An arm without events or covariates uses its Kaplan–Meier area. The PFN has its own [prediction procedure](#training-and-saved-models).

```bash
python -m oci.evaluation.rmst_validation score --references-only \
  --source tabular --input-root artifacts/round_01_validation_structural_20261216/rmst \
  --output-root artifacts/round_01_validation_structural_20261216/scores/rmst
python -m oci.evaluation.rmst_validation score --references-only \
  --source multimodal --input-root artifacts/heldout_rmst \
  --output-root artifacts/rmst_multimodal_references --jobs 3 --resume \
  --feature-cache artifacts/validation_reference_features
```

Rerun either command with `--resume` after an interruption. Label generation rechecks the source manifest, patient worlds, design and code, then verifies the files in each completed corpus. It repeats unfinished corpora without contacting a writer. Keep the hidden `.relabel-validation` directory beside the exported arm. Scoring checks its input and method settings, code and bootstrap size before reusing predictions. Choose a fresh destination when those inputs change.

`--jobs` controls the number of simultaneous label workers or CPU reference fits. Workers can each hold a large patient table in memory. Reduce this value if memory is tight and limit BLAS and OpenMP to one thread per worker. PFN methods run one at a time.

For the adjusted reference methods, both endpoint commands can use the same optional `--feature-cache` directory on a fast disk. It stores per-patient word and phrase counts, numeric observations and structured summaries from unsealed synthetic inputs. Each cohort selects its terms and numeric keys, fits TF-IDF, reduces the text dimensions and fits the tabular transformations using the context patients. The cache reuses fitted features only for identical records, structured inputs and ordered context and query IDs. Treatments and outcomes are read separately for each study. The PFNs read their original inputs. A cache can be rebuilt from the source exports.

Once trained weights are available, omit `--references-only` and choose new output roots. The runner freezes and checks prediction digests before reading oracle labels. `by_horizon_days.json` summarizes the configured methods on primary draws. Inspect `cate_rmse`, `ate_bias` and `risk_rmse` in days alongside rank correlation. `risk_rmse` combines the two arm-mean errors. `cohorts.jsonl` also includes diagnostic references, event pattern, hazard effect structure, query-effect standard deviation in days, censoring and arm-specific counts and fractions reaching the horizon. Zero and oracle-constant references are diagnostics. The oracle constant uses hidden truth.

With trained weights, the tabular and multimodal prediction commands accept `--outcome-type rmst --horizon-days 365 --time-col event_time --event-col event_indicator` for follow-up in days. The `survival` option and its aliases `time_to_event`, `tte` and `cox` select a separate log hazard ratio estimator. The mixed preset trains its time-to-event examples on RMST only. The checkpoint loaders check the recorded training target when available and reject a mismatch. Raw weights without that metadata cannot provide this check. The RMST output columns include `rmst_control_days`, `rmst_treated_days`, `rmst_difference_days`, `rmst_control_sd_days`, `rmst_treated_sd_days` and `horizon_days`.

## Interpreting Round 1

The Round 1 unsealed reference run uses the version 2 observation laws. The tables below report reference estimators only. The nine assigned programs have 1–11 observed columns. This experiment tests small covariate sets. The table gives mean within-cohort CATE RMSE in days. Each cohort has 200 query patients. Contexts range from 50 to 20,000 patients.

| Horizon | Cohorts | Zero effect | Arm Kaplan–Meier | Arm exponential regression | Arm Cox regression |
|---|---:|---:|---:|---:|---:|
| 180 days | 81 | 6.41 | 14.23 | 12.21 | 12.06 |
| 365 days | 81 | 20.63 | 53.40 | 39.35 | 40.35 |
| 730 days | 81 | 45.63 | 116.24 | 85.76 | 84.18 |

The tabular manifest SHA-256 was `72706641deaed141bc9a8458723c52f20d529abf0a9b1b1e4c35096f5afe4a40`. The frozen prediction digest was `1182a00512fdea9c42bc9b9e670f9b22aa6282a384d8211c5f89e07faba4c59b`. One cohort had no follow-up through its horizon in at least one arm. The 27 draws included three exact zeros and 24 varying hazard effects.

Predicting zero effect gives the lowest mean RMSE at each horizon in this bank. At 50 patients, mean Cox error divided by the horizon is 0.162. At 20,000 it is 0.054, close to the zero benchmark of 0.052. Over those same sizes the median calibration slope rises from 0.043 to 0.751. Compare the PFN against zero as well as the arm-specific models.

The 81 tabular cohorts per horizon share nine underlying programs. Each horizon samples different event and censoring settings, so differences between horizons cannot be attributed to follow-up duration alone. Treat predictions beyond observed support as extrapolations. Compare each method against the other methods on the same validation manifest and design version.

## Paired hazard-ratio controls

[This separate validation experiment](../benchmarks/rmst_paired_validation.json) asks whether an estimator invents heterogeneity under a true null or misses it under a constant hazard ratio. It pairs two versions of each proportional-hazards study. The same patients have the same baseline hazards, treatment assignments, random draws for event times and censoring, and query membership. Control-arm observations agree exactly. One version specifies zero treatment effect. The other multiplies every treated patient's hazard by `exp(−0.5)`, about 0.61. This specifies a common treatment hazard ratio across patients. Their baseline hazards, survival probabilities and absolute gains in days can differ. This constraint belongs to the controlled simulation. The PFN receives no value for the hazard ratio.

```bash
python -m oci.evaluation.rmst_validation generate-tabular \
  --round-number 1 --config-path benchmarks/rmst_paired_validation.json \
  --output-root artifacts/round_01_validation_structural_20261216/rmst_paired
python -m oci.evaluation.rmst_validation score --references-only \
  --source tabular --input-root artifacts/round_01_validation_structural_20261216/rmst_paired \
  --output-root artifacts/round_01_validation_structural_20261216/scores/rmst_paired
```

Round 1 covers all 30 combinations of horizon, event law and censoring pattern across nine programs. Each pair contributes two studies, nine context sizes and 200 query patients, giving 540 scored cohorts. The within-study standard deviation of true gains was zero in every null study. For the constant nonzero hazard ratio it ranged from 2.69 to 27.73 days, with a median of 10.46 days.

| Method | Mean RMSE, zero effect | Mean predicted SD, zero effect | Mean RMSE, HR 0.61 | Median slope, HR 0.61 |
|---|---:|---:|---:|---:|
| Zero effect | 0.00 | 0.00 | 38.44 | — |
| Kaplan–Meier per arm | 54.75 | 0.00 | 53.09 | — |
| Exponential per arm | 40.05 | 29.94 | 38.63 | 0.251 |
| Cox per arm | 39.16 | 28.57 | 38.13 | 0.251 |

Errors and standard deviations are in days. Each cohort has equal weight. The calibration slope regresses true gains on predicted gains with an intercept within a cohort where both vary. The low slopes and large predicted spread on null studies illustrate why we check calibration alongside ranking. In four contexts per condition, one arm had no patient observed through the horizon. Retain these cases and flag the required extrapolation.

The paired diagnostic subtracts the predicted average effect in the null study from the predicted average effect in its matched nonzero study. It compares that change with the true change for the same query patients. Across 270 matched contexts the true change averaged 35.87 days. The separate-arm Cox comparator estimated 36.59 days on average with a 10.72-day RMSE across pairs and context sizes. This illustrates how a method can recover an average contrast while overstating individual differences.

`by_horizon_days.json` separates the controlled hazard ratios within each horizon. `diagnostics.json` records matched changes, constant predictions on heterogeneous studies, zero-effect benchmarks, and counts of cohorts lacking arm support at the horizon. The repeated contexts and shared programs make these descriptive comparisons dependent. See the [continuous validation protocol](continuous_training_and_validation.md) for related checks.

## Before production

Check the encoder and cache provenance, assess gradient balance on a short distributed pilot, and inspect arm errors, calibration and support across censoring regimes. The Kaplan–Meier feature can be biased when censoring depends on prognosis within an arm. Limited support near the horizon can make predictions rely heavily on the prior. At-risk counts help diagnose this and cannot establish conditional support. Real-world causal interpretation also needs adequate confounding adjustment, treatment overlap and a defensible observation model. This implementation provides predictions only. It supplies no censoring-adjusted cohort inference or patient confidence intervals. See the [audit and evaluation checklist](multi_outcome_audit_and_rmst_plan_2026-12-15.md).
