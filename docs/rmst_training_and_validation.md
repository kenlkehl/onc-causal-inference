# Restricted mean survival time for the oncology PFNs

Each multi-outcome preset trains one model across binary, continuous and time-to-event studies. The model shares learned parameters across studies and uses the outcome type to interpret each cohort.

The experimental survival target is **expected days gained through a prespecified horizon**. For overall survival with treatment initiation as day zero, 20 days at a 365-day horizon means an estimated 20 additional days alive during the first year for patients with this profile. The endpoint must describe one absorbing event. Competing risks, recurrent events and delayed entry need separate designs.

## Target and observations

For treatment arm `a` and horizon `h`, the oracle computes

```text
m_a(x, h) = E[min(T_a, h) | X = x] = integral of S_a(t | x) from 0 to h
benefit(x, h) = m_1(x, h) − m_0(x, h)
```

Positive benefit favors treatment. The oracle conditions on the simulator's full baseline state. Some settings hide part of that state from the model. The simulator stores both arm means and their difference as `true_y0`, `true_y1` and `true_ite`. It computes them before drawing observed follow-up. Each context patient supplies treatment, observed time `min(T, C, h)` and an event flag equal to one when `T <= C` and `T <= h`. A patient censored at day 60 contributes 60 days of known event-free follow-up. Their remaining survival through the horizon is unknown.

[The simulator](../causal_programs/rmst.py) samples exponential and Weibull proportional hazards and piecewise exponential hazards with delayed, waning or crossing effects. It integrates the piecewise curves analytically and the Weibull curves numerically. Training reuses round 1 pretreatment covariates and assignment, transforming the prognostic log odds and the treatment log-odds contrast into bounded log-hazard scores. Multimodal validation draws its own prognostic and treatment functions. Validation also varies change times and allows the baseline hazard to change at the breakpoint. Both use the same integration and observation code.

[The validation design](../benchmarks/rmst_validation.json) crosses 180, 365 and 730 days with the five event patterns and five follow-up processes. These cover complete observation to the horizon, staggered administrative cutoff, independent dropout, arm-dependent dropout and dropout depending on arm and baseline prognosis. Each three-draw block covers all horizons. A complete cycle covers 75 combinations. Shorter schedules sample a subset. Draws at different horizons generally represent different studies.

## Training and saved models

| Preset | Inputs and initialization |
|---|---|
| `SparseTabularCausalPFN` | Round 1 program library with target probabilities of 50% binary, 25% continuous and 25% RMST. Partial role hints are sampled with probability 50%. |
| `MultimodalTabularPFN` | Initializes from `artifacts/SparseTabularCausalPFN`. Applies the endpoint mixture to Streams A, B, C and tabular replay. Stream C expects `artifacts/rich_records_cache_mixed_rmst`. |

The model sees follow-up as a fraction of the horizon, an event flag, a horizon-reached flag, and a covariate-adjusted conditional remaining RMST (`rmst_conditional_working_time`) computed from leave-one-out Cox ridge risk scores plus arm-stratified Breslow survival curves. Round-1 univariate screening uses treatment-agnostic pooled Kaplan–Meier working times so screening cannot leak arm-specific differential censoring. The conditional working times remain unbiased under confounding, differential arm censoring, non-proportional arm hazards, and censoring conditionally independent given observed baseline covariates ($C \perp T \mid A, X_{\text{obs}}$). Arm-level censoring rates and at-risk-at-horizon fractions enter the final calibration head (`rmst_cal_proj`). The network learns the two oracle means and their contrast directly in fractions of the horizon (with ARD CATE supervision active on the covariate-adjusted working times). The prediction interface converts both means and posterior standard deviations to days. The day count sets the scale. There is no separate calendar-duration token or constraint that predictions across horizons form one survival curve.

A **training checkpoint** saves learned parameters, optimizer state and progress for a run. The round 1 binary checkpoint remains a reference for binary performance. The multi-outcome presets include an RMST outcome embedding and require a fresh training run and output directory. A preset or a file of oracle labels contains no trained weights. Start with fresh optimizer state when training is authorized. The two method lists expect `checkpoint.pt` in the corresponding preset-named run directories.

## Generate validation labels

Use a fresh destination for each command. The tabular command reads only already assigned round 1 validation programs through the rounds environment, including `OCI_HELDOUT_ORACLE_ROOT`. It uses an independent validation seed and leaves the ledger and binary bank unchanged.

```bash
python -m oci.evaluation.rmst_validation generate-tabular \
  --round-number 1 --output-root artifacts/round_01_rmst_validation
```

The multimodal command requires a finalized validation manifest and the matching saved patient worlds. It verifies the source, preserves patient IDs, records and query membership, and writes new assignments, follow-up, oracle labels and manifests. It uses the standard corpus draw schedule, excluding supplemental and program draws. The default design includes prestructured columns and disables role hints. It makes zero calls to note writers. Only pilot and validation arms are supported.

```bash
python -m heldout_bench.rmst \
  --source-root artifacts/heldout_2026-12-09 \
  --output-root artifacts/heldout_rmst
```

## Score validation

The [tabular](../benchmarks/rmst_tabular_methods.json) and [multimodal](../benchmarks/rmst_multimodal_methods.json) configurations include three baseline comparators: unadjusted arm Kaplan–Meier areas (`unadjusted_km`), an exposure-scaled CV-tuned exponential regression fitted separately per arm (`exponential_t`), and a CV-tuned L2-penalized arm-stratified Cox/Breslow conditional RMST T-learner (`cox_rmst_t`, the `primary_comparator`). Adjusted models clip standardized features to `[-10, 10]` and use structured inputs or the text feature stream. `cox_rmst_t` allows separate nonparametric baseline survival curves per arm and is consistent under non-proportional arm hazards and baseline covariate-dependent censoring. All baseline methods provide point predictions, falling back to the arm Kaplan–Meier area if an arm has no observed failures.

```bash
python -m oci.evaluation.rmst_validation score --references-only \
  --source tabular --input-root artifacts/round_01_rmst_validation \
  --output-root artifacts/rmst_tabular_references
python -m oci.evaluation.rmst_validation score --references-only \
  --source multimodal --input-root artifacts/heldout_rmst \
  --output-root artifacts/rmst_multimodal_references
```

Once trained weights are available, omit `--references-only` and choose new output roots. The runner freezes and checks prediction digests before reading oracle labels. `by_horizon_days.json` summarizes the configured methods on primary draws. Inspect `cate_rmse`, `ate_bias` and `risk_rmse` in days alongside rank correlation. `risk_rmse` combines the two arm-mean errors. `cohorts.jsonl` also includes diagnostic references, event pattern, censoring and numbers still at risk just before the horizon in each arm. Zero and oracle-constant references are diagnostics. The oracle constant uses hidden truth.

With trained weights, the tabular and multimodal prediction commands accept `--outcome-type rmst --horizon-days 365 --time-col event_time --event-col event_indicator` for follow-up in days. The output columns include `rmst_control_days`, `rmst_treated_days`, `rmst_difference_days` and `horizon_days`.

## Round 1 reference results

The December 15, 2026 validation run used nine tabular programs, one draw per horizon for each program, nine context sizes from 50 to 20,000 and 200 query patients per draw. All 243 cohorts passed the input checks. The table reports mean within-cohort CATE RMSE in days. These are reference methods only.

| Horizon | Cohorts | Arm Kaplan–Meier | Exponential regression by arm |
|---|---:|---:|---:|
| 180 days | 81 | 14.57 | 13.76 |
| 365 days | 81 | 52.62 | 45.37 |
| 730 days | 81 | 110.85 | 102.11 |

The 81 cohorts per horizon share nine underlying programs. Each horizon samples different event and censoring settings, so differences between rows cannot be attributed to the horizon alone. One 50-patient context with delayed effects and differential censoring had two control patients and zero treated patients at risk at 730 days. Both methods still produced a prediction there. Treat that estimate as extrapolation.

The tabular manifest SHA-256 was `0b6e7a48ccc74a0e17b3e31b01669c047766dca9c187b11d893715c72f107cb4`. The frozen prediction digest was `3649796665001c8a721fba3f88aeea0eec0dac0fdabab406054bad7cb5948b2b`.

## Before production

Check the encoder and cache provenance, assess gradient balance on a short distributed pilot, and inspect arm errors, calibration and support across censoring regimes. The Kaplan–Meier feature can be biased when censoring depends on prognosis within an arm. Limited support near the horizon can make predictions rely heavily on the prior. At-risk counts help diagnose this and cannot establish conditional support. Real-world causal interpretation also needs adequate confounding adjustment, treatment overlap and a defensible observation model. This implementation provides predictions only. It supplies no censoring-adjusted cohort inference or patient confidence intervals. See the [audit and evaluation checklist](multi_outcome_audit_and_rmst_plan_2026-12-15.md).
