# Review of the multi-outcome PFNs and synthetic validation pipeline

This responds to the December 16 audit of `a0c88fa..f00bfd5`. The finding identifiers below refer to that audit. All comparisons use synthetic studies. The validation exercises use the unsealed split. No sealed test results informed these changes.

## What changed for training

**Variable roles describe the equations.** A modifier changes the treatment coefficient on the source link scale, such as log odds, log hazard or the continuous outcome scale. When a binary generator instead specifies an additive risk difference, probit or complementary log-log link, the role refers to the coefficient in that equation before risk clipping. A variable can enter both treatment assignment and the treatment coefficient. A predictor that changes prognosis alone can change the absolute benefit without changing that coefficient. These are separate questions. The role head learns the structural roles and the effect head learns absolute patient benefit.

**For survival, the PFN predicts two restricted means and subtracts them.** The survival simulator supplies the two conditional expectations of time alive through the horizon, using analytic or numerical integration. Delayed, waning and crossing treatment effects are included alongside proportional hazards. A common hazard ratio is a simulation control. For example, multiplying the hazard by 0.61 for every patient can yield different gains in days for two patients with different baseline survival.

One component still uses a proportional hazards approximation. For patients censored early, a shared prognostic score and arm-specific Breslow curves help estimate remaining time. A poor score can distort that input, especially when dropout differs across arms or follow-up is sparse. The model also sees the observed times, event indicators and support summaries. The [RMST protocol](rmst_training_and_validation.md) describes an explicit failure example and distinguishes this feature from the separate Cox comparator.

### Checks on the Round 1 prior

Replaying the same seeds at context sizes 80, 1,260 and 20,000 produced 374 RMST studies. These measurements describe the sampled prior only.

| Diagnostic | Audited code | Revised code |
|---|---:|---:|
| Studies promoting baseline-only predictors to modifiers during RMST conversion | 238 | 0 |
| Studies with covariate-dependent censoring | 88 | 88 |
| Median within-study SD of the covariate term in the log dropout rate in those studies | 0.257 | 0.386 |
| Smallest within-study SD of that covariate term | 0.055 | 0.118 |
| Oracle arm targets clipped by the histogram, out of 95,744 | 0 | 0 |

The role error affected the auxiliary labels often enough to warrant fresh weights and optimizer state. Neither complete collapse of covariate censoring nor tail clipping appeared in this sample. The tabular simulator centers and scales observed features for dropout. New RMST grids have wider tails. The checkpoint records the grid setting. Older checkpoints retain the original grid.

## Findings and fixes

| Findings | Changes and limits |
|---|---|
| C1, M9, L2 | Method identities cover captured records, preprocessing, regularization and implementation files. A frozen result must agree with its recorded identity. Validation resume checks inputs, method settings, code and saved products before reuse. The cache and output trees must be disjoint. |
| C2, L6 | Delayed, referral and incomplete views discard the precomputed scalar table and its role hints because individual source times are unavailable. Text filtering tracks the most recent documented score and removes empty headers. A difference from the full reference can include the cost of losing these scalars. |
| H2, M6 | Context patients determine active feature blocks in live and cached reference methods. Both paths agree on vocabulary truncation, including tied frequencies at 20,000 terms. |
| H3–H5, M4, L1, L4 | Stream C reconstructs sparse measurements using pre-index events, retains source defaults for observable feeds and distinguishes unavailable measurements. Hint sampling checks context variation before and after random masking. Positive-only diagnoses indicate documented presence. A missing encounter denominator suppresses PRO completion. RMST metadata comes from the resulting study. |
| H1, H7, M3, M5 | The prior checks above cover censoring, roles and grid support. Both RMST projections participate in their intended gradient diagnostics. Overlapping baseline roles are retained when the treatment coefficient becomes constant. |
| H6, M2, L5 | A constant prediction scores zero correlation on a varying truth. With no eligible studies the correlation is undefined. Monitors report false heterogeneity on constant truths. The optional best-checkpoint rule averages errors relative to zero within endpoints, with an explicit absolute fallback for near-zero denominators. Round 1 uses the final checkpoint. |
| H8, M1 | The Cox and exponential comparators exclude a penalty that fails on any fold and try alternative valid refits in score order. Exhausting all candidates still raises an error. Stronger penalties, clipped missingness indicators and the continuous ridge R-learner are covered in the validation protocols. |
| H9, M8 | Confounding adjustments update interaction parameters together with main effects and limit saturation in low-event studies. Exports retain requested and realized effects, factual outcome scale and endpoint-specific descriptions. Paired null and constant-ratio controls cover all 30 design cells and prohibit role hints. |
| M7 | Profiles identify the source code and mixed endpoint configuration. They separate source-program checks from realized endpoint summaries. Reports distinguish missing measurements from small gaps and show matched monitor coverage. |
| M9, L3 | Stream C resume records tokenizer and encoder settings, verifies file digests, discards stale journal entries after a gap and checks writer ownership. Restore uses arrays, and failed writers release their files. |
| M10, L5 | Updated the longitudinal documentation, CLI and benchmark schema for history windows, feeds, presets, covariates and outcome descriptions. CPU workers limit numerical library threads. |

## Validation interpretation

### Round 1 validation programs

The reference runs covered 243 continuous, 243 RMST and 540 paired RMST contexts, with no skipped contexts. A second invocation verified saved results. They share nine programs with 1–11 observed covariates. The many context sizes and paired draws are dependent.

* In [continuous validation](continuous_training_and_validation.md), the ridge R-learner reduced average normalized error to 0.305 from 0.471 for arm-specific boosting. Predicting zero scored 0.301. Boosting ranked patients better on average and had a lower calibration slope.
* In [RMST validation](rmst_training_and_validation.md#interpreting-round-1), predicting zero achieved lower mean error than the reference methods at each horizon. The separate-arm Cox comparator produced an average within-study spread of 28.57 days on paired null controls. Its estimated shift in mean benefit between the two controls was close to the true shift. Agreement in the mean leaves individual calibration unresolved.

These results benchmark the reference methods. The new PFN needs its own measurements of error, ranking, calibration, false heterogeneity and censoring sensitivity, separated by endpoint and context size.

### Many covariates and few patients

The nine validation programs are too narrow to assess the regularization concern directly. A [separate synthetic stress test](../scripts/check_validation_regularization.py) crossed 50 and 200 context patients with 500 and 3,500 columns, six seeds per cell, 128 query patients and one treatment-assignment mechanism crossed with two treatment-effect regimes. Four continuous covariates drive prognosis, treatment and response. All columns after the first five have 1.5% missingness. Each draw includes a zero-effect control and a varying-effect version. The same covariates, treatments and underlying random draws are reused. Survival times are exponential and dropout depends on treatment and a measured prognostic covariate.

Each method used the same updated preprocessing and solver in both settings. The restricted penalty grids ended at 300 for Cox, 100 for exponential and 1,000 for ridge. The expanded grids reached 30,000 for survival and 100,000 for ridge. All 384 method fits returned finite predictions. Run `python -m scripts.check_validation_regularization` from the repository root to reproduce the per-study results.

| Method | Predicted SD under the null, restricted | Predicted SD under the null, expanded | RMSE on varying effects, restricted | RMSE on varying effects, expanded |
|---|---:|---:|---:|---:|
| Cox per arm, days | 25.35 | 4.28 | 61.89 | 44.66 |
| Exponential per arm, days | 31.29 | 7.28 | 66.88 | 46.81 |
| Ridge per arm, outcome units | 0.184 | 0.119 | 0.416 | 0.396 |
| Ridge R-learner, outcome units | 0.255 | 0.153 | 0.461 | 0.441 |

The entries average the within-study statistics over 24 draws for each condition. Stronger regularization reduced spurious variation in every comparator. The survival fits still struggled to estimate individual benefits. Predicting zero achieved 40.29 days RMSE on the varying-effect studies, compared with 44.66 for Cox. These small synthetic controls isolate the penalty grid and provide no estimate of performance on patient records.
