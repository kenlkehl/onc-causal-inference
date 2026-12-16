# PFN review through ee75d7c

This review covers the 27 findings in Gemini’s December 16 audit of
`f00bfd5` through `ee75d7c`. The checks use synthetic studies and unsealed
development panels. The two central questions concern uncertainty for a
patient profile and the choice of survival prediction method.

* [Patient-level uncertainty](patient_intervals.md) explains the output,
  support limits, resampling calculation and measured coverage.
* [Matched survival experiment](matched_survival_comparison.md) describes the
  comparison, including the primary analysis and limits of its training budget.
* [Continuous validation](continuous_training_and_validation.md) presents the
  designated primary comparator, ridge and zero effect together.

The matched experiment completed all 12 fits. The two-year effect RMSE
difference between curve and direct multi-landmark regression was −0.74 days
(95% paired study interval −1.78 to +0.18). Both were worse than the starting
model, especially for individual differences. Production resumed from its own
checkpoint. The resampling experiment also found substantial undercoverage.
The patient outputs describe sampling variability and remain unsuitable as
calibrated intervals for individual causal effects.

## Patient-level uncertainty

| Finding | Disposition |
| --- | --- |
| C1 | The ridge solves group sampled rows by original patient ID. A patient sampled *m* times contributes *m* times to the loss and all copies leave together when tuning. Brute-force deletion tests cover both primal and dual solves. The rest of the PFN receives the expanded draw. |
| C2 | The command and output identify sampling variability. Resampling cannot establish causal coverage when a model shrinks effects, selects features, or relies on untestable assumptions. The coverage experiment repeats the same synthetic trials with the corrected estimator. |
| H1, H5 | The multimodal path validates unique patients and checks retention on the original cohort. It reuses patient-specific text and temporal embeddings. Repeated rows index that cache and all cohort-dependent transformations are refit. |
| H2 | The band uses separate tails of the minimum and maximum standardized deviation across supported times. It encloses each pointwise interval, including asymmetric intervals. The adjustment is per profile and quantity. |
| H3 | Explicit zero prior probabilities reject disabled endpoints, including aliases. The file commands check the checkpoint before expensive feature construction. A historical checkpoint without endpoint metadata cannot certify endpoint training. |
| H4 | Cross-validation assigns folds by treatment only. All training folds undergo support checks before any bootstrap work. Each prediction identifies its fold and each interval specifies the actual context size. At-risk counts refer to that context. |
| M1 | Sentence clustering includes patient multiplicities. Numeric templates and categorical support require distinct patients. Template ordering and the two-level reference category stay stable across draws. A constant resample has a neutral fallback. |
| M2 | Canonical IDs must be disjoint for resampling. Horizon support is checked in the original time units and unsupported requests skip prediction draws. |
| L1, L2 | Curve exports use a temporary file and an exclusive destination claim. Large bootstrap draws use patient tiles with explicit memory-map closure. |

## Survival experiments

| Finding | Disposition |
| --- | --- |
| C3 | The native head uses a single PFN pass plus a forward recurrent network over 28 intervals of local and arm-wide risk, exposure, event and censoring data. Earlier grid-edge outputs are insulated from later follow-up. A fractional time uses the estimated rate of its containing interval. |
| C4 | All four models receive identical capped context records. The timing experiment includes a 180-day cutoff and checks the same early outcome at longer observation cutoffs. A [standalone replay](../scripts/check_survival_timing.py) also covers the archived curve fits. |
| C5 | The native head learns patient similarity. The frozen diagnostic uses current risk-set effective sizes, exposure-weighted regression and risk-set-scaled penalties. Its screen uses first-interval risk and interaction scores and supports role hints. Historical replay retains the original features. |
| C6 | Three training streams each compare single-landmark RMST, multi-landmark RMST, curve with the same RMST loss, and curve with added factual likelihood. Data, initialization and per-study backbone gradient norm are matched. The likelihood weight uses measured gradients. The fraction of the numerical loss contributed by a term cannot establish its gradient influence. |
| H6 | The generator preserves exact nulls. Oracle supervision requires follow-up in each treatment arm, and extrapolation is scored separately. Variation metrics exclude essentially flat truths. The large-context panel contains 48 studies. Separate results cover hidden common causes and randomized treatment. |
| M5 | New training reads the recorded schedule or requires an explicit schedule for older checkpoints. The head has warmup, cosine decay and no weight decay on biases or normalization parameters. The prediction command checks implementation hashes and supports native fits and explicitly requested archived curve fits. |
| L3 | A patient who reaches the final horizon event-free contributes exposure through it. Administrative completion does not count as an early dropout. |

## Generation, evaluation and reporting

| Finding | Disposition |
| --- | --- |
| H7 | Streams B and C use a common visible utilization measure, centered and scaled on the context. A patient with zero notes is included in the same distribution. The fallback uses only visible structured events. This changes simulated censoring when episodes are sampled, with no need to regenerate notes. |
| H8 | Validation records and rechecks checkpoint, backbone and specification hashes recursively. A completed resume checks bytes without loading the model or rebuilding cohorts. The current documentation-shift class inherits top-level hashes. Nested baselines and wrappers are covered as well. |
| M3 | Missing feeds produce missing counts and recencies. A fully observed patient with no encounters has a defined PRO completion denominator. With partial capture an ED encounter alone cannot establish outpatient availability. |
| M4 | Library profiling hashes the six cited modules and additional dependencies that affect observed records. An import test includes lazy and relative imports. Affected profiles need regeneration before reuse. |
| M6 | All eight legacy generators retain the structural role vector under a constant coefficient. Conversion uses it to distinguish baseline risk predictors, confounders and instruments, including after feature permutation and missingness. |
| M7 | Boosting remains the prespecified primary for continuous outcomes. The command and reports show ridge R and zero effect alongside it. Diagnostics compare normalized error on paired cohorts, preserving the original patient-world clusters. |
| M8 | The regularization experiment uses one assignment law crossed with two treatment-effect regimes. Multimodal run metadata records the effective prior. A legacy pooled score needs evidence of binary-only training to enter the binary comparison. |
| L4 | Constant censoring inputs score zero. Configuration, label columns, output IDs, fold IDs and at-risk counts are validated. Inference uses checked times, preserves explicit draw labels and selects the integration rule by arm size so duplicate times cannot switch this rule. |
| L5 | Secondary monitors use scale-aware flat-truth handling, treat collapsed predictions on varying truths as zero correlation, and report no correlation when no varying truth is available. |
