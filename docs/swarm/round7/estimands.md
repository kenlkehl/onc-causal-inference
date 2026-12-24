# V3.5 targeting, intervals and sensitivity ranges

24 December 2026 · Independent checks on public source at `91291a49` and artificial examples. The three RMST corrections apply to both V3.5 settings. The original continuous interval and scoring examples below describe the source before separate repairs. No benchmark inputs or encoder weights were used.

## RMST sensitivity cells

**Shared V3.5 correction.** After a follow-up support failure, the optional standardized RMST sensitivity calculation used a matrix intended for subgroup screening. It converted missing values to zero and rounded each rescaled column to six decimals. As a result, a measured zero and a missing measurement could fall in a single cell with apparent observations in both arms. A similar collision occurred with two distinct measurements close to each other.

Take four groups of 20. Controls have values 0 and 1. Treated rows have values x and 1. Everyone in the control arm reaches a horizon of 10, and everyone in the treated arm withdraws at time 5. For x equal to a missing measurement or 0.0000001, the original reported two cells and a sensitivity range of [−5, 0]. Recoding x to 0.0001 gave three cells and [−6.25, 2.5]. In the three-cell calculation, each single-arm group accounts for a quarter of the context and its missing arm can range from 0 to 10. The remaining half contributes an effect range of [−5, 0]. The full empirical Manski range is [−7.5, 5] under all three encodings.

V3.5 now codes the supplied context support matrix before rounding and zero substitution. Each column's missing entries share a distinct level. Constant columns are ignored. The optional range requires at most 12 varying columns, at most four levels per column and at most 64 joint cells. The existing check for a learned follow-up group still applies. The change occurs after the support decision. It leaves the support screen, point suppression, empirical Manski bounds, scoring and legacy V3.4 inputs unchanged.

Exactness refers only to equality in the supplied support design. For histories this matrix contains summaries and may omit information. The standardized range still requires exchangeability and independent censoring within those cells. The empirical Manski range allows arbitrary unobserved potential outcomes in [0, H] and an early withdrawal at time t to have a factual value in [t, H]. Both ranges use the observed sample. Neither provides a population confidence level. Containing one simulated population truth and containing a prespecified compatible range remain separate checks.

The [12 regression checks](../../../tests/test_round7_rmst_sensitivity.py) cover V3.5, the V3.4 legacy behavior, changed units and treatment coding, missingness, nearly coincident values, cardinality limits and unchanged support decisions. The four end-to-end cases for the two colliding values and both treatment codings failed against the original estimator. All 12 checks pass after the correction.

## RMST hazard predictions

**Shared V3.5 correction.** The Breslow fit standardized each feature and clipped it at ±8 training SDs. Prediction applied a raw affine coefficient matrix and clipped the final log hazard. The raw coefficients could not reproduce the original feature clip.

For 400 rows with a binary indicator present only in row 0, let the first 100 rows have events at a quarter of the horizon and all others reach the horizon. With penalty 3 and a constant coefficient over time, the fitted row 0 hazard was 0.608758. The previous prediction for the same design row was 0.998867. The other rows agreed. This example isolates one Cox head.

V3.5 now stores the training center, scale and standardized coefficients at each fit. It reapplies the same transformation to validation and prediction rows for the proportional, time-varying, interaction and pooled censoring models. The earlier versions keep their previous coefficient format. The [seven Cox checks](../../../tests/test_round7_rmst_cox.py) include analytical prediction and baseline-hazard checks, singleton and chunked evaluation, sparse fallback and treatment reversal. One routing check forces all fitted Cox heads to contribute and excludes the tree candidate. This check confirms the paths run and does not measure fitted model selection.

## RMST targeting

Write w for a positive arm weight, η for the initial logit, and Y for the normalized factual pseudo-outcome. The weighted intercept score solves

    sum_observed w expit(η + ε) = sum_observed w Y.

The old code took a linear shift and clipped the result when the weighted mean lay within 0.000001 of either bound or outside the unit interval. Two observations with equal weights, initial predictions 0.2 and 0.8 and response 0.9999995 returned mean 0.84999975. The finite solution ε ≈ 15.2624 gives the requested mean. The mirror example with response 0.0000005 returned 0.15000025.

**Shared V3.5 correction.** For each RMST targeting call, sum wY and w(1−Y) separately over the arm. A positive mass on each side gives a strictly monotone interior equation. Solve the smaller tail on the log scale. The target logit minus the maximum and minimum observed offsets brackets the root. Reversing the tail changes the sign of the offsets and of the fitted shift. Apply the fitted shift to both observed and unobserved rows, then average over the full reference sample. This preserves the arm estimand and allows shifts beyond ±20.

At either endpoint use the constant limit. For a weighted pseudo-mean beyond [0, 1] this limit minimizes the absolute discrepancy within the bounded family. Preserve the discrepancy. The boundary flag records endpoints, impossible targets, shifts reaching the former limit or a material score discrepancy. A large finite shift alone does not imply infeasibility. The [16 targeting checks](../../../tests/test_round7_rmst_target.py) include both tails, the nearest floating-point value below one, the smallest positive subnormal, unequal weights, unclipped pseudo-outcomes, treatment reversal, and unchanged binary and continuous updates. An infeasible score still undermines an influence-function interpretation of the interval.

## Interval and weighting limits

- **Continuous units in the original source.** Repeat A = [0, 1, 0, 1] and Y = [−1, −1, 1, 1] + 0.5 A 25 times. Use arm regressions 0 and 0.5, weights 2, and five consecutive folds. Multiplying Y and both regressions by 0.000001 and undoing units preserved the ATE of 0.5 and the influence-function SE of 0.20101. Absolute variance and fourth-moment cutoffs changed the reported SE from 0.20101 to 1, the degrees of freedom from 98 to 4 and the interval from [0.1011, 0.8989] to [−2.2764, 3.2764].
- **Weight mass.** The continuous correction divides the weighted residual sum by the observed weight sum. The influence approximation uses unnormalized weights. For 20 treated rows with alternating outcomes ±1 and 380 controls with outcome 0, set both regressions to zero and the control weight to 1/0.95. Constant treated weights 5, 10, 20 and 40 leave the estimate at zero and the within-arm effective sample size at 20. The SEs are 0.0560, 0.1119, 0.2239 and 0.4478. Check the arm mass discrepancy, mean(Iw) − 1, as well as effective sample size. These manually perturbed weights illustrate sensitivity to inaccurate nuisance fits.
- **Rare outcomes.** With complete survival times equal to zero or the horizon, one survivor among 200 per arm yields an RMST SE of 0.00706 horizons. The equivalent binary indicator triggers the sparse floor and gives 0.01181. One early death per arm triggers both floors. The RMST rule checks for few early deaths or few resolved outcomes. It need not warn about rare survivors. The Wilson-based floor, fold dispersion and Student-t adjustment are heuristics.

## Scoring and diagnostics

The [component checks](estimand_checks.py) verify arm reversal, endpoint completions for empirical binary and RMST bounds, incomplete paired aggregation and conditional Monte Carlo SE. In a nine-cell independent event and withdrawal table with event-first ties, the expected pseudo-outcome was 0.7 with either model correct and 0.86625 with both supplied models wrong. Individual values exceeded one, as allowed.

In the original scorer, translating a balanced two-row table by 100 million could abort the drift identity assertion. Set both true and fitted means to the offset, Y one higher, e = 0.4, q = 0.3 and w to the corresponding inverse fitted probabilities. The pre-target augmented contrast is 20/21. Add the signed corrections to the arm contrast after subtraction to reduce cancellation. The check repeats the two-row table 16 times.

The general balance statistics use inverse fitted propensities. The population update uses calibrated Riesz weights when available. The original capped kernel balance diagnostic drew a separate subsample per arm in label order, so treatment reversal could change its subsample. With 64 alternating assignments, e = 0.5, x = sin(1.231 i) and a cap of 32, the reported kernel z score changed from −0.851 to −0.976. V3.5 now preserves the same subsample under reversal. See [the updated diagnostic checks](diagnostics.md). This read-only diagnostic does not affect the fitted estimate.

## Reproduction

Run these commands from the source root. The optional `--fit` exercise uses 180 constructed context rows, eight queries, five folds and one CPU fold worker. Both neural paths are disabled. The remaining examples call public components directly. For the historical continuous-unit check the script keeps the original interval behavior.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
~/thisenv/bin/python -m pytest --noconftest -p no:cacheprovider -q tests/test_round7_rmst_{cox,sensitivity,target}.py
~/thisenv/bin/python docs/swarm/round7/estimand_checks.py --fit
```

All 35 focused tests passed together in the isolated copy with the three RMST corrections. In the artificial five-fold example, reversing treatment while multiplying the horizon and times by eight gave a maximum discrepancy of 2.36 × 10⁻¹⁶ for the point estimate, SE and interval and 4.44 × 10⁻¹⁶ for query predictions after conversion. This joint perturbation is one numerical check. It provides no evidence about coverage or the performance of either method on a new study.

The coordinator reproduced the five-fold example after merging the changes. The [output](estimands.json) retains the legacy continuous cutoff illustration alongside the corrected scoring and reversal checks. The V3.5 interval repair and additional scale tests are in the [numerical repair log](repairs.md).
