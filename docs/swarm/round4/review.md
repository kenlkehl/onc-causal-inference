# Round 4 independent source review of bf06c950

## Reproduced defects and repairs

- **Nested calibration.** With a fixed three-way split of 90 rows, the complement of fold 0 had 12 treated and 48 controls. Changing only assignments in fold 0 left its fitted propensity vector exactly unchanged, but shifted its first calibrated treated weight from 1.01333333 to 1.01504928. The Tan fitting code reapplied clipping based on treatment prevalence in the whole outer training set. The repair passes the already computed complement-specific floor into each nested fit, including the inverse-propensity fallback. The outer fit still uses the full outer training floor. The repaired validation weights match exactly under this perturbation. The fold identities are fixed for this comparison.
- **Tied event and censoring times.** With 12 events and 12 withdrawals all at 0.55 of the horizon, the wall screen reported censoring survival 0.5 while the bounds calculation reported 0. A shared reverse Kaplan–Meier curve now removes events before withdrawals at the same time, handles time-zero withdrawals, and counts each exact tie once. The event curve also includes events at zero. With 24 events and 24 withdrawals at 0.55, the repaired screen detects the loss of support and reports 55 of 100 days.
- **Marginal supported horizon.** If one arm lost follow-up at day 55, had no conditional subgroup flagged, and only 0, 1 or 4 of 20 reached day 100, the pipeline abstained yet reported day 100 as supported. The diagnostic now limits the horizon by the arm-specific censoring survival and at-risk thresholds. The count rule applies only after the first withdrawal. Conditional failures can shorten that horizon further.
- **Query support.** New prespecified strata were missing from all loops over context labels. A query now gets a follow-up warning if its stratum is absent from context. Its treatment support flag requires both arms to have been observed there, including in cells below context materiality thresholds. The query labels do not enter population decisions or model fits. Changing those labels in the regression test leaves ATE and query contrasts identical.
- **Poisson diagnostics.** The screen used 1 as a shortcut when count was at most the null mean, and 0 for small positive means. These differed from the reported tail probabilities. The below-mean shortcut was conservative for the screening decision. Direct survival-tail evaluation gives 0.59399415 for a count and mean of 2, and preserves positive tails for tiny positive means. The adaptive cross-fitted wall screen remains a heuristic.

## Centered tensor review

The optional developer change fits the structured and text kernel means on the same training rows with notes separately for all and novel text. It projects each query against training means, centers the product, and reuses the fitted axes for both arm signs. The option propagates to the nested propensity candidates and pooled outcome fits. The RMST support model does not opt in. I flagged the risk of splitting a tied eigenspace at the signed interaction cutoff. The developer implemented a retreat to the nearest complete prefix and added a permutation regression. The underlying general-rank truncation and coordinate clipping still do not guarantee universal row-order invariance. No performance improvement follows from source review alone.

## Checks

- All 10 focused regressions in `tests/test_swarm_support_r4.py` passed.
- Seven existing regressions passed in `tests/test_unified_v35.py` covering target-population mass and query flags, smooth censoring and abrupt walls, prespecified small cells and early mortality, Poisson probabilities, inner-fold isolation, calibration invariances, and within-arm effective sample size.
- In direct before/after checks with fixed clipping and 0, 3, 30, 80, 150 and 180 rows, both validation and inner weights, stack coefficients and ESS were exactly equal.
- The integration patch applied cleanly in a dry run against the developer's two changed source files.

All checks used local code and unit fixtures. No external data, held-out benchmark, or benchmark results were used.
