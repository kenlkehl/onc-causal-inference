# Explaining a missed population effect

24 December 2026 · Secondary diagnostics fixed before disclosure · Synthetic studies

**Use case.** An ATE interval can miss zero with the heterogeneity gate closed. A model can produce apparent effect variation while its average estimate looks good. We predefine two diagnostics for those cases. Neither selects a method. Both are read-only operations on the saved out-of-fold arrays, in the original outcome units. See the [scorer](../../../scripts/swarm/round7_score.py) and [theory review](theory.md).

## 1. Split the population ATE error

On row i and arm a, write p for its true probability, w for the stored arm weight bounded to [1, 50], I for the arm indicator, μ for the true arm mean and m for its initial held-out estimate. Use the same weights as the V3.5 Riesz targeting step. For a binary or continuous observed outcome Y,

    m + Iw(Y−m) − μ
      = (1−pw)(m−μ) + (p−I)w(m−μ) + Iw(Y−μ).

This is an identity on the actual rows. The scorer checks it before summarizing. Average each arm and take treated minus control. The fitted ATE minus the population target equals the sum of the following five signed terms.

| CSV column | Meaning |
|---|---|
| `context_mix` | Mean true conditional contrast in the context sample minus the population effect |
| `weight_product` | Error in the initial outcome prediction multiplied by the Riesz weight discrepancy, (1−pw)(m−μ) |
| `assignment_residual` | Effect of the realized assignment indicator in the prediction-error term |
| `outcome_residual` | Realized outcome minus its true arm mean, weighted in its observed arm |
| `targeting_difference` | Actual ATE minus the pre-targeting augmented inverse probability weighted estimate |

The mean initial arm contrast is `pre_plugin`. The unnormalized augmented estimate is `pre_aipw`. The target update uses a normalized residual or bounded tilt, so a nonzero final difference is expected. For comparison `inverse_product` substitutes the uncapped inverse of the fitted assignment probability for w in the product term only. Its sign can differ from the Riesz result. It is excluded from the five-term identity and **does not** estimate the effect of retraining with different weights.

## 2. Examine a possible source of false variation

Let e denote the true treatment probability and q denote its estimate. At a fixed X, the conditional minimizer of the unpenalized squared residual loss with response Y−[(1−q)m₀+qm₁] and regressor A−q differs from the true contrast by

    (q−e) [(1−q)(m₀−μ₀) + q(m₁−μ₁)] / [e(1−e) + (e−q)²].

The context mean and SD are `r_loss_drift` and `r_loss_drift_sd`. Either exact arm regressions or an exact propensity eliminate this term. The actual model uses restrictions, sample splitting, regularization, candidate-specific pilots and selection. This formula does not describe its realized bias. Slopes and correlations in the main scorer instead compare deployed predictions and query truth directly.

## Limits

The diagnostics require oracle context arm means and treatment probabilities, measured at the relevant information level. Check this interpretation against the generator. Omit the decomposition when those quantities are missing, an estimate is suppressed, a design is structurally unsupported or a survival pseudo-outcome would be needed. Each out-of-fold array can differ by fitting complement. The decomposition is signed and terms can cancel. Realized terms need not be uncorrelated or mean zero, especially when training partitions overlap. Do not attribute a change to one component of a bundle or interpret an individual residual as a causal explanation. The diagnostics do not affect release, pairing, switching or primary estimands.

## Numerical check

Accumulate the two signed residual corrections separately from the difference in initial arm predictions. With alternating arms, a common initial and true mean of 10⁸, a residual of one, e = .4 and q = .3, the pre-target estimate equals 20/21. Adding each correction to a large mean before subtracting the two arms lost about 5 × 10⁻⁹ and could abort the decomposition check. [The regression test](../../../tests/test_round7_trial.py) compares the same case with and without the common offset. This does not change the definitions, tolerances or estimator.

## Reporting uncertainty and balance

Both V3.5 settings separately report the two arm mass residuals, within-arm effective sizes, the two derivative factors and the SE from re-solving the pooled scores with nuisance predictions held fixed. The [derivation and stress tests](tmle_variance.md) describe this quantity. It is unavailable at a boundary or without a finite positive derivative. The scorer keeps this SE, the influence estimate, the fold estimate, any boundary floor, the actual reported SE and the score flags separately. RMST SEs use horizon units. Neither the interval formula nor the switch criteria use the new diagnostic.

The generic balance SMDs and kernel discrepancy use normalized inverse assignment probabilities. They can disagree with balance under independently fitted Riesz weights. V3.5 now labels their source. For more than 1,500 rows, the earlier kernel diagnostic used the first random draw on the group labelled zero. Relabeling patients changed the selected rows. At 1,600 rows with alternating assignment, e = .5 and covariate sin(1.231 i), the standardized discrepancy moved from −.99371 to −.99754. V3.5 fixes the order by membership of the first patient and enforces both the available count and total cap. This preserves the same selected patients under treatment reversal. Reordering rows can still change the sample. Truncating a tied singular subspace or discarding a nearly constant column can affect rotational symmetry. These are descriptive checks and play no role in selecting the estimators.

[Eight tests](../../../tests/test_round7_weight_diagnostics.py) exercise the finite-sample factors, unavailability, severe imbalance, group reversal, odd caps and singleton groups.
