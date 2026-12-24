# Round 7 shared V3.5 repairs

Independent review of the `ab45964c` estimator using factual toy studies and public regression tests. These changes apply to both sides of the V3.5 comparison. They do not estimate performance on new studies.

## Projection and treatment reversal

With reference arms constant at 0.4 and 0.6, a query with raw arms 0.2 and 0.8 got a predicted contrast of 0.2 alone and 0.6 alongside the opposite query. This affected both bounded and continuous outcomes. The fallback now uses the reference contrast spread alone. A flat reference gets the constant contrast even for a diverse query batch.

A second failure came from multiple solutions to a calibration equation. With reference midpoints 0.5, contrasts +2 and −2, and targets 0.5 and 0.5, every shift in [−1, 1] satisfies the constraints. The previous solver selected the left endpoint in either treatment coding. The same query with arms 0.5 and 0.5 received a contrast of −1 after either coding. The new solver starts at zero and seeks the nearest feasible root. The bounded constant-contrast helper fits the smaller target under either coding. This avoids a rounding-induced jump with reference baselines −2 and +2 and targets 0.2 and 0.8.

Across 512 additional bounded toy projections with random Gaussian inputs, boundary targets included, the largest absolute reference arm mean error was 1.34 × 10⁻¹⁵ or less. Maximum observed treatment reversal error, singleton-versus-batch error and box violation were zero. These helper-level checks do not imply exact arithmetic throughout the full estimator.

## Treatment support

**Lexical flags.** The screen stopped at its first hit, skipped the scan after another study-level trigger and never applied detected tokens to queries. It now tests all eligible terms under the existing thresholds and multiplicity correction. A sparse query matrix with the context vocabulary supplies the union of matches. Queries cannot add eligible terms or alter the release decision.

A full three-fold toy fit had 72 treated histories with “amber”, 72 control histories with “cobalt” and 144 histories with “routine” split equally across arms. The original and repaired fits both withheld the study estimate. The original missed all three queries containing a qualifying term. The repair flagged those three and left four other queries clear, including “no amber” and an empty history. The automated regression supplies fixed propensities to isolate the screen, repeats the exercise after another trigger and checks reversal and query batching.

**Clipped propensities.** For the first 40 of 400 rows treated, three folds and seed zero, the training-derived clipping thresholds are approximately 0.00977444, 0.01011236 and 0.01011236. The initial mean cutoff of 0.00999972 missed clipped rows in the last two folds. With the first 100 controls at their own fold floor and remaining predictions at 0.5, it counted 38 and released the estimate. Counting all 100 yields twice 0.96 to the power 100, or 0.03374, below the existing 0.05 tail threshold. V3.5 now withholds in either treatment coding. With 60 clips it releases. A converse test puts 120 controls just above the first fold floor but below the mean. These count as zero clips.

The driver checks exactly one held-out write per context row and maps each row to the threshold of that fold. The reported clip rate and observed tail trigger now agree with those counts. The mean cutoff remains appropriate for averaging query predictions. The overlap margin and statistical thresholds are unchanged. These tests use controlled nuisance outputs and exercise the actual support and reporting paths.

## Insufficient arm counts and survival time

The two sparse-arm exits previously returned unadjusted arm means and an interval despite marking the study abstained. With a treated patient withdrawing at day 20 and all controls observed through day 100, the resulting restricted mean survival time contrast was −80 days. V3.5 now sets the point estimates, uncertainty and interval to NaN and records that the effect gate was unevaluated. It reports the marginal treatment fraction separately. Earlier classes retain the advisory fallback.

For binary outcomes and restricted survival, the sparse and positivity exits share empirical Manski bounds. Missing potential outcomes range over the full outcome domain. For an early withdrawal at time t the factual contribution ranges from t to the horizon H. The helper uses canonical survival fields and caps times at H. An unknown continuous outcome range gives no finite bound. The bounds describe the compatible values in the observed sample and have no nominal confidence level.

## Verification and limits

All 24 new cases failed when replayed against the original source. The [24 new regression cases](../../../tests/test_round7_repairs.py) and public tests in `test_swarm_support_r4.py` and `test_audit_r4_rmst.py` passed together (47 cases). Before the final clipping change, four additional public V3.5 checks passed for V3.4 determinism, V3.5 flatness, offset invariance, inner-fold outcome perturbation through the CATE and midpoint stages, and inner-fold treatment perturbation for calibrated weights.

The projection helpers, lexical screen and support bound helper are shared with earlier estimator classes. Historical numerical reproduction requires a pinned source revision. The new sparse withholding and fold-specific clipped counts are V3.5 changes. A clear query flag remains a finite search result. The tested perturbations do not establish independence of every internal training statistic or statistical validity under arbitrary non-overlap, censoring or confounding.

## Fold-specific offsets in the effect gate

The public width extension exposed a second way a varying rule could appear helpful with a flat prediction. In a fold, the candidate uses nested training predictions for moment calibration. The refit can select a different mixture or shrink all variation to zero. In the continuous projection, subtracting the nested mean from a zero refit still produces an offset. Different training folds have different offsets, so the pooled validation contrast can appear to vary despite **no within-fold change**.

On the public continuous zero-effect draw 2 with 160 added columns and the sparse prior enabled, attenuation in the final training fit was zero in all five folds. The original pilot selected alpha .5. Each entry below is the mean contrast in a held-out fold, with within-fold SD below 2 × 10⁻¹⁶.

| Fold | Constant fit | Earlier alpha .5 | Corrected alpha .5 |
|---:|---:|---:|---:|
| 1 | .183928 | .189805 | .183928 |
| 2 | .196331 | .186064 | .196331 |
| 3 | .235475 | .227553 | .235475 |
| 4 | .186833 | .187162 | .186833 |
| 5 | .258649 | .226398 | .258649 |

V3.5 now requires both a varying nested training direction and a surviving training mixture before calibrating a varying rule. This uses only the outer training complement. Once all out-of-fold predictions are fixed, the selector rejects changes that are constant within every outer fold. It evaluates the actual deployed losses without recentering them over the validation features. A constant query batch cannot turn the rule off.

The rerun selected alpha zero. The query mean changed from .22017349 to .22011460 and the population estimate stayed .22011460. The original interval [.02375, .41648] still missed zero. These gates are predictive checks. The standard error of a paired cross-validation loss difference need not account for dependence induced by shared training sets.

The [regression tests](../../../tests/test_round7_directions.py) cover all three endpoints, treatment reversal, null weights, cancellation and a positive control with within-fold variation. The following command reproduces the public diagnostic in the current source. Use the same command at `686a266d` for a pre-repair implementation. The original exploratory pilot ran from a development snapshot, recorded separately.

```bash
~/thisenv/bin/python -m scripts.swarm.round7_development zero 2 160 prior "$(mktemp -d)"
```

## Outcome units, standard errors and model selection

The original continuous-outcome code used absolute cutoffs at several points, some after predictions had been returned to raw units. In a balanced experiment with 100 observations, alternating treatment, within-arm residuals of ±1 and arm means 0 and .5, it gave SE .20101 with 98 degrees of freedom. Multiplying the outcome and fitted means by 10⁻⁶ and converting back gave SE 1 and four degrees of freedom. In other controlled cases, changing units admitted a model that harmed controls or rejected a varying rule with perfect factual predictions.

The shared V3.5 repair uses the following scales.

* Each training subset uses its own robust continuous scale. A constant outcome retains the unit fallback. Both main and auxiliary propensity screens center by treatment arm within the training slice. No outcome from a held-out patient determines that slice's transformation.
* For uncertainty, center the empirical influence values and divide by their largest absolute centered value before computing dispersion, between-fold variation and the fourth-moment ratio. Restore the original units of each SE. If all values agree exactly, the empirical SE is zero, with both a sparse-outcome warning and a specific zero-influence warning. A degenerate interval has no demonstrated confidence level. Binary and survival endpoints retain their boundary floors.
* For the pooled comparison after all holdout predictions are fixed, use one common RMS of the factual residuals under the constant-contrast rule. This makes the small thresholds on spread and arm-specific losses relative to the study's own scale. Report loss differences in squared outcome units. If every residual is zero, strict factual improvement is impossible. The final unbounded projection no longer applies an additional absolute threshold to a direction that passed the gate.

[The reproducible fixture](../../../tests/test_round7_units.py) includes 200 context patients, 22 queries and three folds. The original estimate was .70396 with SE .14529, alpha 1 and query SD 1.95177. At a scale factor of 2⁻³⁴ the old SE converted back to 17,179.87 and alpha fell to zero. At 2⁻⁶⁴ even the original-unit point estimate changed to .63348. The shared repair recovered the reference estimate, interval, decision and both arm predictions at both small scales. This is a numerical consistency check. It does not address transformations that lose information in floating point, extreme overflow or the calibration of the interval under misspecification.

## Signed forest predictions

All 32 [tabular pilot fits](tabular.md) had 50 recorded causal-forest fallbacks each. The signed ensemble fits two forests with opposite treatment residuals and retains half the difference in their predictions. With the standard 100-tree budget, each sign receives 25 trees inside training and 50 in the final refit. EconML's default covariance estimator requires a multiple of four. The resulting exceptions replaced the signed predictions with zeros. This failure predated the proposed assignment model and affected both sides of the ablation.

Both V3.5 settings now request point prediction from the forest with `inference=False`. They retain honest splitting, the signed fit, the same tree counts and the pipeline's separate effect interval. This is a substantive restoration of an intended candidate and can change the learned mixture. Earlier classes keep their historical library setting. The two [real-forest checks](../../../tests/test_round7_forest.py) verify nonconstant held-out and query predictions and treatment reversal at both budgets. The scorer records average forest weight, skips and error counts. A functioning candidate can receive zero weight from the learner.

## Repeated measurements and screening ties

The pre-lock reviewer found that subtracting the floating-point mean of a constant such as .1 can leave just enough numerical noise to create a predictor. With missing entries, even clipping to five standard deviations can then assign a large score to a new value. A related defect made the number of copies of a constant measurement detectable with cadence excluded. The affected phrase adjustment, follow-up and optional sparse assignment transformations now test the range of the **observed training values** separately from any missingness indicator. Constant lab readings are summarized exactly even with duplicate days. The sparse effect dictionaries discard constant training columns. See [constant-value checks](../../../tests/test_round7_constant.py).

Under tied scores the phrase screen previously chose the first input column. In one example this changed an estimated probability from .648 to .352 under a column permutation. The compact groups are now ordered by their training values before screening. [Two fixtures](../../../tests/test_round7_phrase_ties.py) exercise assignment products and signed modifiers. A finite budget still forces a choice at some ties. Training-row permutations, near ties and weakly identified axes remain possible sources of instability. No evaluation features are used to order the terms.
