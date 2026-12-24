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
