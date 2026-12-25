# Discrete treatment and follow-up support after retirement

These changes affect the default V3.5 reference. They are prospective. The independent evaluation used different code. The [behavior checks](../../../tests/test_round7_support_revision.py) use invented inputs. No retired scenario was refitted.

## Which patients get a warning

I reproduced the one-representable-step failure in both directions for the interior follow-up group. In the example with ten affected queries, exact equality missed all ten perturbed values. V3.5 now localized all ten and left the other twenty alone. An observed level always wins an exact match. A floating query can otherwise match one isolated nonzero level within four times machine epsilon times the level's magnitude, with absolute difference strictly below 0.5. For mixed types the relative tolerance is also capped at 10⁻¹². Ambiguous non-exact matches stay unknown. No fitted groups merge. There is no absolute tolerance around zero. Integer queries and large integer conversions retain the [precision protections](../round7/maintenance/precision.md). Both positive and negative infinity are errors on either side.

The choice above accepts small arithmetic noise. In a codebook containing very close levels a genuine new value can also resemble such noise. Use consistent small integer codes on both sides. Unseen levels are outside the fitted discrete cells. An absent warning for such a query cannot establish support. Other numeric features still use float64.

## Treatment assignment in wider matrices

* For the higher-order search, rank by association and the sorted, arm-symmetric within-level treatment counts. Omit the entire unresolved tie at the eight-column budget. Preserve equivalent descriptions of a detected cell for query localization. The higher-order search remains incomplete.
* A separate scan now considers every pair of varying columns with at most 32 levels each and at most 64 cells together. Missingness counts as its own observed level. There is no cutoff on the number of eligible columns. It uses packed row masks for the intersections. Computation still grows quadratically with the number of eligible columns.
* Count the full Cartesian tables before looking at treatment. For a cell with at least 12 patients in just one arm, require an adjusted one-sided hypergeometric tail below .01 globally and within **both** single-column levels. Each tail is multiplied by twice the total cell count for two allocation directions. Crossing a strongly imbalanced parent with an unrelated measurement produced spurious extra warnings when I tried the global test alone.
* The query mask is advisory. Separately, a **context-only** cell can now also trigger population withholding. Require at most four observed finite levels per column, at least 24 patients and 4% of the cohort in the cell, all three adjusted tails below 10⁻⁵ and twice the family size times the marginal arm prevalence to the cell count below 10⁻⁴. These adapt the existing empirical joint thresholds to the larger family. The scan records the number of material cells and adds a representative record if the other screens have not already withheld. Neither the presence nor the values of query rows affect that decision.

In a balanced exclusive-or assignment with 38 unrelated columns, this localized all four empty-arm cells and withheld the population comparison. Reversing arms, reordering rows and columns, adding a missing category and perturbing a query by a representable step are covered. A treatment shuffle retained point reporting. Separate checks cover a deep marginal imbalance and the count of eligible tables.

These are safety screens. The tails compare with exchangeable allocations under particular nulls. They do not test whether the true conditional probability is exactly zero. Severe but nonzero imbalance can still trigger withholding. Small, diffuse or higher-order holes may escape detection. Other gates, including the out-of-fold trees, have their own sensitivity to data order. No claim of global permutation invariance or nominal familywise error for the combined pipeline follows.

## When an observed gap is a false positive for a structural gap

In a [separate stress test](paired_support.py), four equally frequent groups follow an exclusive-or assignment rule, with 38 independent binary measurements. Each patient independently deviates from the rule with probability p. All four groups have positive population overlap when p is positive. The table counts studies in which the supplemental scan alone found a material empty-arm cell. Other pipeline gates were not fitted.

| Minority probability in each group | 512 patients, out of 200 | 1,200 patients, out of 200 |
|---|---:|---:|
| 0 | 200 | 200 |
| .02 | 57 | 6 |
| .05 | 0 | 0 |
| .10 | 0 | 0 |
| .50 | 0 | 0 |

At p = .02 a single-arm cell can be quite plausible. For m patients in each of four groups the chance of at least one such cell is 1 − [1 − (1 − p)ᵐ − pᵐ]⁴. That is about 26.9% at m = 128 and .93% at m = 300. This probability concerns the four generating cells. The empirical procedure also scans all other eligible pairs and applies the materiality filters. The small simulation counts fluctuate. A conservative decision to withhold can be appropriate in data with severe imbalance even when the population effect is identifiable.

The [complete counts](paired_support.csv) include the four query combinations. Run `python -I -B path/to/paired_support.py` with a source export of `370c4012` as the working directory. The seeded examples do not involve any evaluation generator.
