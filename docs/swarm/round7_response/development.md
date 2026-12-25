# Individual options on previously seen development studies

The [plan](development_plan.md) fixes the roster and contrasts. These public scenarios influenced previous model development. The plan and harness were written before the fits and committed near launch at `5828850f`. These results are exploratory. The independent Round 7 studies are retired.

## What was compared

One draw per scenario, fixed estimator seed zero, five outer folds, frozen text and numeric encoders, and a separate factual worker for each setting. We used the nine exposed studies R4_01 and R5_01 through R5_08, with seven identifiable studies, including three exact nulls, and two structural gaps. The follow-up test is restricted to the two restricted mean survival time studies. One is identifiable. All contrasts except transport use the repaired reference. Transport is compared to the same model with phrase adjustment alone. We did not try all interactions among six switches.

## Errors where both methods returned points

The table gives mean absolute population error and PEHE across the paired draws for each contrast. The wins and ties count draws. Changes are relative to the specified comparator. The follow-up row covers only the paired survival comparison.

| Setting | Pairs | ATE error | Change | Wins / ties | PEHE | Change | Wins / ties | 95% hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 7 | 0.09097 | — | — | 0.18847 | — | — | 5/7 |
| Phrase | 7 | 0.03667 | -0.05430 | 5 / 0 | 0.13658 | -0.05190 | 6 / 0 | 6/7 |
| Transport | 7 | 0.03667 | -1.80e-06 | 1 / 6 | 0.12790 | -0.00868 | 3 / 4 | 6/7 |
| Sparse assignment | 7 | 0.08846 | -0.00251 | 4 / 0 | 0.18534 | -0.00313 | 4 / 0 | 5/7 |
| Sparse effect prior | 7 | 0.09097 | 0 | 0 / 7 | 0.18996 | 0.00149 | 2 / 3 | 5/7 |
| Joint screen | 7 | 0.09097 | 0 | 0 / 7 | 0.18847 | 0 | 0 / 7 | 5/7 |
| Follow-up screen | 1 | 0.03078 | 0 | 0 / 1 | 0.17747 | 0 | 0 / 1 | 1/1 |
| All six | 7 | 0.03591 | -0.05506 | 5 / 0 | 0.12279 | -0.06569 | 6 / 0 | 6/7 |

**The main public signal was phrase adjustment.** It improved mean absolute ATE error by .05430, close to the .05506 change with all six options. Two familiar nulls, R4_01 and R5_02, account for 94.6% of the net improvement for the phrase option. On the third null, R5_01, the error increased by .03728. Reference intervals contained zero on one of the three nulls. Phrase adjustment and the combined version each hit two of three. The comparison cannot isolate interactions by subtracting the average changes.

Adding transport helped PEHE mostly on R5_06 and R5_08. The transport comparison recorded 10,345 projections on query rows across folds and zero on outer validation rows. The combined fit recorded 9,095 and zero, respectively. The follow-up gate withheld early on one survival case, removing five folds of query activity from the reported counts. The tiny ATE change for R5_07 prompted a [post hoc feature check](projections.py) on those context rows. Recomputing the same partitions without any queries found [two projected inner validation rows](projections.csv), one application in each of outer folds 0 and 3. Outer validation alone misses this path to a changed fit. The check isolated a possible mechanism without assigning the entire change to those rows.

The sparse assignment option received nonzero final weight on all nine cases. Its small mean gain was inconsistent across draws. The effect prior had positive ensemble weight on four of seven identifiable draws. Two improved and two worsened. The deterioration on R5_06 alone outweighed both improvements. Neither source of activity proves a general benefit.

## Study decisions and patient warnings

| Setting | Advisories on returned points | Structural gaps withheld | True warnings | Missed | False warnings | Joint advisories | Follow-up advisories |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 0 | 0/2 | 0 | 128 | 0 | 0 | 0 |
| Phrase | 0 | 0/2 | 1 | 127 | 1 | 0 | 0 |
| Transport | 0 | 0/2 | 1 | 127 | 1 | 0 | 0 |
| Sparse assignment | 0 | 0/2 | 0 | 128 | 0 | 0 | 0 |
| Sparse effect prior | 0 | 0/2 | 0 | 128 | 0 | 0 | 0 |
| Joint screen | 0 | 1/2 | 0 | 128 | 0 | 62 | 0 |
| Follow-up screen | 0 | 1/1 | 61 | 25 | 34 | 0 | 0 |
| All six | 0 | 2/2 | 62 | 66 | 35 | 62 | 0 |

No identifiable case was withheld or returned with a study advisory. Except for the two-case follow-up contrast, these counts cover 2,300 queries, including 128 unsupported and 2,172 supported patients. The follow-up contrast covers 500 queries, including 86 unsupported patients. The joint and follow-up advisory columns refer to individual queries and can overlap other flags. Only direct warnings receive credit for localization.

The joint treatment and follow-up screens each suppressed the point on its intended structural gap, with bounds covering the compatible ranges. All six options together suppressed both. The follow-up check evaluated five timing tests on R5_03. It flagged 61 of 86 unsupported patients and 34 of 164 supported patients on that draw. On R5_05 the joint screen alone localized **none** of the 42 unsupported patients directly. All 62 text matches remained ambiguous. Under the full model, a separate warning reached just one of those 42 patients and one supported patient. Detecting a study problem and finding the affected patients are distinct tasks.

## Changes after the audit

| Configuration | Population error before | After | PEHE before | After | Queries with changed CATE | Added warnings | Removed warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 0.09097 | 0.09097 | 0.18847 | 0.18847 | 0 | 0 | 0 |
| All six | 0.04002 | 0.03591 | 0.12038 | 0.12279 | 1800 | 0 | 60 |

Before and after refer to the implementations of the two original configurations on the same exposed studies. All 1,800 conditional estimates on identifiable studies changed numerically with the six revised options. Magnitudes matter more than exact inequality. For this bundle, scaled absolute ATE error improved by about .0041 and PEHE worsened by .0024.

In the R5_05 draw, the 62 patients who previously received assignment warnings exactly matched the 62 who received joint advisories after the repair. Two of those patients were also flagged separately, so the number of direct warnings decreased by 60. This changes the warning definition. It does not resolve the underlying uncertainty about the affected patients. No point release decision changed in these 18 comparisons.

## Interpretation and verification

A point pair requires both methods to return an estimate on the same identifiable study. The [summary](summary.json) records both returned points including advisories and those jointly eligible without advisories. Effect errors are in units of the scenario's outcome scale. A negative change is an improvement. Wins and ties use a tolerance of 10⁻¹⁰ only for counting. The mean changes use full precision. The safety counts include all relevant patients regardless of point release. A projection count is over applications to validation or query rows in the outer folds. A query can be counted once in each of five folds.

The [individual rows](development.csv) retain treatment and follow-up support, held-out diagnostics and ensemble activity. The [archive](development.tar.xz) contains the full numerical predictions, one receipt, job record and log per fit, and a source and configuration manifest. The [version comparison](versions.csv) separately pairs the two complete configurations with the original trial implementation on draw zero of these same public inputs. It distinguishes changed numerical arrays, warning patients and changes to the availability of a point estimate. See [reproduction instructions](checks.md).

Cases are shared across contrasts and draws are fixed. A component with no observed activation provides no information about performance when active. A favorable loss on these data would not justify deployment or revise the decision on the original independent trial.
