# What changed immediately after Round 7?

Two changes had been prepared before the independent scenarios were disclosed. We limited new diagnostics to V3.5 at `9d81748b` and extended direct support checks to later columns and missing levels at `fb99b854`. These checks use the **second revision, including both changes**. The [later audit response](../../round7_response/report.md) assesses a third set of changes. No independent studies were fitted again.

## Original trial implementation versus maintenance revision

Both configurations were run again on the same 18 exposed development studies, with two draws per scenario. They used the same settings, text and numeric checkpoints, CPU and estimator seed. The [comparison](changes.json) covers 4,600 query rows per method.

- All 36 pairs of prediction files agreed on every numeric array, including out-of-fold arrays. The treatment, follow-up and combined warning masks and the patients flagged for ambiguity were identical. The [complete metrics](development.csv) and [paired results](development_pairs.csv) show no change to the scores.
- The only change in diagnostic content was the addition of `joint_screen_truncated`. In 34 files it appears in observed support. In the two withheld R5_05 candidate files it appears in the identification bounds. The latter is covered by the prediction digest, so those two digests changed even though all arrays and warning masks were identical.
- The [26 acceptance checks](probes.json) agreed with the [earlier checks](../public/probes.json) in all recorded fields except source. The fingerprint changed from `083c8e784a8c` to `6c11b76001a8`. Each method passed the eight other tests and failed all five noise comparisons.
- The [50-file regression selection](tests.csv) had **656 passes, one GPU skip and nine failures**. The nine V3.1–V3.3 failure names and assertion messages matched those on the unchanged starting version. All 40 selected V3.5 checks passed. The exclusions are described in the [selection notes](../regression.md). Later work [restores additional cases](../../round7_response/checks.md) independently.

Agreement on these inputs has limited scope. The [late-column examples](../support_order.md) give actual counterexamples on other inputs. The [precision follow-up](precision.md) describes two defects subsequently found in this revision.

## Retrospective comparison with the starting version

**The default changed little on the exposed studies.** Its scaled population error and conditional-effect error were both slightly higher than at the start. The six-option candidate had much lower errors on these development examples. This difference was concentrated in the null cases. Results from the two trial settings are identical here before and after the two maintenance patches.

| Method | Mean absolute ATE error | Mean PEHE | Mean interval width | 95% interval hits | ATE error wins vs start | PEHE wins vs start |
|---|---:|---:|---:|---:|---:|---:|
| Start of Round 7 | .09655 | .19721 | .21113 | 10/14 | — | — |
| Reference | .09690 | .19778 | .18507 | 8/14 | 5/14 | 3/14 |
| Six options | .04334 | .12613 | .17536 | 13/14 | 11/14 | 13/14 |

The table covers all 14 identifiable draws. All three methods returned points without advisories on those draws. Relative to the start, the six options reduced mean scaled ATE error by 55.1% and PEHE by 36.0% on those data. On the six exact nulls, mean absolute ATE error fell from .16925 to .04502. On the eight other identifiable draws it rose slightly, from .04202 to .04209. Those six null draws alone account for the full net ATE gain and 76.2% of the net PEHE gain. The candidate's interval contained zero on five of six development nulls, versus two for the start and one for the reference. The [independent comparison](../report.md) found only eight hits in 15 new nulls for the candidate.

On the four draws with structural gaps, the start and reference returned four points each, with no warnings for any of the 250 unsupported queries. The six options withheld all four points with bounds covering all four compatible ranges. They flagged 202 of 250 unsupported patients and 89 of 750 supported patients on those draws. The study-level success coexisted with 48 missed patients. The [audit](../../round7_response/report.md) later exposed defects in both warning systems.

The start had 900 recorded causal-forest fallbacks, 50 in each fit, consistent with the [tree-count defect](../repairs.md). The later methods recorded none. This comparison cannot assign the difference to restoring those predictions.

## How to check

The [replay commands](../verify.md#other-published-artifacts) verify the [earlier reference archive](baseline.tar.xz) and [maintenance archive](development.tar.xz) against their own source and rebuild the CSV and JSON comparisons. The [starting worker](baseline.py) uses the OCI implementation from `ab45964c` and the public launcher and scorer at `fb99b854`. The [verification program](baseline_replay.py) checks that the two snapshots agree on the schema and neural modules, binds the starting worker files and confirms its inputs and actual encoder use. This isolates the difference in the OCI implementation for this retrospective exercise.

The [development manifest](development.json) and [baseline rows](baseline.csv) bind the 18 repeated draws. The [paired history](history.csv) uses equal weight across common draws within each group. Warnings and suppression counts use all draws in the group, including withheld ones. A lower scaled absolute ATE error means the population effect estimate was closer to the target. PEHE is the root mean square error of the individual conditional effects on query patients. Both losses are divided by the scenario's outcome scale. The `openings` column counts estimates that pass the gate for varying effects.

The starting-version comparison was added after disclosure to answer a different question from the [original decision](../report.md). The development scenarios influenced the method. Any difference combines all intervening changes, including fixes shared by the two trial arms. It cannot establish the independent value of either method against the starting estimator.
