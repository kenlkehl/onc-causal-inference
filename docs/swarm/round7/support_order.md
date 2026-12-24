# Direct support screens can depend on column order and missing-value coding

24 December 2026 · Public hand-built examples · Prepared before independent disclosure

**Both selected estimators can release a point solely because a measured variable moved to the end of a table.** We confirmed this in the full V3.5 implementation after [selection](selection.md) and before disclosure. The original [coding probe](probes.md) did not include these arrangements. A separate review of the public source identified the prefix limits and the missing-value issue. Another reviewer checked the multiplicity arithmetic and found a tie in selection of joint strata.

Keep the selected estimator and all decision criteria fixed for the comparison. Apply the [prespecified correction](discrete_support.patch) to both settings after scoring, following the [older API correction](legacy.md). This second change can alter warnings and release decisions. The independent experiment cannot validate performance of the amended version. Do not refit it on these studies.

## What changed with a permutation

| Public test | Selected version, original → altered coding | Proposed version, original → altered coding |
|---|---|---|
| Treatment-only subgroup in column 1 → 33 | Withhold → release | Withhold → withhold |
| Withdrawal subgroup in column 1 → 65 | Withhold → release | Withhold → withhold |
| Withdrawal subgroup with missing values, swap 0 and 1 | Withhold → release | Withhold → withhold |
| Treatment-only subgroup with missing values, swap 0 and 1, fixed propensities | Withhold → release | Withhold → withhold |
| Tied interaction search, move first column to last, fixed propensities | Withhold → release | Release → release |

- **Assignment.** One 56-person study has 28 patients in each arm and a binary indicator that isolates 24 treated patients. The 32 nuisance columns are individually balanced across arms. The original scan truncated after 32 eligible columns. At a constant propensity of .5, counting all 66 individual levels gives 66 × .5²⁴ = 3.93 × 10⁻⁶ and a multiplicity-adjusted one-sided Fisher tail near 3.10 × 10⁻¹⁰. In the actual fits, moving the indicator to position 33 yielded ATE .2138 in the reference and .2094 in the candidate. Reversing treatment gave the opposite signs. The late indicator still led to a query warning for the affected patient in the fitted example. That warning did not protect the population estimate. With the amended code both fits withheld and warned on **both** queries, including one outside the specified one-way subgroup. Other fitted criteria can widen the warning set.
- **Follow-up.** In a 48-person study, 10 of 24 in one arm withdraw at .4 of the horizon, with everyone else observed to the horizon. A single indicator distinguishes the affected subgroup. The alternative ordering places it after 64 copies of a balanced bit. The direct check previously stopped at 64. The affected population mass is 20/48 and the unresolved tail is .6 of the horizon. Their product is .25. The amended check counts all 130 levels for its diagnostics. The direct exhaustion trigger at ten event-free cases can fire regardless of those probabilities. At time .97 the impact falls to .0125, below the .015 withholding threshold. The amended direct check then warns on the first query with no withholding in both orders. The full fits at time .4 also confirmed the release reversal, from withholding to an ATE of zero in both settings.
- **Missingness.** The original screening design substituted zero for missing manual entries before scaling and rounding. Reversing a binary code could merge the missing category into a different stratum. This changed the verdict on both outcomes. The separate RMST sensitivity calculation already used distinct missing levels. The direct support screens still needed repair.
- **Ties.** Thirty-three distinct columns have the same marginal frequency and association with treatment. The selected eight depended on input order. Moving one column broke the detection of an entirely treated intersection. After the correction both arrangements missed it. The example demonstrates how a reproducible search can still overlook a support gap. We report the truncation and retain this negative example.

## Scope and rationale

The patch applies to V3.5 only. It visits every qualifying column in the direct scans and counts all examined levels, including repeated columns. It codes up to four distinct finite context values and a separate missing level. A level seen only in the queries cannot match a known context category. This removes arithmetic collisions caused by rounding, at the cost of requiring exact equality in categorical membership. Continuous tree proposals retain their own imputation and preprocessing. For historical V3.4 and earlier, the limits and coding remain unchanged.

The joint treatment search remains limited to eight candidates. A numeric correlation can rank arbitrary codes for missingness or nominal categories differently under relabeling. Use the correlation ratio instead. For each level take the within-level treatment rate. Rank by the SD of the fitted rates across patients divided by the marginal treatment SD. This is invariant to category renaming and treatment reversal. For binary variables it equals the absolute point-biserial correlation. Break ties using membership in context row order, with category labels assigned on first appearance. This tie-break can depend on row order. Duplicate partitions may have different query projections. The new `observed_support.joint_screen_truncated` field marks use of the cap. The correction uses no benchmark identities or information about the independent scenarios.

A larger multiplicity denominator can remove a borderline trigger as well as expose a previously hidden stratum. These heuristics have no general family-wise error guarantee. Joint screening uses treatment labels to choose subsets. The supplemental empty-pair warning still skips more than 32 candidate columns. Early withholding for follow-up can bypass subsequent assignment checks. The supplied support design can itself omit information or impute values. A negative scan cannot establish identification.

## Evidence and reproducibility

The [direct tests](direct_support.py) produced 28 isolated results and eight complete treatment fits in each of the [original](public/direct_main.json) and [amended](public/direct_ordered.json) versions. These include both treatment orientations and 40% and 97% withdrawal times. A [separate driver](full_followup.py) ran eight full follow-up fits per version at 40%, including the missing-value control, under [original](public/followup_main.json) and [amended](public/followup_ordered.json) code. The same 27 [legacy extracts](legacy.md) matched the starting version byte for byte after both patches. All 150 targeted checks passed in the amended copy, including 24 new checks. These counts are separate from the [selected regression run](regression.md).

| Artifact | SHA-256 |
|---|---|
| V3.5 source after both changes | `19e8399b386785fe1e097147db3ce1dd0266a839c9e96d73feebf5cd172e043d` |
| New test_round7_discrete_support.py | `00fa99cf12c91a712e92dcc3dc4fd5dae34ee3c969c57c7c9d2b4d9cfc857da9` |

For reproduction use a clean export containing this note at the estimator lock. Run the commands from its root with `PYTHONPATH` set to that root and single-threaded numerical libraries. Save the JSON outside that export. First run both commands on the original. In a disposable copy apply both patches, then repeat.

```bash
d=docs/swarm/round7
~/thisenv/bin/python -B "$d/direct_support.py" --full
~/thisenv/bin/python -B "$d/full_followup.py"
```

```bash
git apply --unidiff-zero docs/swarm/round7/legacy_reporting.patch
git apply --unidiff-zero docs/swarm/round7/discrete_support.patch
```
