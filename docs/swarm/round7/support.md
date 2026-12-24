# Empty treatment cells across notes and measurements

The optional [assignment screen](../../../oci/swarm_pipeline/joint_support.py) asks whether one arm is missing among many context patients defined by a text feature and a baseline measurement. A positive result is evidence against an **8% lower bound** for assignment to either arm. A very small positive probability can also produce it. This is a practical support warning, with no claim of proving a structural zero.

## Rule

Form two text dictionaries using only the context covariates.

- Repeated token occurrence and nonoccurrence give at most 256 distinct context masks from up to 1,536 tokens. For tokens indistinguishable in the context, require agreement on the query row. Terms close to 50% prevalence enter first.
- For each recurrent [phrase factor](../../../oci/swarm_pipeline/phrase_factors.py), require an observed statement with a nonzero loading on that specific axis. Use the unique split maximizing between-group variance on observed context rows. Discard ties between splits. Test both sides. An unrelated phrase cannot make a missing topic observed. The soft prediction used by the outcome or assignment model never counts as evidence of actual support.

Require both sides of a split to have at least 12 patients and 2.5% of context. Consider up to 64 varying measurements, including manual columns and the latest and median recorded values in structured streams and extracted numeric text channels. Rank on coverage, then a hash of the context ranks invariant to reflection. Drop a tied block at the budget. No ranks or thresholds come from queries. This is a limited dictionary. For example, arbitrary recodings of an unordered multi-level variable can change its ordering, and a relevant direction can fall outside the budget.

For each group, test both arm choices on the entire group and on lower and upper prefixes for each measurement. Exclude missing entries from an ordered scan and preserve ties. Suppose there are G groups and D measurements. For each of the M = 2G(1 + 2D) tests, the ordered indices are fixed conditional on context covariates. Under independent assignments and probability at least 0.08 for the tested arm on each row, the probability of no such assignment among the first k is at most 0.92^k. Existence of any empty prefix of length ≥ k implies emptiness of those first k. This justifies searching the prefix length without an additional factor for every possible cut. It does not justify learning the order from assignment, outcomes or fitted propensities.

Use k = ceil(log(level/M) / log(0.92)). Use level 0.025 per family when both are active, otherwise 0.05 for the single family. This union bound pertains only to this new screen under its stated assumptions. It does not cover selection among development variants, the legacy checks, true-positive rates or patient classification. The reported mean fitted propensity is descriptive.

Warn queries matching any qualifying empty cell, using the last included value as the measurement boundary. For a query missing evidence on a qualifying topic, retain the measurement restriction and mark a possible match as ambiguous. An univariate cell has no measurement restriction. Missing numeric values cannot verify a numeric condition. Require the union of context cases in hits within a family to reach 4% of the study before this screen withholds the study estimate. Other screens remain active.

## Development and sensitivity

On exposed R5_05 draws 0 and 1, individual token predicates missed the gap. A first phrase version found the context cells but had zero direct matches at the new site. Adding the ambiguity rule flagged 62 and 65 patients, including all 42 and 44 affected queries but also 20 and 21 others. Every match was ambiguous. This modification used an exposed failure and needs an independent test. We also changed the initial any-topic observation check to a separate mask per topic after testing partially familiar histories. See [focused tests](../../../tests/test_joint_support.py) and [all 18 public cases](public/prefix_contexts.json) for this component alone.

The [fixed-covariate stress test](public/prefix_checks.json) supplies the correct text grouping, eight groups and ten measurements, for a minimum of 115 rows. It reuses each draw of assignment uniforms across scenarios. Each entry is the number of study-level triggers out of 250 assignments.

| Context n | Target rows | Arm absent | 1% in target | 4% in target | 8% in target | 8% everywhere |
|---:|---:|---:|---:|---:|---:|---:|
| 600 | 95 | 0 | 0 | 0 | 0 | 2 |
| 1,200 | 176 | 250 | 80 | 3 | 0 | 5 |
| 1,600 | 237 | 250 | 78 | 2 | 0 | 2 |

The arm probability outside the target is 30% except in the uniform scenario. In the 50% target control there were no triggers. Even in this favorable representation, the small study missed every true gap. Under an actual zero, the two larger studies caught every affected query, with 11 and 37 additional warnings respectively in 80,000 query evaluations each. These evaluations reuse 320 query rows. At 1% probability each hold is a cost to an identifiable study. For arbitrary unobserved covariates neither test size nor detection power is guaranteed.

Reproduce the tables from the lab root in the test environment. This command only uses the designated public development draws and the artificial prefix experiment.

```bash
~/thisenv/bin/python -m scripts.swarm.round7_support_checks /tmp/round7-prefix.json \
    --contexts /tmp/round7-contexts.json
```

## Independent topics and roundoff

A final component review found a warning that depended on the order of the training rows. In an exact Cartesian product of 392 histories, two independent topics entered the same principal component calculation. Loadings of about 10⁻¹⁶ incorrectly counted as evidence on the unrelated topic. In one constructed example rotating the paired rows by one position changed the hard assignment decision from a 200-patient hit to no hit. In another, the same 112-patient hit could generate different query warnings.

The implementation computes correlations from binary occurrence counts so that exactly independent pairs have zero cross-product numerator. Within each retained direction, entries no larger than machine epsilon times the larger matrix dimension times its peak absolute loading are zeroed. Training and evaluation use the same directions for projection, record-level availability and per-axis masks. This change applies to the phrase, assignment and follow-up options. It does not imply that every small nonzero loading is clinically informative.

The [regressions](../../../tests/test_round7_diffuse.py) recover the 168 patients with direct evidence of the first gap in both treatment codings and all three checked context orders. All six queries in the second example receive warnings, five marked ambiguous. The two published support tables reproduced byte for byte with the corrected factor function.
