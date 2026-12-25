# Response to the Gemini audit of Round 7

25 December 2026 UTC · Branch `swarm/bounds-and-hillclimb` · Review of `independent_unified_pipeline_b2c24298_round7_audit_2026-12-24.md`, SHA-256 `9eb0a7afb25140347d7c52a77508f3478adec7cf73491c205441cb4741e9b922`

**Keep the repaired V3.5 reference as the branch default. Leave all six experimental switches off.** The audit found real defects in default support handling and in several experimental components. The follow-up tests are public development evidence. The independent panel is retired. Its [published comparison](../round7/report.md) remains a comparison of the two original configurations at `0872ac6f`.

The [pipeline guide](../round7/pipeline.md) describes the research configuration and which data reach it. The strongest concern remains bias in the population effect. Good treatment prediction, a flat effect estimate or a positive support screen cannot establish that measured confounding is controlled.

The [retrospective check](../round7/maintenance/README.md) now compares the start of Round 7 to both trial methods on the same public data. Across 14 identifiable draws the default's mean scaled population error changed from .09655 to .09690 and its conditional-effect error from .19721 to .19778. The six options reduced population error to .04334 on those examples, entirely through the six exact nulls. That strong development result did not carry over to the independent nulls.

The [65 public fits](development.md) point to phrase adjustment as the largest contributor on these familiar examples. Two null studies accounted for 94.6% of its net reduction in population error. Comparing the original six options with the repaired six on seven identifiable public draws, mean scaled absolute ATE error improved from .04002 to .03591 and PEHE worsened from .12038 to .12279. The revised treatment screen still failed to localize an exposed treatment gap directly. The original study decision held.

The [live rechecks](checks.md) had 760 passes, one GPU skip and nine inherited failures in 59 selected files. All 40 direct V3.5 cases and 26 recovered checks passed. Both versions passed eight of 13 public tests. The five added-noise comparisons still failed for each.

## Disposition of each finding

| Audit | Judgment and action | Evidence |
|---|---|---|
| R7A-1 | Confirmed row-level suppression and spurious nonzero scores for missing topics. Masked and projected individual axes. Observed evidence wins. | [Text and support](text.md), `141fd2db` |
| R7A-2 | Confirmed the compact view was replaced in the optional sparse experts, and pure modifiers could be discarded by a treatment-only screen. Added both feature sources, preserved the full exported basis and separated assignment and outcome budgets. The compact view did not contain every raw lexical feature. | [Wide features](basis.md), `370c4012` |
| R7A-3 | Confirmed missed interior groups, rejected landmarks contributing warnings and misuse of a continuous reference at tied visits. Revised the representation, corroboration and timing comparison. A small rounded-cutoff example still missed. | [Follow-up](followup.md), `bac0e08c` |
| R7A-4 | Confirmed floating-point localization loss, inconsistent infinity rejection, unstable ties and incomplete pair screening. Corrected mixed types and the public launcher's handling of its verified input record. Added a full scan of eligible two-way tables, requiring evidence within both parent levels. **Can change default withholding.** | [Type checks](../round7/maintenance/precision.md), [support](support.md), `849b9f31`, `30a39567` |
| R7A-5 | Confirmed the distorted probability link, missing-value dilution, whole-column loss and residual interpolation. Refit a ridge logistic model, scaled observed measurements and used the supplied treatment residual. | [Sparse models](sparse.md), `7c97c6c1` |
| R7A-6 | Confirmed information loss in the optional factor path, ties and false warning escalation. Added dated views, unit-aware aliases, stable eigenspace handling and separate advisories. The invalid series entered a helper called directly. Full studies already rejected them. | [Text and support](text.md), `d9f70162` |
| R7A-7 | Agreed on concentration and absence of independent attribution. Recorded a [fixed comparison](development_plan.md) on exposed inputs with one switch per comparison. No retrospective independent ablation is possible. | [Individual options](development.md) |
| R7A-8 | Confirmed undercoverage and the noise veto. Both remain unresolved. Retained the original thresholds and checked the repaired versions separately. | [Rechecks](checks.md) |
| R7A-9 | Agreed that the generator's repeated language, disjoint value ranges, regular documentation and simple support gaps limit external validity. Preserved the original generator exactly. | [Design](../round7/design.md), [future tests](../round7/research_questions.md) |
| R7A-10 | Replaying the original snapshot is appropriate for the original claim. It provided no measurement of the revised code. Checked later code on public inputs and extended the wrapper to verify the supporting files and amended report. | [Verification](../round7/verify.md), [maintenance checks](../round7/maintenance/README.md), [rechecks](checks.md) |
| R7A-11 | Restored separable live tests from functions entangled with retired experiments. Added elapsed time and overlapping worker time to the report. | [Recovered tests](../../../tests/test_round7_public_legacy_coverage.py), [timing](../round7/report.md#what-actually-ran) |

## What the retired evidence can establish

The candidate's scaled absolute population error was 21.2% lower across six primary scenarios. Endurance accounted for 69.6% of the net change. Among the three powered scenarios, its contribution was 101.8% of the 8.5% improvement in conditional-effect error. Without it, the mean paired change was about **+0.000685**, slightly worse. The candidate's estimated Endurance effect averaged −1.20 meters against a true +8.97, with the wrong sign on four of five draws. Neither method demonstrated adequate nominal 95% interval coverage. On exact nulls, coverage was 6/15 and 8/15.

The scorer recorded zero transfers in the reported validation and query folds, zero extra joint triggers and zero timing tests on the additional follow-up path. That is weak evidence for their benefit. Activity counts cannot settle what happened at every inner split. A positive ensemble weight and a relationship between unfamiliar phrases and errors are also insufficient to attribute a particular survival error to any one option. The [216 exploratory fits](../round7/selection.md) span multiple implementations. Summary-only fits cannot be reconstructed from their summaries.

The [error decomposition](../round7/interpretation.md) implicates residual error shared between adjustment models. Widening intervals to match these scenarios, picking a new cutoff after seeing the failures or silently switching denominators would give a misleading assessment. The seed-zero noise ratio also worsened relative to the older Round 4 example. One seed cannot establish a broad time trend. All five Round 7 ratios exceeded 1.25 for both methods, which is sufficient for the original veto.

### All five public noise comparisons

The seed-zero comparison in the audit is correct. The [Round 4 follow-up](../round4_response/noise.csv) also preserved all five seeds for its repaired default. I checked the corresponding [Round 7 records](../round7/public/probes.json). These use estimator seeds 0–4 paired with study seeds 61–65, eight original columns and 200 additions. The data and estimator seeds change together.

| Implementation | Mean PEHE before | Mean PEHE after | Median of five after/before ratios | Passes |
|---|---:|---:|---:|---:|
| Round 4 repaired default | .32113 | .49033 | 1.56051 | 0/5 |
| Round 7 trial reference | .31310 | .49620 | 1.60067 | 0/5 |
| Round 7 trial candidate | .30771 | .48661 | 1.60252 | 0/5 |

So **relative degradation worsened**, while mean noisy PEHE in the original trial was slightly lower for the challenger than for the other two versions. A better clean baseline can raise the ratio even when the noisy prediction improves. Neither the small absolute difference nor a favorable width experiment on other laws removes the veto. In the [later recheck](checks.md), the repaired reference reproduced the same figures, while the revised six-option model had .31129 clean PEHE, .49846 with noise and a median ratio of 1.67809. All ten population-error checks passed. All ten conditional-effect ratios failed.

## Limits of the challenge

I checked the [generator source](../../../benchmarks/swarm_bench_v1/adversarial_healthcare_r7_dgps.py). Each finding drew two different templates from six at a site. Four of the six slots were shared. The two site-specific slots reused polarity vocabulary through the same alternating pair of word lists in all twelve contrasts. A changed template could therefore leave a strong exact word cue. Across the six multimodal domains the primary number ranged from 10 to 52 and the ancillary pulse from 57 to 92. Notes were always present at two visits. A missing older patient-reported outcome is a different test from a missing note. The two withholding challenges had simple observed category rules. Withdrawals were recorded on a grid.

These were real limitations on what the experiment tested. The [original design](../round7/design.md) already described the shared clinical vocabulary and structured measurements. I found no evidence that an estimator was given a truth column, a scenario key or a query outcome. Generalization to unrecognized vocabulary, overlapping numeric ranges, irregular ascertainment and new types of support gaps needs new evidence. The encounter-code modality was absent from this entire comparison.

## Scope

The evaluator and development roles share an account. Hashes and isolated workers give evidence about the files and runs that were recorded. They cannot exclude every unrecorded action. The audit prompted repairs after results were public, so these particular synthetic checks are exposed. This response makes no new independent or clinical performance claim.
