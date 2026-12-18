# Unified prior and pipeline audit response

The review baseline is `1c2e81b`. The proposed training recipe uses
[unified v4](../benchmarks/prior_rounds/library/unified_v4.json) with
fixed probabilities. The previous training VM was released. Restart from
scratch only after review. The mixed model still covers binary outcomes,
continuous outcomes and restricted mean survival time (RMST).

## Readiness

The generator can be tested on CPU. Comparative model performance remains
an open question. The [promotion screen](unified_prior.md#compare-candidates)
requires two matched, full-size GPU runs. The teacher remains experimental
and off by default. No sealed outcomes or real clinical records were used to
make these changes. All rounds tests use temporary fixtures.

## What to inspect

| Finding | Change and reason |
|---|---|
| G-1, T-3 | The new clinical comparison pairs the same patients across widths, includes missingness and multiple active predictors, and reports each outcome separately. A short CPU pilot cannot qualify a library for promotion. |
| U-1, U-2 | Rate guards and intercepts use the actual context. Untreated binary risk and propensity have separate expected-count budgets. Both signs share one feasible amplitude for risk differences and risk ratios. The mixed preset allows numerical anchors from 0.001 through 0.999. |
| U-3, U-4, U-8 | Interior knots and fixed-parameter input permutations check roles. The simulator keeps underlying values separate from observations. Proxies use structural parents. Sparse draws vary which roles appear. Ordinary baseline retries preserve their intercept. Rare baseline targets allow for the safety margin. |
| U-5, U-6, U-7, 4, 11 | Endpoint conversion keeps column order and matching sensitivity metadata, derives a censoring score from observed inputs when available and clears obsolete endpoint data. Hazard bounds include both phases. Float32 conversion preserves censoring just short of the horizon. Structural homogeneity and constant patient benefit are separate labels. |
| C-1 | The clinical configuration covers hidden common causes, instruments, colliders, informative recording, dense confounding, grouped indicators, sparse signals, noisy extraction and fragmented proxies. The settings are design assumptions and remain subject to review. |
| T-1, T-2 | The optional teacher uses all eligible actions in a 32-step window, a leave-one-window-out baseline, endpoint-specific credit and a joint constraint on probability updates. Matched feedback uses the same missingness process for active and distractor columns. Momentum still makes attribution approximate. |
| M-1, M-2, 5–7, 13a, 13d | Multimodal monitoring receives the generator and precision policy. Missing labs retain masks. Stream B uses informative recording features and has a separate presence-based monitor. Hint sampling follows endpoint selection and checks context variation. Symptom summaries handle missing responses. |
| M-3 | Unified libraries have their own profile, selection and empirical novelty rule. Freezing checks the matched decision. Registration checks the library and generator identity and excludes adaptive checkpoints. Parent-count rarity is a limited measure of novelty. Review this rule before any sealed use. |
| 1–3, 8, 9, 12, 13b, 13e, 13f | Stable variance computation, historical proxy and modifier handling, role-hint distractors and gating, single-class role loss, boolean report flags, final-layer memory and attention backend checks were corrected. |
| 10, 13c | RMST horizon reports include zero effect. Bootstrap draws need arm support at the horizon. Insufficient supported replicates suppress the affected bounds. |
| H-1 through H-6, 13g | The v4 file uses a stricter schema. Older manifests remain readable. Compatibility names resolve to canonical recipes. Unified run metadata excludes inactive replay settings. The audit reports context-only rates and structural sensitivity. Record adapters can select an endpoint before rendering. |

## Simulation checks

For each row below, 10,000 binary studies used seeds 1,000,000 through
1,009,999, with 80 context patients and 128 queries. The same seeds recur
across configurations. Both arm risks were strictly inside (0, 1) after
float32 conversion. No context had an empty arm.

| Configuration | Fewer than 3 patients in the smaller arm | Inactive structural inputs | Lowest absolute proxy correlation before masking |
|---|---:|---:|---:|
| v4 | 14 | 0 of 91,609 checks | 0.650 |
| v3 manifest on the corrected engine | 14 | 0 of 67,767 checks | 0.650 |
| v4 with both tails forced and wider bounds | 51 | 0 of 91,609 checks | 0.650 |

A check pertains to one column in one structural equation. Some columns
participate in several equations. A nonzero change in an equation does
not guarantee that the effect can be detected from an observed cohort.

### Directional symmetry

Each entry divides median absolute ATE for positive effects by the
corresponding median for negative effects. Zero effects are excluded.
The audit's suggested range is 0.85 to 1.15.

| 10,000 studies per configuration | RD low | RD high | RR low | RR high |
|---|---:|---:|---:|---:|
| v4, ordinary sampling | 1.147 | 1.153 | 1.214 | 1.147 |
| v3, ordinary sampling | 1.116 | 1.146 | 1.177 | 1.060 |
| v4, both tails forced | 1.008 | 0.972 | 0.982 | 1.017 |
| v3, both tails forced | 0.998 | 0.984 | 0.927 | 0.989 |
| v4, both tails forced and wider bounds | 1.035 | 0.944 | 0.951 | 1.039 |

The unrestricted samples **miss the tolerance in some cells**. Each
contains 236–288 nonzero studies before splitting by sign. To isolate
direction from variation in the case mix, the forced-tail checks set both
tail probabilities to one and alternate RD and RR by seed parity, giving
2,091–2,140 nonzero draws in each cell. The wider configuration uses
`minority_range=[0.001, 0.12]` and `binary_magnitude=[0.005, 0.9]`.
The count guard limits the feasible rates in small contexts.

A separate paired test reversed only the sign, holding the patients,
baseline risk, effect law and magnitude fixed. Across 5,100 pairs, the
maximum absolute sum of opposing patient effects was zero in the stored
float32 arrays. This included 100 pairs with 8,000 context patients and
minority rates between 0.001 and 0.0011. This check applies to the RD
and RR constructions. Odds ratios act on a nonlinear scale.

### Signal strength and diversity

The [standard mixed audit](unified_prior.md#keeping-meaningful-signal)
drew 2,000 studies. Among 1,401 eligible wide studies, 359 used the sparse
mode. Of these, 261 had one structural column and 98 had two. Signal
floors were missed in 126 of 1,421 targeted assignment draws, 59 of
1,506 baseline draws and 77 of 1,463 effect draws. These studies remain
in the prior. A large coefficient on a rare feature can still have little
population variation.

A separate 4,000-draw one-column probe yielded 507 complete binary-predictor
studies with nonzero effects. They produced 499 distinct pairs of subgroup
effects rounded to 0.001. The largest repeat count was two. These counts
test numeric repetition. They cannot establish causal generalization.

## Tests and follow-up

[Regression tests](../tests/test_unified_audit_fixes.py) cover matched
signs, masked inputs, proxy parents, RMST support, all teacher panel blocks,
partial-window restoration and rounds safeguards. Across targeted CPU suites,
810 tests passed, including two-process `torchrun` and the optional 4,000-
and 20,000-patient ridge checks. One CUDA host-transfer test was skipped.
An untrained small model produced finite arm and CATE scores in all 48
cases of one clinical panel block with observational assignment. That is
a software check only.

The full promotion comparison, real-cache Stage 3 profiling and GPU throughput measurements
are still outstanding. The next decision is whether to accept the fixed v4
design for a fresh experimental run.
