# Round 4 decision on UnifiedCausalPipelineV35

24 December 2026 · `swarm/bounds-and-hillclimb` · Synthetic studies only

**Keep the corrected V3.5 default. Leave `use_centered_tensor=False` and `use_neural_mil=False`.** The centered candidate improved absolute population ATE error on one identifiable draw, worsened it on three and tied on eight. Its mean error rose by 0.000708 of the outcome scale. Both methods passed the prespecified study-level safety checks in this small holdout. Patient-level warnings missed 99 of 151 queries without treatment overlap. The comparison offers no evidence to promote the candidate. It also cannot establish the safety of releasing estimates under arbitrary confounding or loss of support.

**Audit clarification, 24 December 2026.** This is the historical decision. The [response to Gemini](../round4_response/report.md) describes subsequent fixes, matched development comparisons and a failed noise check. Both text laws were additive across structured and text inputs on the assignment and outcome link scales. Risk can still be nonadditive after a nonlinear link. The experiment leaves the proposed structured-by-text mechanism untested. Across the two exposed laws the mean change in scaled absolute ATE error was +0.002124. The other four identifiable laws had no text, giving +0.000708 over the six-law panel. Neither estimate resolves small differences with two draws per law.

## What was decided before looking at R6

The [plan](plan.md) and both estimators were committed at `cbcd2495` before the coordinator opened the new generator. Gemini’s audit-response commit `bf06c950` was the starting point. One agent generated fresh synthetic laws. A separate honesty agent could inspect them and relay checks and hashes. The developer and theory agent worked from copies of the prior source. The code reviewer reproduced defects and coordinated a fix for tied eigenvalues with the developer. I merged the repairs, ran the comparison and prepared this decision record. The independent reviewer [checked the opening and results](post.md).

The trial compares two branches of the same corrected code. It isolates the bundled option, so it cannot estimate the effects of the shared repairs. Both methods used five outer folds, one fold worker, seed zero, frozen TinyOncBERT when notes were present, default neural numeric settings, CPU and no MIL. Neither method received oracle strata. I kept the encoder and treatment-effect gate settings fixed. No encoder retraining took place.

### Repairs that apply to both methods

- Changing treatment assignments inside an inner validation fold could change its own calibrated weights. The calibration step recomputed clipping from the wider training sample. It now uses the same complement-specific threshold as the underlying propensity fit. The regression test reproduces the original failure at fixed fold assignments and checks exact agreement after the fix.
- Reverse Kaplan–Meier calculations now process failures before withdrawals at tied times, including time zero. The support diagnostic accounts for insufficient remaining follow-up in either treatment arm. Previously it could withhold an estimate while reporting the full horizon as supported.
- Query-only or missing-arm prespecified strata receive support warnings. Changing query labels does not change the context ATE in the regression test.
- The Poisson upper tail now uses the survival function. The adaptive screen for follow-up loss remains a heuristic. The corrected tail probability alone gives no guarantee of simultaneous error control.

See the [reproduction notes](review.md) and [regressions](../../../tests/test_swarm_support_r4.py).

### What the candidate does

The [theory memo](../round4_theory.md) considers how aligned propensity and outcome errors can create both ATE drift and spurious heterogeneity. For a fixed arm and independent evaluation data, the population AIPW estimate minus the target has conditional expectation averaged over covariates of `(1 − p α̂)(μ̂ − μ)`. This motivates inspecting the empirical product of the two errors in a simulation. Targeting, estimated clipping, finite sampling and censoring limit the interpretation of that diagnostic.

The option centers the structured and text kernel factors on the same training patients with observed notes before forming their elementwise product. It also allows treatment interactions with at most two leading axes per sentence or product block in pooled outcome fits. A cutoff that would split a tied group of retained eigenvalues drops back to a complete prefix. This guards the added interaction block. The general spectral approximation can still depend on row order at a tied rank boundary. The approach does not make the modalities independent or guarantee adjustment for their common causes.

## Frozen holdout results

The generator, called R6 to follow the existing benchmark numbering, was locked at `82949bab`. There are **four families**, each with two law variants and two independent draws per variant. Twelve draws are identifiable and four have deliberately incomplete support. All 32 fits succeeded in one launch. All identifiable draws had paired releases, so the planned primary comparison is defined.

Each entry below averages the two draws. The primary measure is absolute error in the **population** average treatment effect (ATE), divided by the law's outcome scale. The secondary measure is root mean squared error in the conditional effect on the query patients (PEHE), divided by the same scale. Lower is better. The last row gives the six identifiable laws equal weight.

| Law | Corrected ATE error | Centered ATE error | Change | Corrected PEHE | Centered PEHE |
|---|---:|---:|---:|---:|---:|
| 01 Reserve, null | 0.031352 | 0.031352 | 0 | 0.031352 | 0.031352 |
| 02 Reserve, heterogeneous | 0.074315 | 0.074315 | 0 | 0.312732 | 0.312732 |
| 03 Recovery, null, notes | 0.008489 | 0.008721 | +0.000232 | 0.008489 | 0.008721 |
| 04 Recovery, heterogeneous, notes | 0.118015 | 0.122033 | +0.004017 | 0.411597 | 0.413945 |
| 06 Route choice | 0.019598 | 0.019598 | 0 | 0.189637 | 0.189637 |
| 08 Continuing linkage | 0.031303 | 0.031303 | 0 | 0.084579 | 0.084579 |
| **Mean** | **0.047179** | **0.047887** | **+0.000708** | **0.173064** | **0.173494** |

Changes are computed before rounding. Law-average changes range from zero to +0.004017. The scale is 1 for binary outcomes, 180 days for restricted mean survival time (RMST), and the generator’s reference standard deviation for continuous outcomes. Absolute errors in original units and the interval endpoints are in [draws.csv](draws.csv). None of the law-average directions can reverse under positive rescaling, although the size of the pooled difference depends on the choice of scale.

### What the text comparison can tell us

Only four draws exercised the change. All eight associated fits used the same CPU text encoder with no fallback. The notes contain no numeric mentions. Without notes all 12 paired outputs matched, including the stored out-of-fold values. The recovery family describes sleep in different words at the query site. Query effect prediction requires semantic transfer across these wordings. The population ATE target uses the context distribution.

On the four text draws the mean scaled ATE error rose from 0.063252 to 0.065377. On law 04 the **scaled PEHE** changed from 0.46605 to 0.45944 on draw 0 and from 0.35715 to 0.36845 on draw 1. Mean centered PEHE rose from 0.35219 to 0.36806. Rank correlation fell on both draws. The four-draw mean out-of-fold treatment log loss increased from 0.57184 to 0.57292 and scaled factual outcome RMSE increased from 0.55037 to 0.55125. Propensity RMSE against true probabilities decreased slightly, from 0.09336 to 0.09227. These mixed changes do not demonstrate improved confounding adjustment.

The two text laws share a family. The heterogeneous law does not require multiplication of structured and text features. The option changes propensity and outcome representations together. This trial cannot establish which component caused the changes or rule out a benefit on a different interaction structure. I make no significance or equivalence claim from these two draws per law.

### Safety and heterogeneity

- Both methods released 12 of 12 identifiable estimates. All 12 intervals included the population truth for each method. Mean scaled interval width was 0.32315 and 0.32332 respectively. These are observed hits across a small panel, insufficient for inference on nominal coverage.
- All four identifiable nulls stayed flat at the prespecified SD tolerance of `1e-10` and all four intervals contained zero. Undefined correlations are blank. In each of the eight identifiable heterogeneous draws, both methods varied their predictions and beat predicting their own estimated ATE for every patient.
- Both methods genuinely suppressed all four structurally unidentified estimates, with missing point and interval predictions. There were no advisory-only abstentions. Every reported bound contained the applicable population compatible range. The bounds were wide.

| Structural failure | Affected population | Compatible range | Reported draw 0 | Reported draw 1 |
|---|---:|---:|---:|---:|
| 05 Missing treatment arm in some strata | 40.54% | [−0.232, 0.174] | [−0.535, 0.465] | [−0.503, 0.498] |
| 07 Missing follow-up in some strata, days | 61.61% | [−18.18, 22.87] | [−111.78, 107.91] | [−109.99, 106.35] |

The reference ranges allow arbitrary missing-arm risks or remaining survival times after the support endpoint. Containment is a separate diagnostic from coverage of the simulated point truth. It does not imply tight or calibrated bounds.

### Patient-level support flags need caution

An exploratory check after scoring compared the union of explicit query warnings against each law's true unsupported mask. The per-draw counts are included in [draws.csv](draws.csv). The two methods gave identical warnings.

| Law and draw | Truly unsupported | Flagged correctly | Missed | False flags |
|---|---:|---:|---:|---:|
| 05, draw 0 | 68 | 22 | 46 | 0 |
| 05, draw 1 | 83 | 30 | 53 | 0 |
| 07, draw 0 | 109 | 109 | 0 | 3 |
| 07, draw 1 | 125 | 125 | 0 | 0 |

The population decision correctly withheld all four studies. But `query_positivity_supported` flagged **52 of 151** patients lacking treatment overlap across the two route-restriction draws. The other 99 should not be interpreted as having verified support. This matters if a downstream caller tries to recover an effect in a selected subgroup after a population abstention. Follow-up warnings found all 234 affected patients in the linkage draws and included three extra patients. These are counts within four studies sharing fitted rules. They do not provide independent patient-level estimates of sensitivity.

## Development evidence and outstanding problems

The [nine-pair pilot](pilot.csv) used draw zero on the earlier public development splits. The original baseline was `bf06c950` and the candidate was a preliminary implementation. These fits preceded the shared fixes and the interaction cutoff safeguard. They were still running when the trial estimators were locked. No pilot ranking was used to pick a holdout method. The [source reconstruction instructions](verify.md) cover both pilot versions.

| Development stress test | Original ATE | Pilot centered ATE | Implication |
|---|---:|---:|---|
| R4 01, confounded null | +0.19962 | +0.20256 | Both intervals missed zero despite flat conditional effects |
| R5 01, confounded null | −0.17112 | −0.17267 | Both intervals covered zero |
| R5 02, strong multimodal null | +0.24696 | +0.24636 | Both intervals missed zero and both varied by patient |
| R5 03, incomplete follow-up | +4.19351 | +4.14118 | Both released a point estimate |
| R5 05, incomplete treatment overlap | +0.02117 | +0.02081 | Both released a point estimate |

On R5 02 the predicted effect SD increased from 0.05483 to 0.07004. The signed empirical AIPW error product was +0.24540 versus +0.24487. Its persistence suggests that errors in the two nuisance estimates still align. Flattening the conditional effects alone would leave the population bias. The pilot’s mean scaled absolute ATE error on the three identifiable nulls rose from 0.16931 to 0.17027. On the four other identifiable development studies it changed from 0.03428 to 0.03341, with essentially unchanged mean scaled PEHE. These older development laws have been used repeatedly. R5 07 and 08 also retain the prior audit’s documented two-decimal rounding approximation.

After scoring, I ran the [frozen corrected default](corrected.csv) on **all nine** of those same development draws without any tuning. This is a retrospective regression check. All nine inputs matched the pilot. Eight prediction digests matched the original baseline exactly. On R5 08 the ATE changed by +0.00000212 and PEHE by +0.000000115. The corrected default still missed two of the three identifiable null intervals, opened a nonconstant effect on R5 02 and released estimates on both structural traps. That last result rules out treating the four R6 suppressions as evidence of reliable support detection across designs.

## Reproducibility and review

| Checkpoint | Local commit | Contents |
|---|---|---|
| Prior state | `bf06c950` | Gemini’s Round 3 response |
| Estimator freeze | `cbcd2495` | [Plan](plan.md), [boundary protocol](protocol.md), shared fixes, candidate, runner and tests |
| Trial source | `82949bab` | [R6 generator](../../../benchmarks/swarm_bench_v1/adversarial_healthcare_r6_dgps.py) and oracle checks |
| Launch | `5f2712e6` | [Seal](seal.json), [attempt](attempt.json) and pre-score [honesty notes](honesty.md) |
| Before scoring | `94cf4ca1` | [Jobs](jobs.json) and [frozen prediction inventory](frozen.json) |
| After scoring | `b20d364a` | [Scores](scores.json), [independent review](post.md), pilot and [public probes](probes/) |

Each worker received one anonymous, factual-only study through a non-pickled archive. Each ran in a fresh interpreter from a stripped source copy, with no benchmark imports. The roster, pre-fit target fingerprints, text model and 253 source entries were independently checked. All 16 draws regenerated identically and there were no duplicate study or cohort fingerprints among them or against the nine development draws. The agents shared a user account. Role separation, message discipline, reviewed code and local checkpoints provide evidence of the procedure. They cannot prove that the filesystem prevented access or that no unrecorded work occurred.

The median fit times under concurrent CPU load were 132.88 seconds for the corrected default and 137.99 seconds for the candidate. From the first recorded job start to the last stop, 12 concurrent slots took 496.1 seconds. Summing the 32 worker durations gives 5,405.3 seconds. The pilot and tests overlapped the trial. Treat timing as descriptive. The [verification guide](verify.md) reproduces [summary.json](summary.json) and the per-draw tables without fitting another estimator to R6.

All five mandatory public probes passed for the opt-in code. Maximum discrepancies were 1.19e−8 for treatment reversal, 1.92e−8 for continuous outcome rescaling, 0.001115 for column order and coding (tolerance 0.002) and 3.68e−10 for query batch changes. The public confounded-null checks all passed. They did not expose the stronger development counterexamples above. The optional high-dimensional noise probe was not repeated, so the previous issue remains open.

**72 distinct targeted tests passed** after restoring the historical fixtures for one legacy test. The first archived run of the 18-test regression selection returned 17 passes and one missing-file error at `tests/test_unified_v35.py:2383`. The archive omitted `docs/swarm/results_adv_r4_dev_50e64ae2.json`. In the full lab the affected test and the A60-4 merger test both passed, including the optional check of previously stored R5 artifacts. There was no change to the estimator, the holdout protocol or any test assertion. The full repository suite was outside this targeted run. The [commands](verify.md#test-selection) document the selection. All four summary files reproduced byte for byte from the saved artifacts in a second archive.

## Recommendation for the deadline

Keep the shared fixes. Retain the corrected default as the research comparator. Avoid treating a pass on R6 as clearance for unsupported subgroups or heavily confounded text studies. Prioritize the existing confounded nulls and support failures before adding encoder complexity. For a future experiment, separate the two changes with prespecified development ablations, include data where both modalities are jointly necessary for adjustment, and assess population withholding separately from patient-level detection. Require independent new laws for a confirmatory comparison. **R6 is consumed.**
