# Astra — Round 10 Audit #3 (Cycle 1): Pre-Freeze Audit & Sealed-Unseal Gate (752cbd8a)

**Independent external scientific, statistical, implementation and custody audit**  
**Audit date:** 2026-12-29  
**External audit cycle:** 1 of 2  
**Audited checkout:** `/data1/ken/pcori_dev/r10-freeze`

---

## 1. Executive Gate 3 verdict

# BLOCK — KEEP [VETO/HOLD: R10_SEALED_UNSEAL] ACTIVE

**I withhold `[APPROVED: R10_M3_PREFREEZE]`.**

The frozen execution identity, submitted artifact commitments, static anti-cheating audit and named sealed-runner recovery corrections survived independent verification. The frozen estimator and scientific evidence do not satisfy the pre-unseal requirements.

Three independently established findings are sufficient to block authorization.

1. **Material inner-fold treatment leakage.** Changing two held-out treatment assignments, while keeping the split fixed, changed predictions for those same held-out observations. The maximum propensity difference was `0.3944282823`. The maximum Riesz-weight difference was `6.3483191257`.
2. **Historical baseline implementation drift.** The frozen Round 9 preset produces different identification bounds and confidence limits from `5a8fd576` on a synthetic positivity violation. Restoring the archival bounds implementation in memory restored the archival outputs exactly.
3. **Four mandatory development gates failed.** Independent offline reconstruction reproduced the submitted frozen scorecard SHA-256 exactly. The scorecard fails Gates 1, 2, 3 and 5. The locked protocol explicitly requires all six gates at M3.

I also established material saved-model validation deficiencies and identified limitations in the evidence supporting retrospective M2 operational cleanliness.

### 1.1 Decision ledger

| Decision | External ruling |
|---|---|
| Detached freeze identity | **PASS** |
| Submitted file and evidence commitments | **PASS — 22/22** |
| Static anti-cheating and legacy hash checks | **PASS** |
| Outer-fold isolation on exercised synthetic paths | **PASS** |
| Exact inner-fold isolation | **FAIL — P0** |
| Historical baseline implementation equivalence | **FAIL — P0** |
| Frozen development Gates 1–6 | **FAIL — 2/6** |
| Persistence API regression suite | **PASS — 17/17** |
| Independent persistence strictness audit | **FAIL — P1** |
| Named sealed-runner recovery corrections | **PASS** |
| `[HOLD: R10_SEALED_RUNNER_PRE_M3]` | **CLEAR for the named M1 runner defects** |
| Prior-dev evidence reconstruction | **PASS — REVIEW_REQUIRED** |
| `[APPROVED: R10_M3_PREFREEZE]` | **WITHHELD** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **KEEP ACTIVE** |
| Production default | **Retain `V35_BASE`** |
| Authorized sealed executions | **0** |

The narrow runner clearance does not authorize execution. The broader scientific and operational veto remains binding.

### 1.2 Consolidated severity count

| Priority | Open findings |
|---|---:|
| P0 — Critical integrity blockers | **2** |
| P1 — Material correctness or evidence blockers | **3** |
| P2 — Nonblocking maintenance | **1** |

The mandatory human disposition of `REVIEW_REQUIRED` remains an additional outstanding authorization prerequisite.

---

## 2. Execution integrity and commitments

### 2.1 Checkout and custody

| Commitment | Independently observed | Result |
|---|---|---|
| Execution HEAD | `752cbd8a91c3fe44e3c40da8993060dd45f3f479` | PASS |
| Checkout mode | Detached HEAD | PASS |
| Estimator freeze | `da10c06b181fcef2af639d6084ced5c279235723` | PASS |
| `HEAD:oci` | `463e334ecdef4dea5d80481a7c79fc5924c93f57` | PASS |
| `da10c06b:oci` | `463e334ecdef4dea5d80481a7c79fc5924c93f57` | PASS |
| M1 development lock | `52a7472cb90bbc43e678b6459d8f6f8b6cbf9526` | PASS |
| Round 9 archival commit | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` | PASS |
| Round 9 archival `oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` | PASS |
| M1 development-lock `oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` | PASS |
| `da10c06b..752cbd8a -- oci benchmarks docs` | 0 bytes | PASS |
| `52a7472c..752cbd8a -- D A P M L T` | 0 bytes | PASS |
| Development runner through estimator freeze | 0 bytes changed since `52a7472c` | PASS |
| Initial `git status --porcelain --ignored` | 0 bytes | PASS |
| Final `git status --porcelain --ignored` | 0 bytes | PASS |
| Python | 3.13.7 | PASS |
| Production claim directory before audit | Absent | PASS |
| Production claim directory after audit | Absent | PASS |
| Production claims acquired by this audit | 0 | PASS |
| Sealed executions or fits by this audit | 0 | PASS |
| Real benchmark fits by this audit | 0 | PASS |
| Sealed internals disclosed in this report | 0 | PASS |
| Audit temporary directories remaining | 0 | PASS |

The final checkout identity was rechecked after temporary-file cleanup.

The execution commit changes only the two Round 10 runners and their corresponding test files relative to the estimator freeze.

All Python execution used bytecode suppression, offline model settings, CPU-only visibility and single-thread numerical-library settings. Synthetic temporary output was confined to `/tmp`.

### 2.2 Locked scientific and protocol SHA-256 commitments

Every value in this table was independently recomputed from the audited checkout.

| Artifact | SHA-256 | Result |
|---|---|---|
| D — Generator | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | MATCH |
| D — Normalized executable AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` | MATCH |
| A — Anti-cheating | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | MATCH |
| P — Protocol | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | MATCH |
| M — Manifest document | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | MATCH |
| L — Legacy sealed runner | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | MATCH |
| T — Generator tests | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | MATCH |

The normalized generator AST was independently reconstructed under Python 3.13.7 by removing only the `_eval_numeric_law` documentation-string node, consistent with Audit #1l §3.4.

### 2.3 Execution runner and test SHA-256 commitments

| Artifact | SHA-256 | Result |
|---|---|---|
| R — Development runner | `e2c82b36e12ebae37c39d8ab1e57e76217b34d0f862aa4e476ccf6a6faf18ce1` | MATCH |
| S — Sealed runner | `0e49370d29236b032d28bd90c9ecb9858de1e4293eeea730f8ebcd3a059179fa` | MATCH |
| J — Adjudicator tests | `651137812b9a6348aa83ec4f9ff6214e9c930bad43e615310a02f51f2639debe` | MATCH |
| K — Sealed-runner tests | `d1ec8ff93806eaf2878f25b7a913a9de5762b5a23a15674dd22e01b4db5a465b` | MATCH |

### 2.4 Manifest commitments

| Manifest | SHA-256 | Verification |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Stored evidence and prior commitment agree |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Runner pin, dry-run plan and prior commitment agree |

**Qualification.** I did not execute either live manifest builder. The generator's manifest construction invokes population and reference computations. Executing those functions would conflict with the explicit zero-benchmark-execution constraint.

The unchanged generator bytes, matching normalized AST, previously recorded manifest commitments, development records and sealed-runner pin provide strong continuity evidence. Independent live regeneration remains unperformed in this cycle.

### 2.5 Estimator configuration commitments

I instantiated all three presets and independently ran the canonical configuration digest calculation.

| Preset | SHA-256 | Result |
|---|---|---|
| `V35_BASE` | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| `round9_unified` | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| `round10_unified` | `c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8` | MATCH |

All ten Round 10 configuration flags were disabled in both historical presets and enabled in the candidate.

Section 4 documents why matching configuration digests provide insufficient assurance of historical implementation equivalence.

### 2.6 M3a evidence SHA-256 commitments

The evidence package was inspected read-only at

`/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/`

| Evidence artifact | Independently recomputed SHA-256 | Result |
|---|---|---|
| `v35_base_m1/scorecard.json` | `019b4c8f90be48853c3c9557386af1310fa7dfed673a62783f7568226331d294` | MATCH |
| `round9_unified_m1/scorecard.json` | `90ae7215c7fb5ecb5f8f4f7eff37c1fbec4969aa15837b46c79b928c00c14358` | MATCH |
| `round10_unified_m3_freeze/run_meta.json` | `d9ae5bb42dee29eba36c71b3d0935afe45bd844d7b0dd389d3e96ad220b10c60` | MATCH |
| `round10_unified_m3_freeze/jobs_sha256_manifest.json` | `a48884dc2784acf541c1149cb795b6660c0b5646d991531967114c0674b377cd` | MATCH |
| `round10_unified_m3_freeze/scorecard.json` | `c5fb61050693fdbef587a7aa4fb6517525e2ff08d4d69d37e08f1fdefdaa19aa` | MATCH |
| `round10_unified_m3_freeze/scorecard.md` | `7b07c17fb3e875581cb946fde4fbe4708e200242b6d145a90456e3206c19bf54` | MATCH |
| `gate6_m3_freeze.json` | `454749f3e7b971ab930e611952cb246e74d303f79ab8edb672df8b0324085045` | MATCH |
| `m3_companion_attestations.json` | `3d92526ebb69bfcfd4ef43f4c31bd1c0eada06fd8345933136114b2741dac550` | MATCH |
| `r10_prior_dev_regression_m3/run_manifest.json` | `37292ca0f124c562980ee7579b872fe97043d7ae798ce19addaa6f6777432d4e` | MATCH |
| `r10_prior_dev_regression_m3/summary.json` | `fb5b231c0c0878837e91dba8c56d0783432465bec8dce2b919ec4fccd2505dc5` | MATCH |
| `r10_prior_dev_regression_m3/summary.md` | `42e0a080a4a7012511dd58b7d534eb738d4d1af3aa964fdfbf4889fbcf89db56` | MATCH |
| `r10_prior_dev_regression_m3/r10_prior_dev_registry.json` | `78df93ead42ab3e934cb3b9df59c3b2ae2a0a04681ccabb352a385b33f20d2f4` | MATCH |

**All 12 submitted evidence-file commitments match.**

### 2.7 Executed test accounting

| Test group | Observed result |
|---|---:|
| Round 10 adjudicator and sealed-runner synthetic tests | **91 passed, 2 deselected** |
| Round 9 golden and `v2` tests | **2 passed**, including all four golden vectors |
| Round 10 persistence API | **17 passed**, one expected duplicate-member warning |
| Selected numeric, calibration, support, OAL and schema tests | **10 passed** |
| Additional CATE, RMST and inactive-path tests | **4 passed** |
| **Total completed passing pytest cases** | **124** |

The two deselected cases were:

- `test_astra_m1f_p0_03_real_dev_laws_zero_fit_wall_eif_and_both_serializers`
- `test_astra_m1f_p0_03_sealed_wall_eif_canonical_rescore_roundtrip`

Both directly invoke real development-law `sample_draw()` operations. Their zero-fit designation does not remove the development-generator execution. I excluded them to comply with the stricter execution constraint.

Consequently, I cannot certify an independently executed `93/93` result.

A redundant, separately queued full Track A/B/C invocation was interrupted during collection, before executing any cases, because two optional fixtures request three fold workers. The 14 selected single-worker Track tests above completed independently.

No real benchmark study was fitted or generated by this audit.

---

## 3. Pillar 1 — Frozen estimator integrity, leakage and persistence

### 3.1 Authoritative hygiene

**PASS.**

I executed the specified freeze-mode hygiene verifier under Python 3.13.7, including the expected execution commit, expected estimator tree, frozen estimator commit and dual runner pin checks.

| Hygiene check | Observed |
|---|---:|
| Static estimator files checked | 33 |
| Static anti-cheating violations | **0** |
| Active pipeline modules checked for forbidden allocation calls | 28 |
| Active `np.empty` calls | **0** |
| Legacy files authenticated | **5/5** |
| Modified legacy files | 0 |
| Active benchmark imports | **0** |
| Authorized historical schema imports | 4 |
| Retired-suite references in estimator | 0 |
| Production-default digest match | True |
| Dual runner pins match | True |
| Detached identity | True |
| Dirty bytes before and after hygiene | 0 / 0 |
| Overall authoritative freeze hygiene | **PASS** |

The authorization-record check was skipped because no authorization record was supplied. Freeze hygiene therefore supplies no independent M4 authorization.

### 3.2 Cumulative estimator source review

The archival-to-freeze diff contains **14 changed or added pipeline modules**, with 21,566 insertions and 1,050 deletions.

| Module | Review disposition |
|---|---|
| `arm_calibration.py` | Candidate calibration additions and shared calibration refactoring reviewed |
| `encounter_splits.py` | Fitted encounter-map retention reviewed |
| `feasibility.py` | OAL and IV screening reviewed, with an isolation qualification |
| `featurizer_v2.py` | Fitted preprocessing export and reconstruction reviewed |
| `fitted_predict.py` | Stored-state prediction and transformed kernel support reviewed |
| `followup_support.py` | Fold-local support and query evaluation reviewed |
| `joint_support.py` | Support localization and exported predicates reviewed |
| `neural_numeric.py` | General physical-unit processing verified, historical-path drift identified |
| `neural_text.py` | Fitted transform and representation export reviewed |
| `persistence.py` | Archive and state validation reviewed, material deficiencies reproduced |
| `round3_components.py` | Cross-modal feature discovery, Riesz and kernel changes reviewed |
| `schema.py` | Coupled-field, bounded-outcome and versioned digest requirements reviewed |
| `stratified_bounds.py` | Material historical baseline drift reproduced |
| `unified_v3.py` | Preset construction, fold selection, nuisance estimation and calibration reviewed |

The review used cumulative source differences, targeted semantic inspection, AST scans and independent executable probes. It does not constitute a formal proof over every branch of the 21,566 inserted lines.

#### Anti-cheating conclusions

I found no evidence of:

- Hardcoded Round 10 development or sealed law identifiers in the estimator.
- Direct oracle access or hidden query-label use in the exercised paths.
- New benchmark imports in active estimator modules.
- `pickle`, `copyreg`, `dill` or `joblib` deserialization.
- A benchmark-specific clinical concept or analyte lookup mechanism.
- Unauthorized changes to the locked scientific generator, firewall, protocol or legacy retirement runner.

The numeric implementation uses recognizable general-purpose physical-unit decomposition, compositional scaling, longitudinal differences, ranks, empirical-distribution transformations and nonlinear bases. Those mechanisms are scientifically defensible as general feature engineering.

The numerical parser also changes historical behavior. That separate qualification is material to the paired comparison.

### 3.3 Outer-fold isolation

**PASS on exercised paths.**

I generated a synthetic multimodal binary study, fixed its outer fold assignment, modified both treatment and outcome on the validation rows, and captured the actual first-fold inputs and outputs from the candidate pipeline.

The pipeline was rerun with the same training observations and identical fixed folds.

| Component | Maximum absolute difference |
|---|---:|
| Training feature bundle | `0.0` |
| Validation feature bundle | `0.0` |
| Query feature bundle | `0.0` |
| Validation propensity | `0.0` |
| Query propensity | `0.0` |
| ATE-specific validation propensity | `0.0` |
| Validation arm 0 | `0.0` |
| Validation arm 1 | `0.0` |
| Validation CATE experts | `0.0` |
| Validation CATE contrast | `0.0` |
| Query CATE contrast | `0.0` |
| Deployed validation arm predictions | `0.0` |
| Deployed query arm predictions | `0.0` |
| Validation Riesz arm 0 | `0.0` |
| Validation Riesz arm 1 | `0.0` |

A separate synthetic probe used deterministic mock text and numeric encoders. Training, validation and query representations were unchanged under the outer validation-label intervention.

The same probe compared the original query batch with its first observation queried individually. The tested manual, longitudinal, numeric, semantic, temporal, lexical, SVD, encounter and neural numeric feature blocks all gave exactly `0.0` difference.

The approved stored Gate 6 evidence also reports exact query-batch independence for both arms and CATE.

These results provide useful positive evidence for outer-fold isolation and row-independent transformations.

### 3.4 AUD10-M3-P0-01 — Material inner-fold treatment leakage

**OPEN — P0.**

Source: [unified_v3.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/unified_v3.py), particularly lines 16860–16878, 17147–17155, 17352–17356 and 18249–18253.

#### Independent reproduction

I exercised `round10_unified()` on a synthetic binary study with the default five outer folds and default candidate algorithmic settings, using one fold worker and CPU execution.

The reproduction used a synthetic Gaussian design and treatment allocation independent of any benchmark generator.

I captured the actual outer-fold arguments and the inner out-of-fold nuisance arrays passed into `fit_fold_local_oal_propensity_blend()`.

The intervention preserved:

- The outer training and validation partition.
- The inner training and validation partition.
- Every inner-training treatment assignment.
- All outcomes.
- All covariates.
- The first treatment assignment used for physical-arm orientation.

Only two treatment labels inside the selected inner validation fold were changed.

| Quantity | Original | Perturbed |
|---|---:|---:|
| Synthetic context observations | 90 | 90 |
| Outer training observations | 72 | 72 |
| Inner validation observations | 24 | 24 |
| Treated count in the outer training set | 21 | 19 |

The intervention crosses the shared small-arm learner-selection boundary.

#### Observed held-out differences

| Inner validation quantity | Maximum absolute difference |
|---|---:|
| `X_tr` entering OAL | `0.0` |
| `e_in` | **`0.3944282823054016`** |
| `alpha0_in` | **`5.391702675947531`** |
| `alpha1_in` | **`6.348319125662066`** |
| `mu0_in` | **`0.24936901228204222`** |
| `mu1_in` | **`0.08263209590167364`** |

Restoring the original labels returned every measured difference to exactly `0.0`.

An independent three-outer-fold reproduction also demonstrated the defect.

| Inner validation quantity | Three-fold reproduction |
|---|---:|
| `e_in` | `0.22453285827686864` |
| `alpha0_in` | `2.031177100562084` |
| `alpha1_in` | `3.0115592606099906` |
| `mu0_in` | `0.238941046385298` |
| `mu1_in` | `0.36309299010983215` |

#### Root cause

`small_n_r9` is computed from the entire outer training treatment vector before inner cross-fitting. It subsequently controls the propensity and arm-outcome learner sets used for inner out-of-fold prediction.

Consequently, the treatment assignments of observations in `I_m` influence which models are used to predict those observations.

The underlying selection logic is inherited from earlier code. Its presence predates this freeze. The candidate actively uses it, and the Round 10 OAL implementation consumes the resulting nuisance arrays.

A further synthetic multimodal intervention that changed the physical-arm orientation produced much smaller, reproducible nonzero inner differences, reaching approximately `9.24e-14` in the Riesz arrays. Repeating the original input produced exact equality.

Those floating-point differences independently qualify the strict zero-difference claim. The larger learner-selection reproduction establishes substantive leakage without relying on floating-point interpretation.

#### Scientific consequence

Inner validation predictions influence nuisance comparison, calibration, propensity blending and variance-selection decisions.

The demonstrated failure invalidates the claimed exact inner-fold decoupling. The successful outer-fold isolation probe does not resolve that violation.

I have not quantified its contribution to the submitted development scorecard, and I do not claim it explains any particular development result.

#### Minimal correction

1. Determine every inner learner-eligibility decision exclusively from the corresponding inner training observations.
2. Keep inner stacking and calibration inputs consistent with the training-local learner set.
3. Derive inner arm orientation and clipping parameters from the applicable training partition wherever they influence held-out nuisances.
4. Add fixed-partition perturbation tests crossing the small-arm boundary in both directions.
5. Require exact equality of inner propensity, Riesz and arm predictions before merging.

The corrections require a new estimator freeze and renewed scientific evidence.

### 3.5 AUD10-M2-P1-05 — OAL closure assessment

**Original supervised cross-modal input removed. Broader isolation certification withheld.**

Source: [feasibility.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/feasibility.py), lines 1320–1663, and `unified_v3.py`, lines 18778–18804.

The requested `Z_extra_in_by_fold` interface does not exist in the frozen implementation.

The actual correction in `e9ccc9e6` removes the formerly supplied outer-refit `Z_extra_tr` and `Z_extra_va` arguments from the deployed OAL call.

That eliminates the particular supervised outer-refit basis transfer identified in the original finding.

I independently exercised the active OAL blend using a synthetic design that triggered actual blending. I captured the inner candidate propensity predictions over the four penalty values.

| Fixed inner fold | Treatment perturbation | Outcome perturbation |
|---|---:|---:|
| 0 | `0.0` | `0.0` |
| 1 | `0.0` | `0.0` |
| 2 | `0.0` | `0.0` |
| 3 | `0.0` | `0.0` |

The active balanced-fold OAL calculation passed.

#### Additional sparse-fold qualification

The candidate arrays are initialized using the full outer-training treatment mean at `feasibility.py:1462–1465`. Inner folds with insufficient training-arm observations can skip replacement.

On a deliberately sparse synthetic inner partition, the resulting held-out candidate propensity changed by `0.029166666666666674` under a held-out treatment intervention.

The standard treatment-stratified splitter and current outer arm-count eligibility guard ordinarily prevent this particular sparse configuration. I therefore distinguish this helper-level fallback from the demonstrated production-path P0 finding.

A safe correction is to initialize skipped folds from their own training complement, or to deactivate the blend if complete honest out-of-fold predictions cannot be obtained.

**Disposition:** The original `Z_extra_tr` transfer is removed. End-to-end closure of the required inner honesty invariant is blocked by `AUD10-M3-P0-01`.

### 3.6 Arm and CATE calibration

The selected synthetic tests covered the beta-calibration family, log-odds stacking, CATE family stacking, treatment reversal, affine outcome transformations, low-ESS stabilization and propensity null candidates.

Independent arm-calibration measurements gave:

| Probe | Observed maximum difference |
|---|---:|
| Query single versus batch | `0.0` |
| Treatment relabeling with corresponding arm mapping | `0.0` |
| Binary outcome complement | `3.565e-10` |

The binary complement result is small numerical deviation. I do not represent it as bit-exact equality.

The tested candidate calibration routines passed their registered numerical tolerances. The independent outer-fold CATE and deployed-arm perturbation measurements were exactly zero.

The inner learner-selection defect remains relevant because calibration receives upstream nuisance predictions.

### 3.7 Regime C follow-up support and bounds

Sources: [followup_support.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/followup_support.py), [joint_support.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/joint_support.py), [stratified_bounds.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/stratified_bounds.py).

The exercised synthetic support detector identified a genuine conditional follow-up wall.

I independently changed validation treatment, observed follow-up times, event indicators and the corresponding study fields while holding the fold assignment fixed.

| Check | Result |
|---|---|
| Arm 0 training partition changes | 0 |
| Arm 0 validation partition changes | 0 |
| Arm 1 training partition changes | 0 |
| Arm 1 validation partition changes | 0 |
| Active arm 1 wall partition | Confirmed |
| Joint support under outcome replacement | Unchanged |
| Joint support single query versus batch | Unchanged |
| Training transform under extreme validation-covariate replacement | `0.0` difference |
| Cox `cv_l2` first evaluation row versus single-row evaluation | `0.0` difference |

The selected synthetic RMST regressions also passed horizon scaling, low-censoring, bounds and inactive-path checks.

The newly introduced penalty-selection behavior is scientifically reasonable for the candidate. Its unconditional use in shared historical code remains a separate baseline-integrity defect.

### 3.8 AUD10-M2-P1-06 and B4 schema hardening

**CLOSED.**

Source: [schema.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/schema.py).

The new line 841 condition properly limits the mandatory training-support metrics requirement to bounded outcomes.

| Case | Expected | Observed |
|---|---|---|
| Continuous Regime B with `fold_arm_tr_support_metrics=None` | Accept | PASS |
| Continuous Regime B with non-`None` training metrics | Reject | PASS |
| Binary Regime B with missing training metrics | Reject | PASS |
| Bounded strict `v3` with missing required training metrics | Reject | PASS |
| Coupled training-support contradiction tests | Reject | PASS |
| Joint clipping-aware ESS and leverage bound | Enforce | PASS |
| Tightened width-reduction tolerance | Enforce | PASS |
| Inactive low-censoring RMST serialization | Accept valid state | PASS |

I also independently exercised full-argument `validate()` calls, including treatment, outcome bounds, context outcome scale, seed and fold count, followed by strict `v3` digests.

The following synthetic states completed successfully:

- Binary positivity abstention, Regime B.
- Released small-sample RMST.
- Conditional follow-up abstention, Regime C.

All three returned valid 64-character strict prediction digests.

### 3.9 Persistence API

**Registered regression suite PASS. Independent strictness audit FAIL.**

Sources: [fitted_predict.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/fitted_predict.py), [persistence.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/persistence.py).

The complete `tests/test_r10_fit_predict_api.py` execution returned **17 passed**.

#### Positive verification

The registered tests and independent checks support:

- Zero-pickle model persistence.
- Successful ZIP and directory round-trips.
- Binary, continuous and RMST coverage.
- Multimodal mock-encoder parity.
- Released and abstained prediction coverage.
- Input immutability and repeated prediction determinism.
- Strict archive member whitelisting.
- Duplicate outer ZIP member rejection.
- Path traversal rejection.
- Encoder checksum enforcement.
- Array and LightGBM payload checksum mismatch rejection.

My separate synthetic Round 10 archive contained 2,131 numeric arrays. I found no context-length array and no matching raw manual training row.

The independent save/load comparison was bit-exact across both arms, CATE, propensity, ATE, standard error and both confidence limits.

Further inspection of all nine ordinary tabular archives and both mock multimodal archives found no matching full-context arrays, raw manual rows or complete note strings in the tested representations.

Some fitted kernels retain transformed training support matrices and sentence representations. These are model-dependent derived data. A zero-raw-row result does not establish anonymity or eliminate model privacy risk.

#### Strict JSON and directory checks

| Independent mutation | Result |
|---|---|
| Numeric overflow `1e500` | Rejected |
| `NaN` | Rejected |
| `Infinity` | Rejected |
| `-Infinity` | Rejected |
| Duplicate JSON key | Rejected |
| Unexpected hidden file | Rejected |
| Unexpected subdirectory | Rejected |
| Modified NPZ with unchanged checksum | Rejected |
| Duplicate internal NPZ member with matching payload checksum | **Accepted** |

#### AUD10-M3-P1-02 — Saved scientific state lacks complete integrity and semantic enforcement

**OPEN — P1.**

The loader verifies the numeric and LightGBM payloads against hashes stored in the manifest. It does not provide equivalent integrity protection for the scientific state stored in that manifest.

I independently demonstrated that an otherwise valid synthetic archive could load and return altered uncertainty estimates.

| Synthetic loaded prediction | ATE | Standard error | 95% confidence interval |
|---|---:|---:|---|
| Original | 0.021346 | 0.080703 | [−0.138235, 0.180927] |
| Changed saved standard error | 0.021346 | **0.000000** | [−0.138235, 0.180927] |
| Changed saved confidence limits | 0.021346 | 0.080703 | **[0.021346, 0.021346]** |

Both modified predictions passed saved-model prediction validation.

Additional malformed state fields were accepted by the loader and failed only during prediction. This includes inappropriate string-to-boolean and string-to-number conversions.

An unexpected state key was also accepted.

The relevant implementation is concentrated in `persistence.py:2420–2499`, where the loader directly reconstructs state fields using ordinary Python coercions.

#### Minimal correction

- Validate the complete saved-state schema before constructing fitted objects.
- Enforce exact scalar types, finite ranges, mandatory fields and allowed keys.
- Validate coupled inferential fields, including standard errors and confidence limits.
- Reject duplicate and unexpected internal NPZ members.
- Provide an independently retained digest covering the complete archive or canonical state when tamper authentication is required.

The current persistence implementation is promising and passes substantial regression coverage. I withhold production-readiness certification.

---

## 4. Pillar 2 — Historical baseline equivalence and production default

### 4.1 Default preservation

**PASS for configuration identity.**

`UnifiedCausalPipelineV35()` retains the exact committed `V35_BASE` configuration digest.

`round9_unified()` retains its canonical configuration digest.

All ten new Round 10 flags are disabled in both historical presets.

The candidate remains opt-in.

### 4.2 Independent archival execution comparison

I loaded the archival `oci/` tree directly from Git into an isolated in-memory Python import environment. No archival checkout was created or modified.

I compared deterministic synthetic studies between `5a8fd576` and the audited execution checkout.

The comparison covered both arms, CATE, propensity, ATE, standard error and both confidence limits.

| Synthetic ordinary study | `V35_BASE` | `round9_unified` |
|---|---|---|
| Binary | Bit-exact | Bit-exact |
| Continuous | Bit-exact | Bit-exact |
| RMST | Bit-exact | Bit-exact |

All six ordinary synthetic comparisons matched.

Those controls make the following counterexample particularly important.

### 4.3 AUD10-M3-P0-02 — Historical Round 9 baseline implementation drift

**OPEN — P0.**

The frozen production execution runner constructs the historical presets from the current estimator implementation.

The adjudicator permits the pinned candidate estimator tree when authenticating paired execution. That mechanism depends on the substantive preservation of the historical code paths.

I found two violations of that premise.

#### A. Unconditional `cv_l2` in stratified identification bounds

Source: [stratified_bounds.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/stratified_bounds.py), particularly lines 361–370, 499–547, 1450, 1455 and 1613.

The Round 10 changes introduce cross-validated regularization into shared stratified-bound nuisance fits.

The logistic call sites explicitly enable `cv_l2=True`. The Cox helper also defaults its new option to true.

These paths are reachable under `round9_unified()`, which enables stratified bounds.

I generated a synthetic binary positivity violation and evaluated the historical Round 9 preset on both implementations.

| Round 9 implementation | Stratified ATE bound | Stratified confidence bound |
|---|---|---|
| Archival `5a8fd576` | [−0.0413126893, 0.3170206441] | [−0.3246473066, 0.5708716815] |
| Frozen `752cbd8a` | [−0.0373470826, 0.3209862508] | [−0.3161071839, 0.5701911165] |
| Frozen implementation with archival bounds module substituted in memory | [−0.0413126893, 0.3170206441] | [−0.3246473066, 0.5708716815] |

Both original implementations correctly identified Regime B. Their reported scientific intervals differ.

Restoring only the archival bounds module restored all four archival endpoints exactly.

This establishes a specific causal link between the shared implementation change and the historical baseline output difference.

#### B. Historical extended numeric parser changed

Source: [neural_numeric.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/neural_numeric.py), particularly lines 206–210 and 487–499.

The historical extended-unit specification includes additional entries at the frozen execution head. The new compositional parser is reached whenever extended-unit parsing is enabled.

`round9_unified()` already enables the preprocessing options that select extended-unit parsing.

An independent synthetic physical-unit parser control changed from an unknown-unit result in the archive to a successfully normalized physical concentration at the execution head.

The parser modification may improve scientific functionality. It nevertheless changes the historical comparison implementation.

#### Scientific consequence

The `52a7472c` development baselines are authenticated to the archival implementation.

The current prior-development regression uses the execution-tree presets, as would the proposed sealed runner.

The historical comparator used during development therefore cannot be assumed equivalent to the historical comparator constructed at sealed execution.

This creates a material paired-comparison integrity defect. Its magnitude and direction on an untouched suite are unknown and must remain unknown before authorization.

#### Minimal correction

1. Preserve the archival fixed-penalty logistic and Cox computations for both historical presets.
2. Route candidate-only regularization through an explicit Round 10 option.
3. Restore the archival extended numeric parser behavior for Round 9.
4. Give compositional parsing its own candidate-controlled activation.
5. Add archival-to-current implementation regression tests covering positivity abstention, conditional follow-up bounds, extended numeric syntax and ordinary released predictions.
6. Repeat the historical comparison after correcting every shared path found to differ.

An alternative implementation could isolate authenticated historical execution code under independently verified archival imports, provided it preserves all existing anti-cheating, custody and paired-scoring requirements.

### 4.4 Frozen `v2` golden vectors

**PASS — 4/4 bit-exact.**

The requested `golden or v2` selection completed with two passing test functions.

The golden-vector function verified all four committed states. I also inspected the historical test changes and found no replacement of the frozen golden digest expectations.

This establishes historical serialization compatibility for the four vectors. It does not establish scientific equivalence of every estimator branch.

---

## 5. Pillar 3 — Sealed runner and named hold closure

### 5.1 Change inventory

Source: [run_r10_sealed_eval.py](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_sealed_eval.py).

The four requested files changed as follows relative to `8ff35cec`.

| Artifact | Diff size |
|---|---:|
| Development runner | 4 changed lines |
| Sealed runner | 1,643 changed lines |
| Adjudicator tests | 60 changed lines |
| Sealed-runner tests | 963 changed lines |

The combined diff contains 2,453 insertions and 217 deletions.

The substantive M1m runner corrections were introduced through `2403fc15`, carried unchanged into `5e42d378`, and subsequently supplemented by the execution pin and candidate configuration commitment.

The development runner change is confined to its candidate-freeze commitment and corresponding comment.

### 5.2 AUD10-M1E-P1-01 — Inconsistent receipt fallback

**CLOSED.**

The direct-publication fallback now invokes canonical claim-history validation and reconciles the output receipt with its corresponding external claim and ledger-head evidence.

Relevant implementation: `S:3382–3570`.

I independently revisited the synthetic custody directories produced by the regression fixtures and called the nonce-resolution implementation against their retained contradictory receipts.

| Synthetic receipt condition | Cases | Rejected |
|---|---:|---:|
| Inconsistent known-nonce history | 6 | **6** |
| Internally consistent mirror contradicting external history | 6 | **6** |

The unauthorized temporary evidence remained present in the inspected fixtures.

The registered M1m recovery test additionally exercises repeated rejection across publication, worker recovery and related paths.

The original direct-publication residual is closed.

### 5.3 AUD10-M1E-P1-01 — Completed contradictions in truncated JSON

**CLOSED for the named residuals.**

Relevant implementation: `S:1963–2166`, `2390–2934` and `2935–3069`.

The implementation now retains completed nested fields and incomplete-value kinds, validates the relevant identities, and participates in cross-entry consistency checks.

Independent synthetic document checks rejected:

- Contradictory completed checkpoint configuration commitments.
- Contradictory estimator configuration commitments.
- Invalid completed validation digests.
- Contradictory nested prefix study commitments.
- Completed wrong-type claim identifiers.
- Incomplete values with an incompatible claim identifier type.
- Duplicate keys.
- Numeric overflow.
- Complete documents misclassified as proper interrupted prefixes.

The registered M1m regression also covers conflicts involving sibling artifacts and partially written prediction arrays.

Valid interrupted-prefix controls continued to be accepted.

### 5.4 AUD10-M1M-P1-01 — Candidate checkpoint commitment before estimator field

**CLOSED.**

The candidate configuration commitment is frozen at

`c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8`.

`S:2658–2692` independently selects the expected candidate configuration when a completed checkpoint commitment is present in an interrupted document.

The implementation no longer requires the later estimator-configuration field to have already been serialized.

My independent truncated-document control was rejected on the canonical checkpoint commitment. The corresponding registered production-writer regression passed.

### 5.5 Exact UTF-8 and JSON whitespace

**CLOSED.**

The runner implements restricted incomplete UTF-8 handling and explicitly limits trailing whitespace to the JSON-defined characters.

| Independent control | Result |
|---|---|
| Invalid terminal UTF-8 cases | **6/6 rejected** |
| Non-RFC trailing whitespace cases | **5/5 rejected** |
| Valid incomplete multibyte sequence inside open string | Accepted |
| Valid interrupted object | Accepted |
| Complete object submitted as interrupted prefix | Rejected |

I found no remaining references to the four prohibited cleanup constructs `rmtree`, `shutil`, `full_digest_re` or `pref_digest_re` in the sealed runner.

### 5.6 Dual runner freeze pins and dry-run plan

| Required property | Observed |
|---|---|
| `R::FROZEN_CANDIDATE_FREEZE_COMMIT` | `da10c06b181fcef2af639d6084ced5c279235723` |
| `S::FROZEN_ESTIMATOR_BASELINE_COMMIT` | `da10c06b181fcef2af639d6084ced5c279235723` |
| `clean_provenance_ok` | `True` |
| `estimator_tree_matches_frozen` | `True` |
| `git_dirty` | `False` |
| `expected_total_jobs` | `768` |
| Dry-run exit status | 0 |
| Claim directory following dry run | Absent |

The dry-run implementation explicitly uses `include_live_manifest=False`. It did not execute an evaluation, acquire a claim or regenerate sealed data.

### 5.7 AUD10-M2-P2-04

**CLOSED.**

The synthetic adjudicator fixtures now accommodate the pinned execution tree while preserving archival identity checks. The relevant dual-baseline tests passed in the eligible synthetic suite.

The independent historical-behavior counterexample in Section 4 concerns a different limitation of the execution-tree equivalence premise.

### 5.8 Explicit runner ruling

**CLEAR `[HOLD: R10_SEALED_RUNNER_PRE_M3]` for the originally named M1 runner-remediation requirements.**

I found sufficient evidence to close the three Audit #1l residuals and the subsequent candidate-checkpoint pin issue.

**KEEP `[VETO/HOLD: R10_SEALED_UNSEAL]` ACTIVE.**

The scientific and historical-pairing defects prevent authorization even with the named runner defects closed.

---

## 6. Pillar 4 — M3a evidence, scientific gates and historical regression

### 6.1 Development sweep authentication

Sources: [Frozen development scorecard](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/round10_unified_m3_freeze/scorecard.json) and [locked protocol](file:///data1/ken/pcori_dev/r10-freeze/docs/swarm/round10/protocol_r10.md).

I loaded the completed directories using the frozen runner's manifest-enforcing job reader. I separately parsed the job files with duplicate-key and nonstandard-numeric rejection and reconciled their stored identities.

| Evidence directory | Commit | `oci` tree prefix | Jobs | Errors |
|---|---|---|---:|---:|
| `v35_base_m1` | `52a7472c` | `125cdf52db` | 120 | 0 |
| `round9_unified_m1` | `52a7472c` | `125cdf52db` | 120 | 0 |
| Candidate sweep 1 | `f7c51cc4` | `90739c0159` | 144 | 0 |
| Candidate sweep 2 | `f4c8a07c` | `8e85f98cc3` | 144 | 0 |
| Candidate sweep 3 | `39fb2a39` | `13810971cc` | 144 | 0 |
| Candidate sweep 4 | `3eb2fe20` | `5e29617129` | 144 | 0 |
| Frozen candidate | `752cbd8a` | `463e334ecd` | 144 | 0 |

**960 stored development job records were inspected across the seven directories.**

Every inspected job had successful status. The Git-resolved estimator trees matched the declared run trees. The frozen candidate and paired baseline configuration digests matched their independently instantiated presets.

I also verified matching factual study digests, oracle fields and stored underlying arm and treatment-effect truth arrays across the frozen candidate and both baseline directories.

This supports correct development pairing.

### 6.2 Independent offline scorecard reconstruction

**PASS for deterministic stored-record reconstruction.**

I independently reconstructed the development law metadata and study-digest expectations from the existing records, reconciled the paired factual records and supplied the resulting read-only metadata to the frozen `score_records()` implementation.

This avoided invoking the real generator or its `sample_draw()` methods.

I retained the original generation timestamp and existing job-manifest metadata for byte-level comparison.

| Check | Result |
|---|---|
| Frozen candidate records | 144/144 |
| Factual studies | 120/120 |
| Numeric ablations | 24/24 |
| Primary baseline | 120/120 |
| Secondary baseline | 120/120 |
| Execution errors | 0 |
| Invalid states | 0 |
| False ATE abstentions | 0 |
| Reconstructed JSON object equality | True |
| Reconstructed Markdown equality | True |
| Reconstructed JSON SHA-256 | `c5fb61050693fdbef587a7aa4fb6517525e2ff08d4d69d37e08f1fdefdaa19aa` |

The internal aggregate jobs commitment also matched

`d0f59dc2d339e9023e12f305f16387aaf392d15118d46964ac2be354efd5045a`.

This verifies deterministic scoring consistency against the supplied records.

Independent physical regeneration of the studies and oracle populations was excluded by the execution constraint. The reconstruction therefore does not independently establish the original generator-to-record relationship.

### 6.3 AUD10-M3-P1-01 — Mandatory development gates remain failed

**OPEN — mandatory M3 blocker.**

The locked [protocol §5](file:///data1/ken/pcori_dev/r10-freeze/docs/swarm/round10/protocol_r10.md) requires successful development Gates 1–6 against both baselines at M2 and M3.

The authenticated frozen scorecard gives the following result.

| Gate | Result | Main observations |
|---|---|---|
| 1 — ATE, residual confounding and coverage | **FAIL** | F4 maximum bias 2.047, pooled RMS 1.416, coverage 0.667 |
| 2 — CATE and gating | **FAIL** | Conditional slope 1.498 and failed Round 9 slope comparison |
| 3 — Arm calibration | **FAIL** | Binary ECE 0.0425, marginal bias 0.0254, RMST slope 1.270 |
| 4 — Abstention, support and bounds | **PASS** | Zero false ATE abstentions, correct primary-reason recall and qualifying bounds coverage |
| 5 — Modality and numeric robustness | **FAIL** | F2 missing-modality ATE **+71.2% error** versus V35 |
| 6 — Invariances and companion evidence | **PASS** | 9/9 authenticated probe records |

The submitted scorecard explicitly records:

- `all_gates_1_to_5_passed=False`
- `gate6_promotion_ready=True`
- `promotion_eligible=False`

All four preceding development sweeps also fail at least one scientific gate.

#### Gate 1

The candidate demonstrates important aggregate improvements:

- ATE error versus `V35_BASE` decreased by **−52.5% error**.
- ATE error versus `round9_unified` decreased by **−27.9% error**.

The F4 absolute requirements remain unsatisfied.

| Development requirement | Required | Observed |
|---|---:|---:|
| Maximum per-law standardized bias | ≤1.12 | **2.047** |
| Pooled standardized RMS | ≤0.80 | **1.416** |
| F4 confidence coverage | ≥0.75 | **0.667** |

These are substantive residual-confounding and uncertainty failures.

#### Gate 2

Aggregate PEHE demonstrates:

- **−24.9% error** versus `V35_BASE`.
- **−18.8% error** versus `round9_unified`.

However, the conditional law-mean CATE calibration slope is `1.4983`, outside the registered `[0.70, 1.30]` interval.

The complete Round 9 conditional slope comparison is unavailable in the scorecard. The alternative absolute calibration condition also fails.

#### Gate 3

| Development criterion | Required | Observed |
|---|---:|---:|
| Binary arm ECE | ≤0.040 | **0.0425** |
| Binary marginal bias | ≤0.025 | **0.0254** |
| RMST slope | ≤1.25 | **1.270** |

Two failures are numerically close to their thresholds. The locked adjudication rules still classify them as failures.

#### Gate 5

The missing-modality ATE comparison is particularly concerning.

| Quantity | Value |
|---|---:|
| Baseline common-support error | 0.030831 |
| Candidate common-support error | 0.052787 |
| Observed change | **+71.2% error** |
| Required change | At least **−15.0% error** |

This development result is based on four paired observations and warrants cautious statistical interpretation. Its formal gate classification remains unambiguous.

#### Required disposition

The current candidate does not satisfy its prespecified pre-freeze criterion.

A human disposition of the separate prior-development diagnostic cannot convert the failed Round 10 scientific gates into passes.

The minimal legitimate route is to correct the estimator, generate a new identity under the required governance controls, and establish compliant results under the existing locked adjudicator. I recommend preserving the thresholds unchanged.

### 6.4 Gate 6 and companion attestations

I independently normalized and authenticated the stored Gate 6 report using the frozen adjudicator, requiring the exact execution commit, variant, estimator tree and candidate configuration digest.

The normalized report exactly matched the Gate 6 object embedded in the reconstructed scorecard.

| Probe | Result |
|---|---|
| Treatment-swap equivariance | PASS |
| Continuous affine equivariance | PASS |
| Column permutation and coding | PASS |
| Query-batch independence | PASS |
| Confounded-null and prognostic-pair falsification | PASS |
| Note order and boilerplate | PASS |
| Small-sample stability | PASS |
| RMST treatment and horizon equivariance | PASS |
| High-dimensional monotone Probe 6 | PASS |
| **Total** | **9/9** |

Query-batch maximum error in the submitted report is exactly `0.0`.

The report has the expected execution, tree and configuration stamps.

| Companion condition | Stored value | Independent qualification |
|---|---|---|
| `static_source_audit_passed` | True | Independently reproduced |
| `golden_v2_digests_passed` | True | Independently reproduced |
| `legacy_regression_passed` | True | Stored summary reports 146 passes |
| `promotion_evidence_complete` | True | Confirmed in authenticated Gate 6 object |

The separate companion file records successful return codes and a 146-test legacy summary. It does not itself contain the complete execution identity, detailed test roster or full underlying test log.

I verified the stored Gate 6 evidence and its internal arithmetic. I did not rerun the entire public probe campaign or all 146 legacy tests.

The positive Gate 6 result is meaningful. It does not test every inner-fold eligibility boundary or establish archival behavioral equivalence.

### 6.5 AUD10-M3-P1-03 — Scoped M2 operational evidence incomplete

**OPEN — P1 evidence qualification.**

The recorded split-gate waiver in `honesty_r10.md` Entry 67 and Audit #1l is explicit about preserving the sealed hold and limiting development to the accepted scientific components.

#### Independently supported

- Both M1 baseline runs carry the exact `52a7472c` execution commit.
- Their estimator tree equals the Round 9 archival tree.
- Their canonical configuration digests match.
- The six specified scientific/protocol/legacy files are unchanged.
- The development runner remained unchanged through the estimator freeze.
- The development runner contains no reference to the deferred sealed runner or active sealed suite.
- All inspected development jobs identify the development suite.
- No evidence of sealed execution was found in the inspected development package.
- The production external claim directory remains absent.

#### Independently unestablished

The seven inspected development run metadata files do not contain a contemporaneous `git_dirty` field.

The submitted job commitments establish the stored Git identity and content continuity. They cannot establish that the executing host had no local modifications at the exact time each job was run.

Likewise, absence of a production claim and absence of sealed-runner references in the inspected development package cannot prove a universal historical negative across every host and invocation.

The supplied governance documents establish internal concurrence and retrospective disclosure. I did not locate a separately authenticated, timestamped human waiver authorization within the reviewed package.

#### Assessment

The scoped waiver remains technically defensible as an isolated development exception. There is no affirmative evidence here that deferred sealed-runner work contaminated development scoring.

The contemporaneous operational assertions requested for independent certification remain incompletely evidenced.

#### Minimal correction

Recover and independently bind any existing:

1. Contemporaneous clean-checkout preflight records for each development execution.
2. Authenticated launcher or execution logs establishing the actual commands and custody scope.
3. Original scoped human authorization, together with its date, scope and expiration.
4. Independent internal concurrence records.

If contemporaneous evidence is unavailable, record that limitation explicitly and seek human disposition under the governance procedure. Do not manufacture retrospective execution attestations.

### 6.6 Prior-development regression reconstruction

Source: [Historical diagnostic summary](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/r10_prior_dev_regression_m3/summary.json).

**PASS for completeness and stored-result reconstruction.**

I did not rerun the authoritative diagnostic.

Instead, I independently:

1. Reconstructed the approved historical development roster from the frozen development-only manifest.
2. Recomputed the seven approved source-file SHA-256s.
3. Reconstructed every expected job identity.
4. Validated the 867 checkpoint records against the expected provenance and scientific contract.
5. Reapplied the frozen paired diagnostic aggregation.
6. Matched the complete stored summary and rendered Markdown.
7. Verified the registry's committed summary digest.

| Check | Observed |
|---|---|
| Approved development suites | 7 |
| Paired study identities | 289 |
| Expected model jobs | 867 |
| Completed jobs | **867** |
| Errors | **0** |
| Invalid records | **0** |
| Unexpected job identities | **0** |
| Source SHA-256 verification | **7/7** |
| Recorded sealed jobs | **0** |
| Worker sealed-module imports | Empty |
| Parent sealed-module imports, recorded | Empty |
| Unapproved suites | Empty |
| Blocked historical/protected suite inventory | 11 |
| Recorded dirty bytes | 0 |
| Registered authoritative attempts | 1 |
| Completed registered attempts | 1 |
| Reconstructed summary equality | True |
| Reconstructed Markdown equality | True |
| Registry summary digest equality | True |
| Diagnostic disposition | **REVIEW_REQUIRED** |

The summary and registry are distinct JSON documents. Their linkage is the matching `summary_sha256` value, not byte equality between the two files.

The diagnostic records the execution commit, estimator tree and configuration commitments expected for this freeze.

I found no subsequent committed estimator changes or current estimator differences in the reviewed execution and integration checkouts. This supports the stated absence of post-diagnostic estimator edits.

The historical comparator qualification in Section 4 applies to these results. The diagnostic faithfully assesses the presets implemented at the execution head. Universal equivalence with the archival Round 9 implementation has been disproved.

### 6.7 Corrected statistical interpretation of `REVIEW_REQUIRED`

The supplied summary contains **87 flagged metric comparisons**.

| Scope | Against `V35_BASE` | Against Round 9 | Total |
|---|---:|---:|---:|
| Suite-level flags | 0 | 7 | 7 |
| Law-level flags | 38 | 42 | 80 |
| **Total** | **38** | **49** | **87** |

The seven suite-level flags against Round 9 occur across **five distinct historical suites**.

| Historical development suite | Flagged metric | Paired observations | Change versus Round 9 |
|---|---|---:|---:|
| `adv_r1_dev` | Scaled ATE MAE | 35 | **+8.1% error** |
| `adv_r2_dev` | Population ATE coverage | 25 | **−8.0 percentage points** |
| `adv_power_dev` | Scaled ATE MAE | 30 | **+6.7% error** |
| `adv_r5_dev` | Scaled ATE MAE | 30 | **+6.4% error** |
| `adv_r9_dev` | Scaled ATE MAE | 84 | **+9.1% error** |
| `adv_r9_dev` | Arm RMSE | 84 | **+7.3% error** |
| `adv_r9_dev` | Arm ECE | 84 | **+9.5% error** |

#### Suite-level continuous error comparisons

| Suite | ATE MAE R9 → R10 | PEHE R9 → R10 | Arm RMSE R9 → R10 |
|---|---:|---:|---:|
| Round 1 | 0.0293 → 0.0317 | 0.1989 → 0.1966 | 0.1572 → 0.1550 |
| Round 2 | 0.0500 → 0.0482 | 0.1850 → 0.1769 | 0.1451 → 0.1429 |
| Power | 0.0415 → 0.0442 | 0.1376 → 0.1333 | 0.1279 → 0.1256 |
| Round 3 | 0.0613 → 0.0622 | 0.2022 → 0.1959 | 0.1591 → 0.1546 |
| Round 4 | 0.0863 → 0.0847 | 0.1772 → 0.1685 | 0.1762 → 0.1736 |
| Round 5 | 0.0747 → 0.0795 | 0.2150 → 0.2121 | 0.2493 → 0.2471 |
| Round 9 | 0.0763 → 0.0833 | 0.2816 → 0.2907 | 0.2578 → 0.2767 |

The claim of lower PEHE and arm RMSE in six of seven suites is correct.

The ATE comparison is less favorable. The candidate has lower suite-level ATE error than Round 9 in two of seven suites.

Against `V35_BASE`, the candidate has lower PEHE and arm RMSE in all seven suites. Zero suite-level comparisons cross the registered regression threshold against that reference.

The 38 law-level flags against `V35_BASE` prevent interpreting zero suite-level flags as universal non-regression.

#### Correction to the reported `20/21` Round 9 law wins

I cannot reproduce the claim that the candidate beats Round 9 on PEHE and arm RMSE in 20 of 21 eligible historical Round 9 laws.

The reconstructed law-level comparison gives:

| Metric | Eligible laws | Candidate lower | Candidate higher |
|---|---:|---:|---:|
| Arm RMSE | 21 | **11** | 10 |
| PEHE | 12 | **6** | 6 |
| ATE MAE | 21 | **10** | 11 |

Four eligible laws have both lower PEHE and lower arm RMSE.

A defensible interpretation of the `20/21` figure is the aggregate over the other twenty arm-eligible laws after excluding the numeric-notes law.

| Historical Round 9 comparison excluding numeric notes | Round 9 | Round 10 |
|---|---:|---:|
| Mean arm RMSE over remaining 20 eligible laws | 0.25345 | 0.25157 |
| Mean PEHE over remaining 11 eligible laws | 0.27070 | 0.26490 |
| Mean ATE MAE over remaining 20 eligible laws | 0.06981 | 0.07725 |

The exclusion analysis supports modest aggregate arm and PEHE improvements elsewhere. It does not establish 20 individual law wins.

The ATE deterioration also persists after removing the numeric-notes law.

### 6.8 `adv_r9_dev/r9_dev_f3_numeric_notes`

This is the clearest concentrated historical degradation.

| Metric | Round 9 | Round 10 | Change |
|---|---:|---:|---:|
| Scaled ATE MAE | 0.20631 | 0.20361 | **−1.3% error** |
| Scaled PEHE | 0.40160 | 0.57396 | **+42.9% error** |
| Scaled arm RMSE | 0.34534 | 0.77976 | **+125.8% error** |
| Scaled arm ECE | 0.13722 | 0.32326 | **+135.6% error** |
| CATE calibration slope error | — | — | **+0.389 slope-error units** |

The four paired arm-RMSE observations are:

| Historical development draw | Round 9 | Round 10 |
|---|---:|---:|
| 1 | 0.26284 | 0.60112 |
| 2 | 0.40882 | 0.98044 |
| 3 | 0.35926 | 0.64117 |
| 4 | 0.35045 | 0.89629 |

All four paired draws are worse for arm RMSE. All four are also worse for PEHE.

The small ATE improvement cannot compensate scientifically for this pattern without an explicit decision about the relative importance of population-average effects, treatment-effect heterogeneity and potential-outcome prediction.

An estimator can preserve the average treatment contrast while producing considerably worse predictions for both potential outcomes. The current evidence is consistent with that possibility. It does not isolate the precise mechanism responsible.

#### Statistical qualification

The prior-development thresholds are deterministic review triggers. They are not multiplicity-adjusted statistical hypothesis tests.

The historical law-level estimates frequently have four or five paired observations, and some calibration measures have even smaller common-support denominators. Individual relative changes can therefore be unstable.

Nevertheless:

- The numeric-notes degradation is large.
- Its direction is consistent across all four arm-error and PEHE comparisons.
- Arm calibration also worsens substantially.
- The broader historical ATE concern extends beyond that law.

I regard this as a material exception requiring explicit human consideration.

### 6.9 Recommended human disposition

**Retain `REVIEW_REQUIRED`. Defer approval of the current freeze.**

There is encouraging evidence of improved arm prediction and heterogeneous-effect estimation across several historical suites, particularly compared with `V35_BASE`.

The present evidence also establishes meaningful ATE, coverage and numeric-note regressions. These concerns deserve accurate disclosure even if a later corrected candidate satisfies the Round 10 development gates.

I recommend that the human disposition explicitly acknowledge:

1. The seven suite-level metric flags across five historical suites.
2. The corrected individual-law win counts.
3. The consistent numeric-notes arm and CATE deterioration.
4. The broader ATE degradation.
5. The limited paired sample sizes.
6. The historical implementation-equivalence defect.
7. The fact that estimator corrections after this diagnostic invalidate the present freeze identity for authorization purposes.

The historical diagnostic should remain a backward-regression assessment. It must not become a target for law-specific development optimization.

---

## 7. Pillar 5 — Retirement locks, secrecy and authorization readiness

### 7.1 Retirement locks

**PASS.**

The authoritative hygiene verification established:

| Invariant | Result |
|---|---|
| Retired consumed suites | **10/10** |
| Active fresh sealed suites | Empty |
| Active suite specifications | Empty |
| Unauthorized retired references in estimator | 0 |
| Unauthorized legacy changes | 0 |
| Production Round 10 claim directory | Absent |

The historical diagnostic's count of eleven blocked suites includes the separately protected historical prose suite. It is consistent with ten consumed suites plus that additional protected suite.

No retired or protected suite was executed by this audit.

### 7.2 Disclosure review

I reviewed the changed-file inventory from the development lock through execution freeze, inspected the material runner and estimator changes, and performed targeted disclosure scans across the evidence package.

The evidence scan covered 1,877 files.

I found no active sealed-suite law catalog, direct sealed execution references in the development evidence, or affirmative disclosure of protected benchmark internals in the reviewed public changes.

The only broad-pattern match requiring follow-up was a synthetic digit-blinding test variable. It was unrelated to sealed benchmark information.

No protected sealed values, per-law evaluation diagnostics or generator internals are disclosed in this report.

**Qualification.** These are source-review and disclosure-scan results. I did not extract the sealed lexicon or generate sealed data to construct an exhaustive secret-string comparison inventory.

### 7.3 Authorization readiness

The current checkout is physically clean and correctly pinned.

The necessary scientific and procedural conditions for authorization are unsatisfied.

| Authorization prerequisite | Current disposition |
|---|---|
| Clean detached execution identity | Satisfied |
| Dual freeze pins | Satisfied |
| Named runner remediation | Satisfied |
| Exact inner-fold honesty | **Unsatisfied** |
| Historical baseline implementation equivalence | **Unsatisfied** |
| Mandatory development Gates 1–6 | **Unsatisfied** |
| Strict saved-state certification | **Unsatisfied** |
| Complete M2 operational evidence | **Incomplete** |
| Prior-development human disposition | **Pending** |
| Unanimous independent M3 clearance | **Unavailable** |
| Machine-verifiable M3 authorization | **Unavailable** |
| Explicit `[UNSEAL_AUTHORIZED]` | **Unavailable** |

No sealed execution should be scheduled or initiated under this identity.

---

## 8. Closure disposition matrix

| Finding or hold | Cycle 1 disposition | Independent basis |
|---|---|---|
| `AUD10-M1E-P1-01` | **CLOSED** | Canonical receipt validation, external reconciliation, interrupted-document checks and strict character handling |
| `AUD10-M1M-P1-01` | **CLOSED** | Pinned candidate configuration and independent early-truncation rejection |
| `AUD10-M2-P1-05` | **PARTIAL — broader requirement remains open** | Original supervised OAL input removed, balanced helper probes pass, production inner-nuisance isolation fails |
| `AUD10-M2-P1-06` | **CLOSED** | Continuous acceptance and bounded rejection tests pass |
| `AUD10-M2-P2-04` | **CLOSED** | Execution-aware synthetic adjudicator fixtures and dual-pin verification |
| Track B `P2-04F` | **CLOSED** | Coupled training-evidence checks |
| Track B `P2-05F` | **CLOSED** | Joint clipped-weight feasibility enforcement |
| Track B `P2-06F` | **CLOSED** | Tightened width-reduction consistency |
| `[HOLD: R10_SEALED_RUNNER_PRE_M3]` | **CLEAR — named runner scope** | Original runner residuals independently reproduced and rejected |
| `[APPROVED: R10_M3_PREFREEZE]` | **WITHHELD** | Open scientific and evidence findings |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **KEEP ACTIVE** | Mandatory preconditions remain unsatisfied |

---

## 9. Consolidated open severity register

### 9.1 P0 — Critical integrity blockers

| ID | Finding | Required correction |
|---|---|---|
| **AUD10-M3-P0-01** | Inner validation treatment assignments influence learner selection and resulting held-out propensity, Riesz and outcome predictions | Make all inner eligibility, orientation and nuisance-selection decisions training-local. Add exact fixed-partition boundary regressions |
| **AUD10-M3-P0-02** | Frozen historical Round 9 implementation produces different scientific intervals and numeric parsing from the authenticated archive | Restore historical branches and explicitly gate candidate-only changes. Establish archival behavioral parity |

**P0 total: 2.**

Both findings block unsealing independently of human willingness to accept the historical regression profile.

### 9.2 P1 — Material correctness and evidence blockers

| ID | Finding | Required correction |
|---|---|---|
| **AUD10-M3-P1-01** | Frozen development scorecard fails mandatory Gates 1, 2, 3 and 5 | Produce a newly authorized freeze satisfying the locked development criteria |
| **AUD10-M3-P1-02** | Saved-state validation accepts scientifically inconsistent uncertainty fields, malformed state types and duplicate internal NPZ members | Enforce complete schema, coupled inference consistency and independently anchored archive integrity |
| **AUD10-M3-P1-03** | Contemporaneous M2 clean-execution and human-waiver evidence cannot be fully reconstructed from the submitted package | Recover original evidence or obtain explicit documented disposition of the evidentiary limitation |

**P1 total: 3.**

The registered prior-development human review remains separately pending.

### 9.3 P2 — Nonblocking maintenance

| ID | Finding | Recommended correction |
|---|---|---|
| **AUD10-M3-P2-01** | `_LightweightNoteEmbedAdapter` contains duplicate `export_fitted_state()` and `from_fitted_state()` definitions in `featurizer_v2.py` | Retain one authoritative definition of each method |

I independently confirmed the duplicate method pairs have identical ASTs. The later definitions shadow the earlier definitions without an observed present-day behavioral difference.

**P2 total: 1.**

---

## 10. Required remediation and Cycle 2 boundary

The recommended sequence is:

1. **Maintain the sealed veto.** Preserve the absent external claim directory and zero-run state.
2. Correct the demonstrated inner-fold treatment dependence.
3. Restore historical estimator implementation equivalence, including stratified bounds and extended numeric parsing.
4. Harden saved scientific state and archive validation.
5. Recover the missing contemporaneous M2 governance and execution evidence.
6. Present the corrected historical regression interpretation to the human user.
7. Obtain explicit human authorization for a replacement estimator freeze and disposition of the already consumed historical diagnostic.
8. Re-establish development evidence under the locked scientific protocol.
9. Repeat internal independent review against the replacement execution identity.
10. Submit one consolidated, complete Cycle 2 evidence package.

Any substantive estimator change invalidates the current frozen candidate identity. The existing historical diagnostic must remain preserved and disclosed.

A replacement historical diagnostic requires the applicable explicit reauthorization and attempt-accounting controls. I authorize no additional diagnostic run in this report.

### 10.1 Required Cycle 2 acceptance evidence

Cycle 2 should independently establish:

- Exact outer and inner validation-label isolation, including learner-selection boundary interventions.
- Exact query-batch independence.
- Historical output equivalence for ordinary, numeric, positivity-bound and follow-up-bound studies.
- Complete strict persistence validation and unchanged frozen golden vectors.
- Successful mandatory Round 10 development Gates 1–6.
- An authenticated and adequately documented historical regression disposition.
- Complete operational evidence supporting the scoped waiver.
- Fresh cross-checked execution and estimator commitments.
- A spotless detached freeze before and after review.
- Continued absence of any sealed execution or production claim.

This is **Cycle 1 of the two-cycle external cap**. One consolidated automated external review remains available for this milestone.

An unresolved P0 or P1 following Cycle 2, or an incomplete Cycle 2, requires a halt and explicit human escalation under the repository governance procedure.

---

## 11. Final independent assessment

The Round 10 work demonstrates real scientific progress. The frozen development evidence shows sizable aggregate reductions in average-treatment-effect and heterogeneous-treatment-effect error, successful support and abstention performance, strong public invariance evidence, and substantial engineering progress on model persistence and runner custody.

The audit also establishes material defects that cannot be resolved by interpreting the favorable aggregate results more generously.

The inner-fold intervention directly contradicts the claimed statistical isolation property. The historical bounds counterexample directly contradicts the premise that the same frozen implementation can execute an unchanged historical comparator. The authenticated development scorecard independently fails four mandatory gates.

The scoped M2 waiver appears technically supportable within its disclosed limits. It does not remove these subsequent obligations.

The old runner-specific recovery hold can be cleared. The pre-unseal scientific veto must remain active.

---

**Final external sign-off**

| Field | Disposition |
|---|---|
| Auditor | Astra |
| Round | 10 |
| Milestone | M3 pre-freeze |
| External cycle | 1 of 2 |
| Execution HEAD | `752cbd8a91c3fe44e3c40da8993060dd45f3f479` |
| Estimator freeze | `da10c06b181fcef2af639d6084ced5c279235723` |
| Estimator tree | `463e334ecdef4dea5d80481a7c79fc5924c93f57` |
| Open P0 / P1 / P2 | **2 / 3 / 1** |
| Runner-specific hold | **CLEAR — named remediation scope** |
| Prior-development disposition | **REVIEW_REQUIRED** |
| Pre-freeze approval | **WITHHELD** |
| Production promotion | **NOT APPROVED** |
| Production sealed claims acquired | **0** |
| Sealed evaluations executed | **0** |
| Final checkout dirty bytes | **0** |
| Remaining audit temporary directories | **0** |

# BLOCK — KEEP [VETO/HOLD: R10_SEALED_UNSEAL] ACTIVE

**No unseal authorization is granted. Retain `V35_BASE` as the production default.**