# External Astra Audit #3 — Round 10 Pre-Freeze
## Cycle 2 of 2 · Independent read-only verification

**Audit date:** December 29, 2026  
**Execution commit:** `0165087339a3bf3d8933fee3cfe0863f98738c9b`  
**Estimator freeze:** `45519afd038053d9d45242d9485a1055048b7c29`

# 1. Executive verdict and severity register

## **BLOCK — ESCALATE TO HUMAN (2-CYCLE CAP REACHED)**

**`[VETO/HOLD: R10_SEALED_UNSEAL]` remains ACTIVE.**

I withhold `[APPROVED: R10_M3_PREFREEZE]`. No blind evaluation or production promotion is authorized.

The replacement freeze materially improves the original implementation. Archival baseline parity is restored in the tested cases, the original first-level treatment-leakage reproduction passes, and the replacement development evidence reproduces exactly.

However, independent adversarial experiments identified a remaining nested treatment-leakage path, incomplete OAL isolation, saved-state integrity failures, and a development provenance verification defect.

All **137 requested pytest cases passed**. The independent experiments expose conditions those tests do not adequately cover.

### 1.1 Severity register

| Severity | Open | Disposition |
|---|---:|---|
| **P0** | **1** | Scientific integrity blocker |
| **P1** | **3** | OAL isolation, persistence integrity, development provenance |
| P2 | 0 | Duplicate methods removed |
| Human-disposed findings | 2 | Limited to their documented historical and scientific scope |

| Finding | Cycle 2 disposition | Independent determination |
|---|---|---|
| `AUD10-M3-P0-01` | **OPEN** | First-level fix verified. Nested treatment-dependent learner selection remains. |
| `AUD10-M3-P0-02` | **CLOSED** | Both archival presets matched across all five synthetic scenarios. |
| `AUD10-M2-P1-05` | **PARTIAL — OPEN** | Original supervised input and sparse fallback corrected. OAL comparison inputs retain outer-treatment-dependent clipping. |
| `AUD10-M3-P1-01` | **WAIVED_BY_HUMAN_DISPOSITION** | Limited to the disclosed development plateau and conditional progression. |
| `AUD10-M3-P1-02` | **OPEN** | Invalid nested state and internally inconsistent inference summaries accepted. |
| `AUD10-M3-P1-03` | **WAIVED_BY_HUMAN_DISPOSITION** | Historical evidentiary limitations only. |
| `AUD10-M3-P2-01` | **CLOSED** | Zero duplicate class methods across the audited pipeline. |
| `AUD10-M3-C2-P1-01` | **NEW — OPEN** | Development evidence can authenticate despite contradictory execution-head telemetry. |

The three P1 findings have distinct reproduction paths. I have counted the OAL comparison defect separately from the nested learner-selection P0.

### 1.2 Authorization implications

- The previously cleared `[HOLD: R10_SEALED_RUNNER_PRE_M3]` remains cleared within its original scope.
- The broader sealed-unseal veto remains active.
- The human Path 1 disposition does not cover the remaining engineering defects.
- `V35_BASE` remains the production default.
- The automated External Astra allowance is exhausted. No automatic third review is permitted.

---

# 2. Freeze identity, immutability, custody and hash verification

## 2.1 Git identity and worktree custody

I verified the detached worktree directly using Git object resolution, scoped diffs, working-file hashes and committed-file hashes.

| Check | Observed result | Status |
|---|---|---|
| Detached HEAD | `0165087339a3bf3d8933fee3cfe0863f98738c9b` | PASS |
| Estimator freeze | `45519afd038053d9d45242d9485a1055048b7c29` | PASS |
| Execution OCI tree | `68782c02553fd2760bcc9f7cb1b598100b1d6ddd` | PASS |
| Frozen estimator OCI tree | `68782c02553fd2760bcc9f7cb1b598100b1d6ddd` | PASS |
| Estimator-to-execution OCI diff | 0 bytes | PASS |
| Execution-only changes | Disposition and two runners | PASS |
| Cycle 1 execution to replacement execution | 15 changed files | PASS |
| Six locked M1 files | 0-byte aggregate diff | PASS |
| Pre-audit `FREEZE_DIRTY_BYTES` | **0** | PASS |
| Post-audit `FREEZE_DIRTY_BYTES` | **0** | PASS |
| Freeze claim directory | Absent | PASS |
| Development repository claim directory | Absent | PASS |

The archival Round 9 commit `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` and scoped M1 lock `52a7472cb90bbc43e678b6459d8f6f8b6cbf9526` both resolve to OCI tree `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`.

The superseded Cycle 1 estimator and execution commits both resolve to `463e334ecdef4dea5d80481a7c79fc5924c93f57`.

## 2.2 Source and governance commitments

**23/23 exact SHA-256 matches**, independently checked against both working-tree bytes and `git show HEAD:<path>`.

The table uses abbreviated digest prefixes for readability. Comparisons used all 64 hexadecimal characters.

| File | Verified SHA-256 prefix | Result |
|---|---|---|
| `adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6` | PASS |
| `anti_cheating.py` | `522df36130d4936d` | PASS |
| `protocol_r10.md` | `42ff8f5bc3038b30` | PASS |
| `dgp_manifest_r10.md` | `3cde5be3a806e25c` | PASS |
| `run_sealed_eval.py` | `7f0c7e5f11ab702b` | PASS |
| `test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b36` | PASS |
| `human_m3_disposition_r10.json` | `21f231380d501064` | PASS |
| `run_r10_dev_sweep.py` | `38ab19f1f5bf53de` | PASS |
| `run_r10_sealed_eval.py` | `739a81aeac9fae6b` | PASS |
| `unified_v3.py` | `116b97c40504235e` | PASS |
| `feasibility.py` | `c1693bea2fa8af62` | PASS |
| `featurizer_v2.py` | `249861d929cea6c1` | PASS |
| `fitted_predict.py` | `9a6fc2e7349eee84` | PASS |
| `neural_numeric.py` | `c1c9389eadfb4d53` | PASS |
| `round3_components.py` | `07a0c0f895003e84` | PASS |
| `stratified_bounds.py` | `0193f0fb990d884a` | PASS |
| `persistence.py` | `366dfa7659b88519` | PASS |
| `test_r10_adjudicator.py` | `df563530f0ad7ad9` | PASS |
| `test_r10_sealed_runner.py` | `d1ec8ff93806eaf2` | PASS |
| `test_r10_track_a1_ric_numeric.py` | `6d78c4ea0c9b30b6` | PASS |
| `test_r10_track_b_support_schema.py` | `9cbeda52fff19272` | PASS |
| `test_r10_fit_predict_api.py` | `a9a35b26e3daa228` | PASS |
| `check_round_hygiene.py` | `5b684ee6591824ea` | PASS |

## 2.3 Hygiene, configuration and manifests

The requested authoritative freeze-mode hygiene command passed under Python **3.13.7**, including dual runner pin verification.

| Check | Result |
|---|---|
| `audit_estimator_source(["oci/swarm_pipeline"])` | 33 files, 0 violations |
| Active pipeline `np.empty` calls | 0 |
| Duplicate class-method definitions | 0 |
| Unauthorized active benchmark imports | 0 |
| Historical import exceptions | Four approved imports preserved |
| Frozen legacy files | Five unchanged |
| Retired-suite locks | 10/10 |
| Active fresh-suite registrations | 0 |
| Development runner pin | `45519afd` |
| Sealed runner pin | `45519afd` |

Canonical configurations recomputed exactly.

| Configuration | SHA-256 |
|---|---|
| `V35_BASE` | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` |
| `round9_unified` | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` |
| `round10_unified` | `c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8` |

Both permitted live manifest computations matched.

| Manifest | SHA-256 |
|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` |
| Sealed | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` |

No sealed parameters are disclosed.

## 2.4 Sealed runner perimeter

The sole direct invocation of the sealed runner used `--dry-run-plan`.

| Dry-run field | Observed |
|---|---|
| `clean_provenance_ok` | `True` |
| `estimator_tree_matches_frozen` | `True` |
| `git_dirty` | `False` |
| `expected_total_jobs` | `768` |
| Executed jobs | **0** |
| Claims created | **0** |

The sealed runner changes since Cycle 1 are confined to the replacement pin and associated comments. I found no regression in the previously cleared runner findings.

Primary sources include the [sealed runner](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_sealed_eval.py), lines 110, 938–1138 and 10536 onward, and the [development runner](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_dev_sweep.py), line 78.

The dry run verifies planning and frozen provenance. Separate pre-unseal authorization remains mandatory.

## 2.5 Live regression tests

| Requested selection | Live result |
|---|---:|
| `test_r10_adjudicator.py` | 40 passed |
| `test_r10_sealed_runner.py` | 54 passed |
| Round 9 `-k golden` | 1 passed, 43 deselected |
| `test_r10_track_a1_ric_numeric.py` | 8 passed |
| `test_r10_track_b_support_schema.py` | 16 passed |
| `test_r10_fit_predict_api.py` | 18 passed |
| **Total** | **137 passed, 0 failed** |

The golden selection contains one collected test that verifies four frozen vectors. All **4/4** matched bit-exactly, including independent comparison with the archival test source.

The adjudicator and runner selections completed all **94/94** cases, including the permitted zero-fit real-law checks.

---

# 3. Independent code and adversarial probe findings

## 3.1 `AUD10-M3-P0-01` — Nested learner selection leaks treatment

**Severity P0 · OPEN**

I inspected the complete replacement diffs in [unified_v3.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/unified_v3.py), [feasibility.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/feasibility.py), and [round3_components.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/round3_components.py).

### Original Cycle 1 reproduction

I reconstructed the fixed-partition intervention using synthetic binary data with 90 context rows, 72 outer-training rows and 18 outer-validation rows. Two inner-validation treatment labels changed the outer-training treated count from 21 to 19.

The outer clipping parameter changed from `0.015` to `0.11875000000000001`. The corresponding held-out fold's independently computed clipping parameter remained `0.1`.

Maximum absolute differences in the held-out inputs entering OAL were as follows.

| Intervention | `e_in` | `alpha0_in` | `alpha1_in` | `mu0_in` | `mu1_in` |
|---|---:|---:|---:|---:|---:|
| Three inner folds, 21→19 | 0 | 0 | 0 | 0 | 0 |
| Five inner folds, 21→19 | 0 | 0 | 0 | 0 | 0 |
| Two inner folds, 21→19 | 0 | 0 | 0 | 0 | 0 |
| Held-out `A_tr[0]` reversal | 0 | 0 | 0 | 0 | 0 |
| Held-out outcome reversal | 0 | 0 | 0 | 0 | 0 |

Full treatment reversal produced maximum discrepancies of `2.22e-16` in the binary experiment and `8.88e-16` in a separate continuous two-feature-pool experiment.

Simultaneously reversing outer-validation treatments and outcomes left all **15 captured outer-fold prediction arrays exactly unchanged**.

These results support closure of the original first-level reproduction.

### Independent nested counterexample

The remaining problem occurs one level deeper. A candidate mask used to construct nested out-of-fold predictions depends on treatment labels from the rows receiving those predictions.

The relevant source locations are:

| Source | Lines | Behavior |
|---|---|---|
| `unified_v3.py` | 16870–16922 | Small-arm eligibility and learner filtering |
| `unified_v3.py` | 17493–17510 | Propensity mask derived from the combined parent partition |
| `unified_v3.py` | 17531–17539 | Nested propensity predictions formed from that mask |
| `unified_v3.py` | 18495–18506 | Equivalent combined-partition arm-model filtering |
| `unified_v3.py` | 18549–18566 | Nested arm prediction means |
| `unified_v3.py` | 18569–18626 | Corresponding non-three-fold branch |
| `unified_v3.py` | 18813–18866 | Consumption by arm calibration |
| `round3_components.py` | 6055–6116 | Nested Riesz fitting and evaluation |

#### Reproduction

I constructed a synthetic binary tabular study using NumPy RNG seed `9807`, 120 training observations, six queries and eight Gaussian covariates. I used the real Round 10 preset, CPU execution, estimator seed `19`, five outer folds and the implementation's normal inner partition.

The first outer-training partition contained 96 rows. Its three inner folds had sizes 33, 32 and 31, with treated counts 11, 11 and 10.

I held the partition fixed, excluded inner fold 0, and changed only treatment assignments at outer-training indices 16 and 20, both in fold 1.

The model supplying predictions to fold 1 was trained on fold 2. Every row in that source fold remained unchanged.

| Quantity | Original | Perturbed |
|---|---:|---:|
| Fold 1 treated count | 11 | 9 |
| Fold 2 treated count | 10 | 10 |
| Combined parent treated count | 21 | 19 |
| Eligible propensity candidates | 12 | 3 |
| Eligible arm candidates | 17 | 3 |

The full-learner experiment completed without recorded fallbacks.

| Nested quantity | Maximum absolute difference |
|---|---:|
| Raw source propensity predictions | `0.0` |
| Raw source arm predictions | `0.0` |
| Riesz training labels | `0.0` |
| Riesz training logits | `0.0` |
| **Nested held-out propensity** | **`0.13933402936093808`** |
| **Nested held-out arm 0 prediction** | **`0.15840839150919883`** |
| **Nested held-out arm 1 prediction** | **`0.12854959742239153`** |
| Riesz evaluation logits, either arm | `0.5686735681690299` |
| Riesz temperature prediction, arm 0 | `0.5042831764492282` |
| Riesz temperature prediction, arm 1 | `1.3752683243454347` |
| First four simplex inputs, arm 0 | `0.8279617444633751` |
| First four simplex inputs, arm 1 | `2.7118601322895817` |

Restoring the original labels returned every measured difference to exactly `0.0`.

The five ordinary first-level held-out arrays remained unchanged during this counterexample. This explains why a regression test limited to those arrays can pass.

#### Independent five-fold reproduction

I also exercised the non-three-fold branch with a fixed nested subpartition. Its combined parent had 76 observations, while the actual nested training complement retained the same ten treated observations.

Changing the parent treated count from 21 to 19 produced:

| Nested held-out prediction | Maximum absolute difference |
|---|---:|
| Propensity | `0.0` |
| Arm 0 | **`0.15128904252691455`** |
| Arm 1 | **`0.17901460740536054`** |

Restoration again produced exact equality. There were no recorded fallbacks.

Separate physical-orientation and two-pool continuous checks passed, including eight and ten captured nested propensity outputs with zero held-out treatment/outcome dependence in the respective experiments.

### Root cause and consequence

At `unified_v3.py:17501` and `18496`, learner eligibility is determined using the union of the two nested partitions. That eligibility decision changes the mean prediction assigned to a subpartition whose own treatments contributed to the decision.

The resulting predictions enter calibration, inverse-probability weighting and Riesz comparison calculations.

The source models themselves remained unchanged in the experiment. The observed variation arises from treatment-dependent candidate selection.

This violates the repository's strict fold-local screening and calibration requirement. I found no evidence of outer-validation leakage in these experiments, and I cannot attribute a particular development metric change to this defect.

### Required correction

Separate the candidate set used for the parent refit from the candidate sets used for individual nested forecasts. Derive every forecast's eligibility mask, clipping and orientation exclusively from its source-training rows.

Apply the same review to `_auxiliary_propensities()` at lines 17227–17272, where `small_n_src` controls fitting inside further subpartitions.

Require exact perturbation equality for the nested matrices entering calibration and Riesz selection, in addition to the existing first-level assertions.

---

## 3.2 `AUD10-M2-P1-05` — OAL isolation

**Severity P1 · PARTIAL — OPEN**

The replacement correctly removes the previously supervised extra-basis transfer. The deployed call at `unified_v3.py:18889–18921` supplies fold-specific clipping information.

The revised sparse-fold implementation at `feasibility.py:1463–1523` also passes independent tests.

| OAL candidate experiment | Three folds | Five folds |
|---|---:|---:|
| Held-out treatment perturbation, four penalties | `0.0` | `0.0` |
| Held-out outcome perturbation, four penalties | `0.0` | `0.0` |
| Sparse complement prediction | `2/48` | `2/57` |
| Sparse complement treatment dependence | `0.0` | `0.0` |

### Remaining clipping defect

At [feasibility.py:1400–1412](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/feasibility.py#L1400), the function still clips the reference propensity and Riesz inputs using the outer-training `eta_clip`.

The resulting arrays enter the comparison objective and dropped-logit guard at lines 1595–1619.

In an active synthetic OAL experiment, the 21→19 intervention produced the following.

| Quantity | Original | Perturbed |
|---|---:|---:|
| Outer clipping | 0.015 | 0.11875 |
| Held-out fold clipping | 0.1 | 0.1 |
| Incoming held-out nuisance differences | — | 0.0 |
| Four held-out OAL candidate differences | — | 0.0 |
| **Held-out reference propensity difference inside guard** | — | **0.01875** |
| OAL blend active | False | True |

A controlled reference-array experiment produced a maximum clipping-induced difference of `0.10275`.

The change in blend activation cannot be attributed exclusively to clipping because treatment assignments also legitimately enter the comparison objective. The reference forecast dependence itself is independently established.

I additionally observed that standardization at lines 1424–1460 uses the complete outer-training feature distribution. A single held-out feature perturbation changed other observations' same-fold OAL predictions by approximately `0.0604` and `0.0743` in separate experiments.

This latter observation concerns inner-fold feature preprocessing. It does not establish query-batch or outer-validation dependence.

**Closure requirement:** Apply fold-specific clipping and arm-weight caps consistently to the reference and candidate out-of-fold arrays. Review whether feature preprocessing must also be fitted within each inner complement under the stated strict nuisance-isolation contract.

---

## 3.3 `AUD10-M3-P0-02` — Archival baseline parity

**CLOSED for the requested archival comparisons.**

I loaded archival OCI source directly from the Git archive for `5a8fd576` in an isolated Python process and compared it with the replacement source on independently constructed synthetic studies.

The comparison covered arm arrays, CATE, query propensity, ATE, SE, CI endpoints and identification-bound fields. Numeric-note experiments enabled neural numeric processing with a deterministic test embedder.

| Synthetic study | `V35_BASE` | `round9_unified()` |
|---|---|---|
| Ordinary continuous tabular, first treatment 1 | Bit-exact | Bit-exact |
| Small binary, 90 observations, first treatment 1 | Bit-exact | Bit-exact |
| Numeric notes with compositional units | Bit-exact | Bit-exact |
| Binary Regime B | Bit-exact | Bit-exact |
| RMST Regime C | Bit-exact | Bit-exact |

**10/10 comparisons matched.**

Selected numerical results from the full-learner runs follow.

| Study | Archival and replacement V35 ATE | Archival and replacement R9 ATE |
|---|---:|---:|
| Ordinary tabular | 0.4680826923357655 | 0.47110288976458875 |
| Small binary | 0.1350727502717155 | 0.13454177156692454 |
| Numeric notes | 0.09693589533123237 | 0.10289295524374897 |

The synthetic bound experiments produced:

| Regime | R9 archival and replacement stratified interval | R10 stratified interval |
|---|---|---|
| B | `[-0.013810118108418597, 0.33202321522491474]` | `[-0.01598011416651496, 0.3298532191668183]` |
| C | `[-0.5800096907035619, 0.5791860568194529]` | `[-0.05674324142381216, 0.0336480673584955]` |

All 14 selected Regime-B and 20 selected Regime-C bound/CI fields matched between archival and replacement R9.

Direct instrumentation confirmed `use_cv_l2=False` for R9 and `True` for R10 in both applicable scenarios.

### Gating inspection

The pertinent implementations are:

- [stratified_bounds.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/stratified_bounds.py), lines 119–179, 1329, 1467–1485, 1621–1645 and 1987–1993.
- [neural_numeric.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/neural_numeric.py), lines 206–253, 466–509 and 1201–1274.
- `unified_v3.py`, lines 16870–16922, 22190–22207, 22391–22401, 22652–22677 and 24916–24941.
- [fitted_predict.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/fitted_predict.py), lines 4031–4044.

The compositional parser requires its intended opt-in flag. The new stratified-bound learner selection is gated by the applicable Round 10 support flags.

Partial-configuration and fitted-state experiments did not demonstrate unintended Round 10 activation in either clean baseline preset.

### Inference API qualification

For the numeric-note scenario, direct query-batch discrepancies and save/load round-trip discrepancies were exactly zero.

The comparison between independently refitted `fit_predict()` and `.fit().predict()` produced small floating-point differences:

| Preset | Maximum arm difference | Maximum propensity difference |
|---|---:|---:|
| R9 | `3.4093e-10` | `8.2681e-10` |
| R10 | `1.8197e-10` | `2.2833e-9` |

ATE, SE and CATE comparisons were exact in those experiments. The observed arm and propensity differences satisfy the repository's API tolerance at `tests/test_r10_fit_predict_api.py:281–314`.

The comparison used the repository's deterministic mock numeric embedder. It does not independently certify every external encoder implementation.

An initial sandboxed execution encountered a learner-environment fallback. I repeated the affected comparisons using isolated temporary runtime directories with the full CPU learner environment. The reported results use those repeated runs.

---

## 3.4 `AUD10-M3-P1-02` — Saved-state integrity

**Severity P1 · OPEN**

I inspected the complete persistence replacement diff, the estimator loader and fitted prediction reconstruction.

The new validation layer closes multiple Cycle 1 defects. Independent testing also established additional cases where invalid state reaches successful load or validated prediction.

### Valid archive reference

The independent active synthetic model used 160 observations, ten queries, six manual features, three folds and the Round 10 preset.

| Property | Value |
|---|---|
| ATE | `0.0896037939602044` |
| SE | `0.0778641974081108` |
| Effective degrees of freedom | `145.16947608477167` |
| Persisted configuration fields | 67 |
| Persisted folds | 3 |

Directory and ZIP saves produced the same digest:

`34c6044ad4d78cd0aa8c7a1f21c216ad2a39064759489b161ca8883ee2345838`

The independent abstained model also produced identical directory and ZIP digests:

`a6468e7155673ec470fbd7d0606e4b3f35e2f45812352e7a5f2a0377727dfb0c`

Both valid states round-tripped with exact prediction parity.

### Verified corrections

The following malformed cases were rejected by the tested validation paths.

| Attack category | Result |
|---|---|
| Isolated SE zeroing | Rejected |
| Collapsed CI | Rejected |
| Joint SE and CI zeroing with original component records | Rejected |
| SE inflation with unchanged component evidence | Rejected |
| Top-level string/boolean and boolean/integer substitutions | Rejected |
| NaN, infinity and prohibited negative scalars | Rejected |
| Missing or unexpected manifest, state and tested fold keys | Rejected |
| Unexpected estimator configuration keys | Rejected |
| Duplicate internal NPZ members with refreshed integrity metadata | Rejected |
| Unreferenced NumPy and LightGBM entries | Rejected |
| Unsafe paths, archive links and directory-member symlinks | Rejected |
| Object-dtype arrays | Rejected |
| Unexpected external files | Rejected |
| Numeric cohort summaries substituted into withheld state | Rejected |
| Missing required abstention reason | Rejected |

The shared archive verification and member-consumption implementation at [persistence.py:2816–2842](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/persistence.py#L2816), 3389–3444 and 3533–3558 materially improves integrity.

### Remaining failures

The following experiments used modified **synthetic** saved states. The same results occurred in ZIP and directory formats.

| Malformed state | Digest computation and unpinned load | Observed consequence |
|---|---|---|
| Missing numeric configuration field | Accepted | Incomplete configuration reconstructed |
| Empty estimator configuration | Accepted | Validated arm prediction changed by `0.01643367335` |
| Configured fold count 2 with three serialized folds | Accepted | Contradictory model identity |
| Configuration feasibility flag contradicting saved state | Accepted | Contradictory state accepted |
| Nested propensity `flip_prob_output` supplied as string `"false"` | Accepted | Validated propensity changed by `0.15809889173` |
| All-zero propensity mixture weights | Accepted | Validated propensity changed by `0.20593301223` |
| Wrong-length propensity weights | Accepted | Subsequent prediction failed |
| NaN propensity weights | Accepted | Subsequent prediction failed |
| Selected alpha missing from stored projections | Accepted | Subsequent `KeyError` |
| Coordinated ATE, CI, psi and projection change | Accepted | Subsequent state-coherence failure |
| Contradictory withheld flag | Accepted | Subsequent prediction failed |

#### Material inferential inconsistency

Three additional experiments produced successfully validated predictions with impossible or contradictory inference records.

| Experiment | Accepted output |
|---|---|
| Effective degrees of freedom changed to 1,000,000 for a 160-observation model | SE `0.0778641974`, CI `[-0.0630074134, 0.2422150013]` |
| Boundary floor increased while retaining the original nonsparse warning state | SE `0.1557283948`, CI `[-0.2181840575, 0.3973916454]` |
| Binary SE components zeroed and reported SE reduced to `1e-8` | CI **`[0.0896037742, 0.0896038137]`** |

The last case retains the original ATE and fitted predictors while replacing the uncertainty statement with extreme apparent precision.

The estimator's inference calculation at `unified_v3.py:12072–12116` establishes constraints that are unavailable or insufficiently enforced by the saved-state validator. In particular, the effective degrees of freedom cannot legitimately exceed the applicable sample-size bound.

### Digest qualification

**An independently retained original `expected_digest` rejected every modified archive tested.**

I found no failure of the externally pinned digest comparison.

The defect is that `compute_saved_state_digest()` and unpinned load accept malformed semantic state. Both functions share the same incomplete decoder and validation path. Consequently, obtaining a digest from an already malformed model does not certify its statistical validity.

### Responsible source

| Source | Lines | Defect |
|---|---|---|
| `persistence.py` | 1778–1811 | Nested stack decoder performs coercions |
| `persistence.py` | 2968–3003 | Validates supplied configuration keys without requiring full configuration |
| `persistence.py` | 3162–3212 | Incomplete recursive fold/model validation |
| `persistence.py` | 3223–3358 | Incomplete coupled inference and abstention constraints |
| `unified_v3.py` | 21882–21900, 21987–22008 | Model reconstruction from decoded configuration |
| `fitted_predict.py` | 4196–4217 | Alpha lookup and configuration-dependent pooling |
| `fitted_predict.py` | 4251–4254 | State-dependent prediction assembly |

### Required correction

1. Enforce complete, versioned estimator configuration schemas.
2. Validate nested stack fields recursively, including exact boolean types, candidate identity, weight dimensions, finite values and appropriate normalization.
3. Cross-check configured fold counts, feasibility flags, selected alphas and available projections.
4. Enforce inference constraints derivable from persisted training summaries, including sample-size and uncertainty bounds.
5. Reject contradictory withheld states before constructing the estimator.
6. Require independently retained digests for trusted model interchange.

Complete reconstruction of historical inference from stripped training rows is inherently limited. The implementation should explicitly distinguish structural validation, inferential consistency and externally anchored model authenticity.

---

## 3.5 `AUD10-M3-P1-03` and `AUD10-M3-C2-P1-01` — Development telemetry

### Historical component

**WAIVED_BY_HUMAN_DISPOSITION.**

The historical limitations acknowledged by the user remain present. I found no basis for reconstructing missing contemporaneous evidence retrospectively.

### Forward telemetry capture

The replacement metadata independently verified as follows.

| Field | Observed |
|---|---|
| `git_dirty` | `False` |
| `git_dirty_start` | `False` |
| `git_dirty_end` | `False` |
| `git_head_start` | `0165087339a3bf3d8933fee3cfe0863f98738c9b` |
| `git_head_end` | Same |
| `git_head_matches_commit_sha` | `True` |
| Git diff digests | `clean` at both endpoints |
| Modified count | 0 |
| Initial untracked count | 0 |
| Jobs | 144 |
| Errors | 0 |
| Resumed jobs | 0 |

The worktree-state helper returned dirty/error results for missing Git metadata and simulated Git failures.

At [run_r10_dev_sweep.py:358–397](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_dev_sweep.py#L358), the output exclusion accepts any nonhidden `jobs/*.json` filename. A foreign JSON file can therefore escape the cleanliness helper's classification. Foreign Python files and tracked modifications remain detectable in the tested cases.

This exclusion alone does not establish that an extra job would survive downstream manifest checking.

### New P1 — Contradictory execution identity accepted

**`AUD10-M3-C2-P1-01` — OPEN**

I independently exercised the score-only verification path with modified in-memory metadata, leaving the actual job files and evidence directory untouched.

I changed the recorded start and end execution heads to the superseded Cycle 1 execution head and set `git_head_matches_commit_sha=False`.

The verifier still accepted the evidence and returned:

```text
candidate_variant_authenticated=True
```

The gate results remained unchanged.

Additional experiments established that the manifest verifier accepts missing forward telemetry fields and explicit dirty or mismatched metadata under conditions where the individual consistency checks do not fire.

It correctly rejects certain contradictory diff and count fields.

The relevant source locations are:

- `_git_worktree_state()`, lines 374–500.
- `_verify_jobs_sha256_manifest()`, lines 2592–2648.
- Candidate authentication, lines 4845–4870.
- `compute_dev_scorecard()`, lines 6904–6946.
- Execution identity and metadata capture, lines 8038–8042 and 8142–8177.

The verifier checks equality between the recorded start and end heads under some conditions. It does not consistently require both heads to equal the authenticated candidate commit, or require all contemporaneous cleanliness assertions for replacement evidence.

**The actual submitted M3v2 metadata is internally consistent.** I found no evidence of falsified replacement execution metadata. The P1 concerns the verifier's ability to certify contradictory evidence.

The correction should make contemporary candidate telemetry mandatory and fail closed while preserving a narrowly identified historical-baseline exception.

---

## 3.6 `AUD10-M3-P2-01` — Duplicate methods

**CLOSED.**

Independent AST inspection of all 33 pipeline modules found zero duplicate class-method definitions.

The `_LightweightNoteEmbedAdapter` implementation at [featurizer_v2.py](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/featurizer_v2.py), lines 3492, 3863 and 3899, now contains one definition of each affected method.

---

# 4. M3v2 evidence reproducibility and scientific comparison

## 4.1 Artifact verification

I recomputed the supplied evidence hashes directly from the development worktree and repeated the checks at audit completion.

| Artifact | Verified SHA-256 prefix | Result |
|---|---|---|
| `run_meta.json` | `ff1c3c91293c3b58` | PASS |
| `jobs_sha256_manifest.json` | `a9e0e1992d4db893` | PASS |
| `scorecard.json` | `a0862814fd6d684d` | PASS |
| `scorecard.md` | `182786109444c78e` | PASS |
| `per_law.csv` | `ddf4560fea9943f3` | PASS |
| `gate6_probes.json` | `e2288c3cd4e602e0` | PASS |
| `gate6_m3v2_freeze.json` | `b436eb5d03b9a347` | PASS |
| `m3v2_companion_attestations.json` | `117902ba37fbeacf` | PASS |
| V35 M1 metadata | `4ac8f85530d1ec4d` | PASS |
| R9 M1 metadata | `70f05c10bf555d28` | PASS |
| Cycle 1 scorecard | `c5fb61050693fdbe` | PASS |
| Historical regression summary | `fb5b231c0c087883` | PASS |

### Raw-job commitments

All **528** job files across the four current-round comparison directories were individually covered by the recomputed aggregate commitments.

| Evidence set | Jobs | Aggregate SHA-256 |
|---|---:|---|
| V35 M1 | 120 | `92fd9b99a39df311c7670313fcc3b15781fb985b12bcde462955bef911e4eb18` |
| R9 M1 | 120 | `df91e7ebaa74f5d9e3c506e48905d4144b44671d4479f678bfebfe543b91c0d3` |
| Cycle 1 candidate | 144 | `d0f59dc2d339e9023e12f305f16387aaf392d15118d46964ac2be354efd5045a` |
| M3v2 candidate | 144 | `f5950e6be7374a979801281897bfec525d16b52abd7f11ec220cb8c1a52ca6a5` |

Every aggregate matched its committed manifest.

## 4.2 Independent offline reconstruction

I reconstructed the replacement scorecard from the saved candidate and baseline jobs, normalized the supplied Gate 6 evidence, and checked the companion attestations.

After restoring the original generation timestamp and derived artifact metadata, the reconstructed JSON matched the submitted digest exactly:

`a0862814fd6d684def724c44630da78c21caa6203e20772c739eb718620e5063`

The Markdown and per-law CSV also reproduced exactly.

A separate NumPy-based mathematical check across 465 applicable saved prediction records reproduced the checked ATE, PEHE, arm-error and interval calculations to maximum discrepancy `5.55e-17`.

**One factual correction to the requested scope:** the saved scorecards contain **30 distinct development laws**, comprising 25 identifiable laws and five traps. There are 120 factual draws and 24 additional candidate control jobs. I compared all 30 laws.

## 4.3 Gate-by-gate comparison

| Gate | Cycle 1 | M3v2 | Result |
|---|---:|---:|---|
| 1 — ATE, RIC, confidence intervals | 14/17 | 14/17 | FAIL |
| 2 — CATE and gating | 17/19 | 17/19 | FAIL |
| 3 — Arm calibration | 25/28 | 25/28 | FAIL |
| 4 — Abstention and bounds | 20/20 | 20/20 | PASS |
| 5 — Multimodal and numeric | 23/24 | 23/24 | FAIL |
| 6 — Invariance | 9/9 | 9/9 | PASS |
| **Gates 1–5 combined** | **99/108** | **99/108** | **FAIL** |

The nine failed checks remained the same.

| Metric | Cycle 1 | M3v2 | Interpretation |
|---|---:|---:|---|
| Overall ATE MAE | 0.080910 | 0.085091 | **+5.2% error** |
| Clean-control ATE delta versus V35 | 0.008302 | 0.019916 | Near 0.020 limit |
| F4 pooled RMS | 1.416058 | 1.416058 | Above 0.80 |
| F4 maximum standardized law bias | ≈2.047 | ≈2.047 | Above 1.12 |
| F4 CI coverage | 0.6667 | 0.6667 | Below 0.75 |
| Overall CI coverage | 0.9000 | 0.9000 | PASS |
| Powered CATE PEHE | 0.390461 | 0.390466 | 0.0% error rounded |
| Conditional CATE slope | 1.498295 | 1.498272 | Above 1.30 |
| Binary ECE | 0.042503 | 0.042504 | Above 0.040 |
| Binary marginal bias | 0.025441 | 0.025442 | Above 0.025 |
| Continuous arm RMSE | 0.372540 | 0.376168 | +1.0% error |
| RMST slope | 1.269638 | 1.269636 | Above 1.25 |
| F2 MNAR ATE error | 0.052787 | 0.052788 | Fails required baseline comparison |

The R9 CATE slope comparison also remains failed because its required reference slope is unavailable while the candidate slope lies outside the permitted band.

The replacement retains substantial aggregate improvements relative to the preserved baselines:

| M3v2 metric | Versus V35 | Versus R9 |
|---|---:|---:|
| ATE MAE | −50.1% error | −24.2% error |
| Powered CATE PEHE | −24.9% error | −18.8% error |

These aggregate improvements coexist with the four failed gates.

### Gate 4

The replacement preserved:

- Zero false ATE abstentions across 100 identifiable draws.
- Complete primary-reason trap recognition.
- 16/16 applicable Manski interval coverage.
- 8/8 applicable stratified interval coverage.
- All 20 mandatory checks.

Observed bound-width differences between the two cycles were at floating-point precision in the checked aggregate.

### Gate 5

The F2 MNAR ATE error remains approximately `0.052788` against `0.030831` for the reference baseline, equivalent to **+71.2% error**.

The required direction is at least −15.0% error.

Numeric activation and the associated control comparisons remain supported by the saved evidence.

## 4.4 Material development regression concealed by the unchanged pass count

The `99/108` plateau masks a concentrated regression.

For `r10_dev_f5_negctrl_highdim_strong_iv`, all four paired draws deteriorated in ATE accuracy.

| Development metric | Cycle 1 | M3v2 | Change |
|---|---:|---:|---:|
| Scaled ATE MAE | 0.126968 | 0.232570 | **+83.2% error** |
| Arm error | 0.485986 | 0.520985 | **+7.2% error** |

On one paired draw the estimated ATE changed from approximately `1.34717` to `−1.20395`. Reported within-arm effective sample sizes dropped from approximately `13.39 / 12.73` to `6.59 / 6.80`.

The high-dimensional randomized-control law moved in the favorable direction, from approximately `0.064097` to `0.063023` scaled ATE error, or **−1.7% error**.

Across the other 28 laws, no checked primary law-level error changed by more than `1e-4`. CI coverage and the recorded number of CATE openings remained unchanged across the 30 laws.

This concentration warrants human attention. It is particularly relevant because the clean-control delta is only approximately `0.000084` below its limit.

The available saved outputs establish the regression. They cannot isolate its causal mechanism among the replacement estimator changes without further controlled development execution.

I performed no such benchmark fits.

## 4.5 Gate 6 and companion evidence

I verified the Gate 6 report identity, required roster, evidence calculations and consistency with the supplied companion artifact.

| Property | Verified result |
|---|---|
| Required probes | 9/9 |
| Treatment reversal maximum normalized error | `3.3091474e-10` |
| Query-batch dependence | **`0.0`** |
| Column/coding invariance maximum discrepancy | Approximately `5.512e-5` |
| `promotion_evidence_complete` | `True` |
| `promotion_eligible` | **`False`** |

The companion artifact records 148 passing legacy regression tests, successful goldens and successful static checks.

I independently reran the specifically authorized goldens, source audit, hygiene checks and listed pytest suites. The wider 148-case legacy selection was outside the authorized live execution list. Its complete historical execution is therefore supported by the supplied attestation rather than independently re-executed here.

The standalone companion JSON also lacks its own execution-head and OCI-tree fields. Its digest and association with the submitted Gate 6 package are verified. Independent execution provenance for that standalone file remains limited.

Primary evidence:

- [Replacement scorecard](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/round10_unified_m3v2_freeze/scorecard.json)
- [Replacement metadata](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/round10_unified_m3v2_freeze/run_meta.json)
- [Gate 6 evidence](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/gate6_m3v2_freeze.json)
- [Companion attestations](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/m3v2_companion_attestations.json)

---

# 5. Governance and human Path 1 disposition

## 5.1 Human disposition authenticity and scope

The [frozen human disposition](file:///data1/ken/pcori_dev/r10-freeze/docs/swarm/round10/human_m3_disposition_r10.json) has the exact SHA-256:

`21f231380d501064215dcadc41fcd6447f6b63a9fc898c1e007958797d742231`

Independent checks established:

- Strict JSON parsing with duplicate-key and nonfinite-number rejection.
- Correct round, estimator freeze, OCI identity and superseded identities.
- Consistent local and UTC timestamps.
- Exact protocol and Cycle 1 report commitments.
- Explicit acknowledgement of the failed development gates.
- Explicit preservation of blind promotion thresholds and the production default.
- Explicit retention of the sealed veto pending independent clearance.
- Zero sealed specification disclosures.

The recorded local timestamp `2026-12-29T05:53:08-05:00` correctly corresponds to `2026-12-29T10:53:08Z`.

The execution commit timestamp follows the recorded disposition.

The user's explicit Path 1 statement in this audit request corroborates the decision recorded in the file. The JSON itself is an attribution record rather than an independently signed human authorization instrument.

## 5.2 `AUD10-M3-P1-01` — Development plateau

**WAIVED_BY_HUMAN_DISPOSITION, limited scope.**

The development scorecard genuinely remains at `99/108`. The human record explicitly accepts that plateau for potential progression after replacement evidence and independent engineering clearance.

The literal M3 condition in [protocol_r10.md:157](file:///data1/ken/pcori_dev/r10-freeze/docs/swarm/round10/protocol_r10.md#L157) requires all six development gates to pass. Path 1 constitutes a disclosed human governance exception to that progression condition.

It does not change the scientific result, confer promotion eligibility or independently authorize execution.

The concentrated high-dimensional control regression discovered in the replacement comparison should accompany any renewed human decision.

## 5.3 Historical M1 waiver and telemetry

The scoped M1 development waiver is documented in the [M1 reference report](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/astra_audit_01l_m1.md) and the [Cycle 1 pre-freeze report](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/astra_audit_03_prefreeze.md).

The separately timestamped historical waiver and contemporaneous telemetry limitations acknowledged in Cycle 1 remain historical evidence gaps.

I accept the explicit human acknowledgement for those historical gaps. I found no retrospective addition of the missing fields presented as contemporaneous evidence.

The newly demonstrated forward verifier defect remains outside that disposition.

## 5.4 Prior development regression

I independently verified the preserved [historical diagnostic directory](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/r10_prior_dev_regression_m3/).

| Artifact | Verified SHA-256 |
|---|---|
| `summary.json` | `fb5b231c0c0878837e91dba8c56d0783432465bec8dce2b919ec4fccd2505dc5` |
| `summary.md` | `42e0a080a4a7012511dd58b7d534eb738d4d1af3aa964fdfbf4889fbcf89db56` |
| `run_manifest.json` | `37292ca0f124c562980ee7579b872fe97043d7ae798ce19addaa6f6777432d4e` |
| `r10_prior_dev_registry.json` | `78df93ead42ab3e934cb3b9df59c3b2ae2a0a04681ccabb352a385b33f20d2f4` |

All 867 historical job records were present. Offline reaggregation supported the recorded summary and corrected statistics.

| Historical diagnostic | Verified result |
|---|---:|
| Completed development jobs | 867/867 |
| Sealed jobs | 0 |
| Automated disposition | `REVIEW_REQUIRED` |
| Execution identity | `752cbd8a` |
| Total flagged comparisons | 87 |
| Suite flags versus V35 | 0/7 |
| Law flags versus V35 | 38 |
| Suite flags versus R9 | 7 across five suites |
| Law flags versus R9 | 42 |
| PEHE and arm-error suite wins versus R9 | 6/7 |
| ATE suite wins versus R9 | 2/7 |

The corrected individual Round 9 development-law comparisons also agree.

| Metric | Laws with lower error |
|---|---:|
| Arm RMSE | 11/21 |
| PEHE | 6/12 |
| ATE MAE | 10/21 |

The numeric-note regression remains concentrated across all four paired draws:

- Arm RMSE **+125.8% error**.
- PEHE **+42.9% error**.
- Arm ECE **+135.6% error**.
- ATE MAE **−1.3% error**.

The disposition accurately describes these historical results and their limitations.

I accept `ACCEPT_AND_LOG_FOR_ROUND_11` as the explicit human decision concerning the preserved historical diagnostic. It remains evidence from the superseded estimator identity.

Matching the preserved commitments and reaggregated job records cannot independently establish an uninterrupted historical chain of custody for every byte in the development worktree. I found no contradictory evidence requiring a historical rerun under the supplied instructions.

## 5.5 Production default and blind promotion gates

The frozen [protocol](file:///data1/ken/pcori_dev/r10-freeze/docs/swarm/round10/protocol_r10.md) retains SHA-256:

`42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc`

The production default and opt-in presets remain separated at `unified_v3.py:26441–26450,26551–26591`.

I verified no change to the six mandatory blind promotion gates.

The machine-verifiable authorization requirements remain applicable under [check_round_hygiene.py:1289–1319](file:///data1/ken/pcori_dev/r10-freeze/.agents/skills/causal-round-iteration/scripts/check_round_hygiene.py#L1289) and the [launch authorization checks](file:///data1/ken/pcori_dev/r10-freeze/.agents/skills/causal-round-iteration/scripts/launch_sweep.sh).

This audit cannot contribute an affirmative external verdict to that authorization record.

---

# 6. Mandatory Human Escalation Packet

## 6.1 Milestone and hold

| Property | Value |
|---|---|
| Round | 10 |
| Milestone | M3 pre-freeze |
| External audit | #3 |
| Automated review count | **2/2 — exhausted** |
| Decision | **BLOCK — ESCALATE TO HUMAN** |
| Active veto | `[VETO/HOLD: R10_SEALED_UNSEAL]` |
| Automatic additional review | Prohibited |

## 6.2 Reviewed identity

```text
Execution commit
0165087339a3bf3d8933fee3cfe0863f98738c9b

Estimator commit
45519afd038053d9d45242d9485a1055048b7c29

OCI tree
68782c02553fd2760bcc9f7cb1b598100b1d6ddd
```

## 6.3 External and internal evidence commitments

| Record | SHA-256 |
|---|---|
| External Cycle 1 report | `e5c14c2ad8a1c7925f6ab144e8a5afd63d21188d33cf3fac1539105f98c0dac2` |
| Internal pre-freeze report, final observed bytes | `85699e709e3133c93642b204d57260e13199355ec7b33ef984834da25307e7dd` |
| Honesty record, final observed bytes | `1b5cad504d853559ef47e2622bdcb709e7a8c4d3077daa362bec6f190bcfad8a` |
| Human Path 1 disposition | `21f231380d501064215dcadc41fcd6447f6b63a9fc898c1e007958797d742231` |
| External Cycle 2 decision record below | `cea9b3040cac14e1dbacb5dd956c472cf393b864285332d7fe41b9761e51218e` |

The internal pre-freeze report changed during this audit, from an initially observed SHA-256 prefix `d610bdc2` to the final digest above. The frozen source and submitted scorecard commitments remained unchanged.

The following compact decision record was hashed in memory as UTF-8 with LF separators and no trailing newline.

```text
External Astra | Round 10 | Pre-Freeze Audit #3 | Cycle 2 of 2
BLOCK — ESCALATE TO HUMAN (2-CYCLE CAP REACHED)
[VETO/HOLD: R10_SEALED_UNSEAL]
HEAD 0165087339a3bf3d8933fee3cfe0863f98738c9b
Estimator 45519afd038053d9d45242d9485a1055048b7c29
OCI 68782c02553fd2760bcc9f7cb1b598100b1d6ddd
Open P0 1 | P1 3 | P2 0
AUD10-M3-P0-01 OPEN | nested treatment leakage
AUD10-M3-P0-02 CLOSED | archival parity
AUD10-M2-P1-05 PARTIAL | OAL comparison inputs
AUD10-M3-P1-01 WAIVED_BY_HUMAN_DISPOSITION | plateau only
AUD10-M3-P1-02 OPEN | fitted-state integrity
AUD10-M3-P1-03 WAIVED_BY_HUMAN_DISPOSITION | historical only
AUD10-M3-C2-P1-01 OPEN | development provenance verification
AUD10-M3-P2-01 CLOSED | duplicate methods
No unseal, promotion or automatic further review.
```

Under the strict read-only instruction, this comprehensive Cycle 2 report is delivered inline. Its complete exported Markdown bytes have no independently computed file digest. The decision-record digest above must not be represented as the full report digest.

## 6.4 Unresolved blocker packet

| ID | Severity | Reproduction evidence | Required acceptance condition |
|---|---|---|---|
| `AUD10-M3-P0-01` | P0 | Fixed nested source, treatment count 21→19, propensity difference 0.139334, Riesz difference 1.375268 | Exact zero dependence throughout nested selection, calibration and Riesz inputs |
| `AUD10-M2-P1-05` | P1 | Incoming arrays unchanged, OAL reference clipping difference 0.01875 | Fold-specific reference clipping and caps, verified inner preprocessing |
| `AUD10-M3-P1-02` | P1 | Accepted SE `1e-8`, invalid effective degrees of freedom, malformed stack weights and configuration | Recursive schema and coupled semantic validation before load returns |
| `AUD10-M3-C2-P1-01` | P1 | Contradictory execution telemetry retains authenticated candidate status | Mandatory contemporary identity and cleanliness verification |

### Consequences

**Scientific:** The estimator's strict nested cross-fitting claim remains unsubstantiated. The development comparison also contains a material concentrated regression.

**Custody:** The current development artifacts are reproducible. The forward verifier does not reliably enforce all claimed provenance conditions.

**Operational:** Invalid saved models can survive loading and, in some cases, emit validated predictions with altered uncertainty or nuisance estimates.

**Scheduling:** The current freeze cannot advance to M4. Any substantive estimator correction requires a replacement freeze and renewed evidence.

### Evidence validity

The following evidence remains useful and verified within its stated scope:

- M1 benchmark and protocol commitments.
- Preserved archival baseline identity.
- Previously cleared runner findings.
- Cycle 1 historical development diagnostic.
- Exact reproducibility of the submitted M3v2 development scorecard.
- Existing valid-state API round-trip and golden-vector results.

The present estimator identity is invalid for pre-unseal certification. Any subsequent scientific estimator change requires fresh candidate evidence and an explicit decision concerning the associated historical diagnostic disposition.

## 6.5 Human options

### Option 1 — Authorize targeted remediation and one exceptional independent review

**Recommended.**

Authorize correction of the four named blockers, preservation of the archival presets, and preparation of a new frozen estimator and execution identity.

Require:

1. Nested partition perturbation tests covering candidate masks and Riesz/calibration matrices.
2. OAL reference and candidate isolation tests.
3. Recursive persistence validation and the independent malformed-state cases documented above.
4. Development identity verification with explicit historical exceptions.
5. Fresh development and Gate 6 evidence on the resulting freeze, with the concentrated regression disclosed.
6. Renewed internal review and one explicitly human-authorized targeted external review.

The existing automated review process must remain stopped. This option requires an explicit human exception for the additional review.

### Option 2 — Defer Round 10 progression

Preserve the present evaluation package, retain `V35_BASE`, and carry the methodological and persistence corrections into Round 11.

This preserves the blind evaluation opportunity without consuming it under a scientifically uncertified freeze.

### Option 3 — Reduce candidate scope and re-freeze

Remove or disable affected optional mechanisms where justified, establish that the remaining estimator satisfies strict nested honesty, and repeat the applicable evidence and review requirements.

Disabling OAL alone would be insufficient. The demonstrated nested learner-selection defect occurs upstream.

### Authorization requested and expiry

The human decision requested is authorization for **Option 1**, limited to the four named blockers and one independent review of the resulting replacement freeze.

That authorization should expire upon completion of the named review, a further material freeze-identity change after review commences, or withdrawal by the human decision-maker.

It would confer no sealed execution authority. The scientific P0 requires correction and independent clearance under every progression option.

---

# 7. Custody, secrecy and environment sign-off

| Requirement | Final observation |
|---|---|
| Python | `/home/klkehl/thisenv/bin/python3.13`, version 3.13.7 |
| Python bytecode writes | Disabled |
| Hugging Face and Transformers | Offline |
| BLAS/OpenMP threads | Pinned to 1 |
| Authoritative computation | CPU-only |
| Pytest cache provider | Disabled |
| Required pytest cache argument | Supplied |
| `/tmp/pytest_astra_r10_m3c2` | Absent at exit |
| Audit-created temporary directories | Removed |
| Auditor-created/modified files in either worktree | **0** |
| Pre-audit freeze dirty bytes | **0** |
| Post-audit freeze dirty bytes | **0** |
| Claim directories in both repositories | **Absent** |
| Benchmark causal-estimator fits | **0** |
| Production sealed-runner executions | **0** |
| Sealed evaluation jobs | **0** |
| Sealed specification disclosures | **0** |

The final live Git check reconfirmed the detached execution commit, matching OCI trees and `FREEZE_DIRTY_BYTES=0`.

All additional estimator experiments used independently constructed synthetic data. Sealed contact was limited to the explicitly permitted manifest verification, zero-fit regression paths and dry-run planning.

---

## Final independent certification

**BLOCK — ESCALATE TO HUMAN (2-CYCLE CAP REACHED)**

**Open findings: 1 P0 / 3 P1 / 0 P2.**

The replacement's archival parity, source immutability and submitted development evidence are verified within the scope documented above. The human Path 1 dispositions are accepted within their explicit limits.

The remaining scientific and software-integrity defects prevent pre-freeze approval.

**`[VETO/HOLD: R10_SEALED_UNSEAL]` remains ACTIVE.**

**Retain `V35_BASE`. Halt automated external re-audits and dependent milestone progression pending human disposition.**