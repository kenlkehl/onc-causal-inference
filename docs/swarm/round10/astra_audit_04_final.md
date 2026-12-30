# External Astra Final Audit #4
## Round 10 Post-Sealed Close-Out & Archival Verification

**Audit date:** December 29, 2026, Eastern time  
**Audit mode:** Independent, read-only, single-pass close-out  
**Retirement commit:** `1c1fc8910d1def1c973f79e8e6602bf58033777c`  
**Executed commit:** `4c2e7506910e872981a9985549ab1df70df6f1ec`

---

# 1. Executive close-out verdict

## **ACCEPT ARCHIVAL CLOSURE WITH QUALIFICATIONS — DO NOT PROMOTE**

The recovered Round 10 evaluation is internally consistent, cryptographically anchored, and numerically reproducible from its archived outputs. I found **no evidence of ledger tampering, substituted prediction artifacts, a second execution claim, altered promotion thresholds, or post-evaluation estimator changes**.

The scientific result is unambiguous. Round 10 substantially improves several important causal estimation metrics, but it fails three preregistered scientific gates. Production promotion is unwarranted.

I also identified a remaining saved-model integrity limitation and several technical-guide corrections that prevent an unconditional certification of every requested claim.

| Audit domain | Independent determination |
|---|---|
| Detached freeze identity and immutability | **PASS** |
| Permanent retirement, 11/11 suites | **PASS** |
| Production default preservation | **PASS** |
| All supplied SHA-256 commitments | **PASS** |
| Static hygiene and requested regression tests | **PASS — 125 pytest cases** |
| Nested candidate-mask isolation | **CLOSED** |
| OAL clipping and preprocessing isolation | **CLOSED** |
| Saved-model recursive and semantic integrity | **QUALIFIED — residual integrity limitation** |
| Development provenance authentication | **CLOSED** |
| External claim and complete hash chain | **PASS — 768/768** |
| Archived prediction integrity | **PASS — 768/768** |
| Independent scorecard reconstruction | **PASS — all three files byte-exact** |
| Execution-host authoritative verification | **PASS in authenticated archived report** |
| Native local authoritative re-verification | **BLOCKED by absolute-path check** |
| Blind scientific promotion criteria | **FAIL — 3/6 gates passed** |
| Technical guide | **CORRECTIONS REQUIRED** |
| Production promotion | **REJECT** |

### Final production determination

```text
production_default              = V35_BASE
round10_unified                 = opt-in
promotion_eligible              = False
gate6_promotion_ready           = False
blind_evaluation_consumed       = True
permanent_retirement_verified   = True
additional_sealed_runs_allowed  = False
```

### Outstanding findings

| Priority | Finding | Consequence |
|---|---|---|
| **P1 — qualified** | Coordinated changes to saved-model inference summaries can survive unpinned loading, digest computation and prediction validation. | Trusted model interchange requires an independently retained original digest. Unconditional semantic-integrity certification is withheld. |
| **P2** | Cross-host verification depends on literal registry-path equality. | Native local replay fails despite identical authenticated artifacts. |
| **P2** | The sealed Gate 6 report lacks inline companion attestations. | The formal promotion-evidence condition remains false independently of the three scientific gate failures. |
| **P2** | The technical guide contains stale retirement language, one frozen-source link mismatch, and several statistical or interpretive overstatements. | Correct before treating the guide as the definitive archival account. |
| **Evidence qualification** | The supplied package does not contain a separately verifiable final authorization record or cloud termination receipt. | Historical authorization and shutdown cannot receive the same independent certification as the recovered evaluation artifacts. |

I do not recommend reopening the completed benchmark for any of these issues.

---

# 2. Permanent retirement, commit identity, hygiene and hash verification

## 2.1 Git identity and immutability

The detached worktree satisfied the requested cleanliness and identity checks.

| Check | Independently observed |
|---|---|
| Freeze worktree | `/data1/ken/pcori_dev/r10-freeze` |
| Detached HEAD | Yes |
| Pre-audit dirty bytes, including ignored files | **0** |
| Post-audit dirty bytes, including ignored files | **0** |
| Retirement HEAD | `1c1fc8910d1def1c973f79e8e6602bf58033777c` |
| Immediate parent | `4c2e7506910e872981a9985549ab1df70df6f1ec` |
| Grandparent | `e04e6d02066c63d5b007b8669c02ab7d3323c2da` |
| HEAD, execution and estimator `oci/` trees | `200a5d6d626787d8a3f3310eeb73ed69e59b010d` |
| Round 9 archival commit | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` |
| Round 9 archival `oci/` tree | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| Execution-to-retirement protected diff | **0 bytes** |
| `52a7472c` to retirement generator, firewall, protocol and manifest diff | **0 bytes** |

I inspected the retirement diff. It changes only the two hygiene-related scripts, the shared retirement registry and its merger refusal, and the two retirement-related test files.

The `717ed3a4..e04e6d02` comparison changes only `persistence.py` and its API tests. The numerical `fit_predict()` implementation remained unchanged during this final persistence correction.

## 2.2 Permanent retirement

The live registry returned exactly the ten previously consumed suites and `adv_r10_sealed`.

```text
len(RETIRED_CONSUMED_SEALED_SUITES) = 11
adv_r10_sealed in retired           = True
ACTIVE_FRESH_SEALED_SUITES          = frozenset()
ACTIVE_SUITE_SPECS                  = {}
```

I verified the live registry import separately and inspected the refusal ordering. The retirement check precedes live manifest capture and estimator execution.

The expressly permitted retirement regression exercises fresh, resumed and CLI refusal against the live retirement registry. It passed.

Relevant source:

- [Permanent retirement registry](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_sealed_eval.py#L61-L85)
- [Round 10 execution refusal](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_sealed_eval.py#L10009-L10029)
- [Retirement regression](file:///data1/ken/pcori_dev/r10-freeze/tests/test_r10_sealed_runner.py#L1629-L1676)

**Determination — permanent retirement is effective.**

## 2.3 Production configuration

I independently reconstructed the three canonical configuration digests using the actual estimator constructors.

| Preset | SHA-256 |
|---|---|
| `V35_BASE` | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` |
| `round9_unified` | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` |
| `round10_unified` | `c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8` |

The bare `UnifiedCausalPipelineV35()` constructor retains the exact production-default identity.

## 2.4 Authoritative hygiene and regression tests

I executed the requested freeze-mode hygiene command with the specified full commit identities and Python 3.13.7.

| Hygiene check | Result |
|---|---:|
| Retirement registry | PASS |
| Historical source authentication | 5/5 |
| Active benchmark imports | 0 |
| Unauthorized retired-suite references | 0 |
| Authorized historical schema imports | 4 |
| Active `np.empty()` calls | 0 |
| Active source modules examined for `np.empty()` | 28 |
| Independent estimator source audit | 33/33 |
| Static audit violations | 0 |
| Duplicate class methods | 0 |
| Default configuration | PASS |
| Both estimator freeze pins | PASS |
| Detached freeze cleanliness | PASS |

The hygiene command reported **`OVERALL: PASS (AUTHORITATIVE FREEZE)`**. Its authorization-record check was explicitly skipped because an authorization record was not supplied.

### Independently executed pytest results

| Test module or selection | Passed | Failed |
|---|---:|---:|
| `test_r10_adjudicator.py` | 41 | 0 |
| `test_r10_sealed_runner.py` | 54 | 0 |
| Selected Round 10 anti-cheating regression | 1 | 0 |
| `test_r9_track_b_feasibility_bounds_support.py -k golden` | 1 | 0 |
| `test_r10_track_a1_ric_numeric.py` | 9 | 0 |
| `test_r10_fit_predict_api.py` | 19 | 0 |
| **Total** | **125** | **0** |

The single golden pytest case verifies **all four bit-exact frozen `v2` vectors**.

These 125 cases are my independently executed selection. The separately archived 150-case companion run is historical evidence.

## 2.5 Source and governance SHA-256 verification

Every supplied source commitment matched disk.

Paths in the following table are relative to the detached freeze unless otherwise indicated.

| File | Verified SHA-256 |
|---|---|
| `adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` |
| `anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` |
| `protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` |
| `dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` |
| `human_m3_disposition_r10.json` | `7cb134df0bcc6335563f90399cb38c7d25487c618a9f8529c25ac2ef16b69d9a` |
| `run_sealed_eval.py` | `57e3a96b16e3e3ff5ca5973c0f99906dd8e3928c55983b44ed5be4d7360d0135` |
| `run_r10_dev_sweep.py` | `36c0e01d9ab2a0ba59979a99202394c2079ce4613e22be17ea907ab38465ee41` |
| `run_r10_sealed_eval.py` | `b18da1812f7a14d5f4fe692e1df6540b3d19a0f205dfc964d81ba2d987c5006d` |
| `check_round_hygiene.py` | `78ae1802581c1b2d5050ec9aa1556981ba0de46c2d92bc16c561669d4b9adf1d` |
| `run_prior_dev_regression.py` | `808e3538d32f97a97e1e3fbd89253f26e5d9af7503d3ced21a13c0788d4267f5` |
| `unified_v3.py` | `ca35414d8f9da6f7351a963daad093a1e84dd45f4a4fbac7bf6019457e990b63` |
| `feasibility.py` | `8d3a2d2fdf04e7eef4e3ae2bfec90bbf7e6dbb8fed0dd5fcd1dc0c857477bdd0` |
| `persistence.py` | `5adf12672b93f4ef69b4818f0c717d351ffc0e22f325bdd731b661a396e7edbe` |
| `test_adversarial_healthcare_r10_dgps.py` | `c274a5c15900d7cad085903bae1f0760db129fc7aaad259e02e6a838d0f9938b` |
| `test_r10_adjudicator.py` | `284f81b85356dab40a084b84e1443ef8a2f84b698694a426b487b0db950cac5a` |
| `test_r10_sealed_runner.py` | `715975063747d7a88e8b7b192819511b2c0fd10c7ed8522dfe9814c5898c13d9` |
| `test_r10_track_a1_ric_numeric.py` | `f855faa8f2aa310f9bcb690d6cb8d7bda12705550f9163a92f9b01e204dca680` |
| `test_r10_fit_predict_api.py` | `73e91b27b6d0b6a33c4fd8832c5885f2f185fc127c1b8151b20e8ee93280b04b` |
| External Audit #3 Cycle 2 | `7048369aec06d3f55a9d32da42f0442fe49363790740619c19f622f45d9cbcb1` |

I also independently verified the local clinical encoder weights, tokenizer bundle and single-file tokenizer hashes against the completed claim.

## 2.6 Governance chronology

The primary [human disposition](file:///data1/ken/pcori_dev/r10-freeze/docs/swarm/round10/human_m3_disposition_r10.json) records Path 1 and Option A, the two-cycle escalation, the targeted remediation scope, prior-development disposition, and preservation of blind thresholds.

The Git chronology, previous audit hashes, earlier scorecards, and superseded estimator trees reconcile with that record.

| Event | Verified evidence |
|---|---|
| Cycle 2 block | Authenticated audit document and `01650873` source |
| Human escalation resolution | Recorded at 17:29:55 UTC, December 29 |
| M3v3 estimator and execution | `e4de9013` / `717ed3a4` |
| M3v3 companion result | 149 passed, 1 failed |
| Final persistence hardening | `e04e6d02` |
| Executed freeze | `4c2e7506` |
| M3v4 companion result | 150 passed, 0 failed |
| Final dev scorecard generated | 21:39:51 UTC, December 29 |
| One-shot claim acquired | 21:51:08 UTC, December 29 |
| Execution completed | 02:40:09 UTC, December 30 |
| Execution-host verification | 02:43:47 UTC, December 30 |
| Permanent retirement commit | 03:05:27 UTC, December 30 |

**Governance qualification.** The human disposition records an exception to the prescribed external pre-unseal process. It also preserves a pending pre-unseal hold and requires subsequent internal clearance. I did not locate a separate, machine-verifiable completed authorization record in the reviewed package binding the final execution head, internal approvals, claim custody and coordinator authorization.

The supplied chronology is consistent with the contemporaneous artifacts. I cannot independently certify the missing authorization instrument or convert this post-hoc audit into retroactive unanimous pre-unseal approval.

---

# 3. Post-hoc verification of the four Cycle-2 findings

## 3.1 `AUD10-M3-P0-01` — Nested candidate-mask isolation

**Verdict: CLOSED on the executed estimator tree.**

I inspected the changes between `01650873` and the retirement HEAD, ran the complete nine-case RIC/numeric suite, and separately instrumented the synthetic nested-fitting paths.

The implementation now selects the low-degree-of-freedom candidate subsets from the actual nested training complement.

Relevant locations:

- [Small-sample candidate selection](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/unified_v3.py#L16875-L16930)
- [Auxiliary propensity fitting](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/unified_v3.py#L17227-L17299)
- [Three-fold nested propensity selection](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/unified_v3.py#L17539-L17566)
- [Nested outcome selection](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/unified_v3.py#L18578-L18688)

### Numerical intervention results

These are synthetic counterexamples constructed solely for this audit. No benchmark estimator was fitted.

| Synthetic intervention | Cycle 2 discrepancy | Executed freeze |
|---|---:|---:|
| Three-fold, `9807`, 21→19, propensity | 0.139334 | **0.0** |
| Three-fold, arm 0 | 0.158408 | **0.0** |
| Three-fold, arm 1 | 0.128550 | **0.0** |
| Riesz evaluation logits | 0.568674 | **0.0** |
| Riesz temperature output | Up to 1.375268 | **0.0** |
| First four relevant simplex inputs | Up to 2.711860 | **0.0** |
| Five-fold, 76-row parent, propensity | 0.0 | **0.0** |
| Five-fold, arm 0 | 0.151289 | **0.0** |
| Five-fold, arm 1 | 0.179015 | **0.0** |
| Auxiliary propensity, both physical orientations | Previously implicated | **0.0** |

The additional independent probe included treatment changes at the documented synthetic indices 16 and 20 under fixed partition membership. I reproduced the documented intervention structure and source-complement conditions. The original Cycle 2 standalone experiment script was unavailable, so I cannot assert that every synthetic input byte matched that prior experiment.

### Archival baseline parity

I loaded the archival Round 9 OCI source directly from Git into memory and compared numerical predictions against the current tree on five independently constructed synthetic study types.

| Synthetic scenario | `V35_BASE` | `round9_unified` |
|---|---|---|
| Continuous tabular | Exact | Exact |
| Small binary tabular | Exact | Exact |
| Multimodal numeric notes | Exact | Exact |
| Binary positivity abstention | Exact | Exact |
| Conditional RMST follow-up abstention | Exact | Exact |

**10/10 matched** across the compared arm predictions, CATE, propensity predictions, ATE, standard errors, confidence limits, abstention and identification-bound outputs.

This verifies preservation of the archival paths within the exercised scenarios.

---

## 3.2 `AUD10-M2-P1-05` — OAL clipping and feature preprocessing

**Verdict: CLOSED on the executed estimator tree.**

The revised [OAL implementation](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/feasibility.py#L1398-L1578) uses row-specific clipping and Riesz weight limits derived from inner-fold training complements.

The inner logistic models separately fit their feature preprocessing using `_standardize_oal_pair(X_tr_work[itr], X_tr_work[iva])`.

I tested both the treatment-count threshold crossing and independent single-row feature perturbations.

| Probe | Earlier observation | Current maximum difference |
|---|---:|---:|
| Reference propensity inside guard | 0.01875 | **0.0** |
| Controlled outer clipping change | 0.10275 | **0.0** |
| Four candidate propensities | 0.0 | **0.0** |
| Reference Riesz weight components | Previously implicated | **0.0** |
| Same-fold feature cross-dependence | Approximately 0.0604–0.0743 | **0.0** |

The regression suite additionally passed its column-permutation, treatment-swap and affine-outcome checks.

The original leakage mechanism is corrected in the tested paths. This does not imply that the OAL blend must always select the same final model when legitimate training labels change.

---

## 3.3 `AUD10-M3-P1-02` — Persistence and semantic validation

**Verdict: Substantial remediation verified. Unconditional closure withheld.**

All 19 persistence/API pytest cases passed.

Inspection confirms a materially strengthened implementation:

- Complete estimator configuration requirements.
- Strict recursive boolean and numeric validation.
- Candidate and mixture-weight consistency.
- Configuration and serialized-fold reconciliation.
- Projection-mode consistency across all four modes.
- Effective degrees-of-freedom and standard-error constraints.
- Shared validation for loading and digest computation.

Relevant source:

- [Projection validation](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/persistence.py#L3346-L3448)
- [Estimator configuration and saved-state validation](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/persistence.py#L3625-L3740)
- [Inference consistency checks](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/persistence.py#L4250-L4445)
- [Archive validation and digest verification](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/persistence.py#L4565-L4773)

### Independent synthetic saved-state results

My probes used a synthetic binary model with 160 training observations, ten queries, six manual features, and three folds. I tested both the open and constant-contrast projection regimes.

| Modified state | Unpinned load | Digest calculation | Original digest pinned |
|---|---|---|---|
| Missing estimator configuration | Reject | Reject | Reject |
| Missing required numeric field | Reject | Reject | Reject |
| Empty configuration | Reject | Reject | Reject |
| Configured fold mismatch | Reject | Reject | Reject |
| Nested string `"false"` | Reject | Reject | Reject |
| All-zero weights | Reject | Reject | Reject |
| NaN weights | Reject | Reject | Reject |
| `nu_eff=1e6` with adjusted CI | Reject | Reject | Reject |
| Zeroed SE components and `ate_se=1e-8` | Reject | Reject | Reject |
| Invalid unused logit projection field | Reject | Reject | Reject |
| Original constant-contrast coordinated shift | Reject | Reject | Reject |
| Constant-contrast shift with incomplete dependent-field adjustment | Reject | Reject | Reject |
| Coordinated logit-moment shift | **Accept** | **Accept** | Reject |
| Fully coordinated constant-contrast shift | **Accept** | **Accept** | Reject |

### Residual finding

The coordinated logit-moment modification changed the reported synthetic ATE by **0.05** while leaving the compared arm-1 predictions unchanged.

A further coordinated constant-contrast modification changed the reported ATE by **0.05** and the compared arm-1 predictions by approximately **0.025**.

Both modified models also passed saved-summary prediction validation. The independently retained original digest rejected both.

This distinction matters scientifically. Internal archive checksums establish consistency among the supplied payloads. They cannot independently establish that the supplied statistical state originated from the trusted fit.

The implementation itself recognizes this limitation in its [persistence contract](file:///data1/ken/pcori_dev/r10-freeze/oci/swarm_pipeline/persistence.py#L20-L34).

**Disposition.** I accept closure of the enumerated recursive-schema and directly derivable inferential defects. I retain a qualified P1 concerning trusted model interchange and any unconditional claim that unpinned semantic validation detects coordinated inferential substitution.

This finding does not invalidate the archived benchmark predictions. The blind benchmark used the numerical `fit_predict()` path, and the independently committed prediction artifacts reconciled successfully.

---

## 3.4 `AUD10-M3-C2-P1-01` — Development provenance verification

**Verdict: CLOSED.**

I inspected the enhanced [telemetry validator](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_dev_sweep.py#L410-L589), [job-manifest authentication](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_dev_sweep.py#L2738-L2908), and [candidate authentication](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_dev_sweep.py#L5070-L5104).

| In-memory intervention | Independent result |
|---|---|
| Authentic M3v4 telemetry | Accepted |
| Both execution heads replaced with `752cbd8a...`, match flag false | Candidate authentication failed |
| Missing contemporary telemetry | Rejected |
| Foreign job JSON | Rejected by manifest inventory |
| Authentic historical M1 baseline omission | Accepted under narrow archival exception |

The substituted execution-head experiment returned `git_head_matches_commit_sha_must_be_true` under strict validation. The full score-only path marked candidate authentication false.

The separate Gate 6 evidence remained authenticated in that experiment. This is appropriate because it uses independent evidence. Promotion remains blocked through candidate authentication.

### M3v4 development reconstruction

I independently authenticated:

- 144 candidate job files.
- 120 `V35_BASE` job files.
- 120 Round 9 job files.
- All three aggregate job manifests.
- Both archival baseline tree identities.
- The final development Gate 6 record.

The reconstructed development JSON, Markdown and CSV matched **byte-for-byte** after restoring the recorded generation timestamp and authenticated manifest metadata.

| Development result | Verified |
|---|---:|
| Gates 1–5 checks | 98/108 |
| Gate 6 probes | 9/9 |
| Companion evidence complete | True |
| Gate 6 promotion ready | True |
| Overall promotion eligible | False |

### Development and historical evidence hashes

| Artifact | Verified SHA-256 |
|---|---|
| M3v4 development scorecard | `bd9d376f1fed557ab207b338d6110d9a68e215363ae5a1a1129deca1ca230735` |
| M3v4 Gate 6 | `61953c84b85f0bcd052f58810428a0d1f95c5f0d2c4217c51b552096a08567e4` |
| M3v4 companion attestations | `0dd079c5bf1d8142440af12462e6cc7482042d030f3590c3975eecade094bbcb` |
| Historical prior-dev summary JSON | `fb5b231c0c0878837e91dba8c56d0783432465bec8dce2b919ec4fccd2505dc5` |
| Historical prior-dev summary Markdown | `42e0a080a4a7012511dd58b7d534eb738d4d1af3aa964fdfbf4889fbcf89db56` |
| Historical run manifest | `37292ca0f124c562980ee7579b872fe97043d7ae798ce19addaa6f6777432d4e` |
| Historical registry | `78df93ead42ab3e934cb3b9df59c3b2ae2a0a04681ccabb352a385b33f20d2f4` |

---

# 4. Blind evaluation custody, one-shot ledger and offline scoring

## 4.1 All eleven supplied archival anchors

All eleven requested SHA-256 commitments matched disk, including a second check immediately before closing the audit.

| Artifact | Verified SHA-256 |
|---|---|
| `emission_commitments.jsonl` | `b0cc61d30b115f743dc567e1ae1358dae47c1920553ec195a195bc56a8de0e0a` |
| `one_shot_execution_claim.json` | `43bcf250d9eaeef72dc5fe0a73e82f06475f429d21254a6bfac7c005187b0fe8` |
| `gate6_probes.json` | `9d138313441d60f1cd018a80380653901cc6299d8b0bc3549e8a0395754e440e` |
| `run_meta.json` | `a8efaf5e0bfde1977c9e815535f26e572c5f9e34824bb00a9676a5ec4d1da059` |
| `scorecard_d8_strict.json` | `6c4a5204ade331db9f9a92aa6265ce096a65f570ff344e8851d504e3e07abb29` |
| `scorecard_d8_strict.md` | `2876a7f8f4e58adbd2312306566acd351e06332bbd4a34c1cecb2fbcb6d729ea` |
| `per_law_d8_strict.csv` | `7b93222993dfb2b06c7a94f7727019f4dbeed0450baea587c8eb816f4398f8ac` |
| `verification_report.json` | `f4e637b5fbae8d9fe2c5f14df4471788fcd44e5a9c1c310b3a2627114feafbf1` |
| External claim | `43bcf250d9eaeef72dc5fe0a73e82f06475f429d21254a6bfac7c005187b0fe8` |
| External completed-job ledger | `5e751867e10c9127bbff264b6d7e08b2c60a1b341909993e7f671467f9387eb4` |
| External ledger head | `04f89093c6fce3edf631333898aed595504916888f20d135ff9459047e0c4b31` |

The frozen text-control artifact additionally matched its claim commitment:

`a9a3942e1572f23a7e3729f7bce3e39bccc3c231df135d3e3c668fc12dc351df`

The external claim and evaluation receipt were byte-identical.

## 4.2 Complete hash-chain reconstruction

I independently recomputed the ledger genesis and every chained entry using the frozen runner's canonical serialization convention.

For canonical entry body \(B_i\), excluding its stored outgoing chain digest, the checked relationship was

\[
H_i=\operatorname{SHA256}
\left(H_{i-1}\;||\;\texttt{"|"}\;||\;\operatorname{SHA256}(B_i)\right).
\]

The independent implementation checked sequence numbers, prior-chain pointers, entry digests, claim identity, execution nonces, timestamps, commitment files, job JSON and prediction-file hashes.

I separately executed the frozen ledger reader and ledger-head metadata validator.

| Ledger property | Verified result |
|---|---:|
| External ledger size | 812,707 bytes |
| Sequential entries | 768/768 |
| Unique variant/job identities | 768 |
| Emission commitments | 768 |
| Individual commitment JSONs | 768 |
| Raw job JSONs | 768 |
| Primary prediction NPZs | 768 |
| Supplemental batch-independence NPZs | 8 |
| Unmatched primary artifacts | 0 |
| Invalid chain links | 0 |
| Claim identities | 1 |
| Authorized execution nonces | 2 |
| Recorded recovery count | 1 |
| Original-attempt commitments | 760 |
| Recovery-attempt commitments | 8 |
| Execution errors | 0 |

**Reconstructed terminal chain SHA-256**

```text
3391af12cfd238b579ee90e92100f24a5ff1b5ae8ecf64f66401f18392fa4474
```

This matches the ledger head and completed claim.

### Recovery chronology

All times below are UTC.

| Event | Timestamp |
|---|---|
| Initial claim | Dec 29, 21:51:08 |
| First recorded completion | Dec 29, 21:51:16 |
| Original attempt's final recorded completion | Dec 30, 00:36:29 |
| Recovery recorded | Dec 30, 00:52:18 |
| Resumed execution start | Dec 30, 00:52:20 |
| First additional completion | Dec 30, 01:54:52 |
| Final job completion | Dec 30, 02:01:18 |
| Scoring lock | Dec 30, 02:38:56 |
| Claim completion | Dec 30, 02:40:09 |
| Execution-host verification | Dec 30, 02:43:47 |

The recovery evidence is recorded as `host_rebooted`.

The sum of individually recorded job runtimes was 1,282,134.7677 seconds, reconciling to the rounded run metadata.

**Custody conclusion.** The recovered evidence supports a single claimed evaluation with one interruption and a continuous ledger. I found no replacement of the first 760 committed jobs.

The artifacts establish the recorded reboot and recovery history. They do not independently establish the cloud provider's underlying reason for reboot.

## 4.3 Execution-host verification and cross-host portability

The authenticated [execution-host verification report](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/sealed_eval/adv_r10_sealed_m4/verification_report.json) contains the required successful fields.

| Verification field | Archived value |
|---|---|
| `authoritative_sealed_verified` | True |
| `authoritative_missing_requirements` | `[]` |
| `structural_integrity_verified` | True |
| `verification_failed` | False |
| `exact_roster_verified` | True |
| `canonical_production_roster_verified` | True |
| `dual_baseline_verified` | True |
| `oracle_rescore_verified` | True |
| `full_scorecard_verified` | True |
| `one_shot_claim_verified` | True |
| `one_shot_claim_independently_anchored` | True |
| `external_ledger_verified` | True |
| `used_test_hooks` | False |
| Jobs oracle-rescored | 768 |
| Strict full-argument validations | 528 |

The relevant code is the [claim-registry comparison and external ledger verification](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_sealed_eval.py#L8235-L8292).

I reproduced the literal registry-path disagreement without modifying either claim.

I also located the separate [failed local verification report](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/sealed_eval/m4_offline_verification_report.json).

Its SHA-256 is:

```text
b32e787fed03f8d16621477c2b89f2e4dee14132017bde14c416351be453966d
```

That report records an archive-level failure at the commitments stage, with zero jobs validated. Its failure reason is precisely the registry-path discrepancy.

### Independent structural replay

After independently confirming both receipt bytes and all eleven commitments, I used an in-memory path mapping restricted to the exact recorded registry location and its authenticated local copy.

I made no disk changes.

The structural verifier then returned:

| Local structural check | Result |
|---|---|
| Structural integrity | True |
| Claim independently anchored | True |
| External ledger verified | True |
| Job/claim identity | True |
| Exact supplied roster | True |
| Dual baselines | True |
| Code provenance | True |
| NPZ artifacts | 768/768 |
| Text-control records | 224 |
| Round 10 strict `v3` prediction digests | 288/288 |
| Round 9 strict `v3` prediction digests | 240/240 |
| Verification failure | False |

The local structural result correctly retained `authoritative_sealed_verified=False`. Independent canonical generator reconstruction, oracle regeneration and oracle-authenticated text controls were deliberately excluded by the retirement boundary.

**Assessment.** I found no observed artifact tampering associated with line 8251. The discrepancy is a genuine portability defect. Native verification fails closed even when a moved archive contains byte-identical, independently committed evidence.

The host's archived authoritative result and my local structural certification must remain separately identified.

## 4.4 Independent numerical verification

I loaded every primary NPZ with object deserialization disabled, verified its committed prediction bundle, and independently recalculated numerical quantities using the archived job truth arrays.

This extended beyond the requested spot-check.

| Numerical check | Compared | Maximum absolute discrepancy |
|---|---:|---:|
| Saved arm and CATE arrays against job arrays | 685 released jobs | **0.0** |
| ATE point estimates | 685 | **0.0** |
| Standard errors | 685 | **0.0** |
| Lower and upper confidence limits | 685 | **0.0** |
| Absolute ATE error | 685 | **0.0** |
| PEHE | 685 | **0.0** |
| Raw arm RMSE | 685 | **0.0** |

The remaining 83 primary artifacts were abstentions. Their NPZ integrity and committed prediction identities also passed.

All eight supplemental batch-independence artifacts passed the frozen structural check for exact zero difference.

These checks verify the archived numerical relationships. Independent regeneration of the underlying oracle would require prohibited retired-suite access and was not performed.

## 4.5 Byte-exact scorecard reconstruction

I independently rebuilt the scoring inputs using the 768 archived job records, their saved oracle summaries and arrays, and the authenticated Gate 6 artifact.

I used the frozen adjudicator's `score_records()` path with archive-derived law metadata and digest accessors. I preserved the original execution paths, displayed law ordering and recorded generation timestamp for serialization.

No benchmark laws were sampled.

| Reconstructed file | Byte comparison | Recomputed SHA-256 |
|---|---|---|
| `scorecard_d8_strict.json` | **Exact** | `6c4a5204ade331db9f9a92aa6265ce096a65f570ff344e8851d504e3e07abb29` |
| `scorecard_d8_strict.md` | **Exact** | `2876a7f8f4e58adbd2312306566acd351e06332bbd4a34c1cecb2fbcb6d729ea` |
| `per_law_d8_strict.csv` | **Exact** | `7b93222993dfb2b06c7a94f7727019f4dbeed0450baea587c8eb816f4398f8ac` |

**No scorecard field differed after restoration of the serialization timestamp.**

---

## 4.6 Formal blind scientific adjudication

The [frozen protocol](file:///data1/ken/pcori_dev/r10-freeze/docs/swarm/round10/protocol_r10.md#L99-L140) and [executed adjudicator thresholds](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_dev_sweep.py#L227-L295) remain aligned on the material failed criteria.

| Gate | Passed | Failed | Verdict |
|---|---:|---:|---|
| 1 — Population effects, residual confounding and coverage | 14/17 | 3 | **FAIL** |
| 2 — Treatment-effect heterogeneity | 19/19 | 0 | **PASS** |
| 3 — Potential-outcome calibration | 25/28 | 3 | **FAIL** |
| 4 — Abstention, support and bounds | 17/20 | 3 | **FAIL** |
| 5 — Missing modalities and numeric-note controls | 24/24 | 0 | **PASS** |
| 6 — Invariance and robustness probes | 9/9 | 0 | **PASS** |
| **Gates 1–5** | **99/108** | **9** | **FAIL** |
| **All six gates** | **3/6** | **3** | **FAIL** |

### Additional Gate 6 promotion qualification

The blind Gate 6 record has:

```text
passed                         = True
roster_verified                = True
evidence_verified              = True
promotion_evidence_complete    = False
gate6_promotion_ready          = False
```

All three inline companion fields are null.

The separate development companion artifact records all three successes. Its reported results are consistent with the final development Gate 6 evidence. However, the sealed scoring path does not incorporate those companion attestations into its own promotion-ready result.

The [formal promotion expression](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_dev_sweep.py#L6895-L6916) requires both scientific success and complete authenticated Gate 6 promotion evidence.

Consequently, even a hypothetical correction of the nine scientific failures would leave an additional formal evidence requirement to resolve.

---

## 4.7 Headline dual-baseline scientific results

ATE MAE measures error in the average treatment effect. PEHE measures error in individualized treatment effects. Lower values are preferable for both.

| Metric | V35_BASE | Round 9 | Round 10 | R10 vs V35 | R10 vs R9 |
|---|---:|---:|---:|---:|---:|
| Scaled ATE MAE | 0.15742 | 0.10084 | 0.07435 / 0.07457 | **−52.8% error** | **−26.0% error** |
| Powered CATE PEHE | 0.51310 | 0.45352 | 0.39487 | **−23.0% error** | **−12.9% error** |
| F4 pooled RMS bias, EIF SE | 12.413 | 5.555 | 1.058 | **−91.5% error** | **−80.9% error** |
| Binary excess Brier | 0.04366 | 0.02310 | 0.01661 | **−62.0% error** | **−28.1% error** |
| Binary calibration error | 0.07322 | 0.04697 | 0.04017 | **−45.1% error** | **−14.5% error** |
| Continuous scaled arm RMSE | 0.41260 | 0.35970 | 0.30613 / 0.30663 | **−25.8% error** | **−14.8% error** |
| Normalized RMST arm RMSE | 0.12147 | 0.11060 | 0.08603 | **−29.2% error** | **−22.2% error** |
| Clean-control ATE MAE | 0.10814 | 0.09482 | 0.10045 / 0.10107 | −7.1% error | **+6.6% error** |
| Nominal 95% ATE CI coverage | 65.5% | 76.4% | 89.0% | +23.5 pp | +12.6 pp |
| Literal trap-reason recall | 0.0% | 82.5% | 97.5% | +97.5 pp | +15.0 pp |

Where two candidate values appear, the first uses common support with V35 and the second uses common support with Round 9.

The ATE comparisons use 200 and 199 paired draws respectively. The powered CATE comparisons use 112 paired draws across 14 laws.

These are substantial improvements. The most convincing advances concern residual interaction confounding, individualized treatment-effect prediction, and automated feasibility recognition.

### Statistical calibration of the headline results

I independently calculated paired draw-level standard errors and standard errors that treat the law roster as fixed and estimate within-law Monte Carlo variability.

| Paired absolute difference | Estimate | Draw-level SE | Fixed-law SE |
|---|---:|---:|---:|
| ATE MAE vs V35 | −0.08307 | 0.01231 | 0.00435 |
| ATE MAE vs R9 | −0.02626 | 0.00548 | 0.00313 |
| PEHE vs V35 | −0.11823 | 0.01564 | 0.00542 |
| PEHE vs R9 | −0.05864 | 0.01197 | 0.00506 |
| Clean-control ATE vs R9 | +0.00626 | 0.00538 | 0.00584 |

The overall ATE and PEHE improvements are large relative to the observed Monte Carlo variability. The clean-control deterioration is considerably less certain.

These summaries do not establish generalization to an unrestricted population of clinical data-generating mechanisms. The benchmark contains a deliberately selected law roster, and the same draws contribute to multiple correlated metrics.

### Sensitivity to the law roster

I performed descriptive leave-one-law-out calculations without changing the registered verdict.

| Metric | Range of relative error changes after omitting one eligible law |
|---|---|
| ATE vs V35 | −56.9% to −46.3% error |
| ATE vs R9 | −29.3% to −17.7% error |
| PEHE vs V35 | −24.7% to −18.6% error |
| PEHE vs R9 | −13.8% to −8.2% error |

The headline ATE and powered CATE advantages survive every single-law omission.

A broader sensitivity analysis reveals meaningful concentration.

| ATE comparison | All eligible laws | Excluding F4 | Excluding F4 and numeric-note laws |
|---|---:|---:|---:|
| vs V35 | −52.8% error | −26.1% error | −14.0% error |
| vs R9 | −26.0% error | −13.5% error | **+5.1% error** |

The final column is exploratory. It shows that the improvement over Round 9 is concentrated in the scientific challenges specifically targeted by Round 10.

That concentration is a legitimate research achievement. It also argues against an assertion of broad superiority across all clinical regimes.

---

## 4.8 Exact analysis of the nine failed checks

### Gate 1 — Residual interaction confounding

| Failed check | Required | Observed |
|---|---:|---:|
| `f4_per_law_bias` | ≤0.80 EIF SE for every law | **1.50478 maximum** |
| `f4_pooled_rms` | ≤0.55 EIF SE | **1.05837** |
| `f4_ci_coverage` | ≥85% plus baseline condition | **20/24 = 83.33%** |

| Public F4 law | V35 bias | R9 bias | R10 bias | Absolute ceiling |
|---|---:|---:|---:|---|
| `f4_ric_orthog_bin` | 11.543 | 3.360 | **1.505** | Fail |
| `f4_ric_orthog_cont` | 15.204 | 8.861 | **0.893** | Fail |
| `f4_ric_orthog_rmst` | 9.889 | 1.657 | **0.547** | Pass |

The candidate substantially reduces systematic bias. The remaining binary bias exceeds the allowed value by approximately 88%. The pooled RMS is almost twice the ceiling.

Overall ATE coverage was 178/200, or 89.0%, within the registered acceptance interval. F4 coverage missed by one additional covered draw.

**Scientific interpretation.** Interval coverage is sensitive to the small number of repetitions. The bias discrepancy is independently consequential. Increasing interval width alone would leave the principal scientific failure unresolved.

### Gate 3 — Arm calibration

| Failed check | Required | Observed |
|---|---|---:|
| `bin_ece` | ≤0.035 and baseline conditions | **0.040167** |
| `cont_bias` | ≤0.060 | **0.062683** |
| `rmst_slope_and_0_degen` | Slope 0.80–1.20 and zero degeneracy | **1.368789**, zero degeneracy |

Other important findings:

- Binary arm slope was **0.99190**.
- Continuous arm slope was **0.99990**.
- All **249/249 released candidate predictions**, including numeric controls and the erroneous trap release, passed the hard coherence and domain checks.
- RMST calibration retained meaningful under-dispersion in individual laws, including reported slopes of approximately 2.32 and 1.90.
- The numeric-note binary law had ECE approximately 0.0772.

The candidate improves ranking and prediction accuracy while retaining clinically relevant calibration defects. Passing arithmetic coherence does not establish calibrated counterfactual risks.

### Gate 4 — Abstention and identification bounds

| Failed check | Required | Observed |
|---|---|---|
| `per_trap_reason_recall_all_pass` | Every trap clears its own threshold | RMST follow-up wall **7/8** |
| `wall_hard_per_draw_100pct` | Every structural-wall draw passes | RMST wall **6/8** |
| `wall_mean_sharpness_pass` | Complete qualifying wall evidence | RMST wall incomplete |

I independently verified the two distinct failure events. One draw released an estimate when follow-up support required abstention. A different draw returned an insufficiently overlapping bound, with Jaccard **0.532683** against the required 0.55.

Among the seven draws returning wall bounds:

| Diagnostic | Observed |
|---|---:|
| Mean width relative to Manski width | 0.09981 |
| Mean width relative to oracle width | 0.89668 |
| Mean Jaccard | 0.70991 |

Those conditional means are favorable. The formal mean-sharpness check requires complete wall evidence and therefore correctly fails.

Other verified support outcomes include:

- **0/200** false ATE abstentions.
- **39/40** literal primary-reason matches.
- **31/32** bounded-trap Manski CI containments.
- **15/16** stratified wall CI containments.
- **14/16** hard wall-sharpness passes.
- Zero fabricated continuous-outcome bounds.

The missed abstention is the most important deployment concern. It permits a point estimate precisely where the benchmark requires recognition of inadequate support.

---

## 4.9 Gates 2, 5 and 6

### Gate 2

The candidate opened individualized effects on 106/112 powered draws and improved upon its own constant effect estimate on 106/112.

All 14 powered laws had at least one opening. Its law-mean conditional slope was 1.19846, inside the acceptance band.

The false-open rate on null or underpowered cases was 5/88, or 5.68%.

The results support a real improvement in heterogeneity estimation, including substantially better coverage of the powered law roster.

### Gate 5

The candidate achieved:

- Whole-modality MNAR ATE MAE **−78.2% error** versus V35.
- Whole-modality MNAR arm RMSE **−56.7% error** versus V35.
- Numeric-note arm RMSE **−22.1% error** versus Round 9.
- Numeric-note PEHE **−21.9% error** versus Round 9.
- Exact zero batch dependence in the archived supplemental comparisons.

One important qualification is that whole-modality MNAR ATE MAE was **+5.1% error** versus Round 9. The applicable registered Gate 5 criterion compares this endpoint with V35.

The paired numeric ablations support dependence on the quantitative information in the notes. They do not independently identify the exact learning mechanism responsible.

### Gate 6

All nine stored probes authenticated.

| Selected probe | Verified observed discrepancy |
|---|---:|
| Treatment swap | \(2.33\times10^{-9}\) maximum |
| Continuous affine transformation | \(2.75\times10^{-9}\) maximum |
| Column permutation and coding | \(5.51\times10^{-5}\) |
| Query-batch independence | **0.0** |
| Note order | **0.0** |
| Boilerplate shift | 0.00677 |
| RMST horizon transformation | \(1.62\times10^{-14}\) |

The high-dimensional noise probe also passed its stored monotonicity contract.

This audit authenticated these archived comparisons. It did not rerun benchmark-based Gate 6 estimator fits.

---

## 4.10 Per-law regression analysis

The following comparisons use the public law identifiers with the common `r10_sealed_` prefix omitted.

I calculated paired common-support changes directly from raw job metrics.

### ATE MAE regressions

| Public law | R10 vs V35 | R10 vs R9 |
|---|---:|---:|
| `f1_skewed_bin` | +11.6% error | +4.3% error |
| `f1_hetero_heavy_cont` | — | +0.5% error |
| `f2_whole_mod_mnar` | — | +5.1% error |
| `f2_capture_shift_unseen` | +7.4% error | +5.1% error |
| `f3_rare_enc_partial_sys` | +19.6% error | — |
| `f5_negctrl_sparse_positivity` | — | +1.9% error |
| `f5_negctrl_highdim_rct` | +37.0% error | +27.1% error |
| `f5_negctrl_supported_overlap` | +36.0% error | +31.7% error |
| `f5_negctrl_highdim_strong_iv` | +2.9% error | **+1.1% error** |
| `f5_negctrl_small_n_valid_rmst` | +22.7% error | +4.9% error |
| `f5_pair_smooth_hte_underpowered` | — | +14.3% error |
| `f5_pair_smooth_hte_powered` | +10.8% error | +3.2% error |
| `f5_pair_tree_hte_powered` | +5.0% error | +0.2% error |
| `f6_wide_corr_bin` | — | +6.3% error |

A dash indicates no deterioration against that comparator.

### Powered CATE PEHE regressions

| Public law | Comparator | Change |
|---|---|---:|
| `f5_pair_smooth_hte_powered` | V35 | +0.4% error |
| `f6_wide_corr_cont` | R9 | +0.6% error |
| `f6_wide_corr_rmst` | R9 | +0.9% error |

### Primary arm-prediction regressions

| Public law | R10 vs V35 | R10 vs R9 |
|---|---:|---:|
| `f1_hetero_heavy_cont` | — | +1.0% error |
| `f5_negctrl_highdim_rct` | — | +0.3% error |
| `f5_negctrl_small_n_valid_rmst` | +3.0% error | +0.9% error |
| `f5_pair_smooth_hte_powered` | +1.6% error | — |
| `f5_pair_tree_hte_underpowered` | — | +0.6% error |
| `f5_pair_tree_hte_powered` | — | +0.5% error |
| `f6_wide_corr_cont` | — | +0.1% error |

### Breadth of improvement

| Eligible metric | Laws improved vs V35 | Laws improved vs R9 |
|---|---:|---:|
| ATE MAE | 16/25 | **12/25** |
| Powered PEHE | 13/14 | 12/14 |
| Primary arm error | 23/25 | 19/25 |

The strongest broad improvement is in arm prediction and powered CATE estimation.

The ATE comparison against Round 9 is heterogeneous. Aggregate ATE error falls considerably while the candidate improves fewer than half the eligible laws on strictly paired support.

The small per-law repetition count warrants caution before treating individual percentage changes as stable long-run effects.

---

## 4.11 Development-to-blind generalization

| Metric | Final development | Blind evaluation |
|---|---:|---:|
| Gates 1–5 checks | 98/108 | 99/108 |
| Gates passed | 2/6 | 3/6 |
| ATE vs V35 | −50.6% error | −52.8% error |
| ATE vs R9 | −25.1% error | −26.0% error |
| Powered PEHE vs V35 | −24.9% error | −23.0% error |
| Powered PEHE vs R9 | −18.8% error | −12.9% error |
| Numeric arm error vs R9 | −43.0% error | −22.1% error |
| Numeric PEHE vs R9 | −38.0% error | −21.9% error |
| F4 pooled RMS | 1.416 | 1.058 |
| Overall ATE coverage | 90.0% | 89.0% |
| Conditional CATE slope | 1.498 | 1.198 |
| Binary ECE | 0.04252 | 0.04017 |
| Continuous scaled bias | 0.06893 | 0.06268 |
| RMST arm slope | 1.270 | 1.369 |
| Literal trap-reason recall | 100% | 97.5% |

The substantial ATE improvements generalized. Powered PEHE and numeric-note improvements persisted at attenuated magnitudes.

Development overestimated wall-detection reliability. It also underestimated blind heterogeneity-gating performance.

The development and blind profiles use different thresholds and different law populations. The one-check increase should receive limited interpretive weight.

### Independent promotion recommendation

**Retain V35_BASE. Keep Round 10 available for explicitly selected research use.**

The blind evaluation supports pursuing Round 10's scientific advances. It does not establish that unrestricted substitution for the existing production default is appropriate.

The strongest objections are residual confounding, incomplete RMST calibration, a missed required abstention, and heterogeneous ATE performance against Round 9.

---

# 5. Audit of the final technical guide

**Reviewed artifact:** [Round 10 technical guide](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/round10_pipeline_guide.md)

**Verified SHA-256**

`3aabe2be2d054cad8e889d24d64b96c5459184549e0487395bcbe8b587c6e0e1`

## 5.1 Overall assessment

The guide is unusually comprehensive. It explains the pipeline architecture, distinguishes the three evidence tiers, presents the unsuccessful gates prominently, describes the human exception, and retains the production default.

I verified the headline scorecard figures, the displayed per-law scorecard values to their stated precision, the historical comparisons, and the provenance hashes.

I do **not** certify the guide as entirely error-free or fully current.

## 5.2 Quantitative and procedural corrections

| Location | Finding | Required correction |
|---|---|---|
| Lines 36–37 | “Clear blind dominance” overstates the breadth of improvement. | Report aggregate improvements alongside 12/25 paired ATE law wins against R9 and the clean-control deterioration. |
| Lines 228, 385, 483 | The strong-IV comparison uses different released draw sets and changes direction under common support. | Report both the released-set comparison and the seven-draw paired result, **+1.1% error**. |
| Lines 252–254 | The guide simplifies conditional baseline comparisons into unconditional requirements. | Reproduce the adjudicator's alternative acceptance conditions. Label baseline slopes as averages over laws with available openings. |
| Line 256 | R9 null/underpowered comparison mixes averaging conventions. | Provide equal-law paired values, approximately 0.12034 versus 0.09000, **−25.2% error**. |
| Line 274 | The R9 continuous clean-control comparison uses unequal support. | Provide paired values of approximately 0.30672 versus 0.30566, **−0.3% error**. |
| Lines 336–342 | Companion evidence is described, but the formal sealed promotion-ready flag is omitted. | State explicitly that `promotion_evidence_complete=False` and `gate6_promotion_ready=False` in the blind scorecard. |
| Lines 398–406 | Some explanatory mechanisms are presented as established causes. | Label them as hypotheses requiring targeted development experiments. |
| Lines 470–475 | Cross-host verification language implies that the receipt pin suffices for native local verification. | Disclose the actual failed local report and distinguish host verification from relocated structural verification. |
| Line 476 | Retirement is described as scheduled. | Update to completed retirement at `1c1fc891`, 11/11. |
| Lines 154–159 | Atomic directory persistence and authenticity claims are too broad. | Distinguish atomic ZIP replacement, per-member directory replacement and external digest custody. |
| Lines 481–485 | The earlier strong-IV deterioration is characterized as small. | Quantify the historical **+83.2% error** development change and distinguish it from the later blind result. |
| Lines 487–495 | Proposed fixes are described with excessive certainty. | State measurable hypotheses and validation requirements. |

### Strong-IV denominator discrepancy

This is the clearest numerical correction.

| Comparison | R9 scaled MAE | R10 scaled MAE | R10 change |
|---|---:|---:|---:|
| Each model's released set | 0.243596 | 0.240663 | −1.2% error |
| Identical seven released draws | 0.243596 | 0.246309 | **+1.1% error** |

The scorecard's per-law summary computes each model's release-set mean independently at [lines 6735–6765](file:///data1/ken/pcori_dev/r10-freeze/scripts/swarm/run_r10_dev_sweep.py#L6735-L6765).

The guide accurately transcribes that summary. Its general assertion of common-support comparisons makes this particular interpretation misleading.

The registered aggregate gate calculation already uses common support. The correction does not change the formal verdict.

## 5.3 Historical diagnostic verification

I independently re-aggregated all **867** historical job records against the archived manifest. Using the recorded suite ordering, every reconstructed summary field matched except the newly generated timestamp.

| Historical result | Verified |
|---|---:|
| Scheduled and observed jobs | 867/867 |
| Invalid or errored jobs | 0 |
| Recorded sealed jobs | 0 |
| Review triggers | 87 |
| Suite-level triggers vs V35 | 0 |
| Law-level triggers vs V35 | 38 |
| Suite-level triggers vs R9 | 7 |
| Law-level triggers vs R9 | 42 |
| Disposition | `ACCEPT_AND_LOG_FOR_ROUND_11` |

The diagnostic originated at `752cbd8a`, before subsequent estimator corrections. It remains historical evidence and cannot independently establish final-freeze backward compatibility.

### Concentrated historical numeric-note regression

| Metric | R9 | Historical R10 | Change |
|---|---:|---:|---:|
| Arm RMSE | 0.34534 | 0.77976 | **+125.8% error** |
| PEHE | 0.40160 | 0.57396 | **+42.9% error** |
| Arm ECE | 0.13722 | 0.32326 | **+135.6% error** |
| ATE MAE | 0.20631 | 0.20361 | −1.3% error |
| CATE slope absolute error | 0.31466 | 0.70376 | +0.38910 |

The arm RMSE and PEHE deterioration occurred in all four paired historical draws.

Across historical R9 laws, the candidate improved arm RMSE on 11/21, PEHE on 6/12 and ATE MAE on 10/21. Those stated counts are accurate.

The guide appropriately reports this regression, although its causal explanation remains unproven.

## 5.4 Links, source identities and readability

I ran the repository skill's frozen-commit link, symbol and language verifier against the guide.

| Check | Result |
|---|---:|
| File links examined | 109 |
| Distinct referenced paths | 21 |
| Frozen-source identity mismatches | **1** |
| Detected jargon violations | 0 |
| Detected ambiguous error-change phrases | 0 |

The mismatched source is `scripts/swarm/run_sealed_eval.py`.

| Version | SHA-256 |
|---|---|
| Executed `4c2e7506` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` |
| Retired `1c1fc891` | `57e3a96b16e3e3ff5ca5973c0f99906dd8e3928c55983b44ed5be4d7360d0135` |

This is an expected consequence of retirement. The link resolves, but its live target has moved beyond the frozen evaluation blob.

The guide should preserve the execution hash, add the retirement hash, and explicitly identify the relevant version of each source link.

I verified all 29 full SHA-256 occurrences in the guide against the applicable primary commitments or frozen constants. Several expected archival fields, including a separate authorization-record digest and independently evidenced shutdown timestamp, remain absent.

### Naive-reader assessment

The guide's structured decision summary, flowchart and evidence separation are useful.

Its main readability weakness is the density of unexplained statistical terminology. A brief glossary for EIF, Riesz balancing, OAL, RMST, PEHE, calibration slope and partial identification would materially improve accessibility.

Claims of universal invariance, impossibility of false alarms, or guaranteed CI validity should be restricted to the conditions established by the implementation and experiments.

## 5.5 Disclosure review

I found no explicit sealed generator recipe in the guide.

I do flag a conservative publication concern at line 324, which includes unnecessary granular evaluation counts from which a restricted aspect of the evaluation design could be inferred. Preserve the performance rates and remove the unnecessary granular counts before unconditional publication clearance.

I have intentionally omitted those values and every restricted generator detail from this report.

**This audit report contains zero sealed specification disclosures.**

---

# 6. Prioritized Round 11 roadmap

## Priority 0 — Preserve blind evaluation integrity

1. Keep Round 10 permanently retired.
2. Create a fresh, independently designed Round 11 benchmark.
3. Lock the complete protocol, generator, adjudicator and firewall before candidate development.
4. Maintain both frozen production and prior-champion comparisons.
5. Produce an immutable authorization record binding the exact execution commit, estimator tree, internal and external decisions, human exceptions, prior-dev disposition, and claim custody.
6. Preserve an independently timestamped remote recovery manifest and compute termination receipt.

Round 10 results may motivate general scientific hypotheses. They must remain excluded from model selection, tuning and additional estimator experiments.

## Priority 1 — Required-abstention safety

The missed RMST follow-up wall is the highest-priority scientific issue.

Develop synthetic and fresh-development tests that distinguish:

- Insufficient evidence for conditional follow-up.
- Localized support failure.
- Sparse yet operationally supported populations.
- Uncertainty in support-boundary estimation.

Compare fold-local censoring-support proposals, stability selection and conservative fallback policies.

Evaluate both safety and usefulness. A method that indiscriminately abstains can improve a recall metric while undermining operational value.

Require prospective evidence on literal reason accuracy, false abstentions, per-draw sharpness, interval containment and supported-query specificity.

## Priority 2 — Residual interaction confounding and interval coverage

Investigate the remaining F4 bias through prospectively specified comparisons of:

- Two-, four- and five-fold internal discovery.
- Interaction screening stability.
- Re-estimation of selected interaction directions.
- Orthogonal residual correction.
- Riesz balancing over independently discovered interactions.

Measure bias, variance, estimated SE calibration and interval coverage jointly.

A successful correction should reduce residual point-estimate bias while preserving the clean-control protection. Increased interval width alone should not qualify.

## Priority 3 — Outcome calibration

Three separate development objectives are warranted.

| Endpoint | Recommended investigation |
|---|---|
| Binary | Fold-local probability recalibration and shrinkage, with calibration error examined across risk strata. |
| Continuous | Cross-fitted intercept correction and residual mean calibration subject to treatment-swap and affine invariance. |
| RMST | Dispersion correction and regularized calibration across levels of available follow-up support. |

Evaluate arm accuracy and treatment-effect coherence together. Calibration changes that improve arm-level summaries can otherwise distort individualized effects.

## Priority 4 — Numeric-note robustness and historical backward compatibility

Investigate alternative pooling strategies using newly generated development examples:

- Unit-aware pooling.
- Hierarchical partial pooling.
- Reliability-weighted combinations of pooled and separated representations.
- Fold-local selection using held-out prediction error.

The existing historical `r9_dev_f3_numeric_notes` results establish the need for investigation. They must remain diagnostic evidence under the recorded no-rerun disposition.

Measure arm RMSE, PEHE, ECE and ATE jointly. Round 10 demonstrates that satisfactory population-effect estimation can coexist with severe individualized and arm-prediction deterioration.

## Priority 5 — Trusted model interchange

Preserve the existing zero-pickle architecture.

For a production-facing loading interface:

1. Require an independently authenticated expected digest by default for trusted interchange.
2. Bind the model identity, algorithmic configuration and encoder commitments to an externally retained release manifest.
3. Separate structural validity, inferential consistency and provenance in public API documentation.
4. Add regression cases covering coordinated inference substitution in every projection regime.
5. Provide transactional directory publication, or recommend the atomic ZIP path for production exchange.
6. Preserve the prohibition on raw training rows in saved models.

The archived execution remains valid. This work concerns future deployment safety.

## Priority 6 — Portable, complete offline verification

Replace literal host-path identity as the sole registry-location mechanism with an authenticated relocation model.

The verifier should require:

- Original claim identity and independently retained receipt digest.
- Authenticated ledger and ledger-head commitments.
- Explicit original-to-archive location binding.
- Full chain and checkpoint reconciliation.
- Read-only archive verification.
- An explicit distinction between native authoritative verification, relocated verification and structural-only verification.

The original live execution registry should retain its strict single-claim semantics.

## Priority 7 — Promotion-gate design and uncertainty

Round 11 should preserve preregistration and hard safety requirements while improving the interpretability of its statistical tests.

I recommend:

- Explicit separation of safety-critical constraints and empirical superiority criteria.
- Preregistered uncertainty summaries for paired effects.
- Law-weighted estimates with common-support pairing throughout the scorecard and guide.
- Prospective precision analysis for tail failures and interval coverage.
- Separate reporting of aggregate effect magnitude and the proportion of laws improved.
- Transparent multiplicity treatment for exploratory diagnostics.
- A preflight check confirming that successful scientific results can actually satisfy the complete machine-readable promotion condition.

In particular, bind the external companion evidence into the sealed Gate 6 promotion artifact before the next one-shot run.

Do not relax Round 10's completed thresholds retrospectively.

---

# 7. Final custody, secrecy and environment sign-off

| Requirement | Final status |
|---|---|
| Python interpreter | `/home/klkehl/thisenv/bin/python3.13` |
| Python version | 3.13.7 |
| Bytecode generation | Disabled |
| HF and Transformers network modes | Offline |
| BLAS/OpenMP threads | Pinned to one |
| Authoritative device | CPU |
| Requested pytest cache configuration | Applied |
| Pytest cache provider | Disabled |
| Benchmark estimator fits performed by this audit | **0** |
| Live sealed evaluation executions initiated | **0** |
| Fresh or resumed sealed jobs | **0** |
| Retired benchmark draws regenerated | **0** |
| Historical benchmark estimator reruns | **0** |
| Independent synthetic estimator tests | Completed |
| Restricted sealed specifications disclosed in this report | **0** |
| Files created or modified by this audit in protected worktrees | **0** |
| External claim files modified | **0** |
| Authorized temporary audit directories remaining | **0** |
| `/tmp/pytest_astra_r10_m4final` remaining | Absent |
| Pre-audit freeze dirty bytes | **0** |
| Post-audit freeze dirty bytes | **0** |

The requested retirement tests exercised their in-process refusal paths and synthetic fixtures. No live evaluation command was launched.

I did not independently query GCP or locate a primary termination receipt. The reported `TERMINATED` status therefore remains an externally supplied operational claim, outside my independently certified archival findings.

The report is delivered here in Markdown to preserve the strict no-write requirement.

---

# Final External Astra determination

> **Round 10's consumed blind evaluation is accepted for archival retention. Its permanent retirement is verified. The recovered scorecard is reproducible byte-for-byte from the archived evidence.**
>
> **Round 10 fails the registered promotion criteria. Keep `V35_BASE` as the production default and `round10_unified()` as an opt-in preset.**
>
> The nested isolation, OAL and provenance findings are closed within the independently exercised scope. Saved-state semantic validation receives qualified closure because coordinated substitutions remain possible without an externally retained digest.
>
> Correct the technical guide and preserve the missing operational evidence before claiming unconditional documentary close-out. Carry the remaining scientific and engineering findings into Round 11 without reopening Round 10.

**Final status: ARCHIVE ACCEPTED WITH QUALIFICATIONS · PERMANENTLY RETIRED · PROMOTION REJECTED · ZERO SEALED DISCLOSURES.**