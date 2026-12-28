# Astra — Round 10 Audit #1h: Milestone 1h Final Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026 · Audited HEAD `72543cea8726ac92aa4be7fb0bd68b53b2a65761`**

## Executive Gate 1h Verdict

# **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**`[R10_M1_LOCK]` withheld. `[VETO/HOLD: R10_SEALED_UNSEAL]` remains strictly active through M2 and M3 Pre-Freeze Audit #3.**

Milestone 1h successfully corrects the original two-worker scheduling failure and all eight contradictory-remnant constructions demonstrated in Audit #1g. The operational-diagnostic persistence correction also satisfies its acceptance criteria.

The independent re-audit nevertheless established two remaining P1 custody defects.

1. **AUD10-M1G-P1-01 remains PARTIAL.** An abruptly terminated parent can leave a spawned publisher alive. Recovery can acquire the claim and retire the shared staging root while that publisher still needs it. Both ordinary and prefix experiments produced permanent pre-publication error records. Four subsequent recovery attempts failed.
2. **AUD10-M1E-P1-01 remains PARTIAL.** The unledgered surviving-marker recovery branch still accepts and deletes contradictory publication metadata. Sixteen independently constructed negative archives subsequently passed both verification modes. Four additional genuine interrupted-publication constructions reproduced the manifest contradiction. All four remaining recursive deletion sites also discarded foreign staging evidence under independently exercised conditions.

The completed-archive cleanliness correction is **PARTIAL**. The diagnostic persistence correction is **CLOSED**.

### Independent verification summary

| Acceptance evidence | Result |
|---|---:|
| Submitted file SHA-256 commitments | **13/13 MATCH** |
| Live scientific manifests | **2/2 MATCH** |
| Normalized executable generator AST | **MATCH** |
| Combined adjudicator and sealed-runner pytest | **88/88 PASS** |
| Isolated `-k astra_m1h` | **1/1 PASS** |
| Original two-worker scheduling controls | **4/4 PASS** |
| Original contradictory-remnant constructions | **8/8 rejected and preserved** |
| Individual cleanup interruptions | **13/13 PASS** |
| Post-commit exception recovery | **16/16 PASS** |
| Pre-publication exception controls | **4/4 PASS** |
| Adjacent publication boundaries | **22/22 PASS** |
| Durable-write interruptions | **48/48 PASS** |
| Progress and nonce-turnover recovery | **52/52 PASS** |
| Negative ledger custody | **18/18 rejected** |
| Population registered pairwise comparisons | **378/378 PASS** |
| Finite-draw registered pairwise comparisons | **4,536/4,536 PASS** |
| Genuine development missing-EIF scoring mutations | **48/48 rejected** |
| Genuine development fresh missing-EIF comparisons | **24/24 rejected** |
| Retired suite locks | **10/10 PASS** |
| Frozen v2 goldens | **4/4 bit-exact** |
| AST firewall | **117/117 protected, 0 violations across 31 files** |
| Estimator fits | **0** |
| Production sealed claims | **0** |

### Consolidated severity

| Scope | P0 | P1 | P2 |
|---|---:|---:|---:|
| M1 development-unlock blockers | **0** | **2** | 0 |
| Secondary pre-M3 hardening | 0 | 0 | **1** |
| **Total distinct open findings** | **0** | **2** | **1** |

No new scientific, statistical, DGP, protocol, manifest, adjudicator or production-estimator defect was established.

---

## 1. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `72543cea8726ac92aa4be7fb0bd68b53b2a65761` |
| Audit #1g ancestor | `414c2ad0b0b8e86dbf5db142445e7a4fccafecef` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival-to-M1h `oci/` diff | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| M1g-to-M1h requested immutable path diff | **0 bytes** |
| D / A / P / M / L / R / T / J individual content changes | **None** |
| M1g-to-M1h changed files | 6 |
| Remediation delta | 3,093 insertions, 112 deletions |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted | **0 / 0 / 0** |
| Other audit-created files under `/data1/ken/pcori_dev/` | **0** |
| Interpreter | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Required environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits | **0** |
| Production sealed execution / claim acquisition | **0 / 0** |
| Production sealed claim registry | Absent before and after |
| Prohibited prose-suite access | **0** |
| Protected sealed disclosures in this report | **0** |
| Pytest cache | Removed, absence verified |
| Independent temporary test directories | Removed, absence verified |

The independently recomputed working-tree provenance commitment is:

`b437176d4e8a5e5e5cc62346e033813a4fb78aec87ea8e070d350d1eaa04a40b`

The Audit #1g report independently reproduced SHA-256:

`8afafc2c85d8cf56519271b00a486b525c90b9e6afca5e121f65dffbd6136b29`

### 1.1 Execution methodology

I reviewed Audit #1g, the six-file remediation delta, the current publication and recovery implementation, the relevant governance records and the registered regression tests.

The independent custody experiments exercised the production publication, claim, ledger, recovery, worker and verification functions using synthetic studies and supplied predictions.

The worker's estimator factory was replaced with a prediction provider returning preconstructed objects. No causal estimator learned parameters or executed a fit.

The independent concurrency experiments included genuine operating-system processes and a separate reproduction using the runner's `spawn` multiprocessing model with a real `ProcessPoolExecutor`.

The synthetic three-variant archives used the repository's mock oracle, evaluator and scorer hooks. Both production verifier modes were executed against those archives.

The scientific numerical battery was executed through its non-fitting portion at T:1798. Execution excluded the fitted model battery beginning at T:1809.

Two harness setup errors were corrected during construction of the independent concurrency controls. The affected experiments were rerun successfully with corrected synthetic baseline configuration and fixture initialization. Only completed, validated experiments contribute to the reported results.

All temporary filesystem access was confined to disposable audit locations under `/tmp`.

### 1.2 Registered test execution

| Execution | Result | Elapsed |
|---|---:|---:|
| Combined adjudicator and sealed-runner pytest | **88 passed** | 349.42 s |
| Isolated `-k astra_m1h` | **1 passed, 87 deselected** | 18.67 s |
| Sealed dry-run plan | **PASS** | — |

Every pytest invocation used `-o cache_dir=/tmp/pytest_astra_r10_m1h`.

The combined suite and isolated selection are fully green.

---

## 2. Artifact and manifest commitments

### 2.1 SHA-256 registry and citation key

I independently hashed the working-tree files and checked their equality with the corresponding pinned Git blobs. For the eight immutable files, I additionally checked direct equality with their M1g blobs.

The reference letters below identify repository-relative files throughout this report.

| Ref | Artifact | Recomputed SHA-256 | Result |
|---|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | MATCH |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | MATCH |
| P | `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | MATCH |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | MATCH |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | MATCH |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | MATCH |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | MATCH |
| J | `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | MATCH |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `a3d9f7afc0b22030d7cef78529ac39ff1c8849bffd8e897f77667d3644bc647c` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `f6e80256aabc6488907dd6914a212125b1255570b78fa890171c3a985641188c` | MATCH |
| H | `docs/swarm/round10/honesty_r10.md` | `10ec797c64ea0d9d15b92dc2ec2b0760426340134f3c255868f784de17006d85` | MATCH |
| G | `docs/swarm/honesty_guard_log.md` | `c91a73abd761618ab070f3052fbffaacb52659a6daa8839b4bb68dca291979b0` | MATCH |
| E | `docs/swarm/round10/astra_audit_01g_m1.md` | `8afafc2c85d8cf56519271b00a486b525c90b9e6afca5e121f65dffbd6136b29` | MATCH |

**13/13 submitted file commitments match.**

The sixth changed file, `docs/swarm/round10/internal_audit_01_m1.md`, independently reproduced SHA-256:

`956e462e705ab6dc8c8419933b3ce477f7ea23a214af5da026ba4f55ebf3a765`

The M1h delta is confined to S, K and four governance or audit documents.

### 2.2 Live scientific manifests

I independently serialized each returned manifest after removing its self-reported digest, using sorted canonical JSON, compact separators and prohibited nonfinite JSON numbers.

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Both independent results equal their returned manifest commitments.

D:4266–4316.

### 2.3 Normalized executable generator AST

I independently parsed the M1g and M1h generator Git blobs under Python 3.13.7, removed only the `_eval_numeric_law` documentation-string node and computed SHA-256 over the resulting AST dumps.

| Check | Result |
|---|---|
| M1g normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| M1h normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| Normalized executable AST equality | **Exact** |
| Generator source delta | **0 bytes** |
| Scientific manifest drift | **None** |

**Artifact and manifest commitment verdict — 15/15 PASS, with exact normalized executable AST preservation.**

---

## 3. Complete four-item Audit #1g remediation disposition matrix

| Finding | Severity | Disposition | Independent evidence |
|---|---|---|---|
| **AUD10-M1G-P1-01** | P1 | **PARTIAL** | Original two-worker schedule passes 4/4, including pre-created and worker-created shared roots. Standalone and interrupted-worker controls pass. Abrupt parent exit leaves spawned publishers alive. Both ordinary and prefix recovery schedules removed an active publisher's shared root, producing 2/2 permanent pre-publication errors and 4/4 subsequent recovery refusals. Separate active-temp experiments produced 2/2 premature deletions. S:1427–1428,1731–1734,4113–4115,4280–4288,4508–4517,4683,6909,6933–6960,7000–7006. K:4763–4868. |
| **AUD10-M1E-P1-01** | P1 | **PARTIAL** | Original 8/8 negative constructions rejected with evidence preserved on repeat recovery. Expanded reconstruction and ledgered-job matrices reject 72/72. The unledgered surviving-marker paths accept and delete 16/54 negative constructions. Four genuine interrupted marker contradictions and four post-install staging mutations also pass completion and both verifier modes. Four remaining recursive deletion sites discard foreign evidence in 8/8 constructions. S:1395–1428,1488–1582,1639–1646,1732–1733,1915–2073,2300–2311,2768–2786,2878–2880,3126–3127,3828–3961,3985–4009,4107–4110. |
| **AUD10-M1G-P2-01** | P2 | **PARTIAL** | Empty staging roots rejected 4/4. Hidden temp constructions rejected 56/56. All 48 durable-write interruptions recover cleanly. Visible root temp files were accepted 4/4. Missing individual commitments were accepted 4/4 under pinned offline verification without the registry. Pre-scoring finalization refuses residual temps without removing them. Recovery can delete active installation temps after parent death. S:448–487,490–627,4130,4683,4745,4802,5351,5689–5720,5804–5819,6041–6049. |
| **AUD10-M1G-P2-02** | P2 | **CLOSED** | Both secondary diagnostic-storage failures preserve committed publication, accurately report persistence failure, retain the original error and recover through both verifier modes. All 16 writable post-commit exception controls return existing diagnostic paths and successful persistence status. S:3093–3125. K:5198–5331. |

**Disposition summary — one CLOSED, three PARTIAL, zero unchanged OPEN among the four submitted findings.**

### 3.1 Governance reconciliation

**PASS.**

H:227 now explicitly describes payload-first, marker-last cleanup and per-job directory retirement.

The statement agrees with G:1715 and the executable ordering at S:1418–1428.

The historical documentation inconsistency identified in Audit #1g is resolved.

---

## 4. AUD10-M1G-P1-01 — Shared staging-root lifecycle

**Disposition — PARTIAL, M1 BLOCKER**

### 4.1 Corrected same-attempt ownership

The M1h worker cleanup now removes only its per-job staging directory.

S:1395–1428.

The publication helper ensures that the shared root exists and creates the job directory without recursive parent creation.

S:1731–1734.

The production parent explicitly creates the shared root before starting its process pool.

S:6953–6960.

Normal finalization occurs after the process-pool context exits.

S:7000–7006.

The recovery parent also retires an empty shared staging root after enumerating the scheduled jobs.

S:4107–4115.

These changes remove the specific worker-versus-worker shared-root deletion mechanism demonstrated in Audit #1g.

### 4.2 Original deterministic concurrent scheduling experiment

I independently executed two operating-system processes sharing one synthetic run and claim.

Worker 1 paused immediately after the shared staging root check or creation. Worker 2 completed publication and cleanup before Worker 1 continued. The parent authenticated and recorded the sibling publication.

Both worker executions used the production worker function with supplied predictions.

| Schedule | Ordinary | Prefix |
|---|---|---|
| Shared root initially absent | PASS | PASS |
| Shared root pre-created by parent | PASS | PASS |
| Sibling publication preserved | PASS | PASS |
| Shared root retained during scheduling pause | PASS | PASS |
| Worker 1 resumed without filesystem error | PASS | PASS |
| Three-variant archive completion | PASS | PASS |
| Structural verification | PASS | PASS |
| Full oracle verification | PASS | PASS |

| Independent acceptance criterion | Result |
|---|---:|
| Scheduled concurrent executions | **4/4 PASS** |
| Successful worker publications | **8/8** |
| Pre-publication error records | **0** |
| Sibling artifacts preserved | **12/12** |
| Three-variant completed archives | **4/4** |
| Required verifier calls | **8/8 PASS** |

The original Audit #1g §5.2 same-attempt scheduling failure no longer reproduces.

### 4.3 Standalone and interrupted-worker controls

I independently exercised shared-root creation and recovery under additional filesystem states.

| Construction | Ordinary | Prefix |
|---|---|---|
| Standalone resumed worker, absent root | PASS | PASS |
| Standalone resumed worker, pre-created root | PASS | PASS |
| Worker termination after root check, no completed sibling | PASS | PASS |
| Worker termination after root check, completed sibling present | PASS | PASS |
| Worker termination after job-directory creation, empty root otherwise | PASS | PASS |
| Worker termination after job-directory creation, committed staged sibling present | PASS | PASS |

All 12 controls completed three-variant archives and passed both verifier modes.

The staged-sibling experiments preserved the committed sibling evidence through authenticated adoption. The interrupted uncommitted job was independently retried with supplied predictions.

### 4.4 Remaining defect — Recovery can begin before publisher quiescence

The production claim owner holds an exclusive file lock.

S:4280–4288.

Recovery recognizes the death of the prior owner PID as evidence of interruption.

S:4482–4517.

The production pool uses the `spawn` multiprocessing context.

S:6909,6958.

An abruptly terminated parent releases its own claim lock. A spawned publisher that is already executing can remain alive after that event.

The recovery implementation does not establish that those publishers have stopped before:

- Cleaning installation temporary files at S:4683.
- Reconciling and deleting uncommitted job directories at S:4107–4110.
- Removing the shared staging root at S:4113–4115.

The cleanup helper explicitly documents a zero-live-worker precondition at S:448–453. The recovery path does not establish that precondition across abrupt parent death.

### 4.5 Independent real-spawn parent-death experiment

I reproduced the issue with an actual `ProcessPoolExecutor` configured with `mp.get_context("spawn")`.

The synthetic claim owner acquired the exclusive claim, created the staging root and launched the production worker with supplied predictions.

The publisher paused immediately after its shared-root check.

The claim owner then terminated using `os._exit(137)`.

The independent recovery process confirmed that the owner had exited and that the publisher remained alive. It acquired the existing claim and executed the production recovery reconciliation.

Recovery found no committed evidence for the paused job, classified it as fresh work and removed the empty shared root.

The original publisher was then permitted to continue.

No filesystem exception was injected into the worker. The resulting `FileNotFoundError` arose from its actual directory-creation operation.

| Observation | Ordinary | Prefix |
|---|---|---|
| Original owner terminated with status 137 | YES | YES |
| Spawned publisher still alive at recovery | YES | YES |
| New recovery claim acquired | YES | YES |
| Job classified as remaining fresh work | YES | YES |
| Shared root removed while original publisher alive | YES | YES |
| Actual `FileNotFoundError` | **YES** | **YES** |
| Structured pre-publication error persisted | **YES** | **YES** |
| First subsequent recovery | **REFUSED** | **REFUSED** |
| Second subsequent recovery | **REFUSED** | **REFUSED** |

**2/2 genuine spawned-worker schedules failed. All 4/4 subsequent recovery attempts refused.**

A separate process-based implementation of the same owner-death schedule independently reproduced the failure for both job types.

### 4.6 Why the error persists

The stranded worker returns through the pre-publication error handler at S:3126–3143.

The resulting live job JSON has an error status without a successful commitment.

During the next recovery, `_reconstruct_commitment_from_unrecorded_job` requires a valid successful job record.

S:2095–2126,4078–4098.

That requirement correctly rejects the error record. The production run remains unable to complete through its normal recovery path.

The defect is the overlapping publisher lifecycle that creates this state.

### 4.7 Active installation temporary files

I additionally paused a spawned worker after synchronization of its first live installation temporary file and before replacement.

The parent terminated abruptly while the worker remained alive.

The recovery parent acquired the claim and removed the worker's still-active temporary file. It then completed the committed bundle through authenticated adoption.

| Observation | Ordinary | Prefix |
|---|---|---|
| Active installation temporary file existed | YES | YES |
| Recovery removed it while publisher remained alive | **YES** | **YES** |
| Original publisher received actual `FileNotFoundError` | YES | YES |
| Worker classified failure as post-commit | PASS | PASS |
| Recovery adopted original publication | PASS | PASS |
| Three-variant completion | PASS | PASS |
| Both verifier modes | PASS | PASS |

The post-commit preservation mechanism prevents loss of the committed publication in these two constructions.

The premature deletion nevertheless independently demonstrates that exclusive parent claim ownership does not establish publisher quiescence.

### 4.8 Required correction

Establish publisher quiescence across execution attempts before recovery may modify staging or installation temporaries.

The correction should ensure:

- A surviving publisher cannot continue modifying an archive after a recovery owner begins reconciliation.
- Recovery cannot remove staging directories or temporary files still owned by a live publisher.
- Abrupt parent death is explicitly covered.
- Synchronous reconciliation remains complete before fresh work begins.
- Genuine computation failures retain structured error accounting.
- Previously committed work remains protected against unauthorized re-execution.

The real-spawn owner-death schedules should become mandatory regression tests.

A normal `with ProcessPoolExecutor(...)` exit is sufficient for the ordinary completion path. The remaining defect concerns abnormal termination of the process responsible for that normal shutdown.

**AUD10-M1G-P1-01 PARTIAL.**

---

## 5. AUD10-M1E-P1-01 — Complete remnant authentication

**Disposition — PARTIAL, M1 BLOCKER**

### 5.1 Corrected missing-commitment reconstruction

M1h constructs expected staged hashes from the authenticated live job and prediction evidence.

The new code independently validates surviving staged commitment JSON, checks its schema and applicable fields, verifies canonical serialization and preserves the applicable original emission information.

S:2205–2297.

The remnant validator is invoked before installing the reconstructed commitment.

S:2298–2305.

Verified cleanup follows installation.

S:2306–2311.

This ordering corrects the missing-commitment reconstruction defect demonstrated in Audit #1g.

### 5.2 Corrected previously ledgered recovery

The parent now authenticates existing live job, commitment and prediction artifacts against the reloaded external ledger before processing staging remnants.

S:3828–3959.

The ledgered worker path also constructs the expected marker fields and authenticates the remnant before cleanup.

S:2651–2745.

The shared validator checks the permitted entry set, file type, expected hashes, exact publication-marker key set, canonical timestamp and expected marker values.

S:1488–1582.

### 5.3 All eight original Audit #1g negative constructions

Each construction used an isolated custody registry and authenticated synthetic publication.

For ledgered jobs, I released the original claim, acquired a recovery claim and reloaded the actual external ledger through `_load_completed_jobs_ledger`.

After the first refusal, I repeated claim interruption, reacquisition, ledger reload and recovery against the retained evidence.

The evidence snapshots tracked file contents, inode and modification time.

| Invalid remnant | Ordinary | Prefix |
|---|---|---|
| Foreign file during missing-commitment reconstruction | REJECT, preserved | REJECT, preserved |
| Differing staged job during missing-commitment reconstruction | REJECT, preserved | REJECT, preserved |
| Foreign file for previously ledgered job | REJECT, preserved | REJECT, preserved |
| Previously ledgered marker contradicting prediction SHA-256 | REJECT, preserved | REJECT, preserved |

| Acceptance criterion | Result |
|---|---:|
| Original negative constructions | **8/8 rejected** |
| Repeat recovery refusals | **8/8** |
| Total refusal observations | **16/16** |
| Conflicting evidence preserved | **8/8** |
| Unwanted commitment reconstruction after refusal | **0** |
| Unexpected live-artifact changes | **0** |

**The exact eight negative constructions from Audit #1g §4.8 are corrected.**

### 5.4 Expanded recovery and worker remnant matrix

I independently extended the construction set to cover differing staged predictions, differing staged prefix predictions, conflicting staged commitments, marker identity and provenance discrepancies, and worker-side recovery.

Each refused construction was retried against the preserved evidence with another recovery claim.

| Recovery branch | Negative constructions | Rejected twice and preserved | Accepted, deleted and verified |
|---|---:|---:|---:|
| Parent missing-commitment reconstruction | 9 | **9** | 0 |
| Worker missing-commitment reconstruction | 9 | **9** | 0 |
| Parent previously ledgered job | 27 | **27** | 0 |
| Worker previously ledgered job | 27 | **27** | 0 |
| Parent complete live job, unledgered | 27 | 19 | **8** |
| Worker complete live job, unledgered | 27 | 19 | **8** |
| **Total** | **126** | **110** | **16** |

The first four rows establish **72/72** successful negative constructions covering the two specifically remediated recovery states.

The final two rows establish that complete remnant authentication remains incomplete.

### 5.5 Clean positive controls

| Control | Parent recovery | Worker recovery |
|---|---:|---:|
| Missing commitment, no remnant | 2/2 | 2/2 |
| Missing commitment, matching staged copies | 2/2 | 2/2 |
| Ledgered job, matching marker and copies | 2/2 | 2/2 |
| Complete unledgered job, matching marker and copies | 2/2 | 2/2 |
| **Total** | **8/8** | **8/8** |

All 16 controls completed three-variant archives and passed both verification modes.

### 5.6 Remaining defect — Surviving unledgered markers receive weaker authentication

The parent dispatches a surviving unledgered publication marker to `_authenticate_and_complete_staged_bundle`.

S:3981–4009.

The worker uses the same helper.

S:2759–2786.

That helper authenticates numerous identity fields, claim information, selected provenance commitments, staged and live payload hashes, prediction commitments and study input evidence.

S:1913–2064.

However, it does not enforce the complete marker field comparison used by `_validate_remnant_stage_dir`.

In particular, the independently demonstrated surviving-marker discrepancies were accepted for the following fields.

| Marker discrepancy | Parent ordinary | Parent prefix | Worker ordinary | Worker prefix |
|---|---|---|---|---|
| Contradictory `manifest_sha256` | ACCEPT | ACCEPT | ACCEPT | ACCEPT |
| Contradictory `study_id` | ACCEPT | ACCEPT | ACCEPT | ACCEPT |
| Contradictory `runtime_sec` | ACCEPT | ACCEPT | ACCEPT | ACCEPT |
| Unknown additional marker field | ACCEPT | ACCEPT | ACCEPT | ACCEPT |

**16/16 constructions accepted and deleted the contradictory marker.**

All 16 subsequently completed three-variant archives.

| Verification | Result |
|---|---:|
| Structural verification | **16/16 PASS** |
| Full oracle verification | **16/16 PASS** |
| Contradictory markers remaining for inspection | **0/16** |

The marker's manifest commitment is explicitly written during publication at S:1811–1813. The expected-field builder also explicitly includes the manifest commitment at S:1470–1472.

The missing validation in the surviving-marker path is therefore material to the declared provenance contract.

### 5.7 Genuine interrupted-publication confirmation

I separately tested the manifest discrepancy without starting from a previously completed live checkpoint.

A child process terminated immediately after the committed marker's synchronization and before installation of any live artifact.

The parent independently confirmed that the staged bundle was committed and that the live installation inventory was empty.

Only the marker's manifest commitment was changed.

| Recovery route | Ordinary | Prefix |
|---|---|---|
| Parent synchronous adoption | ACCEPT | ACCEPT |
| Worker recovery | ACCEPT | ACCEPT |

**4/4 genuine interrupted publications accepted the contradictory manifest, removed the marker and subsequently passed both verification modes.**

This establishes that the remaining defect applies directly to an ordinary crash-recovery state.

### 5.8 Existing payload-conflict protections

The underlying staged and live payload hash checks remain effective across the independently repeated Audit #1g payload matrix.

| Construction | Ordinary | Prefix |
|---|---:|---:|
| Live copy differs from surviving marker | 3/3 rejected | 4/4 rejected |
| Staged copy differs alongside correct live copy | 3/3 rejected | 4/4 rejected |
| Both staged and live copies absent | 3/3 rejected | 4/4 rejected |
| Live mismatch after staged payloads removed | 3/3 rejected | 4/4 rejected |
| Live absence after staged payloads removed | 3/3 rejected | 4/4 rejected |
| **Total** | **15/15** | **20/20** |

All **35/35** constructions refused again on repeat recovery and preserved the remaining evidence.

The scientific prediction digest and installed payload protections remain effective in these experiments.

### 5.9 Post-install staging mutation

The installation helper verifies the live destinations at S:1639–1644 and then calls the ordered cleanup function at S:1646.

The ordered cleanup function checks the entry names before unlinking staged files.

S:1412–1427.

I introduced a separate staged-marker or staged-job discrepancy immediately after the final individual commitment installation, before cleanup.

| Injected staging discrepancy | Ordinary | Prefix |
|---|---|---|
| Marker manifest differs | ACCEPT | ACCEPT |
| Staged job bytes differ | ACCEPT | ACCEPT |

In all four constructions:

- The worker returned successful publication.
- The altered staging evidence was removed.
- The installed live evidence remained valid.
- Three-variant completion succeeded.
- Both verifier modes passed.

This is an injected concurrent-mutation experiment. It establishes a remaining validation gap between installation and staging retirement. It does not demonstrate spontaneous corruption under normal storage operation.

### 5.10 Complete destructive-call inventory

I inspected every `shutil.rmtree`, `os.rmdir` and `os.unlink` call in S.

| Location | Operation | Audit assessment |
|---|---|---|
| S:335 | Unlink failed durable JSON temporary | Local exception cleanup |
| S:385 | Unlink failed installation temporary | Local exception cleanup |
| S:441 | Unlink failed ordinary JSON temporary | Local exception cleanup |
| S:482 | Unlink abandoned installation temporary | **Publisher-quiescence defect across parent death** |
| S:622 | Remove empty shared staging root | Parent finalization, rejects nonempty root |
| S:1265 | Unlink failed prediction temporary | Local exception cleanup |
| S:1421 | Unlink ordered staged payload | Correct order, incomplete authentication on alternate callers |
| S:1425 | Unlink publication marker | Correct order, incomplete marker authentication |
| S:1427 | Remove per-job staging directory | Correct worker ownership |
| S:1733 | Recursive per-job deletion before publication | **Foreign evidence deleted** |
| S:2880 | Recursive deletion on standalone worker resume | **Foreign evidence deleted** |
| S:3127 | Recursive deletion in pre-publication exception handler | **Foreign evidence deleted** |
| S:4110 | Recursive deletion during parent reconciliation | **Foreign evidence deleted** |
| S:4114 | Remove empty shared staging root during recovery | **Publisher-quiescence defect across parent death** |
| S:7043 | Unlink failed aggregate commitments temporary | Local exception cleanup |

No worker-side operation directly removes the shared staging root.

Four per-job recursive deletion calls remain.

### 5.11 Strictly uncommitted paths

Each recursive deletion experiment placed a foreign file in an otherwise uncommitted per-job directory.

The experiments used ordinary and prefix synthetic jobs.

| Execution path | Ordinary | Prefix |
|---|---|---|
| Parent synchronous adoption, S:4110 | Foreign file deleted | Foreign file deleted |
| Standalone resumed worker, S:2880 | Foreign file deleted | Foreign file deleted |
| Direct publication helper, S:1733 | Foreign file deleted | Foreign file deleted |
| Pre-publication error cleanup, S:3127 | Foreign file deleted | Foreign file deleted |
| Fresh worker with existing staging directory, S:2638–2649 | Refused and preserved | Refused and preserved |

The first three deletion paths subsequently permitted successful publication, three-variant completion and both verification modes.

The exception-handler constructions retained their structured pre-publication errors after deleting the foreign evidence.

**8/8 recursive deletion constructions removed the foreign file.**

The fresh-worker guard correctly preserved both independently constructed foreign directories.

These results establish that the absence of a recognized marker and live destination is currently sufficient for recursive deletion of an otherwise unauthenticated directory.

I did not establish deletion of an externally ledgered prediction through these four strictly uncommitted constructions. Their demonstrated deficiency is foreign evidence preservation.

### 5.12 Severity assessment

The surviving-marker experiment concerns contradictory provenance evidence attached to committed publication bundles.

The contradiction is deleted before the completed-archive verifier receives the archive.

Consequently, successful verification of the resulting live artifacts cannot establish that every previously observed publication commitment agreed with those artifacts.

No altered causal estimate, changed scientific law, substituted externally ledgered prediction or cryptographic primitive failure was demonstrated.

The custody acceptance requirement nevertheless remains incomplete.

### 5.13 Required correction

The next remediation should:

1. Apply the complete expected marker schema and field comparison to every surviving committed bundle, including unledgered parent and worker recovery.
2. Reconcile the marker with authenticated job, commitment, prediction and provenance evidence before installation and retirement.
3. Validate all present staged copies immediately before destructive retirement under an exclusive publication lifecycle.
4. Replace unconditional recursive deletion of uncommitted directories with a bounded, authenticated cleanup policy that preserves unexpected evidence.
5. Preserve recovery of legitimate Phase-1 interruptions and clean matching remnants.
6. Require repeat refusal and evidence preservation for every negative construction.

**AUD10-M1E-P1-01 PARTIAL.**

---

## 6. AUD10-M1G-P2-01 — Parent-owned final archive cleanliness

**Disposition — PARTIAL, secondary pre-M3 hardening**

### 6.1 Empty staging-root rejection

The completed-archive verifier now invokes `_verify_archive_cleanliness` before processing archive metadata.

S:5340–5351.

The helper rejects the existence of the staging root, including an empty directory.

S:499–509.

| Construction | Structural | Full |
|---|---|---|
| Ordinary completed archive with empty staging root | REJECT | REJECT |
| Prefix completed archive with empty staging root | REJECT | REJECT |

**4/4 verifier calls rejected.**

This corrects the original empty-root observation from Audit #1g.

### 6.2 Hidden installation temporaries

I independently introduced two hidden temporary filename forms into seven archive locations for both ordinary and prefix archives.

Each mutation was verified separately in both verifier modes.

| Location | Ordinary rejections | Prefix rejections |
|---|---:|---:|
| Archive root | 4/4 | 4/4 |
| `predictions/` | 4/4 | 4/4 |
| `batch_indep_predictions/` | 4/4 | 4/4 |
| `jobs/` | 4/4 | 4/4 |
| `jobs/<variant>/` | 4/4 | 4/4 |
| `commitments/` | 4/4 | 4/4 |
| `operational_errors/` | 4/4 | 4/4 |
| **Total** | **28/28** | **28/28** |

**56/56 hidden temporary-file verifier calls rejected.**

The production-style hidden installation temporary filenames are covered by the revised verifier.

### 6.3 Remaining visible temporary-file discrepancy

I independently repeated the inventory using a visible filename with a temporary installation suffix.

| Location | Ordinary rejections | Prefix rejections |
|---|---:|---:|
| Archive root | **0/2** | **0/2** |
| `predictions/` | 2/2 | 2/2 |
| `batch_indep_predictions/` | 2/2 | 2/2 |
| `jobs/` | 2/2 | 2/2 |
| `jobs/<variant>/` | 2/2 | 2/2 |
| `commitments/` | 2/2 | 2/2 |
| `operational_errors/` | 2/2 | 2/2 |

The root-level check at S:510–519 examines hidden names. A visible `*.tmp*` file at the archive root is accepted.

**4/4 root-level visible temporary constructions passed verification.**

The current production writers generally create hidden temporary filenames. This residual gap therefore remains secondary.

### 6.4 Prediction, prefix and commitment inventories

The main prediction and job inventories now inspect the entire applicable directory inventory.

S:5689–5709.

The prefix inventory now compares the actual and referenced filename sets.

S:5996–6004,6041–6049.

The commitment inventory explicitly rejects extra individual commitment files.

S:5710–5720.

| Construction | Ordinary | Prefix |
|---|---|---|
| Extra prefix NPZ | Both modes reject | Both modes reject |
| Missing required prefix NPZ | N/A | Both modes reject |
| Extra individual commitment | Both modes reject | Both modes reject |
| Missing individual commitment with authenticated registry | Both modes reject | Both modes reject |

**All 14 applicable verifier calls rejected.**

### 6.5 Remaining offline commitment-inventory discrepancy

The individual commitment inventory checks for extra filenames at S:5716–5720.

Missing files are separately required at S:5804–5810 only when an authenticated external ledger is available.

I independently completed authenticated archives, removed one individual commitment, made the synthetic external registry unavailable and retained the pinned claim receipt and aggregate commitments.

| Verification mode | Ordinary | Prefix |
|---|---|---|
| Structural, authenticated registry available | REJECT | REJECT |
| Full, authenticated registry available | REJECT | REJECT |
| Structural, pinned offline receipt only | **ACCEPT** | **ACCEPT** |
| Full, pinned offline receipt only | **ACCEPT** | **ACCEPT** |

**4/4 pinned offline verifier calls accepted a missing individual commitment.**

The aggregate commitments and pinned receipt remained unchanged.

The implementation explicitly distinguishes registry-backed and offline verification. An unconditional completed-archive commitment-file bijection is therefore not established.

If portable completed archives must contain the entire individual commitment inventory, that requirement should be applied independently of registry availability.

### 6.6 Recovery cleanup and pre-scoring finalization

The recovery cleanup helper scans the archive root, applicable artifact directories and per-variant job directories.

S:448–487.

I independently introduced production-shaped abandoned installation temporaries into all seven tested locations.

| Cleanup point | Ordinary | Prefix |
|---|---:|---:|
| Recovery claim acquisition | 7/7 removed | 7/7 removed |
| Subsequent synchronous adoption | 7/7 removed | 7/7 removed |
| Pre-scoring finalizer invoked with residual temps | 7/7 retained, finalization refused | 7/7 retained, finalization refused |
| Explicit parent cleanup followed by finalization | PASS | PASS |

**28/28 abandoned temporary copies were removed by the two recovery cleanup points.**

Installed live files and legitimate operational diagnostics retained their independent content and filesystem snapshots.

Both deliberately corrupted ledgered-prediction controls refused recovery.

The pre-scoring helper removes an empty staging root but calls the cleanliness validator directly afterward.

S:603–627.

It does not itself invoke `_cleanup_abandoned_install_temp_files`.

Refusal of the dirty archive is safe. The requested automatic removal during pre-scoring finalization remains incomplete.

### 6.7 Claim receipt and operational diagnostics

The operational diagnostic directory permits ordinary `*.error.json` files and rejects hidden temporary entries.

S:585–600.

Legitimate operational diagnostics survived recovery, finalization and verification.

I also identified a documentation and filename discrepancy.

The executable claim receipt constant is:

`one_shot_execution_claim.json`

S:179.

The cleanup and verifier documentation refers to:

`.r10_sealed_one_shot_claim.json`

S:451–453,493–496.

The actual receipt was preserved. An additional file under the documented hidden name survived temporary cleanup but was rejected in both verifier modes for both archive types.

The correct resolution should preserve the canonical executable receipt and align the documentation with its actual filename.

### 6.8 Durable-write and commitment-installation regression

All 48 durable-write interruption archives recovered and completed without residual hidden installation temporary files.

Seven interruptions left live-directory temporary copies before recovery.

| Observation | Ordinary | Prefix |
|---|---:|---:|
| Initial live-directory abandoned temporaries | 3 | 4 |
| Residual hidden temporaries in completed archive | 0 | 0 |
| Commitment replacement exception controls | PASS | PASS |
| Structural verification | PASS | PASS |
| Full verification | PASS | PASS |

The original seven durable-interruption residuals from Audit #1g are corrected.

The parent-death experiment in §4.7 separately demonstrates the need to establish publisher quiescence before applying this cleanup.

### 6.9 Required correction

- Reject abandoned root-level temporary filenames across the requested visible and hidden forms.
- Enforce the intended individual commitment-file inventory consistently across registry-backed and pinned offline verification.
- Reconcile the documented and executable claim receipt filenames.
- Perform permitted automatic pre-scoring cleanup only after publisher quiescence has been established.
- Preserve legitimate diagnostics and live evidence.
- Retain all passing durable-write and exception-path controls.

**AUD10-M1G-P2-01 PARTIAL.**

---

## 7. AUD10-M1G-P2-02 — Operational diagnostic persistence accounting

**Disposition — CLOSED**

### 7.1 Corrected implementation

The worker now initializes explicit persistence state and records an `OSError` encountered during operational-diagnostic storage.

S:3102–3109.

The result conditionally returns the diagnostic path only when persistence succeeded.

S:3110–3125.

The original operational failure remains accessible independently of the secondary persistence error.

### 7.2 Independent secondary-storage-failure experiment

I injected a primary storage exception during individual commitment installation and a secondary `OSError` during replacement of the operational diagnostic.

Both experiments ran inside the production worker with supplied prediction objects.

| Acceptance criterion | Ordinary | Prefix |
|---|---|---|
| Primary post-commit exception observed | PASS | PASS |
| Original failure information retained | PASS | PASS |
| `error_phase="post_commit_publication"` | PASS | PASS |
| `committed_publication_preserved=True` | PASS | PASS |
| `operational_error_persisted=False` | PASS | PASS |
| `operational_error_path=None` | PASS | PASS |
| Populated `operational_error_persist_error` | PASS | PASS |
| Committed evidence preserved | PASS | PASS |
| Authenticated recovery adoption | PASS | PASS |
| Three-variant completion | PASS | PASS |
| Structural verification | PASS | PASS |
| Full verification | PASS | PASS |

**2/2 secondary-storage-failure constructions satisfied every requested criterion.**

The worker returned no nonexistent diagnostic path.

### 7.3 Writable-storage controls

The independently repeated post-commit exception matrix supplied 16 writable diagnostic controls.

| Acceptance criterion | Result |
|---|---:|
| `operational_error_persisted=True` | **16/16** |
| Existing returned diagnostic path | **16/16** |
| `operational_error_persist_error=None` | **16/16** |
| Original operational exception retained | **16/16** |
| Diagnostic preserved through recovery | **16/16** |
| Three-variant completion | **16/16** |
| Structural verification | **16/16** |
| Full verification | **16/16** |

The diagnostic accounting correction satisfies the requested worker-result contract.

Operational diagnostic files remain supplementary evidence outside the committed prediction and job inventory.

**AUD10-M1G-P2-02 CLOSED.**

---

## 8. Publication and exception regression preservation

### 8.1 Individual staging-cleanup interruptions

Each child process terminated at its selected actual filesystem boundary using `os._exit(137)`.

| Interruption boundary | Ordinary | Prefix |
|---|---|---|
| After staged full prediction unlink | PASS | PASS |
| After staged prefix prediction unlink | N/A | PASS |
| After staged job unlink | PASS | PASS |
| After staged commitment unlink | PASS | PASS |
| Immediately after marker unlink | PASS | PASS |
| Immediately before per-job directory removal | PASS | PASS |
| Immediately after per-job directory removal | PASS | PASS |
| **Total** | **6/6** | **7/7** |

| Independent acceptance criterion | Result |
|---|---:|
| Actual child exit status 137 | **13/13** |
| Original publication adopted | **13/13** |
| Fresh candidate prediction work during recovery | **0/13** |
| Previously installed ordinary artifacts preserved | **18/18** |
| Previously installed prefix artifacts preserved | **28/28** |
| Combined installed artifacts preserved | **46/46** |
| Three-variant completion | **13/13** |
| Structural verification | **13/13** |
| Full verification | **13/13** |

**26/26 required verifier calls passed.**

S:1395–1428,1585–1646.

### 8.2 Post-commit exception recovery

I independently exercised eight exception locations for each job type.

| Exception location | Ordinary | Prefix |
|---|---|---|
| Before first live prediction installation | PASS | PASS |
| Before commitment installation | PASS | PASS |
| Immediately after final commitment installation | PASS | PASS |
| After first staged payload unlink | PASS | PASS |
| After publication-marker unlink | PASS | PASS |
| After per-job directory removal | PASS | PASS |
| After completed staging cleanup | PASS | PASS |
| After final commitment temporary synchronization, before replacement | PASS | PASS |
| **Total** | **8/8** | **8/8** |

All 16 retained the successful publication evidence, returned the correct post-commit error classification and completed through authenticated adoption.

| Previously installed artifacts | Preserved |
|---|---:|
| Ordinary | 19/19 |
| Prefix | 26/26 |
| **Combined** | **45/45** |

**32/32 required verifier calls passed.**

### 8.3 Genuine pre-publication controls

| Failure location | Ordinary | Prefix |
|---|---|---|
| Before first staged prediction write | PASS | PASS |
| Before publication-marker replacement | PASS | PASS |

All four controls retained:

- A structured live job error.
- `error_phase="pre_publication"`.
- `committed_publication_preserved=False`.
- No incorrect post-commit diagnostic classification.

**4/4 PASS.**

The prior post-commit overwrite finding, `AUD10-M1F-P1-01`, remains **CLOSED**.

### 8.4 Adjacent publication-boundary matrix

| Interruption boundary | Ordinary | Prefix |
|---|---|---|
| Before first staged write | PASS | PASS |
| After per-job staging-directory creation | PASS | PASS |
| After staged full prediction | PASS | PASS |
| After staged prefix prediction | N/A | PASS |
| After staged job JSON | PASS | PASS |
| After staged commitment JSON | PASS | PASS |
| After publication-bundle commitment | PASS | PASS |
| After live full prediction | PASS | PASS |
| After live prefix prediction | N/A | PASS |
| After live job JSON | PASS | PASS |
| After live commitment JSON | PASS | PASS |
| After completed cleanup | PASS | PASS |
| **Total** | **10/10** | **12/12** |

The matrix produced 11 authorized synthetic pre-commit retries and 11 post-commit adoptions.

All 22 archives completed without residual hidden installation temporaries.

**44/44 required verifier calls passed.**

### 8.5 Durable-write interruption matrix

I independently interrupted each applicable staged and installed write at three distinct durability boundaries.

| Boundary | Ordinary | Prefix |
|---|---:|---:|
| After temporary-file synchronization, before replacement | 7/7 | 9/9 |
| After replacement, before directory synchronization | 7/7 | 9/9 |
| After directory synchronization | 7/7 | 9/9 |
| **Total** | **21/21** | **27/27** |

The combined matrix produced 23 authorized synthetic pre-commit retries and 25 authenticated post-commit adoptions.

| Acceptance criterion | Result |
|---|---:|
| Durable-write interruption recovery | **48/48** |
| Previously installed artifacts preserved | **41/41** |
| Completed archives without residual hidden installation temporaries | **48/48** |
| Three-variant completion | **48/48** |
| Structural verification | **48/48** |
| Full verification | **48/48** |

**96/96 required verifier calls passed.**

The revised writer exception cleanup and recovery cleanup correct the residual hidden installation files demonstrated in Audit #1g.

---

## 9. Progress, nonce-turnover and external ledger custody

**M1b-03 closure retained for the established progress and turnover matrices.**

### 9.1 Independent genuine process-termination matrix

The independent recovery experiment used genuine child-process termination at ledger recording, progress reconciliation and nonce-turnover boundaries.

The parent authenticated the original completed-job entry, claim identity, emission nonce and installed-artifact snapshots before completing each synthetic archive.

| Recovery matrix | Completed archives | Structural | Full |
|---|---:|---:|---:|
| Single turnover interruptions | 9/9 | 9/9 | 9/9 |
| Ordered turnover interruption pairs | 9/9 | 9/9 | 9/9 |
| Combined progress and turnover interruptions | 16/16 | 16/16 | 16/16 |
| Mid-Phase-1 reconciliation interruptions | 18/18 | 18/18 | 18/18 |
| **Total** | **52/52** | **52/52** | **52/52** |

**104/104 required verifier calls passed.**

All 52 archived the original first-job publication without changing its existing ledger entry or emission identity.

S:3659–3737,4134–4260,4524–4684.

The new publisher-quiescence finding in §4 concerns a distinct state in which a worker remains alive after its parent dies.

### 9.2 Negative ledger custody

I independently modified the external ledger-head document and tested each construction during resume and against completed archives in both verifier modes.

| Invalid condition | Resume | Structural | Full |
|---|---|---|---|
| Unrelated nonce | REJECT | REJECT | REJECT |
| Greater-than-one nonce jump | REJECT | REJECT | REJECT |
| Contradictory progress-chain commitment | REJECT | REJECT | REJECT |
| Unknown ledger-head field | REJECT | REJECT | REJECT |
| Timestamp predating claim acquisition | REJECT | REJECT | REJECT |
| Invalid timestamp | REJECT | REJECT | REJECT |

**18/18 negative custody checks failed closed.**

The restored positive archive passed both verification modes.

S:3435–3589,3740–3790,4134–4260,4990–5050.

The existing ledger loss, truncation, excess-tail, timestamp and claim-identity pytest regressions also passed.

---

## 10. Scientific and statistical regression preservation

### 10.1 Numerical pairwise registration

**AUD10-M1F-P2-01 CLOSED retained.**

The scientific generator, registered tests, protocol and mathematical manifest remain byte-identical to M1g.

I independently executed the non-fitting portion of the registered numerical battery and instrumented the per-feature comparison counts.

The seven population expressions remain explicitly registered in both the population and finite-draw calculations.

T:1276–1282,1325–1337,1695–1701.

| Diagnostic family | Independent comparisons | Result |
|---|---:|---|
| Population registered pairwise | 378 | **378/378 PASS** |
| Finite-draw registered pairwise | 4,536 | **4,536/4,536 PASS** |
| Remaining finite-draw proper-subset and displayed-value comparisons | 6,480 | **6,480/6,480 PASS** |
| **Complete finite-draw battery** | **11,016** | **11,016/11,016 PASS** |

The existing numerical assertions, canonicalization checks and non-fitting controls through T:1798 passed with their registered thresholds.

The separate elementwise population-expression reconstruction experiment from Audit #1g was not rerun in this round. Its underlying source and executable mathematics remain identical, and the registered population and finite-draw batteries were independently rerun.

The prior scientific `P0-01` closure remains intact.

### 10.2 Genuine development unavailable-EIF evidence

**AUD10-M1F-P2-02 CLOSED retained.**

I independently constructed genuine development studies and production-shaped records using the repository's supplied-prediction fixture.

J:3163–4001.

| Record inventory | Result |
|---|---:|
| Genuine development laws | 30 |
| Genuine factual studies | 120 |
| Structurally identified factual studies | 112 |
| Structural-wall studies | 8 |
| Additional paired numeric controls | 24 |
| Candidate records | 144 |
| Historical V35 records | 120 |
| Historical R9 records | 120 |
| **Total production-shaped records** | **384** |

The unmodified fixture returned `11111` and `promotion_eligible=True` for both in-memory and disk scoring.

For every role and applicable development wall, I removed only `eif_se_n`, retained the remaining oracle representation and rebuilt the applicable disk jobs manifest and aggregate metadata.

| Role | In-memory rejection | Disk rejection | Fresh oracle comparison rejection |
|---|---:|---:|---:|
| Candidate | 8/8 | 8/8 | 8/8 |
| Historical V35 | 8/8 | 8/8 | 8/8 |
| Historical R9 | 8/8 | 8/8 | 8/8 |
| **Total** | **24/24** | **24/24** | **24/24** |

All 48 scoring mutations produced `00000` and `promotion_eligible=False`.

Every fresh comparison identified the missing field.

After restoring the records:

| Scoring path | Gates 1–5 | Promotion eligible |
|---|---|---|
| In-memory before mutation | `11111` | True |
| Disk before mutation | `11111` | True |
| In-memory after restoration | `11111` | True |
| Disk after restoration | `11111` | True |

The results confirm that the explicit-null convention and mandatory-field checks remain effective.

R:2855–2890,4391–4408,4446–4465. J:3790–4001,4135–4216.

The prior scientific `P0-03` and shared `P1-03` closures remain intact.

### 10.3 Scientific scope limitation

These results establish continued mathematical and record-schema consistency under the requested zero-fit execution constraint.

They establish no fitted causal performance, model superiority, fitted numerical learnability, fitted historical regression outcome or production sealed performance.

---

## 11. Governance, defaults, firewall and secrecy

### 11.1 Permanent retirement locks

I independently recomputed the ten retired generator source SHA-256 commitments against the governance registry and the archival Git objects.

I exercised each permanent retirement guard using an empty law roster.

| Check | Result |
|---|---:|
| Retired generator source commitments | **10/10 MATCH** |
| Exact retirement registry membership | **10/10 MATCH** |
| Empty-roster permanent execution refusals | **10/10 PASS** |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Archival legacy runner diff | **0 bytes** |
| Retired estimator executions | **0** |

L:61–86,1300–1334. H:108–123.

### 11.2 Production defaults and frozen goldens

I independently constructed the bare V35 configuration and the sealed-runner baseline factories without fitting them.

| Commitment | Recomputed value | Result |
|---|---|---|
| Bare V35 algorithmic configuration | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Sealed-runner V35 factory | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Frozen R9 configuration | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| Production default | `V35_BASE` | PRESERVED |
| Frozen v2 payloads | 4/4 | **BIT-EXACT** |

The frozen v2 test independently compares production encoding with its reference byte encoding and precommitted SHA-256 values.

R:1352–1391. S:2531–2565. `tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`.

The production estimator tree remains exactly identical to the Round 9 archival tree.

### 11.3 AST firewall

I independently enumerated the top-level generator declarations and checked direct identifier registration and applicable string protection.

| Check | Result |
|---|---:|
| Scientific declarations independently enumerated | 117 |
| Direct forbidden-identifier registration | **117/117** |
| Applicable string protection | **117/117** |
| Production pipeline Python files | **31** |
| AST violations | **0** |
| Registered negative firewall fixtures | PASS |

A:183–216,2960–2985. T:2379–2453.

**AST firewall verdict — PASS.**

### 11.4 Encoder, tokenizer and live provenance

I exercised live provenance capture with manifest generation enabled and independently compared the dry-run commitments against the captured provenance.

| Commitment | Result |
|---|---|
| Raw tokenizer JSON | MATCH |
| Combined tokenizer bundle | MATCH |
| Encoder weights | MATCH |
| Generator SHA-256 | MATCH |
| Live sealed manifest SHA-256 | MATCH |
| Git HEAD | MATCH |
| Git dirty flag | False |
| Estimator tree | MATCH |

**5/5 submitted scientific and encoder provenance commitments match.**

S:90–117,719–878.

### 11.5 Public-material secrecy

The disclosure review examined the six M1g-to-M1h changed public files and the wider archival-to-M1h changed public inventory.

The protected generator implementation supplied the confidential reference inventory and was excluded from the public-file target set.

| Review | Result |
|---|---:|
| M1g-to-M1h changed public files | 6 |
| Archival-to-M1h changed public files | 20 |
| Protected rendered-language four-gram intersections | **0** |
| Protected root literal intersections | **0** |
| Rendered numeric context/query intersections | **0 across all registered draws** |
| Attributable protected disclosures identified | **0** |
| Protected disclosures in this report | **0** |

The lexical screen returned isolated overlaps with short programming identifiers and historical terminology. I checked the source contexts of those matches.

I found no attributable disclosure of protected scientific configuration in the reviewed public materials.

This is scoped negative evidence from the changed public inventory. It does not establish exhaustive semantic disjointness across materials outside that inventory.

T:571–645.

### 11.6 Sealed dry-run plan

The requested command completed successfully.

```bash
~/thisenv/bin/python3.13 scripts/swarm/run_r10_sealed_eval.py --dry-run-plan
```

| Check | Result |
|---|---|
| Planned jobs | 768 |
| Exact Git HEAD | MATCH |
| Git dirty flag | False |
| Archival estimator-tree identity | MATCH |
| Generator and manifest pins | MATCH |
| Separately recomputed live generator and manifest | MATCH |
| Encoder and tokenizer provenance | MATCH |
| Frozen-estimator authorization | **False** |
| Reason | `PENDING_M3_FREEZE_COMMIT` |
| Production claim registry | Absent |
| Production claim acquisition | None |
| Production sealed execution | None |

The unsuccessful frozen-estimator authorization predicate is the expected pre-freeze behavior.

The ordinary dry-run captures provenance without live manifest generation. The separate live provenance experiment authenticated the generator and scientific manifest commitments.

S:106–117,7253–7285.

**The production pre-freeze launch constraint remains effective.**

---

## 12. Consolidated open severity register

### 12.1 P0 — None

**0 open P0 findings.**

| Prior finding | Current disposition |
|---|---|
| `P0-01` | CLOSED retained. Exact scientific source and normalized executable AST preservation. Registered pairwise comparisons pass. |
| `P0-03` / shared `P1-03` | CLOSED retained. Genuine unavailable-EIF evidence, all-role scoring and fresh oracle comparison verified. |

The current evidence supplies no scientific justification for modifying D, A, P, M, L, R, T, J or `oci/`.

### 12.2 P1 — Two M1 blockers

| ID | Status | Finding | Required acceptance evidence |
|---|---|---|---|
| **AUD10-M1G-P1-01** | **PARTIAL** | Recovery can retire shared staging or remove active installation temporaries while publishers from an abruptly terminated parent remain alive. Both real-spawn pre-publication schedules produced persistent error records. | Establish publisher quiescence across attempts. Demonstrate original concurrent publication and genuine spawned-worker parent-death recovery for ordinary and prefix jobs, preserving siblings and committed work through both verification modes. |
| **AUD10-M1E-P1-01** | **PARTIAL** | Unledgered surviving markers receive incomplete provenance and schema authentication. Contradictory staging evidence can be deleted before verification. Four recursive pre-publication deletion sites also discard foreign evidence. | Authenticate every surviving marker and present payload consistently before destructive retirement. Preserve foreign and contradictory evidence on repeat refusal. Retain legitimate uncommitted retries, matching-remnant recovery and all passing interruption matrices. |

These findings are consolidated under their existing identifiers to avoid double counting related symptoms.

The prematurely deleted active installation temporaries in §4.7 are part of the shared publisher-lifecycle P1 finding.

The prior post-commit exception overwrite finding, `AUD10-M1F-P1-01`, remains **CLOSED**.

### 12.3 P2 — One secondary pre-M3 finding

| ID | Status | Finding | Recommended correction |
|---|---|---|---|
| **AUD10-M1G-P2-01** | **PARTIAL** | Visible root-level temporary files are accepted. Pinned offline verification accepts missing individual commitments. Pre-scoring cleanup refuses residual temps without automatically clearing them. Claim-receipt documentation names a different file from the implementation. | Complete the declared archive inventory and cleanup contract, align receipt documentation and preserve the corrected hidden-temp rejection and authenticated recovery behavior. |

### 12.4 Closed secondary findings

| ID | Disposition |
|---|---|
| `AUD10-M1G-P2-02` | **CLOSED** |
| `AUD10-M1F-P2-01` | **CLOSED retained** |
| `AUD10-M1F-P2-02` | **CLOSED retained** |

---

## 13. Required acceptance evidence for the next remediation pin

The outstanding changes can remain concentrated in the sealed publication lifecycle and completed-archive verification.

### A. Publisher ownership across attempts

The next pin should establish all of the following.

- Same-attempt ordinary and prefix concurrent publication remains successful.
- Shared-root creation and retirement remain parent-controlled.
- Abrupt parent death cannot permit overlapping destructive recovery and surviving publication.
- Recovery preserves active temporary files until publisher quiescence is established.
- Committed staged siblings survive interrupted-worker reconciliation.
- No legitimate prior publication is re-executed.
- Both verifier modes pass after authorized three-variant recovery.

### B. Complete staging evidence authentication

The next pin should demonstrate:

- All eight original contradictory-remnant constructions remain rejected and preserved.
- All 126 independently exercised expanded remnant constructions enforce the applicable negative and positive contracts.
- Every contradictory surviving marker field and unexpected field is refused.
- The genuine interrupted-marker manifest discrepancy is refused for both recovery routes and job types.
- Foreign staging evidence survives every applicable cleanup and exception path.
- Post-install staged evidence is protected through retirement.
- Legitimate uncommitted and authenticated matching remnants remain recoverable.

### C. Archive cleanliness

The next remediation should retain:

- Empty-root rejection in both verifier modes.
- All hidden installation temporary rejection controls.
- The complete visible and hidden temporary-file policy.
- Full prediction, prefix and individual commitment inventory enforcement.
- Legitimate operational diagnostic preservation.
- Canonical claim receipt preservation.
- Successful writable and failed diagnostic-storage accounting.

### D. Regression preservation

| Required regression | Minimum retained result |
|---|---:|
| Registered combined pytest | 88/88, plus new regressions |
| Isolated M1h selection | 1/1 |
| Original concurrent publication schedules | 4/4 |
| Individual cleanup interruptions | 13/13 |
| Installed-artifact preservation during cleanup | 46/46 |
| Post-commit exception recovery | 16/16 |
| Installed-artifact preservation during post-commit exceptions | 45/45 |
| Pre-publication controls | 4/4 |
| Adjacent publication boundaries | 22/22 |
| Durable-write interruptions | 48/48 |
| Progress and turnover recovery | 52/52 |
| Negative ledger custody | 18/18 rejected |
| Existing payload-conflict matrix | 35/35 rejected |
| Population registered pairwise comparisons | 378/378 |
| Finite-draw registered pairwise comparisons | 4,536/4,536 |
| Genuine development missing-EIF scoring mutations | 48/48 rejected |
| Genuine development fresh missing-EIF comparisons | 24/24 rejected |
| Positive development scorecards | `11111`, eligible |

### E. Immutable commitments

Preserve the scientific generator, firewall, protocol, mathematical manifest, legacy runner, development adjudicator, scientific regression tests, archival production estimator tree, historical goldens, production default and live scientific manifest commitments.

The prospective M3 baseline implementation-equivalence qualification remains a separate future freeze requirement.

---

## 14. Final independent disposition

Milestone 1h successfully repairs the original same-attempt worker race, both previously identified alternate remnant-recovery branches, the hidden temporary-file residuals, the empty staging-root verifier discrepancy, diagnostic persistence accounting and the historical cleanup-order documentation.

Every registered test passed.

The complete individual-cleanup, exception, durable-write, progress and nonce-turnover regression matrices also passed.

Two independently demonstrated custody failures nevertheless prevent final M1 approval.

**First, the death of the process holding the exclusive claim does not establish the termination of its spawned publishers.** Recovery removed the shared staging root while an original publisher was still alive, reproducing permanent pre-publication errors in both job types.

**Second, the surviving-marker recovery path can delete contradictory provenance evidence before completed-archive verification.** Sixteen complete-live negative constructions and four genuine interrupted-publication constructions subsequently passed both verifier modes.

These observations are sufficient to withhold development unlock under the requested zero-open-P1 criterion.

No fitted causal performance, candidate superiority, historical fitted-regression outcome, fitted numerical learnability or production sealed performance is certified by this audit.

# **Final Gate 1h verdict — BLOCK**

| Authorization | Disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[VETO/HOLD: R10_DEV_UNLOCK]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE through M2 and M3 Pre-Freeze Audit #3** |
| Production sealed execution authorization | **NONE** |

**Outstanding M1 severity — 0 P0, 2 P1, 0 P2.**

**Separate pre-M3 hardening — 0 P0, 0 P1, 1 P2.**

**Final execution integrity — exact pinned HEAD, zero-byte archival estimator-tree diff, zero-byte immutable scientific artifact diff, zero-byte pre/post repository status, zero protected workspace changes, zero estimator fits, zero production sealed claims, zero protected report disclosures, and all audit-created temporary directories and pytest cache removed.**