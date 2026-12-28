# Astra — Round 10 Audit #1g: Milestone 1g Final Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026 · Audited HEAD `414c2ad0b0b8e86dbf5db142445e7a4fccafecef`**

## Executive Gate 1g Verdict

# **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**`[R10_M1_LOCK]` withheld. `[VETO/HOLD: R10_SEALED_UNSEAL]` remains strictly active through M2 and M3 Pre-Freeze Audit #3.**

Milestone 1g successfully corrects the individual staging-cleanup interruptions demonstrated in Audit #1f, the post-commit worker exception overwrite, and both requested scientific and statistical P2 findings.

The independent re-audit established the following.

- **12/12** submitted file and live manifest commitments match.
- **87/87** combined pytest cases and **2/2** isolated M1g selections pass.
- **13/13** individual cleanup interruptions recover successfully, preserving all **46/46** installed artifacts.
- **16/16** post-commit exception constructions recover successfully, including the six original Audit #1f locations.
- **22/22** adjacent publication boundaries and **48/48** durable-write interruptions pass.
- **52/52** progress and nonce-turnover recovery scenarios pass.
- **18/18** negative ledger custody checks fail closed.
- **1,512/1,512** finite-draw feature vectors exactly reproduce their corresponding population expressions.
- **4,536/4,536** finite-draw registered pairwise comparisons pass.
- **24/24** genuine development role-by-wall omissions fail in memory, **24/24** fail on disk, and **24/24** fail fresh oracle comparison.
- All **24/24** genuine structural-wall draws preserve the canonical unavailable-EIF representation through both serializers.

Development unlock nevertheless remains blocked by two independently demonstrated custody defects.

1. **AUD10-M1E-P1-01 remains PARTIAL.** The new ordered cleanup works at every requested individual interruption boundary. Two alternate recovery branches still recursively delete unauthenticated staging evidence, including a contradictory publication bundle. Eight independently constructed negative archives subsequently passed both verification modes.
2. **AUD10-M1G-P1-01 is newly OPEN.** Concurrent workers can race over deletion of their shared staging root. Four independently scheduled executions produced a permanent pre-publication error. All eight subsequent recovery attempts failed. Both serial controls and all four retained-root controls passed.

The second defect requires no deliberate artifact corruption, storage failure, estimator fit or unauthorized production execution. It follows from an admissible interleaving of the current publication operations.

### Consolidated severity

| Scope | P0 | P1 | P2 |
|---|---:|---:|---:|
| M1 development-unlock blockers | **0** | **2** | 0 |
| Secondary pre-M3 hardening | 0 | 0 | **2** |
| **Total distinct open findings** | **0** | **2** | **2** |

The two original Audit #1f P2 items are closed. The two new secondary observations concern archive cleanliness and diagnostic-write accounting.

---

## 1. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `414c2ad0b0b8e86dbf5db142445e7a4fccafecef` |
| M1f ancestor | `bc77a5a981535d0556af2f59b59a909ffb65bec1` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival-to-M1g `git diff … -- oci` | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| M1f-to-M1g `benchmarks/`, protocol, manifest and legacy runner diff | **0 bytes** |
| D / A / P / M / L individual content changes | **None** |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted | **0 / 0 / 0** |
| Other files created, modified or deleted under `/data1/ken/pcori_dev/` | **0** |
| Interpreter | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Required environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits | **0** |
| Production sealed executions / claims | **0 / 0** |
| Production sealed claim registry | Absent, independently confirmed after testing |
| Prohibited prose-suite access | **0** |
| Protected sealed disclosures in this report | **0** |
| Pytest cache | `/tmp/pytest_astra_r10_m1g` removed, absence verified |
| Independent synthetic archives | Disposable `/tmp` directories, removed after testing |

The independently recomputed working-tree provenance commitment is:

`b3021568b22b5d92e82c4f706ab8548ee559db685389a6ce4a8665e2d0382405`

The Audit #1f report independently reproduced SHA-256:

`bbda793d79d395ec4b3bbeb8815bedc7f1a5567a1c32c090ffa9654f81703795`

I reviewed Audit #1f and the nine-file M1f-to-M1g remediation delta, comprising **2,319 insertions and 93 deletions**.

The read-only sandbox required approved temporary-file access for pytest, offline dependencies and synthetic fault-injection archives. All audit fixtures remained outside the protected workspace.

### 1.1 Test execution

| Execution | Result |
|---|---:|
| Combined adjudicator and sealed-runner pytest | **87/87 passed** |
| Isolated `-k astra_m1g_p2_02` | **1/1 passed** |
| Isolated `-k astra_m1g_p1_01` | **1/1 passed** |
| Independent ordinary cleanup interruptions | **6/6** |
| Independent prefix cleanup interruptions | **7/7** |
| Independent ordinary post-commit exceptions | **8/8** |
| Independent prefix post-commit exceptions | **8/8** |
| Independent pre-publication error controls | **4/4** |
| Adjacent publication-boundary recovery | **22/22** |
| Durable-write interruption recovery | **48/48** |
| Progress and turnover recovery | **52/52** |
| Negative ledger custody checks | **18/18 rejected** |
| Sealed dry-run plan | Successful, 768 planned jobs |

The combined pytest invocation completed in **354.87 seconds**. The isolated selections completed in 6.93 and 42.09 seconds, respectively.

Every pytest invocation used `-o cache_dir=/tmp/pytest_astra_r10_m1g`.

### 1.2 Independent experiment boundaries

The publication and recovery experiments used genuine production publication, ledger, claim, recovery and verification functions with synthetic studies and supplied prediction objects.

The worker experiments substituted a zero-fit prediction provider for the estimator factory. The provider returned preconstructed predictions without learning parameters or calling a causal estimator. The synthetic archive verification used the repository's mock oracle, evaluator and scorer hooks.

The scientific numerical test was executed through its non-fitting portion. Execution stopped before the fitted model battery beginning at `T:1809`.

The development adjudicator experiment used genuine generated studies, production record evaluation, synthetic predictions and synthetic Gate 6 evidence.

These experiments establish functional acceptance, schema correctness and custody behavior. They establish no fitted causal performance or candidate superiority.

---

## 2. Artifact and manifest commitments

### 2.1 File commitments and citation key

I recomputed the following SHA-256 values directly from the working-tree files. I also confirmed equality with the corresponding pinned Git blobs.

The reference letters identify repository-relative files throughout this report.

| Ref | Artifact | Recomputed SHA-256 | Result |
|---|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | MATCH |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | MATCH |
| P | `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | MATCH |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | MATCH |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | MATCH |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | MATCH |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `9e9f9e30eeef156479a172d44be6923657173d57f2a5c2a97b20e5f13b544ade` | MATCH |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | MATCH |
| J | `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `5044f29642fff16df56605ebeaa90ea739a676a0f51de2bc43a7457fccc5623d` | MATCH |

All five immutable artifacts D, A, P, M and L remain byte-identical to M1f.

The five submitted updated Python files match their M1g commitments. The additional four changed files are governance and audit documentation.

### 2.2 Live scientific manifests

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

I independently serialized each returned manifest after removing its self-reported digest, using sorted canonical JSON, compact separators and prohibited nonfinite JSON numbers.

Both independently calculated values exactly equaled their returned manifest commitments.

D:4237–4316. S:90–95.

### 2.3 Normalized executable generator AST

I parsed the M1f and M1g Git blobs independently under Python 3.13.7, removed only the `_eval_numeric_law` documentation-string node and computed SHA-256 over the resulting AST dumps.

| Check | Result |
|---|---|
| M1f normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| M1g normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| Normalized AST equality | **Exact** |
| Generator source delta | **0 bytes** |
| Scientific manifest drift | **None** |

**Artifact and manifest commitment verdict — 12/12 PASS, with exact normalized executable AST preservation.**

---

## 3. Complete four-item Audit #1f remediation disposition matrix

| Finding | Severity | Disposition | Independent evidence |
|---|---|---|---|
| **AUD10-M1E-P1-01** | P1 | **PARTIAL** | All 13 individual cleanup boundaries recover, preserving 46/46 installed artifacts. All 22 adjacent and 48 durable-write interruptions pass. The normal bundle and complete-live-checkpoint paths reject conflicting copies and foreign entries. Two alternate recovery branches still delete unauthenticated staging evidence. Eight negative constructions passed through completion and both verification modes. S:331–369,1174–1297,1597–1723,1851–1854,3300–3305,3408–3442. K:3679–4144. |
| **AUD10-M1F-P1-01** | P1 | **CLOSED** | All six original exceptions and ten additional post-commit exceptions recover without overwriting successful job evidence. All 16 produce separate operational diagnostics under normal diagnostic storage. All 16 complete and pass both verifier modes, preserving 45/45 previously installed artifacts. Four pre-publication controls retain structured error behavior. S:2453–2613. K:4146–4356. |
| **AUD10-M1F-P2-01** | P2 | **CLOSED** | All seven expressions explicitly registered. Independent application of the population formulas to finite-draw inputs produced 1,512/1,512 elementwise-identical feature vectors. All 378 population and 4,536 finite-draw pairwise comparisons pass. All 5,184 proper-subset and 1,296 displayed-value comparisons also pass. T:1276–1282,1325–1336,1612–1719. |
| **AUD10-M1F-P2-02** | P2 | **CLOSED** | Missing `eif_se_n` rejected by standalone validation, both synthetic profiles and all three real development roles. All 24 genuine development in-memory mutations, 24 disk mutations and 24 fresh comparisons reject. Explicit-null controls and restored scorecards return `11111` with promotion eligibility. R:2855–2890,4391–4408,4446–4465. J:4135–4216. S:2665–2676. |

**Disposition summary — three CLOSED, one PARTIAL, zero unchanged OPEN among the four submitted findings.**

The new concurrent-publication finding appears in §5. The new secondary observations appear in §10.

---

## 4. AUD10-M1E-P1-01 — Deterministic staging cleanup and live-match recovery

**Disposition — PARTIAL, M1 BLOCKER**

### 4.1 Corrected publication sequence

The M1g installer now constructs the expected ordered payload list, performs idempotent installation and authenticates every installed live destination before retiring staging evidence.

The observed cleanup sequence was:

1. Staged full prediction copy.
2. Staged prefix prediction copy, when applicable.
3. Staged job JSON.
4. Staged individual commitment JSON.
5. `publication_bundle.json`.
6. Per-job directory removal.
7. Attempted removal of the shared staging root.

S:1174–1209,1242–1297.

The surviving-marker recovery path now independently validates every present staged and live copy. A missing staged file is acceptable when its corresponding installed file matches the committed SHA-256.

A missing live destination is installable from the authenticated staged copy.

A conflicting present copy or simultaneous absence of both copies causes refusal.

S:1597–1627,1663–1723.

This directly resolves the individual recursive-deletion defect demonstrated in Audit #1f §6.6.

### 4.2 Independent child-process methodology

I independently instrumented the filesystem operations beneath the production worker and publication helpers.

Each termination experiment used a genuine child process executing `os._exit(137)` at its selected boundary.

The parent independently checked:

- Actual child exit status.
- Observed unlink order.
- Claim and original nonce continuity.
- Bundle and installed-file SHA-256 equality.
- Installed-file inode and modification-time preservation.
- Original emission commitment and prediction digest.
- Absence of a completed ledger entry before adoption.
- Adoption count and remaining-task count.
- Three-variant archive completion.
- Structural verification and full synthetic oracle verification.
- Archive snapshot equality across verification.

The parent additionally preserved an independent copy of the publication marker outside the synthetic archive for comparison after the production cleanup removed it.

### 4.3 Every individual staging-cleanup boundary

| Interruption boundary | Ordinary | Prefix |
|---|---|---|
| After full prediction unlink | PASS | PASS |
| After prefix prediction unlink | N/A | PASS |
| After staged job unlink | PASS | PASS |
| After staged commitment unlink | PASS | PASS |
| Immediately after bundle unlink | PASS | PASS |
| After bundle-directory synchronization, immediately before per-job `rmdir` | PASS | PASS |
| Immediately after per-job `rmdir` | PASS | PASS |
| **Total** | **6/6** | **7/7** |

The separate pre-`rmdir` experiment distinguishes immediate bundle unlink from the subsequent directory synchronization.

| Independent acceptance criterion | Result |
|---|---:|
| Child exit status 137 | **13/13** |
| Deterministic unlink order | **13/13** |
| Successful prior-nonce adoption | **13/13** |
| Fresh candidate work scheduled | **0/13** |
| Original claim and emission identity preserved | **13/13** |
| Ordinary installed artifacts preserved | **18/18** |
| Prefix installed artifacts preserved | **28/28** |
| Combined installed artifact preservation | **46/46** |
| Three-variant archive completion | **13/13** |
| Structural-only verification | **13/13** |
| Full verification | **13/13** |
| Verification-induced archive modifications | **0** |

**All 26 required verifier calls passed.**

The five persistently unrecoverable interruption states from Audit #1f no longer reproduce through these boundaries.

### 4.4 Existing adjacent-boundary regression matrix

I independently repeated the original publication-boundary matrix using the production worker and supplied predictions.

| Boundary | Ordinary | Prefix | Observed disposition |
|---|---|---|---|
| Before staging | PASS | PASS | Clean retry |
| After per-job directory creation | PASS | PASS | Clean retry |
| After staged full prediction | PASS | PASS | Clean retry |
| After staged prefix prediction | N/A | PASS | Clean retry |
| After staged job JSON | PASS | PASS | Clean retry |
| After staged commitment JSON | PASS | PASS | Clean retry |
| After publication-bundle commitment | PASS | PASS | Adopt |
| After live full prediction | PASS | PASS | Adopt |
| After live prefix prediction | N/A | PASS | Adopt |
| After live job JSON | PASS | PASS | Adopt |
| After live commitment JSON | PASS | PASS | Adopt |
| After completed cleanup | PASS | PASS | Adopt |
| **Total** | **10/10** | **12/12** | **22/22** |

The matrix produced 11 authorized synthetic retries before commitment and 11 authenticated adoptions after commitment.

All 22 archives completed. Both verifier modes passed for every archive.

**44/44 required verifier calls passed.**

### 4.5 Existing durable-write interruption matrix

I independently interrupted every staged and installed write at three distinct durability boundaries.

| Boundary | Ordinary | Prefix |
|---|---:|---:|
| After temporary-file synchronization, before replacement | 7/7 | 9/9 |
| After replacement, before directory synchronization | 7/7 | 9/9 |
| After directory synchronization | 7/7 | 9/9 |
| **Total** | **21/21** | **27/27** |

The combined matrix produced 23 authorized pre-commit retries and 25 authenticated post-commit adoptions.

All 48 archives completed and passed both verification modes.

**96/96 required verifier calls passed.**

Seven interruptions before a live-file replacement left a hidden installation temporary file in an otherwise accepted archive. This separate cleanup observation is documented in §10.1.

### 4.6 Negative custody checks that correctly fail closed

I independently mutated each applicable payload position for both job types.

| Construction | Ordinary | Prefix |
|---|---:|---:|
| Live copy differs from surviving bundle commitment | 3/3 rejected | 4/4 rejected |
| Staged copy differs while live copy remains correct | 3/3 rejected | 4/4 rejected |
| Both staged and live copies missing | 3/3 rejected | 4/4 rejected |
| Live mismatch after all staged payloads were already removed | 3/3 rejected | 4/4 rejected |
| Live absence after all staged payloads were already removed | 3/3 rejected | 4/4 rejected |
| Foreign remnant with surviving marker | REJECT | REJECT |
| Foreign remnant with complete live checkpoint and retired marker | REJECT | REJECT |
| Orphan prediction without job or publication bundle | REJECT | REJECT |
| Completed archive with leftover per-job directory, structural | REJECT | REJECT |
| Completed archive with leftover per-job directory, full | REJECT | REJECT |

The first five rows represent **35/35 rejected payload constructions**. Each recovery refusal was repeated independently against the same retained evidence.

Both valid missing-individual-commitment controls also recovered successfully with their original job and prediction files preserved.

S:1212–1233,1597–1627,1726–1854,3408–3449,4693–4699.

### 4.7 Residual failure — Alternate branches still recursively delete unverified remnants

The newly added `_cleanup_verified_remnant_stage_dir` correctly rejects unexpected entries and checks retained payload hashes.

S:1212–1233.

However, two alternate recovery paths bypass it.

#### A. Recovery of a live job without its individual commitment

`_reconstruct_commitment_from_unrecorded_job` authenticates the available job and prediction artifacts, reconstructs the emission commitment and then executes an unconditional recursive deletion of the staging directory.

S:1726–1854, particularly S:1851–1853.

This branch does not authenticate unexpected or contradictory staged payloads before deleting them.

#### B. Recovery of a previously ledgered job

`_adopt_unrecorded_prior_checkpoints` detects an existing ledger entry, checks for the live job and commitment files, and recursively deletes the corresponding staging directory.

S:3300–3305.

The external ledger authentication protects the previously ledgered live evidence. That protection does not establish the validity of the additional staging evidence being removed.

I repeated this experiment after releasing the original claim, acquiring another recovery claim and reloading the actual external ledger with `_load_completed_jobs_ledger`.

The behavior persisted.

### 4.8 Independent contradictory-remnant experiments

All experiments below began with valid authenticated live artifacts and isolated synthetic custody registries.

| Invalid remnant condition | Ordinary recovery | Prefix recovery | Structural | Full |
|---|---|---|---|---|
| Foreign file during missing-commitment reconstruction | Accepted and deleted | Accepted and deleted | PASS | PASS |
| Staged job copy differing from live job during missing-commitment reconstruction | Accepted and deleted | Accepted and deleted | PASS | PASS |
| Foreign staging file for previously ledgered job | Accepted and deleted | Accepted and deleted | PASS | PASS |
| Surviving publication marker contradicting the installed prediction SHA-256 for a previously ledgered job | Accepted and deleted | Accepted and deleted | PASS | PASS |

**8/8 invalid constructions were accepted.**

All eight subsequently completed three-variant archives and passed both verification modes.

The authenticated live records remained intact. I did not demonstrate an altered causal estimate or substitution of an externally ledgered prediction.

The demonstrated failure is the destruction of contradictory custody evidence before verification, preventing the completed-archive verifier from detecting its prior existence.

This directly conflicts with the requested fail-closed treatment of foreign staging remnants and conflicting publication evidence.

### 4.9 Required correction

Apply consistent staging validation to every recovery branch that encounters previously published or ledgered evidence.

Before removing a remnant:

- Reconcile its identity with the existing claim, job and authoritative commitment.
- Authenticate every present payload against the applicable evidence.
- Refuse unknown entries and contradictory surviving publication markers.
- Preserve conflicting evidence on refusal.
- Retain successful reconstruction when no contradictory remnant exists.

The additional negative cases must exercise both ordinary and prefix jobs, with the actual externally reloaded ledger where applicable.

The original individual-interruption defect is corrected. The complete custody acceptance requirement remains incomplete.

**AUD10-M1E-P1-01 PARTIAL.**

---

## 5. New finding — AUD10-M1G-P1-01

### Concurrent publication can permanently interrupt a valid one-shot run

**Severity — P1, M1 blocker**

### 5.1 Production mechanism

The production runner permits concurrent estimator workers, with a default worker count of 160.

S:6070–6077,6276–6279,6513–6517.

Each publisher creates its per-job staging directory using:

`job_stage_dir.mkdir(parents=True, exist_ok=True)`

S:1382–1384.

After removing its own per-job directory, each worker independently attempts to remove the shared parent staging root.

S:1204–1209.

Python 3.13 `Path.mkdir(parents=True)` performs multiple filesystem operations when the parent does not already exist. After creating the missing parent, it retries creation of the target directory without recursive parent creation.

A different worker can remove that shared parent in the intervening interval.

### 5.2 Independent concurrency experiment

I exercised two genuine operating-system processes sharing the same synthetic run and claim.

Both used the production worker and publication code with supplied predictions. The experiment imposed a deterministic scheduling pause immediately after one worker created the shared staging parent.

The second worker then completed its own publication, including its ordinary cleanup of the shared root.

When the first worker continued, its per-job directory creation failed with an actual `FileNotFoundError` at S:1384.

The experiment did not manufacture the filesystem exception. It controlled only the order in which the two workers executed their existing filesystem operations.

The first worker subsequently entered the production pre-publication error handler and persisted a structured error into its live job location.

S:2598–2613.

The second worker's successful publication was entered into the external completion ledger.

### 5.3 Independent results

| Construction | Ordinary | Prefix |
|---|---:|---:|
| Sequential positive control | 1/1 PASS | 1/1 PASS |
| Concurrent schedule permitting shared-root removal | 2/2 FAIL | 2/2 FAIL |
| First recovery attempt | 2/2 refused | 2/2 refused |
| Second recovery attempt | 2/2 refused | 2/2 refused |
| Same schedule with shared root retained | 2/2 PASS | 2/2 PASS |

**4/4 scheduled concurrent failures, 8/8 subsequent recovery refusals and 4/4 retained-root controls passing.**

The paired retained-root controls kept an additional active sibling directory present during the same scheduling interval. Both workers then published successfully.

The observed failure therefore depends on the shared staging-root lifecycle.

### 5.4 Why recovery becomes permanently blocked

The resulting state contains:

- A valid completed and externally ledgered sibling job.
- A structured `status="error"` record from the interrupted worker.
- No successful individual commitment for that worker.
- No committed publication bundle for that worker.

During resume, `_adopt_unrecorded_prior_checkpoints` selects the live-job-without-commitment branch.

S:3422–3442.

The reconstruction helper correctly requires a successful job record and refuses the pre-publication error.

S:1755–1775.

The second recovery attempt encounters the same evidence. No acceptable state transition resolves it.

The worker's error record and its sibling's successful evidence remained unchanged through both refusals.

### 5.5 Severity assessment

This failure is material to the prospective one-shot execution guarantee.

It arises during successful concurrent publication of distinct jobs, under an allowed worker configuration, without an underlying estimator failure or deliberate data mutation.

The current implementation can therefore render an authorized run persistently incomplete through ordinary worker scheduling.

The experiment establishes reachability. It does not estimate the probability of this scheduling sequence on the future production host.

### 5.6 Required correction

Give the shared staging root a lifecycle controlled by the parent process.

The worker cleanup operation should retire only its own authenticated per-job directory. The parent should manage shared-root creation and retirement at points where no publisher can still create or consume a per-job directory.

The correction must preserve:

- Post-commit recovery and ordered per-job cleanup.
- Strict refusal of orphan and contradictory evidence.
- Genuine pre-publication computation-error accounting.
- Original claim and emission identity.
- Zero unauthorized re-execution of previously committed work.

Required acceptance evidence includes the independently demonstrated concurrent schedule for both ordinary and prefix jobs, successful sibling publication, three-variant completion and both verification modes.

A blanket conversion of structured error records into retryable jobs would weaken the existing custody protections and would not address the cause of this failure.

**AUD10-M1G-P1-01 OPEN.**

---

## 6. AUD10-M1F-P1-01 — Post-commit installation and cleanup exception isolation

**Disposition — CLOSED**

### 6.1 Corrected exception boundary

The production worker now checks whether publication evidence exists before deciding where to write an error record.

Its evidence inventory includes the publication marker, live job, live commitment and applicable prediction artifacts.

S:2544–2570.

When post-commit evidence exists, the worker returns and separately records:

- `status="error"`
- `error_phase="post_commit_publication"`
- `committed_publication_preserved=True`

The operational diagnostic is routed under `operational_errors/`.

S:2571–2597.

When no committed or live publication evidence exists, the worker retains the structured pre-publication error behavior at the live job path.

S:2598–2613.

### 6.2 All six original Audit #1f exception locations

I injected transient `OSError` exceptions inside the actual `_worker_run_sealed_estimator_job` publication path.

| Exception location | Ordinary | Prefix |
|---|---|---|
| Before initial live prediction installation | PASS | PASS |
| During individual commitment installation | PASS | PASS |
| After final commitment installation, before successful return | PASS | PASS |

**6/6 original exception constructions recovered successfully.**

The first location retained the committed staged evidence without introducing an erroneous live job JSON.

The later locations preserved previously installed successful job evidence.

All six were subsequently adopted without candidate re-fitting, completed three-variant archives and passed both verification modes.

### 6.3 Extended exception regression matrix

I additionally exercised transient exceptions after individual cleanup operations and within the durable installation sequence.

| Additional exception location | Ordinary | Prefix |
|---|---|---|
| After first staged payload unlink | PASS | PASS |
| After publication-marker unlink | PASS | PASS |
| After per-job staging-directory removal | PASS | PASS |
| After completed staging cleanup | PASS | PASS |
| After final commitment temporary-file synchronization, before replacement | PASS | PASS |

**10/10 additional exception constructions recovered.**

### 6.4 Combined exception evidence

| Acceptance criterion | Result |
|---|---:|
| Original Audit #1f exceptions | **6/6** |
| Additional exception boundaries | **10/10** |
| Correct post-commit error phase | **16/16** |
| Correct preservation flag | **16/16** |
| Separate operational diagnostics with writable diagnostic storage | **16/16** |
| Live successful job overwritten by an error | **0/16** |
| Ordinary existing installed artifacts preserved | **19/19** |
| Prefix existing installed artifacts preserved | **26/26** |
| Total previously installed artifacts preserved | **45/45** |
| Successful authenticated adoption | **16/16** |
| Fresh candidate work scheduled during recovery | **0/16** |
| Three-variant completion | **16/16** |
| Structural-only verification | **16/16** |
| Full verification | **16/16** |

All 32 required verifier calls passed.

### 6.5 Genuine pre-publication error controls

I independently injected failures before the first staged write and immediately before publication-marker installation.

| Pre-publication condition | Ordinary | Prefix |
|---|---|---|
| Initial staging write failure | PASS | PASS |
| Failure before marker replacement | PASS | PASS |

All four produced:

- A structured live job error.
- `error_phase="pre_publication"`.
- `committed_publication_preserved=False`.
- No incorrectly classified post-commit operational diagnostic.

The registered estimator-construction failure control also passed through pytest.

K:4328–4356.

### 6.6 Interaction with archive verification

The separate operational directory did not interfere with production job enumeration, prediction-file bijection, ledger verification, candidate recovery or synthetic oracle rescoring.

S:5037–5059,6006–6014.

The 16 operational diagnostics remained present and unchanged after recovery and verification.

The archive verifier does not independently authenticate these diagnostic files as part of the committed job inventory. They remain supplementary operational evidence.

A secondary diagnostic-storage failure is discussed separately in §10.2.

The original post-commit overwrite and recovery defect is closed.

**AUD10-M1F-P1-01 CLOSED.**

---

## 7. Existing progress, turnover and ledger custody regressions

**M1b-03 closure retained.**

### 7.1 Independent recovery matrix

I independently exercised the existing progress and turnover mechanisms using genuine child-process termination, durable publication and ledger operations, and synthetic three-variant archive completion.

| Recovery matrix | Archives completed | Structural verification | Full verification |
|---|---:|---:|---:|
| Single turnover interruptions | 9/9 | 9/9 | 9/9 |
| Ordered turnover interruption pairs | 9/9 | 9/9 | 9/9 |
| Combined progress and turnover interruptions | 16/16 | 16/16 | 16/16 |
| Mid-Phase-1 reconciliation interruptions | 18/18 | 18/18 | 18/18 |
| **Total** | **52/52** | **52/52** | **52/52** |

**104/104 required verifier calls passed.**

Every scenario retained the original first-job publication, persisted ledger entry, claim identity and original emission nonce.

The production recovery sequence remains effective across these experiments.

S:3131–3210,3478–3604,3871–4035.

### 7.2 Negative custody checks

I independently modified the external ledger-head document, testing each construction during resume and against completed archives in both verification modes.

| Invalid condition | Resume | Structural | Full |
|---|---|---|---|
| Unrelated nonce | REJECT | REJECT | REJECT |
| Greater-than-one nonce jump | REJECT | REJECT | REJECT |
| Contradictory progress-chain commitment | REJECT | REJECT | REJECT |
| Unknown ledger-head field | REJECT | REJECT | REJECT |
| Timestamp predating claim acquisition | REJECT | REJECT | REJECT |
| Invalid timestamp | REJECT | REJECT | REJECT |

**18/18 negative checks failed closed.**

S:3212–3261,3478–3604,3871–3908.

The existing excess-tail, external-ledger loss, timestamp, nonce and claim-identity pytest regressions also passed.

K:815–1089,1533–1623,1882–1989,2422–2515,2616–2898.

The outstanding staging findings occur outside the established progress and turnover reconciliation mechanism.

---

## 8. AUD10-M1F-P2-01 — Identical finite-draw mathematical pairwise registration

**Disposition — CLOSED**

### 8.1 Registration completeness

The finite-draw test now explicitly registers all seven population pairwise diagnostics.

| Registered expression | Population definition | Finite-draw definition | Result |
|---|---|---|---|
| `pair_G1_ld_dint` | T:1276 | T:1695 | MATCH |
| `pair_G2_raw_dint` | T:1277 | T:1696 | MATCH |
| `pair_G3_punct_unit` | T:1278 | T:1697 | MATCH |
| `pair_G4_w_raw` | T:1279 | T:1698 | MATCH |
| `pair_G4_w_dint` | T:1280 | T:1699 | MATCH |
| `pair_G5r_cr_ur` | T:1281 | T:1700 | MATCH |
| `pair_G5e_ce_ue` | T:1282 | T:1701 | MATCH |

The finite-draw implementation reconstructs the canonical flags and measurement values independently of the local discovery ordering.

T:1673–1683.

The eight proper-subset ablations remain explicitly present at T:1687–1694. Both additional displayed-value single-visit regressions remain present at T:1702–1703.

The resulting 17-feature inventory is iterated for every registered target in both context and query partitions.

T:1612–1616,1705–1719.

### 8.2 Independent mathematical-equivalence experiment

I independently reapplied the exact population expressions from T:1276–1282 to the reconstructed finite-draw inputs.

The comparison used the canonical generator conversion and the population feature builder, independently of the finite-draw expressions being tested.

| Dimension | Count |
|---|---:|
| Numeric laws | 6 |
| Factual numeric draws | 36 |
| Partitions | 2 |
| Measurement roles | 3 |
| Registered pairwise expressions | 7 |
| Feature-vector comparisons | **1,512** |

**1,512/1,512 feature vectors matched elementwise.**

The equality check covered the complete vectors. It did not rely on agreement between aggregate correlations.

### 8.3 Registered statistical battery

I executed the non-fitting population and finite-draw portions of the numerical test and independently instrumented the per-feature accumulation.

| Diagnostic family | Comparisons | Maximum observed \(r^2\) | Required ceiling | Result |
|---|---:|---:|---:|---|
| Population registered pairwise | 378 | 0.00007220 | 0.001 | PASS |
| Context registered pairwise | 2,268 | 0.01213443 | 0.05 | PASS |
| Query registered pairwise | 2,268 | 0.04762995 | 0.085 | PASS |
| Context proper-subset ablations | 2,592 | 0.01685050 | 0.05 | PASS |
| Query proper-subset ablations | 2,592 | 0.08176715 | 0.085 | PASS |
| Context displayed-value checks | 648 | 0.00749178 | 0.05 | PASS |
| Query displayed-value checks | 648 | 0.04026527 | 0.085 | PASS |

The seven-expression finite-draw battery therefore passes all **4,536/4,536** comparisons.

The complete 17-feature finite-draw battery passes all **11,016/11,016** comparisons.

The original registered thresholds remain satisfied without relaxation.

### 8.4 Prior scientific closure

The generator's executable AST, protocol, mathematical manifest and live commitments remain unchanged.

The independently executed non-fitting numerical test also retained its symmetry, strict-inclusion witness, canonicalization, parser and numerical control checks through T:1798.

The existing `P0-01` closure remains intact.

**AUD10-M1F-P2-01 CLOSED.**

---

## 9. AUD10-M1F-P2-02 — Explicit unavailable-EIF field presence

**Disposition — CLOSED**

### 9.1 Production correction

The revised released-metric validator now independently records whether `eif_se_n` is present.

R:2855–2859.

In the unavailable branch, the record must contain an explicit null alongside the correctly authenticated structural and availability states.

R:2879–2889.

The canonical law comparison independently requires the submitted denominator field.

R:4391–4408.

The cross-role comparison also requires explicit field presence on both records before comparing available or unavailable representations.

R:4446–4465.

The fresh recursive comparison retains exact mapping-key equality.

S:2665–2676.

The distinction between mathematical unavailability and omission is now enforced across all requested adjudication layers.

### 9.2 Standalone and synthetic-profile experiments

I independently removed only `eif_se_n`, preserving the valid structural and availability flags.

| Construction | Explicit null | Missing key |
|---|---|---|
| Standalone released historical baseline, dev | PASS | REJECT |
| Standalone released historical baseline, strict | PASS | REJECT |
| Synthetic candidate, dev | `11111`, eligible | `00000`, ineligible |
| Synthetic historical V35, dev | `11111`, eligible | `00000`, ineligible |
| Synthetic historical R9, dev | `11111`, eligible | `00000`, ineligible |
| Synthetic candidate, strict | `11111`, eligible | `00000`, ineligible |
| Synthetic historical V35, strict | `11111`, eligible | `00000`, ineligible |
| Synthetic historical R9, strict | `11111`, eligible | `00000`, ineligible |

The standalone validator identified `oracle.eif_se_n` as the missing required field.

All six synthetic role/profile mutations failed all five gates and were promotion ineligible.

### 9.3 Genuine development integration

I independently constructed the complete genuine development fixture using the production generator and record evaluator with supplied predictions.

| Record inventory | Result |
|---|---:|
| Genuine development laws | 30 |
| Genuine factual studies | 120 |
| Structurally identified factual studies | 112 |
| Genuine development structural-wall studies | 8 |
| Paired numeric controls | 24 |
| Candidate records | 144 |
| Historical V35 records | 120 |
| Historical R9 records | 120 |
| **Total production-shaped records** | **384** |

The complete unmodified fixture returned `11111` and `promotion_eligible=True` for the in-memory and disk scoring paths.

J:3790–4006.

For each negative disk experiment, I rebuilt the corresponding jobs SHA-256 manifest and matching `run_meta.json` aggregate after changing the record.

This isolates the record-schema requirement from stale-directory integrity failures.

R:2374–2387,2441–2449,6706–6748,7338–7376.

### 9.4 All genuine development role and wall combinations

| Role | In-memory missing-key rejection | Disk missing-key rejection | Fresh oracle rejection |
|---|---:|---:|---:|
| `cand` | 8/8 | 8/8 | 8/8 |
| `v35_base` | 8/8 | 8/8 | 8/8 |
| `round9_unified` | 8/8 | 8/8 | 8/8 |
| **Total** | **24/24** | **24/24** | **24/24** |

All 48 genuine role/path scoring mutations produced `00000` and `promotion_eligible=False`.

All 24 independent fresh comparisons identified the missing key.

The eight genuine released V35 wall records also passed standalone validation with explicit null and failed standalone validation after omission.

### 9.5 Positive restoration

| Scoring path | Gates 1–5 | Promotion eligible |
|---|---|---|
| Genuine development in-memory before mutation | `11111` | True |
| Genuine development disk before mutation | `11111` | True |
| Genuine development in-memory after restoration | `11111` | True |
| Genuine development disk after restoration | `11111` | True |
| Synthetic dev positive control | `11111` | True |
| Synthetic strict positive control | `11111` | True |

The restored results establish that the new presence requirement preserves legitimate unavailable-EIF evidence.

### 9.6 All genuine structural-wall draws

I additionally regenerated all 24 genuine structural-wall draws and independently evaluated supplied constant predictions.

For each draw, I regenerated the study again for the fresh comparison.

| Independent check | Result |
|---|---:|
| Genuine mathematical unavailable-variance convention | **24/24** |
| Repeated study input digest equality | **24/24** |
| Canonical availability conversion | **24/24** |
| Development serializer explicit-null preservation | **24/24** |
| Sealed serializer explicit-null preservation | **24/24** |
| Fresh positive serializer comparisons | **48/48** |
| Fresh missing-key serializer comparisons | **48/48 rejected** |

No production sealed estimator, worker publication or claim acquisition occurred during these scientific checks.

The prior `P0-03` and shared `P1-03` closures remain intact.

**AUD10-M1F-P2-02 CLOSED.**

---

## 10. New secondary pre-M3 observations

### 10.1 AUD10-M1G-P2-01 — Completed-archive cleanliness is incomplete

**Severity — P2, pre-M3 hardening**

The completed-archive verifier rejects leftover staging entries.

S:4693–4699.

However, it permits an empty `.job_publication_staging` root because the rejection condition depends on a nonempty directory inventory.

| Construction | Ordinary | Prefix |
|---|---|---|
| Leftover per-job staging directory | Both verifier modes reject | Both verifier modes reject |
| Empty staging root alone | Both verifier modes accept | Both verifier modes accept |

The latter produced **4/4 accepted verifier calls**.

I also independently observed hidden installation temporary files surviving seven of the durable-write interruption experiments.

| Residual temporary-file observation | Count |
|---|---:|
| Ordinary durable-write interruptions | 3 |
| Prefix durable-write interruptions | 4 |
| Additional commitment-installation exceptions | 2 |

The recovered archives passed both verification modes despite these residual temporary files.

The prediction and job inventories correctly authenticate their declared file sets. The hidden installation temporary files fall outside those inventories.

S:358–369,5037–5059.

I established no alteration to the authenticated job or prediction contents through these residual temporary files.

**Recommended correction**

Define explicit final archive-cleanliness requirements, including how to handle empty staging roots and abandoned temporary installation copies. Perform final cleanup under parent ownership after all publishers have stopped.

The separate operational diagnostics directory should remain distinguishable from abandoned installation temporaries.

### 10.2 AUD10-M1G-P2-02 — Diagnostic-write failure can return a nonexistent path

**Severity — P2, pre-M3 hardening**

The post-commit diagnostic writer suppresses `OSError` during operational-error JSON persistence.

The worker subsequently returns `operational_error_path` unconditionally.

S:2580–2593.

I independently injected a second storage failure specifically at diagnostic persistence after the original post-commit installation exception.

| Check | Ordinary | Prefix |
|---|---|---|
| Committed publication preserved | PASS | PASS |
| Recovery and completion | PASS | PASS |
| Both verifier modes | PASS | PASS |
| Returned diagnostic path exists | **FAIL** | **FAIL** |

**2/2 constructions returned a path for a file that had not been written.**

The original publication remained recoverable, so the repaired post-commit preservation finding stays closed.

**Recommended correction**

Report whether operational diagnostics were successfully persisted. Return a usable path only when persistence succeeds, and retain the original operational failure information when secondary diagnostic storage fails.

---

## 11. Regression verification and governance

### 11.1 AST firewall

I independently enumerated top-level generator declarations and checked their direct registration and string protection.

| Check | Result |
|---|---:|
| Scientific declarations independently enumerated | 117 |
| Direct forbidden-identifier registration | **117/117** |
| Applicable string protection | **117/117** |
| Production pipeline Python files audited | **31/31** |
| AST violations | **0** |
| Registered negative firewall fixtures | PASS |

A:183–216,2960–2985. T:2379–2453.

The complete production estimator tree remains identical to the Round 9 archival tree.

### 11.2 Permanent retirement locks

I independently recomputed each of the ten retired generator source commitments against the recorded registry and archival Git objects.

I also exercised the permanent refusal path with empty law rosters.

| Check | Result |
|---|---:|
| Retired source SHA-256 commitments | **10/10 matched** |
| Exact retired registry membership | **10/10 matched** |
| Empty-roster execution guards | **10/10 rejected** |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Retired estimator executions | **0** |

L:61–86,1300–1334. `docs/swarm/round10/honesty_r10.md:108–123`.

The legacy runner also remains byte-identical to its archival version.

### 11.3 Production defaults and frozen goldens

| Commitment | Independently verified value | Result |
|---|---|---|
| Bare V35 default algorithmic configuration | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Frozen R9 default algorithmic configuration | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| Production default | `V35_BASE` | PRESERVED |
| Frozen v2 payloads | 4/4 | BIT-EXACT |

The bare V35 constructor and sealed-runner baseline factory returned identical algorithmic configuration commitments.

The four frozen v2 vectors reproduced both their independently encoded reference bytes and expected SHA-256 values.

R:1352–1391. S:110–117,2073–2107. `tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`.

### 11.4 Encoder, tokenizer and live provenance

I independently exercised live provenance capture with manifest generation enabled.

| Commitment | Recomputed SHA-256 | Result |
|---|---|---|
| Raw tokenizer JSON | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` | MATCH |
| Combined tokenizer bundle | `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` | MATCH |
| Encoder weights | `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd` | MATCH |
| Live generator | Submitted D commitment | MATCH |
| Live sealed manifest | Submitted manifest commitment | MATCH |

**5/5 live provenance checks passed.**

S:90–117,497–664. K:727–810.

### 11.5 Public-material secrecy

The disclosure review examined all nine M1f-to-M1g changed public artifacts and the wider archival-to-M1g changed public inventory.

The protected generator implementation supplied the confidential reference inventory and was excluded from the public-file target set.

| Review | Result |
|---|---:|
| M1f-to-M1g changed public files | 9 |
| Archival-to-M1g changed public files | 19 |
| Attributable protected disclosures in changed public files | **0** |
| Protected rendered-language four-gram intersections in changed public files | **0** |
| Rendered numeric context/query intersections | **0 across 36/36 draws** |
| Protected disclosures in this report | **0** |

The lexical screen produced isolated overlaps with ordinary programming identifiers and historical terminology. I reviewed the short-identifier matches and the remaining newly occurring vocabulary matches against their source contexts.

I found no attributable disclosure of protected scientific configuration through the reviewed public delta.

This is scoped negative evidence from the changed public materials, with no claim of exhaustive semantic disjointness across arbitrary external materials.

T:571–645.

### 11.6 Sealed dry-run plan

The requested command completed successfully:

`~/thisenv/bin/python3.13 scripts/swarm/run_r10_sealed_eval.py --dry-run-plan`

| Check | Result |
|---|---|
| Planned jobs | 768 |
| Exact Git HEAD | MATCH |
| Git dirty flag | False |
| Archival estimator-tree identity | MATCH |
| Generator and manifest pins | MATCH |
| Separately recomputed live generator and manifest | MATCH |
| Encoder and tokenizer commitments | MATCH |
| Production frozen-estimator authorization | **False** |
| Reason | `PENDING_M3_FREEZE_COMMIT` |
| Production sealed registry | Absent |
| Production sealed claim acquisition | None |
| Production sealed execution | None |

The dry-run's unsuccessful frozen-provenance authorization predicate is the expected pre-freeze behavior.

The ordinary dry-run captures provenance without live manifest generation. The separate live provenance experiment independently authenticated the generator and manifest commitments.

S:106–109,6097–6121,6560–6594.

**The production pre-freeze launch constraint remains effective.**

### 11.7 Governance documentation consistency

The current implementation and `docs/swarm/honesty_guard_log.md:1715` establish payload-first, marker-last cleanup.

The historical triage summary at `docs/swarm/round10/honesty_r10.md:227` describes the opposite proposed ordering.

The executable implementation follows the requested marker-last sequence. The historical description should be reconciled when the next governance record is updated.

The independent Gate 1g approval requirement remains documented at `docs/swarm/round10/honesty_r10.md:132–135`.

---

## 12. Consolidated open severity register

### 12.1 P0 — None

**0 open P0 findings.**

The two prior P0 closures remain intact.

| Prior finding | Current disposition |
|---|---|
| `P0-01` | CLOSED retained. Immutable executable mathematics and explicit registered pairwise equivalence verified. |
| `P0-03` / shared `P1-03` | CLOSED retained. Genuine unavailable-EIF representation, all-role scoring and fresh oracle consistency verified. |

No generator-law, manifest, protocol or estimator-tree modification is indicated by this audit.

### 12.2 P1 — Two M1 blockers

| ID | Status | Finding | Required acceptance evidence |
|---|---|---|---|
| **AUD10-M1E-P1-01** | **PARTIAL** | Alternate recovery branches delete unverified staging evidence. Eight independently constructed negative archives were accepted and subsequently passed both verifier modes. | Validate foreign and contradictory staging evidence on every applicable branch before deletion, including missing-commitment reconstruction and previously ledgered jobs. Preserve all passing interruption matrices. |
| **AUD10-M1G-P1-01** | **OPEN** | Concurrent workers can remove the shared staging root during another worker's directory creation. Four scheduled failures caused eight persistent recovery refusals. | Establish parent-controlled shared-root lifetime. Demonstrate successful concurrent ordinary and prefix publication, authenticated recovery where applicable, and three-variant completion through both verifier modes. |

The original `AUD10-M1F-P1-01` post-commit exception overwrite is **CLOSED**.

### 12.3 P2 — Two secondary pre-M3 findings

| ID | Status | Finding | Recommended correction |
|---|---|---|---|
| **AUD10-M1G-P2-01** | OPEN | Empty staging roots and hidden abandoned installation temporary copies can remain in accepted completed archives. | Define and enforce final archive-cleanliness requirements under parent ownership. |
| **AUD10-M1G-P2-02** | OPEN | Secondary diagnostic-storage failure can return an operational-error path that does not exist. | Explicitly report diagnostic persistence success or failure. |

Both original Audit #1f secondary findings are **CLOSED**.

| ID | Disposition |
|---|---|
| `AUD10-M1F-P2-01` | CLOSED |
| `AUD10-M1F-P2-02` | CLOSED |

The prospective M3 baseline implementation-equivalence qualification remains a separate future freeze requirement.

---

## 13. Required acceptance evidence for the next remediation pin

The remaining implementation correction can stay narrow and concentrated in the sealed publication lifecycle.

### A. Shared staging-root ownership

- Establish a stable shared staging root before concurrent publication.
- Prevent individual workers from retiring the shared root while another worker may still need it.
- Retire the root after publisher quiescence and applicable recovery reconciliation.
- Reproduce the demonstrated two-process scheduling interleaving.
- Require successful ordinary and prefix controls, complete publication and both archive verification modes.

### B. Complete remnant authentication

- Apply consistent remnant authentication to missing-commitment reconstruction.
- Apply consistent remnant authentication to previously ledgered jobs.
- Refuse contradictory publication markers and differing staged copies.
- Refuse foreign staging entries while preserving the evidence.
- Retain valid missing-commitment reconstruction and authenticated adoption.

### C. Regression preservation

The next remediation should preserve all independently established passing evidence.

| Required regression | Minimum retained result |
|---|---:|
| Individual cleanup interruptions | 13/13 |
| Post-commit exception recovery | 16/16 |
| Adjacent publication boundaries | 22/22 |
| Durable-write interruptions | 48/48 |
| Progress and turnover recovery | 52/52 |
| Negative ledger custody | 18/18 rejected |
| Population registered pairwise comparisons | 378/378 |
| Finite-draw registered pairwise comparisons | 4,536/4,536 |
| Genuine development missing-EIF scoring mutations | 48/48 rejected |
| Genuine development fresh missing-EIF comparisons | 24/24 rejected |
| Positive development scorecards | `11111`, eligible |
| Existing combined adjudicator and runner pytest | 87/87, plus new regressions |

### D. Immutable commitments

Preserve the generator, firewall, scientific protocol, manifest, live scientific commitments, archival estimator tree, historical goldens and production default.

The current evidence provides no scientific justification for modifying those artifacts.

---

## 14. Final independent disposition

Milestone 1g makes substantial progress on the two publication defects identified in Audit #1f.

Every independently exercised individual cleanup interruption now recovers. The original six installation exceptions and ten additional exception constructions preserve committed evidence and recover successfully. Both scientific and statistical P2 corrections satisfy their acceptance criteria.

The outstanding issue is the complete publication lifecycle under concurrent execution and alternate recovery states.

**A worker can remove the shared staging root while another valid worker is creating its publication directory, leaving a persistent error record that prevents recovery.** Separately, recovery can discard contradictory staging evidence before the completed-archive verifier receives it.

These findings were independently reproduced despite the passing 87-test suite and the complete passing progress, turnover, durability and individual-cleanup regression matrices.

No fitted causal performance, candidate superiority, historical fitted-regression outcome, fitted numerical learnability or production sealed performance is certified by this audit.

# **Final Gate 1g verdict — BLOCK**

| Authorization | Disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[VETO/HOLD: R10_DEV_UNLOCK]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE through M2 and M3 Pre-Freeze Audit #3** |
| Production sealed execution authorization | **NONE** |

**Outstanding M1 severity — 0 P0, 2 P1, 0 P2.**

**Separate pre-M3 hardening — 0 P0, 0 P1, 2 P2.**

**Final execution integrity — exact pinned HEAD, zero-byte archival estimator-tree diff, zero-byte immutable scientific artifact diff, zero-byte pre/post repository status, zero protected workspace changes, zero estimator fits, zero production sealed claims, zero protected report disclosures and temporary pytest cache removed.**