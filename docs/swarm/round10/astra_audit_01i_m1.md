# Astra — Round 10 Audit #1i: Milestone 1i Final Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026 · Audited HEAD `cfac77ba07f448c20e0cbccc9dbda497cc525c10`**

## Executive Gate 1i Verdict

# **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**`[R10_M1_LOCK]` withheld. `[VETO/HOLD: R10_SEALED_UNSEAL]` remains strictly active through M2 and M3 Pre-Freeze Audit #3.**

Milestone 1i closes the cross-attempt publisher-quiescence P1 and corrects every previously demonstrated surviving-marker authentication failure. All 89 registered tests passed. The immutable scientific artifacts, manifests, production estimator tree, retirement guards, numerical regressions and development adjudication remain intact.

One targeted P1 remains **PARTIAL**.

**`AUD10-M1E-P1-01` — Foreign staging evidence preservation remains incomplete.** The eight original foreign-file constructions now pass. However, an independent extension using a genuine interrupted Phase-1 publication and an additional prediction belonging to a different synthetic study demonstrated deletion of foreign evidence in **4/8** constructions. Three of those cases subsequently completed three-variant archives and passed both verifier modes.

This finding directly concerns Audit #1h §5.13 and §13B's existing acceptance requirement that foreign staging evidence survive every applicable cleanup and exception path. It occurs in three of the four specifically targeted replacement cleanup paths. I therefore retain the existing P1 classification.

The remaining completed-archive cleanliness and offline commitment-type discrepancies are classified separately as **pre-M3 hardening**. Neither independently prevents development unlock.

### Independent verification summary

| Acceptance evidence | Result |
|---|---:|
| Submitted file SHA-256 commitments | **13/13 MATCH** |
| Live scientific manifest commitments | **2/2 MATCH** |
| Normalized executable generator AST | **MATCH** |
| Combined adjudicator and sealed-runner pytest | **89/89 PASS** |
| Isolated `-k astra_m1i` | **1/1 PASS** |
| Genuine surviving-spawned-publisher parent-death schedules | **4/4 PASS** |
| Additional parent-death-signal schedules | **4/4 PASS** |
| Original concurrent scheduling controls | **4/4 PASS** |
| Standalone and interrupted-worker controls | **12/12 PASS** |
| Original alternate-branch negative remnants | **8/8 rejected and preserved** |
| Expanded reconstruction and ledgered-remnant matrix | **72/72 rejected and preserved** |
| Complete-live unledgered negative matrix | **54/54 rejected and preserved** |
| Previously accepted marker discrepancies | **16/16 rejected twice** |
| Genuine post-marker-crash manifest contradictions | **4/4 rejected twice** |
| Post-install staged mutations | **4/4 rejected and preserved** |
| Original strictly uncommitted foreign files | **8/8 preserved** |
| Extended wrong-study Phase-1 evidence preservation | **4/8 PASS — residual P1** |
| Clean matching recovery controls | **16/16 PASS** |
| Additional clean Phase-1 retries | **4/4 PASS** |
| Payload-conflict matrix | **35/35 rejected and preserved** |
| Individual cleanup interruptions | **13/13 PASS** |
| Post-commit exception recovery | **16/16 PASS** |
| Secondary diagnostic-write failures | **2/2 PASS** |
| Genuine pre-publication exception controls | **4/4 PASS** |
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
| M1 development-unlock blockers | **0** | **1** | **0** |
| Pre-M3 sealed-unseal hardening | **0** | **0** | **1** |
| **Total distinct open findings** | **0** | **1** | **1** |

No new scientific, statistical, DGP, protocol, manifest, development-adjudicator or production-estimator defect was established.

---

## 1. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `cfac77ba07f448c20e0cbccc9dbda497cc525c10` |
| M1h ancestor | `72543cea8726ac92aa4be7fb0bd68b53b2a65761` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival-to-M1i `oci/` diff | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| M1h-to-M1i requested immutable path diff | **0 bytes** |
| D / A / P / M / L / R / T / J individual content changes | **None** |
| M1h-to-M1i changed files | 6 |
| Remediation delta | 3,329 insertions, 296 deletions |
| `rmtree` occurrences in S | **0** |
| `shutil` occurrences in S | **0** |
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
| `/tmp/pytest_astra_r10_m1i` | Removed, absence verified |
| Independent temporary audit directory | Removed, absence verified |

The independently recomputed working-tree provenance commitment is

`1697b1c27aa07bfea9fa8daa2efb4959f0c56042ee80d8f9709ccd6c013f371b`

The Audit #1h report independently reproduced SHA-256

`10ed4d70eda695b981bb3bf8685a036c8c85f93a82b2e6ddcb8f2c62d6b291e8`

### 1.1 Execution methodology

I reviewed Audit #1h, the six-file remediation delta, the current publication and recovery implementation, the governance records and the registered regression tests.

The independent custody experiments exercised the production claim, locking, publication, installation, ledger, recovery, cleanup and verification functions against disposable synthetic archives.

The experiments used supplied predictions and synthetic studies. The production estimator factory was replaced in worker experiments with a prediction provider that returns preconstructed objects. No causal estimator learned parameters or performed a fit.

The three-variant archive experiments used the repository's mock prediction, oracle, evaluator and scorer fixtures. The independent harness supplied the scheduling, interruption, mutation, evidence-preservation and recovery logic.

The parent-death experiments used genuine operating-system processes and `ProcessPoolExecutor` with `multiprocessing.get_context("spawn")`. Separate controls exercised surviving publishers and the production Linux parent-death-signal mechanism.

The scientific numerical battery was executed only through its non-fitting portion at T:1798. The fitted model battery beginning at T:1809 was excluded.

An initial archive-cleanliness harness assertion included the modification time of the operational-diagnostic directory itself. The experiment deliberately created and removed test files in that directory. I corrected the assertion to track the legitimate diagnostic file and claim receipt individually, then reran the complete cleanliness matrix successfully.

All disposable audit files were confined to `/tmp`.

### 1.2 Registered test execution

| Execution | Result | Elapsed |
|---|---:|---:|
| Combined adjudicator and sealed-runner pytest | **89 passed** | 464.82 s |
| Isolated `-k astra_m1i` | **1 passed, 88 deselected** | 95.50 s |
| Sealed dry-run plan | **PASS** | — |

Every pytest invocation used `-o cache_dir=/tmp/pytest_astra_r10_m1i` with a separate temporary test directory.

The combined suite and isolated selection are fully green.

---

## 2. Artifact and manifest commitments

### 2.1 SHA-256 registry and citation key

I independently hashed the working-tree files and checked equality with their pinned Git blobs. For the eight immutable artifacts, I additionally established direct equality with the corresponding M1h blobs.

The following reference letters identify repository-relative files throughout this report.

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
| S | `scripts/swarm/run_r10_sealed_eval.py` | `a08aa2959a9c4b3227f5de4e03ffe9399f853ab77e169f41f768eeda59e67880` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `229546bad5fd269cc614d04e492c13fb04e2d78cd6b4a2fa000fc5450e6352b9` | MATCH |
| H | `docs/swarm/round10/honesty_r10.md` | `12d0e117da593888959e316d1752782534560a211900b6a4a1accede66c9b73d` | MATCH |
| G | `docs/swarm/honesty_guard_log.md` | `2324ef0d5d8ad8d0e764d259413927ea78878bb027991fdb929c02cfea0ccfb3` | MATCH |
| E | `docs/swarm/round10/astra_audit_01h_m1.md` | `10ed4d70eda695b981bb3bf8685a036c8c85f93a82b2e6ddcb8f2c62d6b291e8` | MATCH |

**13/13 submitted file commitments match.**

The sixth changed file, `docs/swarm/round10/internal_audit_01_m1.md`, independently reproduced SHA-256

`98cdb37d3a07ea98412a7e05364f0138ac8e30fa5424bdf89a5cf855def2db8d`

### 2.2 Remediation-delta scope

| Changed file | Insertions | Deletions |
|---|---:|---:|
| G | 35 | 0 |
| E | 1,476 | 0 |
| H | 28 | 14 |
| `docs/swarm/round10/internal_audit_01_m1.md` | 47 | 0 |
| S | 878 | 281 |
| K | 865 | 1 |
| **Total** | **3,329** | **296** |

The executable delta is confined to S and K. Four governance or audit documents account for the remaining changes.

**Scope preservation — PASS.**

### 2.3 Live scientific manifests

I independently serialized each returned manifest after removing its self-reported digest, using sorted canonical JSON, compact separators and prohibited nonfinite JSON numbers.

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Both recomputed results equal their returned manifest commitments.

The registered manifest coverage, balance and scientific separation checks also passed.

D:4266–4316. T:399–480.

### 2.4 Normalized executable generator AST

I independently parsed the M1h and M1i generator Git blobs under Python 3.13.7, removed only the `_eval_numeric_law` documentation-string node and computed SHA-256 over the resulting AST dumps.

| Check | Result |
|---|---|
| M1h normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| M1i normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| Normalized executable AST equality | **Exact** |
| Generator source delta | **0 bytes** |
| Scientific manifest drift | **None** |

**Artifact and manifest commitment verdict — 15/15 PASS, with exact normalized executable AST preservation.**

---

## 3. Complete three-item Audit #1h remediation disposition matrix

| Finding | Severity | Disposition | Quantitative independent evidence |
|---|---|---|---|
| **AUD10-M1G-P1-01** | P1 | **CLOSED** | Four genuine surviving-publisher parent-death schedules refused recovery, cleanup, adoption and finalization while the publisher was active. All four preserved staging, active temporary files and committed siblings, then completed through both verifier modes. Four additional Linux parent-death-signal schedules passed. Same-attempt concurrency 4/4 and standalone/interrupted controls 12/12 passed. S:460–595,609–639,792–825,2125–2126,3076–3085,4327–4351,5092–5097,5258–5262,7545–7557. K:5343–5854. |
| **AUD10-M1E-P1-01** | P1 | **PARTIAL** | All 16 previously accepted marker discrepancies, four genuine interrupted-marker contradictions, four post-install mutations, 72 reconstruction/ledgered negatives, 35 payload conflicts and eight original foreign-file constructions now satisfy their requested contracts. Zero recursive deletion sites remain. Extended wrong-study staging evidence was nevertheless deleted in 4/8 constructions across parent adoption, resumed-worker and exception cleanup. Three affected archives subsequently passed both verifier modes. S:1593–1737,1740–1846,1951–2068,2155–2166,2533–2580,3394–3404,3650–3663,4666–4678. E:649–670,1350,1398. |
| **AUD10-M1G-P2-01** | P2 | **PARTIAL** | Original visible root temporary 4/4 rejected, hidden temporaries 56/56 rejected, empty staging 4/4 rejected, leftover lock 4/4 rejected, missing commitments 4/4 rejected with registry and 4/4 offline. Automatic quiescent finalization and receipt documentation corrected. Extended visible root temporary suffixes accepted 8/8. Offline individual commitment Boolean-to-integer substitutions accepted 4/4. S:185,598–657,671–681,792–825,1580,5934,6293–6311,6395–6407. K:6136–6194. |

**Disposition summary — one CLOSED, two PARTIAL, zero unchanged OPEN among the three submitted findings.**

### 3.1 Governance reconciliation

H:227 continues to describe payload-first, marker-last cleanup and per-job directory retirement.

The statement agrees with S:1709–1737.

H:254–259 and G:1780–1793 accurately record the prior external audit's withdrawal of M1h approval and the renewed M1i acceptance requirements.

No reopening of the historical documentation discrepancy is warranted.

---

## 4. AUD10-M1G-P1-01 — Cross-attempt publisher quiescence

**Disposition — CLOSED**

### 4.1 Publisher-lifetime shared ownership

S:183 introduces the archive-scoped `.publisher_quiescence.lock`.

S:482–523 implements the shared publisher guard using non-blocking `fcntl.flock` and verifies that the locked descriptor and current pathname identify the same device and inode.

The production worker acquires this guard before entering the worker body at S:3076–3085.

The direct publication helper independently acquires the shared guard at S:2125–2126.

The resulting shared ownership covers:

- Worker-side recovery.
- Supplied-prediction processing.
- Phase-1 staging.
- Publication-marker creation.
- Live installation.
- Ordered staging retirement.
- Worker exception handling.

The shared lock is released in the guard's `finally` block.

### 4.2 Parent-owned exclusive recovery

S:525–595 provides the corresponding non-blocking exclusive guard.

The guard supports nested acquisition by the parent process and tracks the retained descriptor and nesting depth.

| Parent operation | Exclusive protection | Citation |
|---|---|---|
| Interrupted claim recovery | PASS | S:5092–5097,5258–5262 |
| Progress-anchor reconciliation and nonce turnover | PASS | S:5099–5258 |
| Synchronous checkpoint adoption | PASS | S:4327–4351 |
| Abandoned installation temporary cleanup | PASS | S:598–639 |
| Shared staging-root setup before the pool | PASS | S:7545–7548 |
| Pre-scoring archive finalization | PASS | S:792–825 |
| Successful lockfile retirement | PASS | S:577–595 |

The exclusive guard acquires the lock before recovery modifies the progress anchors or begins temporary cleanup.

The finalizer removes the lockfile while its exclusive descriptor remains locked.

### 4.3 Defensive Linux parent-death signaling

S:460–478 installs the best-effort Linux parent-death signal and checks the expected parent PID.

The worker entry point repeats the parent-death setup at S:3078.

Production task construction propagates the parent PID at S:7452 and S:7477. The process-pool initializer is configured at S:7550–7555.

The shared/exclusive lock remains the principal independently tested protection when a publisher survives its parent.

### 4.4 Genuine spawned-worker abrupt-parent-death experiments

I independently constructed synthetic claims containing an already committed sibling and a separate uncommitted staging directory.

A genuine spawned pool worker paused at each of the two Audit #1h boundaries. Its claim-owning parent terminated using `os._exit(137)` without shutting down the pool.

To exercise the lock independently, the surviving-publisher experiments deliberately omitted the optional parent-death signal.

| Schedule | Recovery while active | Staging preserved | Active temp preserved | Recovery after release |
|---|---|---|---|---|
| Ordinary, after shared-root check | REFUSED | Yes | N/A | PASS |
| Prefix, after shared-root check | REFUSED | Yes | N/A | PASS |
| Ordinary, before first live replacement | REFUSED | Yes | Yes | PASS |
| Prefix, before first live replacement | REFUSED | Yes | Yes | PASS |

Each surviving publisher remained active during independent attempts to invoke all four protected parent operations.

| Protected operation | Fail-closed refusals |
|---|---:|
| Interrupted claim acquisition | 4/4 |
| Direct abandoned-temp cleanup | 4/4 |
| Direct pre-scoring finalization | 4/4 |
| Direct synchronous adoption | 4/4 |
| **Total** | **16/16** |

All 16 operations raised `SealedExecutionError` identifying active publication.

The before-and-after comparisons included archive and synthetic external-registry inventories, file contents, inodes and modification times.

**No active publisher evidence, progress anchor, uncommitted staging entry or active installation temporary was modified during these refusals.**

After the paused publishers finished, the recovery owner acquired each claim and authenticated the completed publications.

| Post-quiescence acceptance criterion | Result |
|---|---:|
| Original publisher completed successfully | **4/4** |
| Original publication nonce preserved | **4/4** |
| Committed sibling preserved | **4/4** |
| Existing sibling artifacts preserved | **12/12** |
| Original committed work repeated | **0** |
| Clean three-variant completion | **4/4** |
| Structural verification | **4/4** |
| Full mock-oracle verification | **4/4** |
| Residual staging roots | **0** |
| Residual publisher lockfiles | **0** |

The specific Audit #1h §4.5 and §4.7 failures no longer reproduce.

### 4.5 Production parent-death-signal controls

I repeated the four schedules with the production pool initializer and expected-parent-PID propagation enabled.

All four workers terminated following parent death.

| Schedule | Expected recovery action | Result |
|---|---|---|
| Ordinary, pre-publication | Authorized fresh synthetic retry | PASS |
| Prefix, pre-publication | Authorized fresh synthetic retry | PASS |
| Ordinary, active live installation | Adopt committed publication | PASS |
| Prefix, active live installation | Adopt committed publication | PASS |

All four retained their committed siblings, completed the three-variant archives and passed both verifier modes.

No permanent pre-publication error record resulted from the original parent-death race.

### 4.6 Original same-attempt scheduling controls

I independently executed the original deterministic two-worker scheduling experiment.

Worker 1 paused immediately after the shared staging-root check. Worker 2 published its sibling and completed per-job cleanup before Worker 1 continued.

| Schedule | Ordinary | Prefix |
|---|---|---|
| Shared root initially absent | PASS | PASS |
| Shared root pre-created | PASS | PASS |
| Shared root retained during sibling cleanup | PASS | PASS |
| Resumed worker publication | PASS | PASS |
| Sibling evidence preserved | PASS | PASS |
| Structural verification | PASS | PASS |
| Full verification | PASS | PASS |

**4/4 schedules passed, preserving all 12 sibling artifacts.**

### 4.7 Standalone and interrupted-worker controls

| Construction | Ordinary | Prefix |
|---|---|---|
| Standalone resumed worker, absent root | PASS | PASS |
| Standalone resumed worker, pre-created root | PASS | PASS |
| Termination after root check, no sibling | PASS | PASS |
| Termination after root check, completed sibling | PASS | PASS |
| Termination after job-directory creation, no sibling | PASS | PASS |
| Termination after job-directory creation, committed staged sibling | PASS | PASS |

All **12/12** controls completed three-variant archives and passed both verifier modes.

### 4.8 Final disposition

The remediation establishes the required cross-attempt exclusion for all independently exercised parent-death and concurrent scheduling boundaries.

The original publisher-lifecycle failures, including premature active-temp removal, are corrected.

**AUD10-M1G-P1-01 CLOSED.**

---

## 5. AUD10-M1E-P1-01 — Marker authentication and staging evidence preservation

**Disposition — PARTIAL, M1 BLOCKER**

### 5.1 Unified strict publication-marker authentication

The new `_validate_publication_bundle_doc` at S:1593–1649 validates:

- Regular-file status and symbolic-link exclusion.
- Applicable previously captured marker-file SHA-256.
- JSON object structure.
- Exact expected field inventory.
- Canonical staging timestamp.
- Strict integer fields.
- Finite runtime representation and the declared numerical comparison tolerance.
- Expected identity, provenance and payload commitments.

The centralized expected-field builder at S:1848–1902 includes the scientific manifest commitment, study identity, runtime, claim identity and relevant payload commitments.

The surviving-marker recovery path now explicitly builds and validates the complete expected marker before installation at S:2533–2580.

Additional job and commitment consistency checks appear at S:2415–2463.

The correction applies to both parent and worker recovery.

### 5.2 Complete-live unledgered surviving-marker matrix

I independently created authentic synthetic publications with complete live evidence and surviving staging markers.

Each negative construction was recovered through a separate parent or worker route. After the first refusal, I interrupted and reacquired the synthetic claim and repeated recovery against the retained evidence.

| Previously accepted discrepancy | Parent ordinary | Parent prefix | Worker ordinary | Worker prefix |
|---|---|---|---|---|
| Contradictory `manifest_sha256` | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Contradictory `study_id` | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Contradictory `runtime_sec` | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Unknown additional marker field | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |

| Acceptance criterion | Result |
|---|---:|
| Previously failing constructions rejected | **16/16** |
| Repeat recovery refusals | **16/16** |
| Required refusal observations | **32/32** |
| Contradictory evidence preserved | **16/16** |
| Unexpected live-artifact changes | **0** |

The wider complete-live unledgered matrix also passed.

| Recovery route | Previously failing cases | Other negative cases | Total rejected twice |
|---|---:|---:|---:|
| Parent | 8 | 19 | **27/27** |
| Worker | 8 | 19 | **27/27** |
| **Total** | **16** | **38** | **54/54** |

**The Audit #1h §5.6 surviving-marker discrepancy is corrected.**

### 5.3 Genuine interrupted-publication manifest contradictions

The registered M1i regression uses an injected exception immediately after marker commitment at K:5955–5956.

I independently repeated the experiment using actual child-process termination at that boundary.

The child terminated immediately after durable publication-marker creation, before any live installation.

I confirmed that the marker existed and the live artifact inventory was empty. I then changed only the marker's manifest commitment.

| Recovery route | Ordinary | Prefix |
|---|---|---|
| Parent synchronous adoption | REJECT ×2 | REJECT ×2 |
| Worker recovery | REJECT ×2 | REJECT ×2 |

All **4/4** genuine interrupted-publication constructions were refused twice.

All conflicting evidence remained intact. No live artifact was installed during the refusals.

**The Audit #1h §5.7 failure is corrected.**

### 5.4 Post-install staged byte verification

S:2040–2045 verifies every installed live destination against the publication commitments.

S:2047–2068 revalidates the present staging inventory and binds the expected payload and marker commitments to ordered cleanup.

S:1683–1707 performs a complete pre-deletion validation pass. S:1709–1735 repeats the applicable checks immediately before individual retirement.

I injected staging discrepancies immediately upon entry to ordered cleanup, after the final live installation and initial staging validation.

| Injected discrepancy | Ordinary | Prefix |
|---|---|---|
| Altered marker manifest | REJECT | REJECT |
| Altered staged job bytes | REJECT | REJECT |

**4/4 post-install mutations failed closed with conflicting evidence preserved.**

All four were also rejected during subsequent recovery attempts.

The previously demonstrated post-install discrepancy is corrected.

### 5.5 Original alternate-branch negative remnants

| Invalid remnant | Ordinary | Prefix |
|---|---|---|
| Foreign file during missing-commitment reconstruction | REJECT ×2 | REJECT ×2 |
| Differing staged job during missing-commitment reconstruction | REJECT ×2 | REJECT ×2 |
| Foreign file for previously ledgered job | REJECT ×2 | REJECT ×2 |
| Ledgered marker contradicting prediction SHA-256 | REJECT ×2 | REJECT ×2 |

**8/8 original constructions rejected twice, preserving all remaining evidence.**

The missing-commitment cases retained the absence of the uncreated commitment file after refusal.

S:2704–2820,3167–3260,4387–4519.

### 5.6 Expanded reconstruction and ledgered-remnant matrix

| Recovery branch | Negative constructions | Rejected twice and preserved |
|---|---:|---:|
| Parent missing-commitment reconstruction | 9 | **9/9** |
| Worker missing-commitment reconstruction | 9 | **9/9** |
| Parent previously ledgered job | 27 | **27/27** |
| Worker previously ledgered job | 27 | **27/27** |
| **Total** | **72** | **72/72** |

Together with the 54 complete-live unledgered negatives, the independent expanded remnant matrix produced **126/126 successful negative constructions**.

The 16 formerly accepted surviving-marker cases are included in that total.

### 5.7 Payload-conflict matrix

I repeated the established payload-conflict constructions across the full prediction, applicable prefix prediction, job JSON and individual commitment JSON.

| Construction | Ordinary | Prefix |
|---|---:|---:|
| Live copy differs from surviving marker | 3/3 rejected | 4/4 rejected |
| Staged copy differs alongside correct live copy | 3/3 rejected | 4/4 rejected |
| Both staged and live copies absent | 3/3 rejected | 4/4 rejected |
| Live mismatch after staged payloads removed | 3/3 rejected | 4/4 rejected |
| Live absence after staged payloads removed | 3/3 rejected | 4/4 rejected |
| **Total** | **15/15** | **20/20** |

All **35/35** constructions were refused again on repeat recovery.

The remaining staging and live evidence was preserved.

S:2388–2409,2478–2531.

### 5.8 Clean positive controls

| Recovery construction | Parent | Worker |
|---|---:|---:|
| Missing commitment, no remnant | 2/2 | 2/2 |
| Missing commitment, matching staged copies | 2/2 | 2/2 |
| Ledgered job, matching marker and copies | 2/2 | 2/2 |
| Complete unledgered job, matching marker and copies | 2/2 | 2/2 |
| **Total** | **8/8** | **8/8** |

All **16/16** controls completed three-variant archives and passed both verifier modes.

Four additional legitimate uncommitted Phase-1 recovery controls passed through parent and standalone worker recovery.

**20/20 independent clean recovery controls passed.**

### 5.9 Complete destructive-call inventory

I independently enumerated the filesystem deletion calls through source inspection and AST traversal.

S contains **10 `os.unlink` calls, 4 `os.rmdir` calls, 0 `rmtree` occurrences and 0 `shutil` occurrences**.

| Location | Operation | Audit assessment |
|---|---|---|
| S:341 | Unlink failed durable JSON temporary | Own-temporary exception cleanup |
| S:391 | Unlink failed live installation temporary | Own-temporary exception cleanup |
| S:447 | Unlink failed ordinary JSON temporary | Own-temporary exception cleanup |
| S:587 | Remove quiescence lockfile | Successful exclusive parent finalization |
| S:634 | Remove abandoned installation temporary | Exclusive parent guard and recognized regular-file check |
| S:816 | Remove empty shared staging root | Exclusive parent finalization |
| S:1463 | Unlink failed prediction temporary | Own-temporary exception cleanup |
| S:1718 | Remove authenticated staged payload | Prechecked and individually rechecked |
| S:1734 | Remove publication marker | Marker-last authenticated retirement |
| S:1736 | Remove empty committed per-job directory | Per-job ownership retained |
| S:1842 | Remove recognized uncommitted staging files | **Residual foreign-study recognition discrepancy** |
| S:1844 | Remove empty uncommitted per-job directory | Follows recognition at S:1821–1842 |
| S:4681 | Remove empty shared staging root during adoption | Exclusive parent recovery |
| S:7640 | Unlink failed aggregate commitments temporary | Own-temporary exception cleanup |

The recursive deletion mechanism has been removed completely.

The remaining issue concerns the accuracy of the replacement recognition policy.

### 5.10 Original strictly uncommitted foreign-file constructions

S:1797–1846 implements bounded, non-recursive cleanup.

The helper inventories entries before deletion and rejects unexpected file types and unrecognized filenames.

I independently exercised all four replacement callers using both ordinary and prefix synthetic jobs.

| Execution path | Ordinary | Prefix |
|---|---|---|
| Direct publication helper | REFUSED, preserved | REFUSED, preserved |
| Standalone resumed worker | REFUSED, preserved | REFUSED, preserved |
| Pre-publication exception cleanup | Structured error, preserved | Structured error, preserved |
| Parent synchronous adoption | REFUSED, preserved | REFUSED, preserved |

**8/8 original foreign-file constructions preserved the foreign evidence.**

The direct, worker-resume and parent constructions also retained the recognized staging evidence present alongside the foreign file.

The exception handlers retained their required structured pre-publication error accounting.

S:2155–2166,3394–3404,3650–3663,4666–4678. K:6048–6110.

### 5.11 Remaining defect — Recognition of a different study's prediction

**Independent finding within the existing `AUD10-M1E-P1-01` acceptance requirement.**

The replacement recognition helper documents that it recognizes only exact Phase-1 filenames that the publication function can create.

S:1740–1751.

When the caller supplies a study identity, the helper constructs the corresponding exact prediction filename.

S:1758–1764.

When that identity is absent, the fallback permits a broader study-name component.

S:1765–1772.

The same distinction applies to the prefix prediction at S:1778–1793.

The replacement callers provide different amounts of identity information.

| Caller | Full-study identity supplied | Prefix-study identity supplied |
|---|---|---|
| Direct publication, S:2157–2166 | Yes | Yes when applicable |
| Standalone resumed worker, S:3396–3404 | Yes | No |
| Pre-publication exception cleanup, S:3652–3660 | Yes | No |
| Parent synchronous adoption, S:4670–4677 | No | No |

The worker already establishes the applicable prefix-study identity during normal publication at S:3444–3455.

The parent recovery resolver currently supplies a study digest at S:7515–7523. The uncommitted-cleanup branch does not establish the applicable study filename identity before destructive cleanup.

### 5.12 Independent wrong-study evidence experiment

I constructed production-format synthetic prediction artifacts using the runner's registered prediction writer.

The initial experiment placed a prediction belonging to a different synthetic study in an otherwise uncommitted per-job directory.

The different-study evidence was preserved in four constructions and deleted in four.

I then repeated the experiment with a stronger control using a genuine Phase-1 interruption.

1. Create an isolated synthetic claim.
2. Begin ordinary or prefix publication.
3. Terminate the publishing child immediately after the applicable genuine prediction artifact is written.
4. Confirm that the publication marker and live installation inventory are absent.
5. Retain all genuine interrupted staging files.
6. Add a separate valid-format prediction belonging to a different synthetic study.
7. Exercise each applicable cleanup route.
8. Compare the foreign and legitimate staging snapshots and, where publication proceeded, complete the three-variant archive through both verifier modes.

The additional prediction was distinct from the genuine interrupted study's prediction. The directory therefore contained two different study identities for the same applicable prediction role.

| Cleanup route | Ordinary different-study evidence | Prefix different-study evidence |
|---|---|---|
| Direct publication helper | REFUSED twice, preserved | REFUSED twice, preserved |
| Standalone resumed worker | REFUSED twice, preserved | **DELETED** |
| Pre-publication exception cleanup | Preserved | **DELETED** |
| Parent synchronous adoption | **DELETED** | **DELETED** |

| Independent acceptance criterion | Result |
|---|---:|
| Foreign evidence preservation | **4/8** |
| Foreign evidence deleted | **4/8** |
| Affected parent recovery constructions | **2/2** |
| Affected resumed-worker prefix construction | **1/1** |
| Affected exception-handler prefix construction | **1/1** |
| Affected non-exception archives completed | **3/3** |
| Structural verification of those completed archives | **3/3 PASS** |
| Full verification of those completed archives | **3/3 PASS** |

The parallel clean controls containing only genuine Phase-1 staging evidence completed successfully in every applicable non-exception route. Both clean exception-handler controls retained their structured error behavior.

The independent initial construction and the genuine interrupted-publication extension produced the same pattern of evidence loss.

### 5.13 Severity and scope assessment

This experiment establishes a narrower residual defect than the original recursive-deletion implementation.

It does not establish loss of an externally ledgered prediction, a substituted scientific result, an incorrect causal estimate or a cryptographic primitive failure.

It does establish deletion of unexpected evidence before the archive reaches verification.

The applicable prior acceptance requirements are explicit.

- E:649 identifies foreign-evidence preservation as the deficiency in the strictly uncommitted demonstrations.
- E:670 requires bounded authenticated cleanup that preserves unexpected evidence.
- E:1350 incorporates foreign and contradictory evidence preservation into `AUD10-M1E-P1-01`.
- E:1398 requires foreign staging evidence to survive every applicable cleanup and exception path.
- H:257 and G:1787 retain this requirement in the M1i remediation checklist.

The different-study construction exercises the same three replacement cleanup paths and the same foreign-evidence preservation requirement.

Consequently, I cannot certify complete closure of the targeted P1.

I would classify a separate prospective improvement to future sealed performance, scoring, process scheduling or an unrelated recovery boundary under pre-M3 hardening, consistent with the requested scope separation. The demonstrated residual directly concerns the existing targeted correctness requirement.

### 5.14 Required correction

The next remediation can remain concentrated in S and K.

1. Establish the expected full-study and applicable prefix-study identities before destructive Phase-1 cleanup.
2. Apply a consistent recognized-file policy across direct publication, resumed workers, exception cleanup and parent adoption.
3. Require preservation and refusal when the staging inventory contains a prediction belonging to a different study or multiple incompatible predictions for the same role.
4. Preserve the current validate-before-delete behavior.
5. Retain legitimate Phase-1 recovery, including partially written production temporaries.
6. Add the ordinary and prefix interrupted-publication constructions from §5.12 to the mandatory regression suite.

The existing scientific benchmark, production estimator tree, protocol and development adjudication require no modification to address this finding.

**AUD10-M1E-P1-01 PARTIAL.**

---

## 6. AUD10-M1G-P2-01 — Completed-archive cleanliness and offline commitment bijection

**Disposition — PARTIAL, secondary pre-M3 hardening**

### 6.1 Original visible and hidden temporary-file inventory

S:642–644 introduces `_is_temp_like_filename`.

S:671–681 applies the root-level inventory check. S:683–789 applies the artifact-directory checks.

I independently introduced two hidden installation temporary filename forms into seven locations for completed ordinary and prefix archives. Each mutation was independently verified with both verifier modes.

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

The original visible root-level temporary construction was rejected **4/4**, correcting Audit #1h §6.3.

The additional visible temporary checks in the six applicable artifact directories were rejected **24/24**.

The separate terminal `.tmp` root filename control was rejected **4/4**.

### 6.2 Staging-root and quiescence-lock inventory

| Construction | Structural | Full |
|---|---:|---:|
| Empty staging root, ordinary | REJECT | REJECT |
| Empty staging root, prefix | REJECT | REJECT |
| Publisher lockfile, ordinary | REJECT | REJECT |
| Publisher lockfile, prefix | REJECT | REJECT |

**4/4 empty-root checks and 4/4 leftover-lockfile checks rejected.**

S:659–681,5934.

### 6.3 Remaining visible temporary-file discrepancy

The current helper at S:642–644 recognizes names ending in `.tmp` and names containing `.tmp.`.

The requested policy and the governance checklist describe the broader `*.tmp*` inventory.

I independently tested two additional visible temporary suffix forms at the archive root.

| Visible root suffix | Ordinary structural | Ordinary full | Prefix structural | Prefix full |
|---|---|---|---|---|
| `.tmp123` | ACCEPT | ACCEPT | ACCEPT | ACCEPT |
| `.tmp~` | ACCEPT | ACCEPT | ACCEPT | ACCEPT |

**8/8 additional root-level temporary constructions were accepted.**

The passing original visible-temp regressions therefore establish coverage of the particular supported forms. The complete requested wildcard policy remains incomplete.

The production writers use more specific hidden temporary-file forms. All independently executed production-style durable-write interruption controls recovered without residual archive temporaries.

This discrepancy remains secondary pre-M3 hardening.

### 6.4 Prediction and individual commitment inventories

S:6293–6311 now requires the individual commitment directory and exact equality between actual and expected commitment filenames.

S:6395–6407 additionally compares the individual commitment document with the corresponding aggregate commitment entry.

I independently tested completed ordinary and prefix archives using both verifier modes.

| Construction | Verifier calls | Result |
|---|---:|---|
| Extra prefix prediction | 4 | **4/4 REJECT** |
| Missing required prefix prediction | 2 | **2/2 REJECT** |
| Extra individual commitment, registry available | 4 | **4/4 REJECT** |
| Extra individual commitment, registry unavailable | 4 | **4/4 REJECT** |
| Missing individual commitment, registry available | 4 | **4/4 REJECT** |
| Missing individual commitment, pinned offline | 4 | **4/4 REJECT** |
| Different individual commitment study identity, pinned offline | 4 | **4/4 REJECT** |

All restored archives passed both registry-backed and pinned-offline verification.

**The Audit #1h missing-individual-commitment discrepancy is corrected.**

### 6.5 Residual offline commitment-type equality discrepancy

The commitment writer explicitly emits `abstained` as a Boolean at S:1580.

The recovery reconstruction code distinguishes Boolean identity from integer identity at S:2750–2765.

The completed-archive verifier compares decoded individual and aggregate commitment mappings using ordinary Python equality at S:6402–6404.

Python Boolean values compare equal to corresponding integer values under ordinary equality.

I independently changed only an individual synthetic commitment's Boolean representation to its corresponding integer representation. The aggregate commitments and pinned receipt remained unchanged.

| Verification path | Ordinary | Prefix |
|---|---|---|
| Registry-backed structural | REJECT | REJECT |
| Registry-backed full | REJECT | REJECT |
| Pinned offline structural | **ACCEPT** | **ACCEPT** |
| Pinned offline full | **ACCEPT** | **ACCEPT** |

Registry-backed verification rejected all **4/4** altered documents through the authenticated individual-file SHA-256 check.

Pinned offline verification accepted all **4/4** altered documents.

The independent missing-file and genuinely different-value protections remain effective.

The residual concerns exact JSON field-type equality in portable verification. The M1 development adjudicator and sealed launch block are unaffected.

I consolidate this discrepancy with the existing archive-inventory P2 to avoid double counting closely related completed-archive requirements.

### 6.6 Quiescent abandoned-temporary cleanup

I independently introduced production-shaped abandoned installation temporaries into all seven locations at three different cleanup points.

| Cleanup point | Ordinary | Prefix |
|---|---:|---:|
| Interrupted claim acquisition | 7/7 removed | 7/7 removed |
| Parent synchronous adoption | 7/7 removed | 7/7 removed |
| Pre-scoring finalization | 7/7 removed | 7/7 removed |
| **Total** | **21/21** | **21/21** |

**42/42 abandoned installation temporaries were removed.**

For the pre-scoring finalizer, I additionally attempted to obtain an independent non-blocking shared lock immediately before each temporary unlink and the final lockfile unlink.

| Exclusive ownership observation | Result |
|---|---:|
| Temporary removal protected by exclusive lock | **14/14** |
| Final lockfile removal protected by exclusive lock | **2/2** |
| Total protected unlink observations | **16/16** |

Every independent shared-lock attempt was blocked while the parent performed the protected removal.

The legitimate operational diagnostic and canonical receipt retained their content, inode and modification-time snapshots through the finalizer.

S:598–639,792–825.

**The automatic pre-scoring cleanup correction is effective.**

### 6.7 Claim receipt and supplementary diagnostics

The executable receipt constant has moved to S:185 in M1i.

It remains `one_shot_execution_claim.json`.

The cleanup and cleanliness documentation at S:603–604 and S:656–657 now uses that exact filename.

The verifier explicitly permits legitimate `operational_errors/*.error.json` files at S:771–789.

The original receipt documentation discrepancy is corrected.

### 6.8 Required pre-M3 correction

Before production sealed authorization:

- Complete the visible temporary-file policy across the requested wildcard forms.
- Enforce type-preserving individual-to-aggregate commitment equality during pinned offline verification.
- Retain the corrected unconditional commitment filename inventory.
- Retain exclusive-lock protection for abandoned-temp cleanup and final lockfile removal.
- Preserve legitimate receipts and supplementary diagnostics.

These remaining corrections belong to the **pre-M3 sealed-unseal register**.

**AUD10-M1G-P2-01 PARTIAL.**

---

## 7. Publication, durability and diagnostic regression preservation

### 7.1 Individual staging-cleanup interruptions

Each independent child terminated at its selected actual filesystem boundary using `os._exit(137)`.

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

| Acceptance criterion | Result |
|---|---:|
| Actual child exit status 137 | **13/13** |
| Original publication adopted | **13/13** |
| Fresh candidate prediction work during recovery | **0/13** |
| Previously installed ordinary artifacts preserved | **18/18** |
| Previously installed prefix artifacts preserved | **28/28** |
| Combined installed artifacts preserved | **46/46** |
| Clean three-variant completion | **13/13** |
| Structural verification | **13/13** |
| Full verification | **13/13** |

**26/26 required verifier calls passed.**

S:1652–1737,1979–2068.

### 7.2 Post-commit exception recovery

I independently exercised eight exception locations for each job type.

| Exception location | Ordinary | Prefix |
|---|---|---|
| Before first live prediction installation | PASS | PASS |
| Before individual commitment installation | PASS | PASS |
| Immediately after final commitment installation | PASS | PASS |
| After first staged payload unlink | PASS | PASS |
| After publication-marker unlink | PASS | PASS |
| After per-job directory removal | PASS | PASS |
| After completed staging cleanup | PASS | PASS |
| After final commitment temporary synchronization, before replacement | PASS | PASS |

All 16 retained successful publication evidence and returned the correct post-commit error classification.

| Acceptance criterion | Result |
|---|---:|
| Post-commit exception recovery | **16/16** |
| Previously installed ordinary artifacts preserved | **19/19** |
| Previously installed prefix artifacts preserved | **26/26** |
| Combined installed artifacts preserved | **45/45** |
| Existing returned operational diagnostic path | **16/16** |
| Diagnostic persistence reported accurately | **16/16** |
| Clean three-variant completion | **16/16** |
| Structural verification | **16/16** |
| Full verification | **16/16** |

**32/32 required verifier calls passed.**

The prior `AUD10-M1F-P1-01` post-commit overwrite closure remains intact.

### 7.3 Secondary diagnostic-write failure

**AUD10-M1G-P2-02 CLOSED retained.**

S:3617–3649 retains explicit primary and secondary failure accounting.

I independently injected a primary commitment-installation exception and a secondary `OSError` during operational-diagnostic replacement.

| Acceptance criterion | Ordinary | Prefix |
|---|---|---|
| Original publication preserved | PASS | PASS |
| Original operational failure retained | PASS | PASS |
| Post-commit classification | PASS | PASS |
| `operational_error_persisted=False` | PASS | PASS |
| `operational_error_path=None` | PASS | PASS |
| Secondary persistence error populated | PASS | PASS |
| Authenticated recovery | PASS | PASS |
| Three-variant completion | PASS | PASS |
| Both verifier modes | PASS | PASS |

**2/2 secondary diagnostic-storage failure controls passed.**

### 7.4 Genuine pre-publication exception controls

| Failure location | Ordinary | Prefix |
|---|---|---|
| Before first staged prediction write | PASS | PASS |
| Before publication-marker replacement | PASS | PASS |

All four retained:

- A structured live job error.
- `error_phase="pre_publication"`.
- `committed_publication_preserved=False`.
- Absence of an incorrectly represented successful commitment.

**4/4 PASS.**

### 7.5 Adjacent publication-boundary matrix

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

The matrix produced 11 authorized synthetic pre-commit retries and 11 authenticated post-commit adoptions.

All 22 completed archives were clean.

**44/44 required verifier calls passed.**

### 7.6 Durable-write interruption matrix

I independently interrupted each applicable staged and installed write at three durability boundaries.

| Boundary | Ordinary | Prefix |
|---|---:|---:|
| After temporary-file synchronization, before replacement | 7/7 | 9/9 |
| After replacement, before directory synchronization | 7/7 | 9/9 |
| After directory synchronization | 7/7 | 9/9 |
| **Total** | **21/21** | **27/27** |

| Acceptance criterion | Result |
|---|---:|
| Durable-write recovery | **48/48** |
| Authorized synthetic pre-commit retries | **23** |
| Authenticated post-commit adoptions | **25** |
| Previously installed artifacts preserved | **41/41** |
| Initial abandoned live-directory temporaries | 7 |
| Residual completed-archive temporaries | **0** |
| Clean three-variant completion | **48/48** |
| Structural verification | **48/48** |
| Full verification | **48/48** |

**96/96 required verifier calls passed.**

The original seven abandoned installation temporaries are correctly retired during authenticated recovery.

### 7.7 Consolidated publication-boundary execution

| Matrix | Independent cases | Passed |
|---|---:|---:|
| Individual cleanup | 13 | 13 |
| Post-commit exceptions | 16 | 16 |
| Diagnostic-storage failures | 2 | 2 |
| Pre-publication controls | 4 | 4 |
| Adjacent boundaries | 22 | 22 |
| Durable writes | 48 | 48 |
| **Total** | **105** | **105** |

The 101 applicable completed archives contained zero residual hidden or temporary entries.

---

## 8. Progress, nonce turnover and external ledger custody

**M1b-03 closure retained.**

### 8.1 Independent genuine process-termination matrix

The independent experiments used actual child-process termination during ledger recording, progress reconciliation and nonce turnover.

The initial completed-job publication was retained throughout recovery.

| Recovery matrix | Completed archives | Structural | Full |
|---|---:|---:|---:|
| Single turnover interruptions | 9/9 | 9/9 | 9/9 |
| Ordered turnover interruption pairs | 9/9 | 9/9 | 9/9 |
| Combined progress and turnover interruptions | 16/16 | 16/16 | 16/16 |
| Mid-Phase-1 reconciliation interruptions | 18/18 | 18/18 | 18/18 |
| **Total** | **52/52** | **52/52** | **52/52** |

**104/104 required verifier calls passed.**

The independent checks confirmed preservation of:

- The original completed-job ledger entry.
- The original claim identity.
- The original emission nonce.
- Existing installed-artifact contents, inodes and modification times.
- The ledger prefix during subsequent three-variant completion.

S:3971–4125,4195–4273,4701–4827,5092–5262.

### 8.2 Negative ledger custody

I independently modified the synthetic external ledger-head document and tested each construction during recovery and against completed archives in both verifier modes.

| Invalid condition | Resume | Structural | Full |
|---|---|---|---|
| Unrelated nonce | REJECT | REJECT | REJECT |
| Greater-than-one nonce jump | REJECT | REJECT | REJECT |
| Contradictory progress-chain commitment | REJECT | REJECT | REJECT |
| Unknown ledger-head field | REJECT | REJECT | REJECT |
| Timestamp predating claim acquisition | REJECT | REJECT | REJECT |
| Invalid timestamp | REJECT | REJECT | REJECT |

**18/18 negative custody checks failed closed.**

The restored archive passed both verification modes.

The registered ledger loss, truncation, excess-tail, timestamp and claim-identity regressions also passed.

S:4276–4325,4701–4827,5430–5638.

K:857–1089,1533–1623,1882–1989,2422–2515,2616–2898.

---

## 9. Scientific and statistical regression preservation

### 9.1 Numerical pairwise registration

**AUD10-M1F-P2-01 CLOSED retained.**

The generator, registered scientific tests, protocol and mathematical manifest remain byte-identical to M1h.

I independently executed the non-fitting portion of the registered numerical battery and instrumented the applicable per-feature comparison counts.

The seven population expressions remain registered in both the population and finite-draw calculations.

T:1276–1282,1325–1337,1695–1719.

| Diagnostic family | Independent comparisons | Result |
|---|---:|---|
| Population registered pairwise | 378 | **378/378 PASS** |
| Finite-draw registered pairwise | 4,536 | **4,536/4,536 PASS** |
| Remaining finite-draw proper-subset and displayed-value comparisons | 6,480 | **6,480/6,480 PASS** |
| **Complete finite-draw battery** | **11,016** | **11,016/11,016 PASS** |

The registered numerical assertions and non-fitting controls through T:1798 passed with their existing thresholds.

The prior scientific `P0-01` closure remains intact.

### 9.2 Genuine development unavailable-EIF evidence

**AUD10-M1F-P2-02 CLOSED retained.**

The registered genuine development integration test created production-shaped records using supplied predictions.

J:3163–4001.

I independently reloaded those records from the completed pytest fixture into a separate disposable directory and reconstructed the applicable job manifests and aggregate metadata for each mutation.

| Record inventory | Result |
|---|---:|
| Genuine development laws | 30 |
| Candidate records | 144 |
| Historical V35 records | 120 |
| Historical R9 records | 120 |
| **Total records** | **384** |

The unmodified fixture returned `11111` and `promotion_eligible=True` in both scoring paths.

For every role and applicable development wall, I removed only the mandatory `eif_se_n` field, retaining the remaining oracle representation.

| Role | In-memory rejection | Disk rejection | Fresh mapping comparison rejection |
|---|---:|---:|---:|
| Candidate | 8/8 | 8/8 | 8/8 |
| Historical V35 | 8/8 | 8/8 | 8/8 |
| Historical R9 | 8/8 | 8/8 | 8/8 |
| **Total** | **24/24** | **24/24** | **24/24** |

All 48 scoring mutations produced `00000` and `promotion_eligible=False`.

Each of the 24 fresh mapping comparisons identified the missing field.

After restoring the original records:

| Scoring path | Gates 1–5 | Promotion eligible |
|---|---|---|
| In-memory before mutation | `11111` | True |
| Disk before mutation | `11111` | True |
| In-memory after restoration | `11111` | True |
| Disk after restoration | `11111` | True |

The explicit-null and mandatory-field requirements remain effective.

R:2855–2890,4391–4408,4446–4465. J:3790–4001,4135–4216.

The prior scientific `P0-03` and shared `P1-03` closures remain intact.

### 9.3 Scientific scope limitation

The independent evidence supports preservation of the registered executable mathematics, scientific manifests, numerical controls and record-scoring contracts.

The zero-fit constraint remains fully observed.

This report makes no certification of fitted causal performance, candidate superiority, fitted numerical learnability, historical fitted-regression outcomes or production sealed performance.

---

## 10. Governance, production defaults, firewall and secrecy

### 10.1 Permanent retirement locks

I independently recomputed the ten retired generator source SHA-256 commitments against the governance registry and their archival Git objects.

I exercised the permanent execution guard for each retired suite using an empty law roster.

| Check | Result |
|---|---:|
| Retired generator source commitments | **10/10 MATCH** |
| Exact retirement-registry membership | **10/10 MATCH** |
| Permanent execution refusals | **10/10 PASS** |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Archival legacy runner diff | **0 bytes** |
| Retired estimator executions | **0** |

L:61–86,1300–1334. H:108–123.

**Permanent retirement governance — PASS.**

### 10.2 Production defaults and frozen goldens

I independently constructed the bare V35 configuration and sealed-runner baseline factories without fitting them.

| Commitment | Recomputed value | Result |
|---|---|---|
| Bare V35 algorithmic configuration | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Sealed-runner V35 factory | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Frozen R9 configuration | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| Production default | `V35_BASE` | PRESERVED |
| Frozen v2 payloads | 4/4 | **BIT-EXACT** |

The frozen v2 test compares production encoding with its independent reference byte representation and precommitted SHA-256 values.

R:1352–1391. S:108–117,3039–3074. `tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`.

The production estimator tree remains exactly identical to the Round 9 archival tree.

### 10.3 AST firewall

I independently enumerated the generator's top-level declarations and checked direct identifier registration and applicable string protection.

| Check | Result |
|---|---:|
| Scientific declarations independently enumerated | 117 |
| Direct forbidden-identifier registration | **117/117** |
| Applicable string protection | **117/117** |
| Production pipeline Python files checked | **31** |
| AST violations | **0** |
| Registered negative firewall fixtures | PASS |

A:183–216,2960–2985. T:2379–2453.

**AST firewall verdict — PASS.**

### 10.4 Encoder, tokenizer and live provenance

I exercised live provenance capture with live manifest generation enabled and independently compared the resulting commitments with the dry-run plan.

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
| Working-tree provenance | MATCH |

**5/5 submitted scientific and encoder provenance commitments match.**

S:90–117,917–1076.

### 10.5 Public-material secrecy

The disclosure review covered all six M1h-to-M1i changed public files and the wider archival-to-M1i changed public inventory.

The protected generator supplied the confidential reference inventory and was excluded from the public-file target set.

| Review | Result |
|---|---:|
| M1h-to-M1i changed public files | 6 |
| Archival-to-M1i changed public files | 21 |
| Protected rendered-language four-gram intersections | **0** |
| Protected root literal intersections | **0** |
| Rendered numeric context/query overlaps | **0 across the registered checks** |
| Attributable protected disclosures identified | **0** |
| Protected disclosures in this report | **0** |

The lexical screen returned isolated overlaps with short programming identifiers and historical terminology. I checked their source contexts.

I found no attributable disclosure of protected scientific configuration in the reviewed public inventory.

This is scoped negative evidence. It does not establish exhaustive semantic disjointness across unrelated materials outside that inventory.

T:571–645.

### 10.6 Sealed dry-run plan and strict launch block

The requested dry-run command completed successfully.

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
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

The placeholder remains at S:108.

The frozen-estimator check requires a valid pinned commit at S:1185–1197.

The production driver enforces frozen provenance before acquiring a one-shot claim at S:7363–7388.

The ordinary dry run captures provenance without live manifest generation. The separate live provenance experiment authenticated the scientific commitments.

S:7850–7879.

**The strict pre-freeze launch constraint remains effective.**

### 10.7 Development-sweep isolation

The development sweep obtains the development law registry at R:526–531.

The development worker and scoring paths use that registry at R:2066,3889–3914,7842–7879.

The inspected development runner contains no import or execution of `run_r10_sealed_eval.py`.

P:155–157 separately defines M1 development authorization, M2 development work and M3 production sealed authorization.

The production default, retirement locks and pre-freeze placeholder remain intact.

**No M2 authorization could authorize production sealed execution.**

---

## 11. Consolidated open severity register

### 11.1 M1 development-unlock blockers

#### P0 — None

**0 open M1-scope P0 findings.**

| Prior finding | Disposition |
|---|---|
| `P0-01` | CLOSED retained. Scientific source, normalized AST and numerical consistency verified. |
| `P0-03` / shared `P1-03` | CLOSED retained. Genuine development unavailable-EIF evidence and all-role scoring verified. |

#### P1 — One remaining targeted finding

| ID | Status | Finding | Required acceptance evidence |
|---|---|---|---|
| **AUD10-M1E-P1-01** | **PARTIAL** | The replacement Phase-1 recognition policy deletes foreign prediction evidence belonging to a different study in 4/8 independent interrupted-publication constructions. Three affected archives subsequently pass both verifier modes. | Establish consistent study-specific staging inventory recognition across the four replacement callers. Demonstrate repeat refusal and evidence preservation for wrong-study ordinary and prefix predictions alongside genuine interrupted staging files. Retain all existing positive and negative matrices. |

**1 open M1-scope P1 finding.**

The following previously targeted P1s are closed.

| ID | Disposition |
|---|---|
| `AUD10-M1G-P1-01` | **CLOSED** |
| `AUD10-M1F-P1-01` | **CLOSED retained** |

#### P2 — None

**0 open M1-scope P2 findings.**

### 11.2 Pre-M3 sealed-unseal hardening

#### P0 — None

**0 open pre-M3 P0 findings.**

#### P1 — None

**0 separate pre-M3 P1 findings.**

The targeted foreign-evidence finding remains registered once under M1.

#### P2 — One consolidated finding

| ID | Status | Finding | Required pre-M3 correction |
|---|---|---|---|
| **AUD10-M1G-P2-01** | **PARTIAL** | Supported temporary forms, staging rejection, lockfile rejection, automatic cleanup and missing-file inventory are corrected. Additional visible root temporary suffixes remain accepted 8/8. Offline individual commitment type discrepancies remain accepted 4/4. | Complete the visible temporary filename policy and enforce type-preserving offline commitment equality. Preserve quiescent cleanup and both verification modes. |

**1 open pre-M3 P2 finding.**

These residual verifier discrepancies do not affect the current development sweep, development adjudication or `PENDING_M3_FREEZE_COMMIT` authorization lock.

They remain under the separate sealed-unseal hold.

### 11.3 Closed secondary findings

| ID | Disposition |
|---|---|
| `AUD10-M1G-P2-02` | **CLOSED retained** |
| `AUD10-M1F-P2-01` | **CLOSED retained** |
| `AUD10-M1F-P2-02` | **CLOSED retained** |
| Historical H:227 cleanup-order reconciliation | **PASS retained** |

### 11.4 Governance scope determination

The requested scope separation is applied explicitly.

| Gate criterion | Result |
|---|---|
| Scientific benchmark and executable mathematics | PASS |
| Registered protocol and manifests | PASS |
| Anti-cheating firewall | PASS |
| Development sweep and adjudicator | PASS |
| Retired-suite permanent locks | PASS |
| Production default and archival estimator tree | PASS |
| Strict pre-freeze sealed launch block | PASS |
| Targeted `AUD10-M1G-P1-01` closure | **PASS** |
| Targeted `AUD10-M1E-P1-01` closure | **INCOMPLETE** |
| Secondary completed-archive hardening | Deferred to pre-M3 register |
| M1 requirement of zero remaining targeted P1s | **FAIL** |

If the remaining discrepancy concerned only the prospective sealed archive verifier, the supplied governance rule would permit M2 development approval with the separate sealed-unseal hold remaining active.

The present M1 block rests exclusively on demonstrated incomplete foreign-evidence preservation under the existing targeted P1.

---

## 12. Required acceptance evidence for the next remediation pin

### A. Remaining M1 blocker

The next pin should demonstrate all of the following across ordinary and prefix synthetic publications.

| Required construction | Required outcome |
|---|---|
| Genuine Phase-1 interruption with only legitimate artifacts | Recover and complete |
| Wrong-study prediction alone in the uncommitted directory | Refuse and preserve |
| Wrong-study prediction alongside legitimate interrupted files | Refuse and preserve |
| Repeated recovery against retained evidence | Refuse again without modification |
| Direct publication helper | Consistent identity-aware behavior |
| Standalone resumed worker | Consistent identity-aware behavior |
| Pre-publication exception handler | Preserve unexpected evidence and structured error accounting |
| Parent synchronous adoption | Preserve unexpected evidence before requeue |
| Applicable positive archive completion | Both verifier modes pass |

The independently demonstrated negative constructions should become mandatory regression tests.

### B. Preserve the completed P1 corrections

| Existing acceptance evidence | Minimum retained result |
|---|---:|
| Genuine surviving-publisher parent-death schedules | 4/4 |
| Production parent-death-signal schedules | 4/4 |
| Original concurrent publication schedules | 4/4 |
| Standalone/interrupted-worker controls | 12/12 |
| Previously failing marker contradictions | 16/16 rejected twice |
| Genuine interrupted-marker contradictions | 4/4 rejected twice |
| Complete unledgered marker matrix | 54/54 rejected |
| Reconstruction and ledgered matrix | 72/72 rejected |
| Post-install staged mutations | 4/4 rejected |
| Original strictly uncommitted foreign files | 8/8 preserved |
| Original alternate-branch negative remnants | 8/8 rejected |
| Payload conflicts | 35/35 rejected |
| Matching-remnant clean controls | 16/16 |
| Recursive deletion occurrences in S | 0 |

### C. Preserve the full interruption and exception regressions

| Required regression | Minimum retained result |
|---|---:|
| Registered combined pytest | 89/89, plus new regressions |
| Isolated M1i selection | 1/1 |
| Individual cleanup interruptions | 13/13 |
| Installed artifacts preserved during cleanup | 46/46 |
| Post-commit exception recovery | 16/16 |
| Installed artifacts preserved through post-commit exceptions | 45/45 |
| Secondary diagnostic-write failures | 2/2 |
| Pre-publication exception controls | 4/4 |
| Adjacent publication boundaries | 22/22 |
| Durable-write interruptions | 48/48 |
| Completed-archive residual installation temporaries | 0 |
| Progress and nonce turnover | 52/52 |
| Negative ledger custody | 18/18 rejected |

### D. Pre-M3 sealed-unseal hardening

Complete the residual visible temporary-file and offline type-equality controls before the dedicated pre-freeze audit.

Retain:

- Hidden installation temporary rejection.
- Empty staging-root rejection.
- Leftover publisher lockfile rejection.
- Missing and extra individual commitment rejection in both verification configurations.
- Quiescent automatic cleanup.
- Canonical receipt preservation.
- Operational diagnostic preservation and accurate diagnostic-storage failure reporting.

These requirements remain separately governed by `[VETO/HOLD: R10_SEALED_UNSEAL]`.

### E. Immutable commitments

Preserve D, A, P, M, L, R, T, J, the archival `oci/` tree, the frozen historical goldens, production default and both live scientific manifest commitments.

The prospective M3 baseline implementation-equivalence qualification remains a separate future freeze requirement.

---

## 13. Final independent disposition

Milestone 1i materially improves sealed publication custody.

The cross-attempt publisher lock corrects the previously demonstrated abrupt-parent-death failures. The new marker authentication rejects every surviving-marker contradiction demonstrated in Audit #1h. Post-install staging verification, recursive deletion removal, automatic quiescent temporary cleanup and unconditional missing-commitment rejection are independently verified.

All 89 registered tests passed.

The independent publication-boundary, exception, durable-write, progress, nonce-turnover, scientific, statistical and governance regressions also passed.

The remaining development-unlock decision turns on one specific requirement.

**A foreign prediction belonging to a different synthetic study was deleted during four independently exercised Phase-1 cleanup constructions.** Three affected archives subsequently completed and passed both verifier modes. The discrepancy persists when the foreign prediction is present alongside genuine evidence from an actual interrupted publication.

Audit #1h expressly requires foreign staging evidence to survive every applicable cleanup and exception path. That targeted acceptance requirement remains incomplete.

The separate residual completed-archive P2 is assigned exclusively to pre-M3 hardening.

No scientific or production-estimator modification is warranted by these findings.

# **Final Gate 1i verdict — BLOCK**

## **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

| Authorization | Disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[VETO/HOLD: R10_DEV_UNLOCK]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE through M2 and M3 Pre-Freeze Audit #3** |
| Production sealed execution authorization | **NONE** |

**Outstanding M1 severity — 0 P0, 1 P1, 0 P2.**

**Separate pre-M3 hardening — 0 P0, 0 P1, 1 P2.**

**Scientific, DGP, protocol, manifest, adjudicator and production-estimator defects established — 0.**

**Final execution integrity — exact pinned HEAD, zero-byte archival estimator-tree diff, zero-byte immutable scientific artifact diff, zero-byte pre/post repository status, zero protected workspace changes, zero estimator fits, zero production sealed claims, zero protected report disclosures, and all audit-created temporary directories and pytest cache removed.**