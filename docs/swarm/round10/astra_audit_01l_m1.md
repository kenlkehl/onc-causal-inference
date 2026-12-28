# Astra — Round 10 Audit #1l: Milestone 1l Final Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026**  
**Audited HEAD** `8ff35cec17ce1db5158340f1b987e7f1cbc2dc8a`

---

## Executive Gate 1l Verdict

# **BLOCK — KEEP [HOLD: R10_SEALED_RUNNER_PRE_M3] ACTIVE**

**Full `[R10_M1_LOCK]` remains WITHHELD.**

**`[VETO/HOLD: R10_SEALED_UNSEAL]` remains STRICTLY ACTIVE through M2 and dedicated M3 Pre-Freeze Audit #3.**

Milestone 1l corrects the specific complete-document evidence losses independently established in Audit #1k. All **92/92 registered tests passed**, including the isolated M1l regression.

The immutable scientific artifacts, development harness, registered numerical controls, live manifests, archival estimator tree, retirement guards, publisher-quiescence protections, durable publication and ledger recovery remain intact.

**One existing M1 P1 finding remains PARTIAL.**

`AUD10-M1E-P1-01` continues to permit destructive cleanup of affirmatively contradictory uncommitted evidence.

Three independently reproduced results prevent certification of complete shared-validator parity.

1. **Incomplete nonce-history authentication.** Direct publication accepted unauthorized publication nonces in **6/6** ordinary and prefix constructions when the output-directory receipt contained a nonce absent from the authoritative claim history. The existing canonical claim-history validator rejected that receipt.

2. **Completed contradictory commitments inside genuinely truncated JSON.** The runner deleted job temporaries containing already-completed incompatible checkpoint commitments in **10/10** identity-equipped constructions. Contradictory completed validation digests produced the same result in **10/10** constructions. Separate production-writer interruption experiments confirmed both outcomes.

3. **Incomplete truncation classification.** Invalid terminal UTF-8 and complete matching documents followed by non-RFC JSON whitespace were accepted as recoverable evidence across the tested identity-equipped routes.

The strongest findings concern the precise Phase-1 ownership and evidence-preservation requirements carried forward from Audit #1k.

The previously closed Pre-M3 hardening findings remain closed. No additional distinct scientific, statistical, DGP, protocol, manifest, development-adjudicator or production-estimator defect was established.

### Executive severity register

| Scope | P0 | P1 | P2 |
|---|---:|---:|---:|
| M1 scientific benchmark and development harness | 0 | 0 | 0 |
| Remaining M1 sealed-runner custody remediation | 0 | **1** | 0 |
| Separate Pre-M3 hardening | 0 | 0 | 0 |
| **Total distinct open findings** | **0** | **1** | **0** |

### Authorization disposition

| Authorization | Independent disposition |
|---|---|
| Scoped `[APPROVED: R10_M1_DEV_LOCK]` at `52a7472c` | Acknowledged under the disclosed waiver |
| Scoped `[APPROVED: R10_DEV_UNLOCK]` | Development-only technical scope remains supportable |
| Full `[R10_M1_LOCK]` | **WITHHELD** |
| `[HOLD: R10_SEALED_RUNNER_PRE_M3]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE** |
| M3 freeze authorization | **NONE** |
| Production sealed execution authorization | **NONE** |

---

## 1. Transparent assessment of the scoped M2 development unlock

### 1.1 Mandatory governance disclosure

I reviewed the split-gate governance decision recorded in the following documents.

- `docs/swarm/round10/honesty_r10.md:295–303`
- `docs/swarm/honesty_guard_log.md:1883–1900`, Entry 67
- `docs/swarm/round10/internal_audit_01_m1.md:595–602`, §15.3
- `docs/swarm/round10/protocol_r10.md:151–158`
- `docs/swarm/round10/astra_audit_01k_m1.md:1716–1744,1870–1908`

The preceding external Audit #1k returned **BLOCK** on the full M1 gate, with one outstanding P1 finding confined to the sealed runner.

The governance records accurately preserve that verdict and document the withdrawal of the earlier conditional full M1 approval.

Following five consecutive external audits, #1g through #1k, reporting no remaining defects across the nine M2-relevant scientific, firewall, protocol, manifest, development-harness and production-tree artifacts, `honesty-r10` and `auditor-r10` adopted the scoped waiver.

The disclosed development lock is

`M1_DEV_LOCK_SHA = 52a7472cb90bbc43e678b6459d8f6f8b6cbf9526`

The waiver permits the following development work in parallel with sealed-runner remediation.

| Development activity | Disclosed authorization |
|---|---|
| `v35_base` paired development baseline | Clean `52a7472c` |
| `round9_unified` paired development baseline | Clean `52a7472c` |
| `round10_unified` Sweep 1 | Development suite only, clean committed implementation HEAD |
| Sealed-runner remediation | Separate S/K remediation before M3 |
| Production sealed evaluation | Prohibited |
| Retired-suite estimator execution | Prohibited |

The governance disclosure records zero sealed-runner execution during M2 development, zero production sealed executions, and continuing enforcement of `PENDING_M3_FREEZE_COMMIT`.

### 1.2 Independent technical verification of scope separation

| Check | Independent result |
|---|---|
| M2-relevant artifacts certified without open scientific or development defects | **9/9** |
| Requested immutable artifact diff, `414c2ad0..52a7472c` | **0 bytes** |
| Requested immutable artifact diff, `52a7472c..8ff35cec` | **0 bytes** |
| Development runner references to `run_r10_sealed_eval` | **0** |
| Development runner references to `adv_r10_sealed` | **0** |
| Development baseline authentication at `52a7472c`, V35 | **PASS** |
| Development baseline authentication at `52a7472c`, Round 9 | **PASS** |
| `52a7472c:oci` equals archival estimator tree | **Yes** |
| Production sealed claim registry | Absent |
| Pre-freeze production authorization | **False** |

I directly exercised `_authenticate_baseline_execution_identity` for both baseline roles, supplying the full development-lock commit and archival estimator-tree identity. Both returned successful authentication.

The development runner obtains its development roster independently and contains no import or execution reference to the Round 10 sealed runner.

Relevant implementation locations include R:406–474,526–531,2066,3889–3914,7842–7879.

### 1.3 Independent procedural judgment

**The split-gate decision is technically defensible as a narrowly scoped, disclosed governance exception.**

The scientific and development-harness evidence supports proceeding with development-only work under the frozen benchmark commitments. The remaining demonstrated failures occur inside sealed-runner recovery and publication custody.

There is an important procedural qualification.

The unchanged protocol at P:155 ordinarily requires the hardened harness and external M1 clearance before development unlock. External Audit #1k expressly withheld that clearance. The subsequent internal consensus therefore constitutes a deviation from the ordinary sequencing requirement.

The explicit waiver, recorded withdrawal of conditional full approval, preservation of the original external verdict and continuing sealed veto materially improve the procedural defensibility of that deviation.

I do not retrospectively convert Audit #1k into an external development-unlock approval.

I also distinguish independently verified code isolation from historical operational attestations. The pinned repository establishes that R contains zero references to S and that both baseline identities are compatible with the archival estimator tree. The actual M2 execution logs and completed baseline archives were outside this read-only M1l target. Consequently, zero historical S execution during M2 and the cleanliness of each individual M2 run remain disclosed operational attestations requiring confirmation during Audit #2.

### 1.4 Conditions retained

The following controls remain binding under the disclosed waiver.

- Preserve the locked scientific and development artifacts.
- Authenticate both paired baseline executions against `52a7472c`.
- Require clean, committed candidate sweep provenance.
- Preserve the production default and permanent retirement guards.
- Maintain zero sealed execution authorization.
- Disclose the split-gate waiver in Mid-Dev Audit #2 and Pre-Freeze Audit #3.
- Close `AUD10-M1E-P1-01` before full M1 and M3 freeze clearance.

**Scoped M2 development waiver assessment — technically supportable, procedurally exceptional, explicitly disclosed. Full M1 approval remains withheld.**

---

## 2. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `8ff35cec17ce1db5158340f1b987e7f1cbc2dc8a` |
| M1k ancestor | `52a7472cb90bbc43e678b6459d8f6f8b6cbf9526` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival-to-M1l `oci/` diff | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `52a7472c:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| M1k-to-M1l requested immutable path diff | **0 bytes** |
| D / A / P / M / L / R / T / J individual changes | **None** |
| Archival legacy runner diff | **0 bytes** |
| M1k-to-M1l changed files | 6 |
| Remediation delta | 3,703 insertions, 151 deletions |
| `rmtree` occurrences in S | **0** |
| `shutil` occurrences in S | **0** |
| `full_digest_re` occurrences in S | **0** |
| `pref_digest_re` occurrences in S | **0** |
| Executable `os.unlink` sites in S | 10 |
| Executable `os.rmdir` sites in S | 4 |
| Uncommitted-cleanup callers | 4 |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted | **0 / 0 / 0** |
| Other audit-created files beneath `/data1/ken/pcori_dev/` | **0** |
| Interpreter | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Required offline environment | Enforced |
| Estimator fits | **0** |
| Production sealed executions | **0** |
| Production sealed claim acquisitions | **0** |
| Production sealed claim registry pre / post | Absent / absent |
| Prohibited prose-suite access | **0** |
| Protected sealed disclosures in this report | **0** |
| `/tmp/pytest_astra_r10_m1l` | Removed, absence verified |
| `/tmp/astra_r10_m1l` and nested temporary directories | Removed, absence verified |

The independently recomputed working-tree provenance commitment is

`31eb13616b33472c0510144c0c185cc6ea1fd9b44d6250465383bbdcd35b0831`

### 2.1 Execution methodology

I reviewed the preceding external report, the six-file remediation delta, the active governance provisions, the changed production validators and their callers, and the registered tests.

Independent custody experiments used synthetic claims and archives confined to `/tmp`.

The harness reused registered synthetic study constructors, supplied prediction objects, record constructors and mock-rescoring facilities. Independent logic controlled production-writer interruption, donor provenance, claim turnover, evidence mutations, caller selection, preservation checks and acceptance criteria.

I separately executed the actual nested production study-resolver definitions at S:8935–8963 against synthetic law objects.

For negative recovery constructions, I compared complete staged and applicable installed-file bytes, inode numbers and nanosecond modification times. Expected refusals were exercised twice against retained evidence.

For pre-publication exception repetitions, I preserved the structured error separately between attempts and reintroduced the same staging inventory.

Successful destructive outcomes were recorded as failures immediately, since a second refusal against the original evidence becomes impossible once that evidence has been deleted.

The scientific numerical battery was restricted to the non-fitting portion through T:1798. Development scoring used supplied predictions and previously generated zero-fit integration fixtures.

### 2.2 Audit-harness corrections

Several independent harness corrections were necessary.

- An initial malformed-JSON fixture inserted a character inside a quoted key. I corrected the fixture to introduce an actual syntax error outside the string.
- A durability hook initially classified operational-diagnostic replacement as a commitment replacement. I separated those filesystem events.
- An abstention control initially carried mock fold metadata incompatible with its synthetic study. I used a compatible historical-baseline abstention fixture.
- The concurrency completion helper initially mishandled iteration over already recorded sibling jobs. I corrected the helper and prevented duplicate ledger recording following parent adoption.

I reran the affected matrices through completion. None of these harness corrections required a repository edit.

Abrupt spawned-pool termination produced Python resource-tracker cleanup warnings during the forced parent-death experiments. The completed schedules satisfied their process, lock, evidence and archive-verification assertions.

### 2.3 Registered regression execution

| Execution | Result | Elapsed |
|---|---:|---:|
| Combined adjudicator and sealed-runner pytest | **92 passed** | 671.95 s |
| Isolated `-k astra_m1l` | **1 passed, 91 deselected** | 118.18 s |
| Sealed dry-run plan | **PASS** | — |

Every pytest invocation used the required cache configuration.

```text
-o cache_dir=/tmp/pytest_astra_r10_m1l
```

Both pytest executions used dedicated temporary test directories outside the repository.

**Registered regression verdict — PASS.**

---

## 3. Artifact and manifest commitments

### 3.1 SHA-256 registry and citation key

I independently hashed all thirteen submitted files, verified working-tree equality with their pinned Git blobs, and verified the eight immutable files against the M1k blobs.

The following citation letters identify repository-relative files throughout this report.

| Ref | Artifact | Independently recomputed SHA-256 | Result |
|---|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | MATCH |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | MATCH |
| P | `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | MATCH |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | MATCH |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | MATCH |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | MATCH |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | MATCH |
| J | `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | MATCH |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `e2fa44fdde9731fb75d25b264ff30ea88019cb06d399b7c781e2e3edf57b1642` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `7a85ba49692da7b871bd5f7af3d3f23d31e4d230456dee14af171f0e0e8c7f48` | MATCH |
| H | `docs/swarm/round10/honesty_r10.md` | `18d210a0d2a4961a7241b3f99f681393b11f1185d87379a3b8ead5e6810c1763` | MATCH |
| G | `docs/swarm/honesty_guard_log.md` | `dea0cb364929de2d87916585002f084aa9122a9df3dda54e32855c7bedd0038c` | MATCH |
| E | `docs/swarm/round10/astra_audit_01k_m1.md` | `da3837a1d0de1521c9b6cb0e4ce5c86a09fdc6b8ad37bfef188ceded6b9a8b44` | MATCH |

**13/13 submitted file commitments match.**

The additional changed governance document, `docs/swarm/round10/internal_audit_01_m1.md`, independently reproduced SHA-256

`1518a3271340f99b89704a42f269691f769a28758018eaff9384877e13f1674a`

### 3.2 Remediation-delta scope

| Changed file | Insertions | Deletions |
|---|---:|---:|
| G | 39 | 0 |
| E | 1,908 | 0 |
| H | 33 | 15 |
| `internal_audit_01_m1.md` | 52 | 0 |
| S | 939 | 130 |
| K | 732 | 6 |
| **Total** | **3,703** | **151** |

The audited range includes governance commit `5310caf1`, remediation commit `7906914a`, and merge commit `8ff35cec`.

Executable changes are confined to S and K.

The prior M1k fixture was updated to serialize the actual supplied prediction values. The new M1l regression begins at K:7802.

`git diff --check` reported a new blank line at the end of K:8497. This is cosmetic and carries no scientific or custody severity.

**Remediation scope preservation — PASS.**

### 3.3 Live scientific manifests

I regenerated both manifests, removed the self-reported digest, and independently recomputed the digest using sorted canonical JSON, compact separators and prohibited nonfinite values.

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Both equal the manifest functions' returned values and the submitted commitments.

Registered coverage, balance and scientific-separation assertions passed. Prior-code comparisons were restricted to the ten authorized retirement-registry generator sources.

D:4266–4316. T:399–479.

### 3.4 Normalized executable generator AST

I independently parsed both generator Git blobs under Python 3.13.7, removed only the `_eval_numeric_law` documentation-string node and hashed the resulting AST dumps.

| Check | Result |
|---|---|
| M1k normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| M1l normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| Normalized executable equality | Exact |
| Generator source delta | 0 bytes |
| Scientific manifest drift | None |

**Submitted file and live manifest commitments — 15/15 PASS. Normalized executable AST preservation — PASS.**

---

## 4. Complete five-item `AUD10-M1E-P1-01` disposition

| Item | Disposition | Quantitative independent evidence | Principal citations |
|---|---|---|---|
| 1. Authorized nonces across all four cleanup callers | **PARTIAL** | Original 6/6 direct-publication unauthorized-nonce cases refused twice. 36/36 across six route configurations preserved. 18/18 additional missing or invalid claim, nonce and provenance controls refused. Legitimate turnover recovery passed. Independent inconsistent-receipt extension lost 6/6 unauthorized temporaries through direct publication. | S:2650–2690,2725–2744,3491–3513,4755–4769,5018–5032,5289–5315,6080–6094 |
| 2. Six-field provenance and canonical checkpoint parity for complete documents | **CLOSED** | 16/16 genuine, unedited writer contradictions refused twice after turnover. All 10/10 identity-equipped estimator-tree and 10/10 checkpoint contradictions refused, together with finalized and paired controls. Six commitment provenance fields passed 72/72 route checks. Truncated-document checkpoint coverage remains deficient under item 4. | S:2387–2394,2419–2437,2542–2591,7501–7513,8011–8034. R:2287–2359 |
| 3. Prefix, validation, NPZ recomputation and repeated-readable-document consistency | **CLOSED for material complete-document contradictions** | All original prefix and validation discrepancies refused twice. 54/54 independent NPZ metadata contradictions refused. 36/36 repeated readable document type discrepancies refused. Four committed-marker-plus-temporary controls refused. Timestamp-only differences remain explicitly excluded from repeated commitment and marker equality. | S:2026–2107,2438–2541,2851–2942,3040–3178,7056–7156,7873–7985 |
| 4. Exact truncation classification and completed-field contradiction preservation | **PARTIAL** | Original wrong-study trailing-content cases passed 10/10. Ordinary syntax controls passed. All 13,038 tested proper writer prefixes were accepted. However, 10/10 completed contradictory checkpoint fields and 10/10 completed validation digests were deleted inside truncated jobs. Invalid UTF-8 and non-RFC trailing whitespace also reproduced evidence loss. | S:1783–2024,2138–2217,2258–2354,2830–2853,2941–2942,3174–3178 |
| 5. Recursive finite-number enforcement | **CLOSED** | Complete overflow, truncated overflow, nested truncated overflow and paired-document overflow each refused across all 12 ordinary/prefix route configurations. Explicit nonfinite and duplicate-key controls also passed. | S:1757–1781,1819–1876,2303–2354 |

**Overall disposition — PARTIAL. Retain `AUD10-M1E-P1-01` as one M1 P1 finding.**

The registered corrections substantially improve complete-document authentication. The remaining failures prevent certification of the broader ownership and evidence-preservation invariant.

---

## 5. Independent cleanup-route verification

### 5.1 Route definitions

The independent matrix exercised six route configurations.

| Route | Identity source | Expected negative behavior |
|---|---|---|
| Direct publication | Publication arguments and authorized nonce history | Refuse |
| Standalone resumed worker | Synthetic production-format task and resolved study | Refuse |
| Pre-publication exception cleanup | Resolved study and task claim metadata | Preserve evidence and structured original failure |
| Identity-resolved parent adoption | Independent digest and identity resolvers | Refuse |
| Actual production-resolver parent adoption | Extracted nested production resolver definitions | Refuse |
| Digest-only parent adoption | Insufficient independent study identity | Refuse |

The first five configurations constitute the identity-equipped route population. The digest-only parent serves as a separate insufficient-identity control.

The nested production resolvers were executed against supplied synthetic law objects. No production sealed evaluation was launched.

### 5.2 Validate-before-delete architecture

The revised helper contains the following protections.

| Protection | Citation | Assessment |
|---|---|---|
| Duplicate-key rejection | S:1757–1763 | Present |
| Explicit nonfinite constant rejection | S:1766–1767 | Present |
| Recursive decoded-number finiteness | S:1770–1781 | Present |
| Streaming JSON prefix scanner | S:1783–2024 | Substantially improved |
| NPZ digest and metadata recomputation | S:2026–2107 | Present |
| Partial top-level contradiction checking | S:2138–2217 | Incomplete |
| Complete readable JSON validation | S:2219–2647 | Substantial coverage |
| Direct-publication nonce derivation | S:2650–2690 | Incomplete authentication |
| Mandatory independent cleanup arguments | S:2725–2758 | Present |
| Exact study-specific filename construction | S:2760–2784 | Present |
| Read-only staging inventory | S:2785–3038 | Present |
| Cross-entry consistency checks | S:3040–3172 | Present for complete readable evidence |
| Bounded deletion after inventory | S:3174–3178 | Present |

The destructive operations remain after the inventory checks. The residual failure concerns the classification of evidence as eligible for deletion.

### 5.3 Mandatory ownership arguments

I varied the independent study identity, prefix eligibility and applicable digest arguments through omission, empty values and invalid representations.

| Control | Result |
|---|---:|
| Missing or invalid full study identity | 6/6 refused twice |
| Missing or invalid full study digest | 6/6 refused twice |
| Missing or invalid explicit prefix eligibility | 6/6 refused twice |
| Missing or invalid applicable prefix study identity | 3/3 refused twice |
| Missing or invalid applicable prefix digest | 3/3 refused twice |
| **Original helper identity matrix** | **24/24 PASS** |

I separately tested the newly mandatory arguments.

| Control | Result |
|---|---:|
| Missing, empty or malformed `expected_claim_id` | 6/6 refused twice |
| Missing, empty or malformed `valid_run_nonces` | 6/6 refused twice |
| Missing, empty or malformed `expected_provenance` | 6/6 refused twice |
| **Additional ownership matrix** | **18/18 PASS** |

Incomplete explicit parent task metadata also refused in **6/6** constructions.

Every applicable negative construction preserved the staged bytes, inodes and modification times.

S:2693–2758,6050–6095.

**Identity-deficient destructive cleanup refusal — CLOSED retained.**

---

## 6. Item 1 — Publication nonce authorization

### 6.1 Original Audit #1k reproduction

The M1k direct-publication caller supplied no authorized nonce set. M1l introduces `_resolve_authorized_nonces_for_direct_publish` and forwards an effective nonempty authorized set to cleanup.

S:2650–2690,3491–3513.

I generated actual production-writer JSON temporaries carrying the correct claim ID and study identity, with a publication nonce outside the authorized claim history.

I retained the genuine applicable staged prediction files.

| Route | Job temporary | Commitment temporary | Marker temporary | Result |
|---|---:|---:|---:|---|
| Direct publication | 2/2 | 2/2 | 2/2 | PASS |
| Standalone resumed worker | 2/2 | 2/2 | 2/2 | PASS |
| Pre-publication exception cleanup | 2/2 | 2/2 | 2/2 | PASS |
| Identity-resolved parent | 2/2 | 2/2 | 2/2 | PASS |
| Actual production resolver | 2/2 | 2/2 | 2/2 | PASS |
| Digest-only parent | 2/2 | 2/2 | 2/2 | PASS |
| **Total** | **12/12** | **12/12** | **12/12** | **36/36 PASS** |

Every original construction refused twice or preserved the expected structured failure twice.

**Exact Audit #1k §6.1 reproduction — 6/6 corrected through direct publication.**

### 6.2 Legitimate cross-nonce recovery

I interrupted genuine publication before marker replacement, performed synthetic claim turnover, confirmed that the original nonce remained in the authorized history and retried direct publication.

| Construction | Result |
|---|---|
| Ordinary prior-authorized nonce | PASS |
| Prefix prior-authorized nonce | PASS |
| Three-variant completion | 2/2 PASS |
| Structural verification | 2/2 PASS |
| Full mock-oracle verification | 2/2 PASS |

The registered positive turnover control also passed.

K:8474–8496.

### 6.3 Residual authorization discrepancy

The direct-publication resolver has two logically distinct sources of permitted nonces.

- An explicitly supplied authorized nonce sequence.
- A fallback derived from the output-directory claim receipt.

The explicit sequence receives syntax and current-membership checks at S:2662–2672.

The receipt fallback at S:2673–2689 checks selected receipt metadata, hexadecimal representation and current-nonce membership. It does not apply the canonical recovery-history validation already implemented at S:5289–5315.

The recovery path applies that canonical validation to both the external claim and its receipt at S:6159–6163.

This creates an observable disagreement between the independently authenticated claim history and the direct-publication cleanup decision.

### 6.4 Independent inconsistent-receipt controls

I independently tested receipt/history disagreement with otherwise genuine production-writer output and a real synthetic claim turnover.

The external synthetic claim and authenticated handle retained their original consistent history.

| Acceptance criterion | Result |
|---|---:|
| Original compatible-receipt controls | 12/12 refused twice |
| Canonical validator rejection of inconsistent receipt | 12/12 |
| Explicit authenticated history supplied to direct publication | 12/12 refused twice |
| Actual production-resolved parent adoption | 6/6 refused twice |
| Direct publication relying on receipt fallback | **6/6 evidence losses** |

The six direct-publication evidence losses comprised both ordinary and prefix cases for each of the three JSON roles.

This result is narrower than the original M1k defect. A clean, consistent receipt now produces correct refusal. Explicit authenticated history also produces correct refusal across all tested cases.

The remaining issue is the fallback's acceptance of a receipt history that the runner's own canonical history validator rejects.

I established no failure of the authenticated external ledger's recovery checks.

**Item 1 disposition — PARTIAL.**

---

## 7. Item 2 — Complete-document provenance and checkpoint parity

### 7.1 Six-field emission-commitment provenance

The revised complete-document commitment validator compares the same six provenance fields checked in completed-archive verification.

| Provenance field | Uncommitted check | Completed verifier | Independent result |
|---|---|---|---|
| `git_head` | S:2575 | S:7502 | PASS |
| `worktree_content_sha256` | S:2576 | S:7503 | PASS |
| `manifest_sha256` | S:2577 | S:7504 | PASS |
| `encoder_weights_sha256` | S:2578 | S:7505 | PASS |
| `encoder_tokenizer_bundle_sha256` | S:2579 | S:7506 | PASS |
| `encoder_tokenizer_json_sha256` | S:2580 | S:7507 | PASS |

Independent complete-commitment discrepancies were rejected in **72/72** route configurations.

The corresponding completed scalar provenance discrepancies inside truncated commitment documents were also rejected in **72/72** configurations.

### 7.2 Genuine incompatible production-writer provenance

I independently executed the Audit #1k §6.5 constructions.

The actual publication writer received synthetic donor provenance before serialization. I introduced no subsequent edits to the serialized donor evidence.

For estimator-tree donors, I independently invoked the canonical checkpoint verifier and established that each donor's checkpoint commitment was internally consistent with its own provenance.

After restoring the expected provenance, I performed claim turnover and invoked parent adoption through the actual nested production study resolvers.

| Incompatible provenance | Ordinary temporary | Prefix temporary | Ordinary finalized | Prefix finalized |
|---|---|---|---|---|
| Job estimator-tree commitment | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |
| Commitment encoder weights | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |
| Commitment tokenizer bundle | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |
| Commitment tokenizer JSON | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |

| Acceptance criterion | Result |
|---|---:|
| Genuine production-writer contradictions | 16 |
| Refused twice | **16/16** |
| Original bytes preserved | **16/16** |
| Original inodes preserved | **16/16** |
| Original modification times preserved | **16/16** |
| Replacement publication completed | **0** |

**Exact Audit #1k §6.5 reproduction — PASS.**

### 7.3 Estimator-tree and canonical checkpoint contradictions

The revised job validator compares `oci_tree_sha1` at S:2424 and invokes the canonical checkpoint verifier at S:2542–2552.

The completed verifier performs the corresponding operations at S:8011–8034.

R:2287–2359 defines the canonical reconstruction.

| Contradiction | Readable temporary | Finalized job | Genuine job plus conflicting temporary |
|---|---:|---:|---:|
| Incompatible `oci_tree_sha1` | 10/10 | 10/10 | 10/10 |
| Conflicting `checkpoint_config_sha256` | 10/10 | 10/10 | 10/10 |

These counts cover the five identity-equipped configurations and both job types.

The digest-only parent separately refused all corresponding constructions.

Every tested complete-document contradiction was refused twice with the original evidence preserved.

**Complete-document provenance and canonical checkpoint parity — CLOSED.**

A residual problem involving an already-completed checkpoint field inside an incomplete JSON document is evaluated separately in §9.

---

## 8. Item 3 — Prediction, prefix, validation and repeated-document consistency

### 8.1 Prefix commitment parity

The revised validator checks the nested prefix artifact schema, count, prediction commitments and study identity.

S:2497–2536.

The inventory records prefix metadata signatures and prediction commitment tuples at S:2880–2902,3007–3033. Cross-entry comparisons occur at S:3071–3115.

I independently varied the following fields through every requested route and the additional production resolver.

| Prefix contradiction | Temporary only | Finalized staged job | Genuine job plus conflicting temporary |
|---|---:|---:|---:|
| `prediction_digest` | 6/6 | 6/6 | 6/6 |
| `extra_sha256` | 6/6 | 6/6 | 6/6 |
| `bundle_sha256` | 6/6 | 6/6 | 6/6 |
| `n_q` alone | 6/6 | 6/6 | 6/6 |
| `k_prefix` alone | 6/6 | 6/6 | 6/6 |
| Both counts changed consistently | 6/6 | 6/6 | 6/6 |
| Changed prediction digest with corresponding bundle | 6/6 | 6/6 | 6/6 |
| Changed extra commitment with corresponding bundle | 6/6 | 6/6 | 6/6 |
| Prefix NPZ file commitment | 6/6 | 6/6 | 6/6 |
| Prefix study-input commitment | 6/6 | 6/6 | 6/6 |
| **Total** | **60/60** | **60/60** | **60/60** |

The internally consistent modified bundle controls establish that the implementation compares the job against independently recomputed NPZ evidence.

All **180/180** applicable complete-document comparisons refused twice with evidence preservation.

### 8.2 Job validation digest

The complete-document validator now checks the nested validation commitment at S:2467–2487.

The completed verifier compares the corresponding field against the freshly computed prediction digest at S:7934–7935.

| Construction | Identity-equipped routes | Digest-only controls |
|---|---:|---:|
| Readable validation-digest contradiction | 10/10 | 2/2 |
| Finalized validation-digest contradiction | 10/10 | 2/2 |
| Genuine job and contradictory readable temporary | 10/10 | 2/2 |

All complete-document constructions refused twice.

**Exact Audit #1k §6.3 complete-document reproduction — PASS.**

### 8.3 NPZ recomputation

I independently modified stored NPZ metadata while retaining the underlying supplied prediction arrays and other applicable evidence.

| Role | Prediction digest | Extra commitment | Bundle commitment |
|---|---:|---:|---:|
| Ordinary full prediction | 6/6 | 6/6 | 6/6 |
| Prefix-eligible full prediction | 6/6 | 6/6 | 6/6 |
| Applicable prefix prediction | 6/6 | 6/6 | 6/6 |
| **Total** | **18/18** | **18/18** | **18/18** |

**54/54 independent NPZ metadata contradictions refused twice.**

S:2026–2107,2944–3033.

### 8.4 Repeated readable documents

The revised helper compares repeated readable job, commitment and publication-marker documents using `_strict_json_equal`.

S:649–661,3040–3070.

I introduced type-distinct but numerically equal runtime representations into otherwise matching records. This isolates type-preserving repeated-document comparison from ordinary numerical tolerance.

| Repeated evidence | Refused twice and preserved |
|---|---:|
| Genuine `job.json` plus contradictory readable job temporary | 12/12 |
| Genuine `commitment.json` plus contradictory readable commitment temporary | 12/12 |
| Two contradictory readable marker temporaries | 12/12 |
| **Total** | **36/36** |

I additionally verified a surviving committed publication marker accompanied by a contradictory marker temporary through both parent and worker recovery.

**4/4 refused twice.**

### 8.5 Timestamp-only qualification

The repeated commitment comparison removes `emitted_utc` from both mappings before strict comparison. The repeated publication-marker comparison similarly excludes `staged_utc`.

S:3047–3069.

Independent timestamp-only differences were accepted through the ten identity-equipped constructions for each role.

The individual timestamps still undergo canonical timestamp validation. Different valid emission times can arise from distinct writes. I therefore do not assign a separate severity to this behavior.

The implementation documentation should describe this as strict equality of material fields with explicit timestamp exclusions. Literal equality of every decoded field is not established.

**Item 3 disposition — CLOSED for the material complete-document contradictions specified in Audit #1k.**

---

## 9. Item 4 — Streaming truncation classification and contradictory evidence

**Disposition — PARTIAL, P1 retained.**

### 9.1 Exact Audit #1k malformed-document reproductions

I independently generated readable wrong-study job temporaries from the production writer and appended unrelated trailing content.

| Construction | Identity-equipped routes | Digest-only controls |
|---|---:|---:|
| Complete wrong-study job plus unrelated trailing content | 10/10 | 2/2 |
| Complete matching job plus unrelated trailing content | 10/10 | 2/2 |
| Mid-stream syntax error | 10/10 | 2/2 |
| Invalid array/object syntax | 10/10 | 2/2 |
| Truncated job with completed wrong-study identity | 10/10 | 2/2 |
| Truncated job with completed unauthorized nonce | 10/10 | 2/2 |
| Truncated job with completed incompatible estimator-tree identity | 10/10 | 2/2 |

Every listed construction refused twice and preserved the staged evidence.

The new `raw_decode` branch correctly distinguishes a complete document followed by ordinary unrelated content from a genuinely incomplete document.

S:2297–2354.

**Exact Audit #1k §6.6 trailing-content reproduction — PASS.**

### 9.2 Genuine empty and interrupted writes

I interrupted production writers before initial writes, inside unfinished ZIP archives, during JSON serialization, and immediately before replacement.

| Temporary role | Ordinary | Prefix |
|---|---|---|
| Empty full NPZ | PASS | PASS |
| Unfinalized full NPZ | PASS | PASS |
| Empty applicable prefix NPZ | N/A | PASS |
| Unfinalized applicable prefix NPZ | N/A | PASS |
| Empty job JSON | PASS | PASS |
| Truncated job JSON | PASS | PASS |
| Empty commitment JSON | PASS | PASS |
| Truncated commitment JSON | PASS | PASS |
| Empty publication-marker JSON | PASS | PASS |
| Truncated publication-marker JSON | PASS | PASS |
| **Total** | **8/8** | **10/10** |

All **18/18** controls recovered through authenticated parent adoption and completed three-variant structural and full mock-oracle verification.

### 9.3 Readable matching pre-replacement temporaries

| Temporary role | Ordinary | Prefix |
|---|---|---|
| Full prediction NPZ | PASS | PASS |
| Applicable prefix NPZ | N/A | PASS |
| Job JSON | PASS | PASS |
| Commitment JSON | PASS | PASS |
| Publication-marker JSON | PASS | PASS |
| **Total** | **4/4** | **5/5** |

**9/9 PASS through both verifier modes.**

### 9.4 Supported clean recovery routes

| Route | Ordinary | Prefix |
|---|---|---|
| Direct publication following turnover | PASS | PASS |
| Standalone resumed worker | PASS | PASS |
| Actual production-resolver parent adoption | PASS | PASS |
| Complete explicit parent task metadata | PASS | PASS |
| Pre-publication exception cleanup | Correct structured error | Correct structured error |

All **8/8** applicable successful recoveries completed archive verification in both modes.

Both exception controls removed legitimate uncommitted staging and preserved correct structured failure accounting.

### 9.5 Exhaustive proper-prefix acceptance over sampled writer output

I generated actual ordinary and prefix production-writer JSON documents for each of the three roles and tested every nonempty proper character prefix of their serialized JSON objects.

The sampled writer documents used the production JSON escaping behavior.

| Check | Result |
|---|---:|
| Ordinary writer prefixes | 5,633/5,633 accepted |
| Prefix-eligible writer prefixes | 7,405/7,405 accepted |
| **Total** | **13,038/13,038 accepted** |

The positive prefix evidence is strong for the sampled production serializations.

It does not establish that every accepted input is a genuine or compatible production prefix.

### 9.6 Residual completed checkpoint contradiction

The streaming classifier collects completed top-level scalar values at S:1878–2024.

The contradiction checker at S:2138–2217 compares selected identity and provenance fields. Its comparison inventory omits `checkpoint_config_sha256`.

Consequently, a completed contradictory checkpoint commitment may be available to the validator and remain unchecked.

The incomplete-document branch returns without admitting that document to the complete-document consistency inventory.

S:2309–2331,2851–2853,2941–2942.

#### Independent experiment

I retained genuine applicable staged prediction files and produced an interrupted job document with a completed incompatible checkpoint commitment.

The document was missing only its final root-object closing brace and terminal newline. Its ownership and applicable prediction inputs otherwise remained present.

I independently confirmed that the completed checkpoint field was returned by the prefix scanner and that the complete form failed canonical checkpoint reconstruction.

| Cleanup route | Ordinary | Prefix |
|---|---|---|
| Direct publication | DELETED | DELETED |
| Standalone resumed worker | DELETED | DELETED |
| Pre-publication exception cleanup | DELETED | DELETED |
| Identity-resolved parent adoption | DELETED | DELETED |
| Actual production-resolver parent adoption | DELETED | DELETED |
| Digest-only parent adoption | REFUSED ×2 | REFUSED ×2 |

**10/10 identity-equipped constructions deleted the incompatible evidence.**

The eight applicable non-exception replacement archives subsequently passed both structural and full mock-oracle verification.

The exception route retained its structured failure while deleting the contradictory staging inventory.

### 9.7 Independent interrupted-writer confirmation

I repeated the experiment by supplying the contradictory checkpoint value before production serialization and terminating a publishing child during the actual temporary-file write.

I made no subsequent edits to the interrupted writer's serialized bytes.

After authenticated claim turnover, I repeated the full route population.

| Property | Result |
|---|---:|
| Identity-equipped constructions | 10 |
| Contradictory evidence retained | **0/10** |
| Contradictory evidence deleted | **10/10** |
| Digest-only controls preserved twice | 2/2 |
| Applicable replacement archives completed | 8/8 |
| Structural verification of replacements | 8/8 PASS |
| Full mock-oracle verification of replacements | 8/8 PASS |

The result also reproduced when the genuine finalized staged `job.json` remained alongside the incompatible interrupted temporary.

That paired construction lost evidence in **10/10** identity-equipped cases.

This establishes that the failure extends to a completed contradiction for which independently authenticated matching evidence already exists in the same staging directory.

### 9.8 Completed validation-digest contradictions inside truncated jobs

The streaming classifier retains only selected top-level scalar information.

A completed nested validation block can therefore carry a demonstrable contradiction without participating in the complete-document digest inventory.

I independently tested an incompatible completed `validation.digest_sha256` inside an otherwise production-format job document interrupted before root-object closure.

| Cleanup route | Ordinary | Prefix |
|---|---|---|
| Direct publication | DELETED | DELETED |
| Standalone resumed worker | DELETED | DELETED |
| Pre-publication exception cleanup | DELETED | DELETED |
| Identity-resolved parent adoption | DELETED | DELETED |
| Actual production-resolver parent adoption | DELETED | DELETED |
| Digest-only parent adoption | REFUSED ×2 | REFUSED ×2 |

**10/10 identity-equipped constructions lost the evidence.**

A separate genuine interrupted-writer repetition independently confirmed **10/10** losses, with **8/8** applicable replacement archives passing both verifier modes.

The completed-document validator correctly refuses the same contradiction under §8.2.

The remaining discrepancy arises when an unfinished outer document already contains enough completed inner evidence to demonstrate incompatibility.

### 9.9 Other completed identity and provenance discrepancies

I separately exercised completed identity representations and completed estimator-configuration commitments inside truncated documents.

| Construction | Identity-equipped evidence losses | Digest-only refusals |
|---|---:|---:|
| Completed incompatible claim identity represented by an incorrect JSON type | 10/10 | 2/2 |
| Completed conflicting estimator-configuration commitment alongside genuine staged job | 10/10 | 2/2 |
| Completed conflicting checkpoint commitment alongside genuine staged job | 10/10 | 2/2 |

S:1878–2024,2138–2217,3040–3070.

The scalar-only partial inventory does not retain completed container-valued identity fields. The completed estimator-configuration and checkpoint commitments also fall outside the selected partial comparison inventory.

### 9.10 Exact RFC-8259 qualification

Two independent encoding and trailing-content controls remain inconsistent with the declared exact truncation contract.

| Construction | Identity-equipped evidence losses | Digest-only refusals |
|---|---:|---:|
| Invalid terminal UTF-8 byte within an unfinished string | 10/10 | 2/2 |
| Complete matching JSON followed by non-RFC whitespace | 10/10 | 2/2 |

The UTF-8 exception branch at S:2265–2295 accepts an error ending at the final byte when the preceding text ends inside an open string. The tested invalid byte cannot represent the beginning of a valid UTF-8 continuation.

The trailing-content branch at S:2340–2344 applies general Python string whitespace stripping. Its accepted whitespace set exceeds the four whitespace characters permitted in the JSON grammar.

Both constructions produced verified replacement archives in the eight applicable non-exception cases.

These controls further qualify the claim of exact streaming truncation classification.

### 9.11 Severity assessment

The M1l prefix classifier correctly handles the original §6.6 reproductions and sampled genuine production prefixes.

The remaining completed checkpoint and validation commitment discrepancies independently establish a violation of the targeted evidence-preservation requirement.

The P1 determination does not depend on timestamp-only differences, UTF-8 classification or the additional whitespace case.

**Item 4 disposition — PARTIAL.**

---

## 10. Item 5 — Recursive nonfinite-number enforcement

The revised code checks recursively decoded floats with `math.isfinite` at S:1770–1781.

The streaming number scanner separately rejects nonfinite decoded numerical tokens at S:1819–1876.

The complete-document validator invokes the recursive guard at S:2349–2354.

### 10.1 Independent numerical overflow matrix

| Representation | Identity-equipped routes | Digest-only controls | Result |
|---|---:|---:|---|
| Complete job containing numeric overflow | 10/10 | 2/2 | PASS |
| Truncated job containing completed numeric overflow | 10/10 | 2/2 | PASS |
| Nested overflow at the interrupted numerical token | 10/10 | 2/2 | PASS |
| Genuine staged job plus overflowing readable temporary | 10/10 | 2/2 | PASS |
| **Total** | **40/40** | **8/8** | **PASS** |

All expected refusals preserved the original evidence twice.

### 10.2 Basic hostile-document regression

| Temporary content | Refused twice and preserved |
|---|---:|
| Non-object JSON array | 12/12 |
| Empty JSON object | 12/12 |
| Unrelated non-JSON text | 12/12 |
| Duplicate JSON keys | 12/12 |
| Explicit `NaN` | 12/12 |
| Explicit positive infinity | 12/12 |
| Explicit negative infinity | 12/12 |
| **Total** | **84/84** |

**Item 5 disposition — CLOSED.**

---

## 11. Preservation of prior uncommitted and committed custody corrections

### 11.1 Original foreign evidence and contradictory documents

| Construction | Independent result |
|---|---:|
| Audit #1j incompatible-prefix constructions, requested five configurations | 15/15 preserved twice |
| Additional actual production resolver | 3/3 preserved twice |
| Wrong-study readable JSON temporaries, requested five configurations | 30/30 preserved twice |
| Additional actual production resolver | 6/6 preserved twice |
| Original different-ID prediction cases | 16/16 preserved twice |
| Original foreign-file cases | 8/8 preserved twice |
| Incorrect claim ID across JSON roles | 36/36 preserved twice |
| Conflicting full prediction digest across JSON roles | 36/36 preserved twice |
| Conflicting manifest across JSON roles | 36/36 preserved twice |

The additional digest-only and production-resolver foreign-file and different-ID controls also passed.

S:2026–2107,2356–2382,2693–2784,2944–3038.

### 11.2 Recursive deletion and destructive-call inventory

Independent AST enumeration confirmed the following.

| Operation | Count |
|---|---:|
| `os.unlink` | 10 |
| `os.rmdir` | 4 |
| Recursive deletion occurrences | 0 |
| `shutil` occurrences | 0 |
| Wildcard study-name fallback occurrences | 0 |
| `_cleanup_uncommitted_stage_dir` calls | 4 |

The four uncommitted-cleanup calls occur at S:3497,4755,5018,6080.

The applicable uncommitted-stage unlink and directory removal remain at S:3175,3177.

The residual custody finding concerns authorization and eligibility for these operations.

### 11.3 Surviving publication-marker authentication

I independently repeated the previously established marker discrepancies across parent and worker recovery.

| Marker discrepancy | Parent ordinary | Parent prefix | Worker ordinary | Worker prefix |
|---|---|---|---|---|
| Contradictory manifest commitment | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Contradictory study ID | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Contradictory runtime | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Unknown additional marker field | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |

**16/16 PASS.**

The genuine post-marker-crash controls independently passed **4/4**.

S:1610–1666,3238–3283,3671–3930.

### 11.4 Expanded remnant matrix

| Recovery branch | Parent | Worker | Total |
|---|---:|---:|---:|
| Complete live, unledgered | 27/27 | 27/27 | **54/54** |
| Missing-commitment reconstruction | 9/9 | 9/9 | **18/18** |
| Previously ledgered | 27/27 | 27/27 | **54/54** |
| **Total** | **63/63** | **63/63** | **126/126** |

Each negative construction was refused twice.

The independent matrix covered conflicting staged payloads, unexpected entries and applicable marker discrepancies. Existing staged and live evidence retained its bytes, inodes and modification times.

**Committed and ledgered remnant authentication — PASS retained.**

### 11.5 Post-install mutation checks

| Mutation introduced immediately before ordered cleanup | Ordinary | Prefix |
|---|---|---|
| Contradictory marker manifest | REJECT | REJECT |
| Altered staged job | REJECT | REJECT |

All **4/4** were refused during cleanup and subsequently refused through parent and worker recovery.

S:1669–1754,3312–3403.

### 11.6 Payload conflicts

| Construction | Ordinary | Prefix |
|---|---:|---:|
| Live copy differs from surviving commitment | 3/3 | 4/4 |
| Staged copy differs alongside correct live copy | 3/3 | 4/4 |
| Both copies absent | 3/3 | 4/4 |
| Live discrepancy after staged retirement | 3/3 | 4/4 |
| Live absence after staged retirement | 3/3 | 4/4 |
| **Distinct conflicts** | **15/15** | **20/20** |

All **35/35** distinct conflicts were independently exercised through both parent and worker recovery, yielding **70/70** route-specific rejections with repeated refusal.

### 11.7 Matching-remnant clean controls

| Recovery construction | Parent | Worker |
|---|---:|---:|
| Missing commitment, no staged remnant | 2/2 | 2/2 |
| Missing commitment, matching staged copies | 2/2 | 2/2 |
| Ledgered, matching marker and copies | 2/2 | 2/2 |
| Complete unledgered, matching marker and copies | 2/2 | 2/2 |
| **Total** | **8/8** | **8/8** |

All **16/16** positive controls completed three-variant archives and passed both verifier modes.

**Previously closed committed-publication and remnant protections — CLOSED retained.**

---

## 12. `AUD10-M1G-P2-01` — Completed-archive cleanliness and offline equality

**Disposition — CLOSED retained.**

### 12.1 Extended temporary-file rejection

I independently exercised six visible temporary naming forms at seven archive locations, ordinary and prefix archives, and both verifier modes.

| Check | Result |
|---|---:|
| Extended visible temporary names | **168/168 rejected** |
| Hidden production-shaped temporary names | **56/56 rejected** |
| Empty staging roots | **4/4 rejected** |
| Leftover publisher locks | **4/4 rejected** |

The archive predicate and directory checks remain implemented at S:644–805.

### 12.2 Offline type-preserving equality

I completed synthetic archives containing released and abstaining commitment controls, verified the original archives through registry-backed and pinned-offline modes, and independently changed individual commitment representations.

| Modification | Ordinary structural | Ordinary full | Prefix structural | Prefix full |
|---|---|---|---|---|
| Boolean false to integer zero | REJECT | REJECT | REJECT | REJECT |
| Boolean true to integer one | REJECT | REJECT | REJECT | REJECT |
| Integer count to equivalent float | REJECT | REJECT | REJECT | REJECT |

All **12/12** verifier calls rejected specifically at individual-to-aggregate commitment comparison.

S:649–661,7820–7821.

### 12.3 Commitment and prefix inventories

| Invalid inventory | Rejections |
|---|---:|
| Missing individual commitment, registry available | 4/4 |
| Missing individual commitment, pinned offline | 4/4 |
| Extra individual commitment, registry available | 4/4 |
| Extra individual commitment, pinned offline | 4/4 |
| Extra prefix prediction | 4/4 |
| Missing required prefix prediction | 2/2 |

Both verification modes passed after restoration.

### 12.4 Quiescent abandoned-temporary removal

I independently introduced recognized installation temporaries at seven locations and exercised three authorized cleanup boundaries.

| Cleanup boundary | Ordinary | Prefix |
|---|---:|---:|
| Interrupted synthetic claim acquisition | 7/7 | 7/7 |
| Parent synchronous adoption | 7/7 | 7/7 |
| Pre-scoring finalization | 7/7 | 7/7 |
| **Total** | **21/21** | **21/21** |

**42/42 abandoned installation temporaries removed.**

During finalization, nonblocking shared-lock acquisition was attempted immediately before each protected removal.

| Exclusive ownership observation | Result |
|---|---:|
| Temporary removal under exclusive lock | 14/14 |
| Final lockfile removal under exclusive lock | 2/2 |
| **Total** | **16/16** |

The canonical claim receipt and legitimate operational diagnostic retained their original bytes, inodes and modification times through the applicable cleanup and read-only verification checks.

S:528–641,809–842.

**`AUD10-M1G-P2-01` — CLOSED retained.**

---

## 13. `AUD10-M1G-P1-01` — Publisher quiescence and concurrency

**Disposition — CLOSED retained.**

### 13.1 Genuine surviving-publisher schedules

I independently exercised spawned process-pool publishers with a committed sibling and abrupt claim-owning parent termination.

The surviving-publisher controls omitted the optional Linux parent-death signal to establish independent lock protection.

| Schedule | Active recovery | Evidence preserved | Subsequent verification |
|---|---|---|---|
| Ordinary, after shared-root check | REFUSED | Yes | PASS |
| Prefix, after shared-root check | REFUSED | Yes | PASS |
| Ordinary, before first live replacement | REFUSED | Yes | PASS |
| Prefix, before first live replacement | REFUSED | Yes | PASS |

The active worker remained paused while each protected operation was attempted.

| Protected operation | Fail-closed refusals |
|---|---:|
| Interrupted claim acquisition | 4/4 |
| Direct abandoned-installation cleanup | 4/4 |
| Pre-scoring finalization | 4/4 |
| Direct synchronous adoption | 4/4 |
| **Total** | **16/16** |

The active archive and synthetic external registry snapshots remained unchanged.

Following publisher release, all four schedules completed successfully, preserved the original sibling and passed both verifier modes.

### 13.2 Production parent-death-signal schedules

I repeated the four schedules with the production Linux worker initializer and parent-PID propagation.

S:462–480,4423–4428,8994.

All four paused workers terminated following abrupt parent death. The expected termination signal was independently observed.

| Schedule | Recovery action | Result |
|---|---|---|
| Ordinary, pre-publication | Authorized retry | PASS |
| Prefix, pre-publication | Authorized retry | PASS |
| Ordinary, active installation | Authenticated adoption | PASS |
| Prefix, active installation | Authenticated adoption | PASS |

All **4/4** preserved the previously committed sibling and passed both verification modes.

### 13.3 Same-attempt concurrent schedules

I paused one publisher after establishing the shared staging root and completed and ledgered its sibling before release.

| Schedule | Ordinary | Prefix |
|---|---|---|
| Shared staging root initially absent | PASS | PASS |
| Shared staging root initially present | PASS | PASS |

All **4/4** retained the active staging root, preserved the completed sibling and passed both verifier modes.

### 13.4 Standalone and interrupted workers

| Construction | Ordinary | Prefix |
|---|---|---|
| Standalone resumed worker, absent root | PASS | PASS |
| Standalone resumed worker, existing root | PASS | PASS |
| Interrupted after root check, no sibling | PASS | PASS |
| Interrupted after root check, completed sibling | PASS | PASS |
| Interrupted after job-directory creation, no sibling | PASS | PASS |
| Interrupted after job-directory creation, committed staged sibling | PASS | PASS |

**12/12 PASS.**

The independently repeated cross-attempt and same-attempt schedules support preservation of the existing publisher-quiescence closure.

**`AUD10-M1G-P1-01` — CLOSED retained.**

---

## 14. Publication, durability and operational diagnostic custody

### 14.1 Individual staging-cleanup interruptions

I terminated publishing children at the selected filesystem boundaries.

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
| Actual child exit status 137 | 13/13 |
| Original committed publication recovered | 13/13 |
| Installed payloads preserved | 46/46 |
| Three-variant archive completion | 13/13 |
| Structural verification | 13/13 |
| Full mock-oracle verification | 13/13 |

S:1669–1754,3312–3403.

### 14.2 Post-commit exception recovery

Eight independent exception boundaries were exercised per job type.

| Acceptance criterion | Result |
|---|---:|
| Accurate post-commit classification | 16/16 |
| Existing committed publication retained | 16/16 |
| Operational diagnostic persisted | 16/16 |
| Authenticated recovery | 16/16 |
| Three-variant completion | 16/16 |
| Structural verification | 16/16 |
| Full mock-oracle verification | 16/16 |

The worker retained successful publication evidence without overwriting installed job records with error records.

S:4957–5015.

**`AUD10-M1F-P1-01` — CLOSED retained.**

### 14.3 Secondary diagnostic-storage failure

I introduced a primary commitment-installation failure followed by a separate operational-diagnostic replacement failure.

| Acceptance criterion | Ordinary | Prefix |
|---|---|---|
| Original committed publication retained | PASS | PASS |
| Primary operational failure retained | PASS | PASS |
| Correct post-commit classification | PASS | PASS |
| `operational_error_persisted=False` | PASS | PASS |
| `operational_error_path=None` | PASS | PASS |
| Diagnostic persistence failure accurately reported | PASS | PASS |
| Authenticated recovery and both verifiers | PASS | PASS |

**2/2 PASS.**

S:4980–5015.

**`AUD10-M1G-P2-02` — CLOSED retained.**

### 14.4 Genuine pre-publication failures

| Failure boundary | Ordinary | Prefix |
|---|---|---|
| Before first staged prediction replacement | PASS | PASS |
| Before publication-marker replacement | PASS | PASS |

All **4/4** retained correct structured error accounting, pre-publication classification, absence of false committed-publication status and absence of a live successful commitment.

The separate evidence-preservation exception described in §9 remains assigned to the shared staging validator.

### 14.5 Adjacent publication boundaries

| Acceptance criterion | Result |
|---|---:|
| Ordinary publication-boundary interruptions | 10/10 |
| Prefix publication-boundary interruptions | 12/12 |
| Authorized pre-commit retries | 11 |
| Authenticated post-commit adoptions | 11 |
| Successful structural and full verification | **22/22** |

The independent matrix covered initial staging, individual staged payload completion, marker commitment, live installation and completed cleanup.

### 14.6 Durable-write interruptions

I interrupted each applicable staged and live installation write at three durability boundaries.

| Boundary | Ordinary | Prefix |
|---|---:|---:|
| After temporary synchronization, before replacement | 7/7 | 9/9 |
| After replacement, before directory synchronization | 7/7 | 9/9 |
| After directory synchronization | 7/7 | 9/9 |
| **Total** | **21/21** | **27/27** |

| Acceptance criterion | Result |
|---|---:|
| Durable-write recovery | **48/48** |
| Authorized pre-commit retries | 23 |
| Authenticated post-commit adoptions | 25 |
| Previously installed artifacts preserved | 41/41 |
| Genuine abandoned installation temporaries | 7 |
| Residual completed-archive installation temporaries | **0** |
| Structural verification | 48/48 |
| Full mock-oracle verification | 48/48 |

S:323–399,1380–1521,3312–3403,3514–3615.

### 14.7 Consolidated publication and durability matrix

| Matrix | Cases | Passed |
|---|---:|---:|
| Individual cleanup interruptions | 13 | 13 |
| Post-commit exceptions | 16 | 16 |
| Secondary diagnostic-storage failures | 2 | 2 |
| Pre-publication controls | 4 | 4 |
| Adjacent publication boundaries | 22 | 22 |
| Durable-write interruptions | 48 | 48 |
| **Total** | **105** | **105** |

**Publication-boundary regression preservation — 105/105 PASS.**

---

## 15. M1b-03 — Progress reconciliation, nonce turnover and external ledger custody

### 15.1 Independent genuine interruption matrix

I used synthetic claims with production-format completed-job recording and genuine child-process termination during progress recording, progress reconciliation and nonce turnover.

| Recovery matrix | Completed archives | Structural | Full |
|---|---:|---:|---:|
| Single turnover interruptions | 9/9 | 9/9 | 9/9 |
| Ordered turnover interruption pairs | 9/9 | 9/9 | 9/9 |
| Combined progress and turnover interruptions | 16/16 | 16/16 | 16/16 |
| Mid-Phase-1 reconciliation interruptions | 18/18 | 18/18 | 18/18 |
| **Total** | **52/52** | **52/52** | **52/52** |

All **104/104** required verifier calls passed.

The independent checks confirmed preservation of the first completed-job ledger entry, initial publication nonce, claim identity, applicable installed-file bytes, inodes and modification times, and original ledger prefix through three-variant completion.

S:5343–5497,5567–5646,6118–6244,6528–6685.

**M1b-03 closure retained.**

### 15.2 Negative external ledger custody

I independently modified the synthetic external ledger-head document and tested interrupted recovery and completed-archive verification.

| Invalid condition | Resume | Structural | Full |
|---|---|---|---|
| Unrelated nonce history | REJECT | REJECT | REJECT |
| Greater-than-one nonce jump | REJECT | REJECT | REJECT |
| Contradictory progress-chain commitment | REJECT | REJECT | REJECT |
| Unknown ledger-head field | REJECT | REJECT | REJECT |
| Timestamp predating claim acquisition | REJECT | REJECT | REJECT |
| Invalid timestamp | REJECT | REJECT | REJECT |

**18/18 negative ledger checks rejected.**

The restored archive passed both verification modes.

S:5648–5698,6118–6244,6847–7055.

The external ledger's successful negative controls remain consistent with the narrower receipt-fallback discrepancy identified in §6. The authoritative recovery path validates nonce history more strictly than the direct-publication fallback.

**External ledger custody — PASS retained.**

---

## 16. Scientific and statistical regression preservation

### 16.1 Registered non-fitting numerical battery

**`AUD10-M1F-P2-01` — CLOSED retained.**

I independently executed the registered numerical assertions through T:1798 and instrumented the comparison counts.

| Diagnostic family | Independent comparisons | Result |
|---|---:|---|
| Population registered pairwise | 378 | **378/378 PASS** |
| Finite-draw registered pairwise | 4,536 | **4,536/4,536 PASS** |
| Remaining finite-draw proper-subset and displayed-value comparisons | 6,480 | **6,480/6,480 PASS** |
| **Complete finite-draw battery** | **11,016** | **11,016/11,016 PASS** |

All included registered assertions passed at their existing thresholds.

The fitting section beginning at T:1809 was excluded.

T:1088–1798, particularly T:1276–1282,1325–1337,1695–1719.

**Historical scientific `P0-01` closure retained.**

### 16.2 Genuine development unavailable-EIF scoring

**`AUD10-M1F-P2-02` — CLOSED retained.**

The registered integration test generated genuine development-law records using supplied predictions.

I independently copied that zero-fit fixture within the audit's temporary directory, reloaded the records and rebuilt the applicable job manifests and run metadata for each mutation.

| Development inventory | Records |
|---|---:|
| Candidate | 144 |
| Historical V35 | 120 |
| Historical Round 9 | 120 |
| **Total** | **384** |

The clean development fixture returned `11111` and `promotion_eligible=True` through both scoring paths.

For every applicable development record and role, I removed the mandatory unavailable-EIF field while preserving the remaining oracle representation.

| Role | In-memory rejection | Disk rejection | Fresh mapping rejection |
|---|---:|---:|---:|
| Candidate | 8/8 | 8/8 | 8/8 |
| Historical V35 | 8/8 | 8/8 | 8/8 |
| Historical Round 9 | 8/8 | 8/8 | 8/8 |
| **Total** | **24/24** | **24/24** | **24/24** |

All **48/48** scoring mutations produced `00000` and `promotion_eligible=False`.

All **24/24** independent fresh mapping comparisons identified the omitted field.

Both scoring paths returned to `11111` with promotion eligibility after restoration.

R:2855–2890,4391–4408,4446–4465. J:3163–4001,4135–4216.

**Historical scientific `P0-03` and shared `P1-03` closures retained.**

### 16.3 Scientific certification boundary

The independent evidence supports preservation of the following.

- Registered scientific generator mathematics.
- Scientific separation and manifest commitments.
- Registered numerical comparison controls.
- Development-adjudicator and record-scoring contracts.
- Development and sealed-runner estimator configuration commitments.
- Archival production implementation.

This audit performed **zero estimator fits**.

It makes no certification of fitted candidate performance, candidate superiority, actual M2 paired-baseline outcomes or production sealed performance.

**Scientific and statistical regression preservation — PASS within the authorized zero-fit scope.**

---

## 17. Governance, defaults, firewall and secrecy

### 17.1 Permanent retirement guards

I independently verified the ten retirement-registry source commitments against the governance registry and archival Git objects.

I exercised the permanent execution guard with an empty law roster for each retired suite.

| Check | Result |
|---|---:|
| Retired generator source SHA-256 commitments | **10/10 MATCH** |
| Retirement-registry membership | **10/10 MATCH** |
| Permanent execution refusals | **10/10 PASS** |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Archival legacy runner diff | **0 bytes** |
| Retired estimator executions | **0** |

L:61–86,1300–1334. H:109–124.

**Permanent retirement governance — PASS.**

### 17.2 Production default and frozen goldens

I constructed the bare production configuration and sealed-runner baseline factories without fitting them.

| Commitment | Independently recomputed value | Result |
|---|---|---|
| Bare V35 algorithmic configuration | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Sealed-runner V35 factory | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Frozen Round 9 configuration | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| Production default | `V35_BASE` | PRESERVED |
| Frozen v2 golden payloads | 4/4 | **BIT-EXACT** |

The historical golden-vector test compared production encoding against the independent reference representation and precommitted digest values.

R:1352–1391. S:110–119,4386–4420.

`tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`.

**Production defaults and historical goldens — PASS.**

### 17.3 AST firewall

I independently enumerated the generator's top-level declarations, verified direct identifier registration and applicable string protection, and executed the production source audit and registered negative fixtures.

| Check | Result |
|---|---:|
| Scientific declarations independently enumerated | 117 |
| Direct forbidden-identifier registration | **117/117** |
| Applicable string protection | **117/117** |
| Production pipeline Python files | **31** |
| AST violations | **0** |
| Registered negative firewall fixtures | PASS |

A:183–216,2960–2985. T:2379–2453.

**AST firewall — PASS.**

### 17.4 Encoder, tokenizer and live provenance

I exercised manifest-enabled production provenance capture and independently compared the returned fields against the frozen expectations.

| Commitment | Result |
|---|---|
| Raw tokenizer JSON | MATCH |
| Combined tokenizer bundle | MATCH |
| Encoder weights | MATCH |
| Generator SHA-256 | MATCH |
| Live sealed manifest SHA-256 | MATCH |
| Exact Git HEAD | MATCH |
| Git dirty flag | False |
| Archival estimator tree | MATCH |
| Independently reconstructed working-tree provenance | MATCH |

**5/5 scientific and encoder provenance commitments match.**

S:92–119,915–1091.

### 17.5 Public-material secrecy

I screened the six M1k-to-M1l changed public files and the broader archival-to-M1l changed public inventory.

The protected generator supplied the confidential comparison inventory and was excluded from the public-file target set.

| Review | Result |
|---|---:|
| M1k-to-M1l changed public files | 6 |
| Archival-to-M1l changed public files | 24 |
| Protected rendered-language four-gram intersections | **0** |
| Protected root literal intersections in the screen | **0** |
| Complete protected lexical phrase intersections in the screen | **0** |
| Protected clinical code intersections in the screen | **0** |
| Registered rendered context/query overlap assertions | PASS |
| Protected disclosures in this report | **0** |

T:571–645.

This is scoped negative evidence over the reviewed material. It does not establish exhaustive semantic disjointness outside that inventory.

**Public-material secrecy — PASS within the reviewed scope.**

### 17.6 Dry-run plan and pre-freeze launch lock

The requested dry-run command completed successfully under the specified offline environment.

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
~/thisenv/bin/python3.13 scripts/swarm/run_r10_sealed_eval.py --dry-run-plan
```

| Check | Result |
|---|---|
| Planned total jobs | 768 |
| Exact Git HEAD | MATCH |
| Git dirty flag | False |
| Archival estimator-tree identity | MATCH |
| Generator and manifest pins | MATCH |
| Independently recomputed live manifest | MATCH |
| Encoder and tokenizer provenance | MATCH |
| Frozen-estimator authorization | **False** |
| Reason | `PENDING_M3_FREEZE_COMMIT` |
| Production claim registry | Absent |
| Production claim acquisition | None |
| Production sealed execution | None |

The dry-run branch captures provenance without live manifest generation. I separately exercised the manifest-enabled provenance path and directly compared all five scientific and encoder commitments.

Both paths refused frozen-estimator authorization for the expected unpinned placeholder.

The placeholder remains at S:110.

Frozen-estimator authorization requires a valid authenticated commit at S:1202–1219.

The production driver performs its frozen-provenance validation before claim acquisition at S:8782–8805.

The dry-run branch returns without launching evaluation at S:9291–9324.

**Strict pre-freeze sealed launch lock — PASS.**

---

## 18. Registered-test coverage assessment

The M1l regression at K:7802–8496 materially improves the registered coverage.

It includes direct-publication unauthorized nonces, incompatible writer provenance, nested prefix commitments, checkpoint contradictions, validation digests, trailing-content refusal, numerical overflow and a legitimate cross-nonce positive control.

The independent audit identified several limits to the registered acceptance evidence.

| Coverage limitation | Citation | Independent audit treatment |
|---|---|---|
| Registered staged snapshots omit modification times | K:8093–8094 | Compared bytes, inode and nanosecond modification time |
| Nominal repeated-refusal helper takes a single exception-route attempt | K:8201–8226 | Exercised two structured exception attempts against retained evidence |
| Registered primary helper enumerates four route configurations | K:8183–8190 | Also exercised digest-only and actual production-resolver configurations |
| Registered contradictory job mutations retain a genuine finalized job | K:8378–8411 | Added temporary-only and finalized-only controls |
| Registered truncation tests emphasize complete trailing content and selected completed identity contradictions | K:8413–8472 | Added completed checkpoint and nested validation contradictions in interrupted production writes |
| Registered history testing assumes a compatible receipt | K:8474–8496 | Compared receipt fallback with canonical claim-history validation and explicitly supplied history |

The 92 passing tests establish successful execution of their registered assertions. Independent extensions are necessary to establish the stronger shared-validator parity claim.

---

## 19. Consolidated open severity register

### 19.1 M1 P0

**None.**

Previously closed scientific P0 findings remain closed.

| Prior finding | Disposition |
|---|---|
| `P0-01` | CLOSED retained. Exact scientific source, normalized AST and numerical controls verified. |
| `P0-03` / shared `P1-03` | CLOSED retained. Genuine development unavailable-EIF representation and all-role scoring verified. |

### 19.2 M1 P1

**One existing targeted finding remains open.**

| ID | Status | Scope | Independent determination |
|---|---|---|---|
| **`AUD10-M1E-P1-01`** | **PARTIAL** | S, uncommitted Phase-1 cleanup authorization and evidence preservation | Direct-publication receipt history can disagree with authoritative history. Genuinely interrupted documents containing completed contradictory checkpoint or validation commitments can be deleted. Additional malformed encoding and trailing-content cases remain accepted. |

The finding remains material because it establishes destructive loss of contradictory evidence before the publication commitment point, followed in applicable cases by successful verification of replacement archives.

No incorrect fitted scientific result or alteration of a ledgered production prediction was established.

Previously targeted P1 closures remain intact.

| Finding | Disposition |
|---|---|
| `AUD10-M1G-P1-01` | **CLOSED retained** |
| `AUD10-M1F-P1-01` | **CLOSED retained** |

### 19.3 M1 P2

**None.**

The cosmetic end-of-file whitespace observation and explicitly excluded timestamp comparisons do not warrant separate custody findings.

### 19.4 Separate Pre-M3 hardening register

| Severity | Open findings |
|---|---|
| P0 | **None** |
| P1 | **None** |
| P2 | **None** |

| Prior finding | Disposition |
|---|---|
| `AUD10-M1G-P2-01` | **CLOSED retained.** Completed-archive cleanliness, quiescent cleanup, commitment inventories and offline type-preserving equality verified. |
| `AUD10-M1G-P2-02` | **CLOSED retained.** Secondary operational-diagnostic persistence failures correctly reported. |

The remaining shared-validator issue is counted once under its original M1 finding.

### 19.5 Consolidated severity determination

| Governance scope | P0 | P1 | P2 | Gate |
|---|---:|---:|---:|---|
| Scientific benchmark and M2 development artifacts | 0 | 0 | 0 | Scoped waiver acknowledged |
| M1 sealed-runner custody remediation | 0 | **1** | 0 | **BLOCK** |
| Separate Pre-M3 hardening | 0 | 0 | 0 | Standing sealed hold remains active |
| **Total distinct findings** | **0** | **1** | **0** | **BLOCK** |

---

## 20. Required acceptance evidence for the next remediation pin

The remaining remediation can stay concentrated in S and K.

### 20.1 Authoritative publication-nonce history

The next pin should establish all of the following.

1. Every destructive cleanup caller derives its authorization from sufficiently authenticated claim history.
2. Direct publication refuses contradictory receipt history before destructive cleanup.
3. Current and historical nonces are reconciled consistently with the runner's existing canonical claim-history requirements.
4. Legitimate prior-attempt recovery continues to work.
5. The inconsistent-receipt construction refuses twice while preserving all evidence for all three JSON roles and both job types.

The existing canonical history contract at S:5289–5315 and authoritative recovery checks at S:6118–6244 provide relevant comparison behavior.

### 20.2 Affirmative contradictions inside partial documents

The partial-document validator should preserve already-completed evidence whenever sufficient information exists to demonstrate contradiction.

| Evidence | Required invariant |
|---|---|
| Completed claim identity | Correct expected value and JSON type |
| Completed estimator configuration | Compatible with independently authenticated applicable evidence |
| Completed checkpoint configuration | Compatible with available canonical reconstruction or independently matching evidence |
| Completed validation digest | Compatible with the authenticated full prediction |
| Completed applicable prefix commitments | Compatible with independently readable prefix evidence |
| Repeated completed material fields | No affirmative contradiction with other authenticated staged entries |

The correction must preserve genuine empty and interrupted writer recovery, including cases where insufficient bytes exist to reconstruct a complete field.

### 20.3 Exact partial-write classification

Require classification consistent with the registered single-object serialization and the claimed JSON grammar.

The acceptance matrix should distinguish genuine interrupted multibyte characters from invalid terminal encoding and recognize only applicable JSON whitespace after complete documents.

Positive controls should continue to include every proper prefix of actual sampled production-writer output.

### 20.4 Mandatory additional negative constructions

| Construction | Required outcome |
|---|---|
| Direct-publication nonce absent from authenticated claim history despite inconsistent receipt | Refuse and preserve |
| Completed checkpoint contradiction in genuinely interrupted job writer output | Refuse and preserve |
| Completed validation-digest contradiction in genuinely interrupted job writer output | Refuse and preserve |
| Genuine staged job accompanied by truncated contradictory material evidence | Preserve entire inventory |
| Completed incompatible identity value of incorrect JSON type | Refuse and preserve |
| Invalid terminal UTF-8 | Refuse and preserve |
| Complete matching JSON followed by non-RFC whitespace | Refuse and preserve |
| Repeated recovery against retained evidence | Refuse again without changing bytes, inodes or modification times |
| Pre-publication exception with incompatible staging | Preserve evidence and correct structured failure accounting |
| Genuine partial and matching writer controls | Recover through supported authenticated paths |

The primary matrix should continue to exercise direct publication, resumed worker, exception cleanup, identity-resolved parent and identity-deficient parent configurations.

Production-resolver repetitions should remain mandatory for the provenance and cross-entry acceptance criteria.

### 20.5 Preserve all successful regression evidence

| Existing acceptance matrix | Required retained result |
|---|---:|
| Registered combined pytest | 92/92 plus new regressions |
| Original helper identity refusal | 24/24 |
| New ownership-argument refusal | 18/18 |
| Incomplete explicit parent identity | 6/6 |
| Audit #1j incompatible-prefix cases | 15/15 |
| Audit #1j wrong-study JSON temporaries | 30/30 |
| Audit #1k direct unauthorized-nonce cases | 6/6 |
| Genuine incompatible production-writer provenance | 16/16 |
| Applicable complete-document prefix matrix | 180/180 |
| NPZ metadata contradictions | 54/54 |
| Complete repeated-document material contradictions | 36/36 |
| Empty and interrupted writer recovery | 18/18 |
| Matching readable temporaries | 9/9 |
| Supported clean recovery routes | 8/8 |
| Surviving-publisher schedules | 4/4 |
| Production parent-death-signal schedules | 4/4 |
| Same-attempt concurrency schedules | 4/4 |
| Standalone and interrupted workers | 12/12 |
| Negative remnant matrix | 126/126 |
| Distinct payload conflicts | 35/35 |
| Matching remnant controls | 16/16 |
| Publication and durability matrix | 105/105 |
| Progress and nonce-turnover recovery | 52/52 |
| Negative ledger custody | 18/18 |
| Residual completed-archive installation temporaries | 0 |
| Recursive deletion and wildcard fallback occurrences | 0 |

Preserve all completed-archive cleanliness, offline commitment equality and exclusive quiescence protections verified in this audit.

### 20.6 Preserve immutable scientific and governance commitments

Preserve D, A, P, M, L, R, T, J, the archival `oci/` tree, both scientific manifest commitments, frozen historical goldens and the production default through this targeted remediation.

Retain the disclosed scoped M2 governance conditions and the independent Gate 2 and Gate 3 audit requirements.

The present evidence supplies no scientific justification for changing the benchmark, protocol, development adjudicator or production estimator implementation.

---

## 21. Final independent disposition

Milestone 1l establishes substantial and independently verified progress.

All thirteen submitted file commitments and both live manifest commitments match. The normalized executable generator AST is identical. All **92 registered tests** pass.

The original unauthorized-nonce, complete-document provenance, prefix commitment, validation digest, ordinary trailing-content and numerical-overflow reproductions from Audit #1k are corrected under their original conditions.

The historical custody regression matrices remain intact, including **126/126 remnant checks**, **35/35 payload conflicts**, **105/105 publication and durability cases**, **52/52 progress and turnover recoveries**, and **18/18 negative ledger checks**.

The independently established remaining discrepancies prevent full closure.

**Direct publication lost 6/6 unauthorized-nonce temporaries under inconsistent receipt history. Genuinely interrupted writer documents containing completed conflicting checkpoint commitments lost evidence in 10/10 identity-equipped cases. Completed validation-digest contradictions independently reproduced 10/10 losses.**

These results concern the same existing Phase-1 evidence-preservation contract. They leave one targeted M1 P1 finding open.

The scoped M2 development waiver remains technically supportable within its disclosed limitations. The formal M1 gate and sealed-runner hold remain unresolved.

# **Final Gate 1l verdict — BLOCK**

## **BLOCK — KEEP [HOLD: R10_SEALED_RUNNER_PRE_M3] ACTIVE**

| Authorization | Final disposition |
|---|---|
| Scoped `[R10_M1_DEV_LOCK]` at `52a7472c` | Acknowledged under documented waiver |
| Scoped development-only `[R10_DEV_UNLOCK]` | Existing waiver preserved |
| Full `[R10_M1_LOCK]` | **WITHHELD** |
| `[HOLD: R10_SEALED_RUNNER_PRE_M3]` | **ACTIVE** |
| Dedicated M2 Mid-Dev Audit #2 | **REQUIRED** |
| Dedicated M3 Pre-Freeze Audit #3 | **REQUIRED** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE** |
| Production sealed execution authorization | **NONE** |

**Outstanding M1 severity — 0 P0, 1 P1, 0 P2.**

**Separate Pre-M3 hardening — 0 P0, 0 P1, 0 P2.**

**Scientific, statistical, DGP, protocol, manifest, development-adjudicator and production-estimator defects established — 0.**

**Final execution integrity — exact pinned HEAD, zero-byte archival estimator-tree diff, zero-byte immutable artifact diff, zero-byte pre/post repository status, zero protected-workspace changes, zero estimator fits, zero production sealed claims, zero protected report disclosures, and verified removal of all audit-created temporary directories and pytest cache.**