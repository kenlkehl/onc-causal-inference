# Astra — Round 10 Audit #1j: Milestone 1j Final Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026**  
**Audited HEAD** `e5eec10f39ea879b7d00692399d3e1c5ae4b2546`

---

## Executive Gate 1j Verdict

# **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**`[R10_M1_LOCK]` withheld. `[VETO/HOLD: R10_SEALED_UNSEAL]` remains strictly active through M2 and M3 Pre-Freeze Audit #3.**

Milestone 1j corrects every specific different-study-ID prediction failure demonstrated in Audit #1i §5.12. It also closes the remaining completed-archive temporary-file and offline commitment-type discrepancies.

All **90/90 registered tests passed**. The immutable scientific artifacts, live manifests, normalized executable generator AST, production estimator tree, retirement locks, development adjudication, numerical controls and publisher-quiescence protections remain intact.

One targeted M1 P1 remains **PARTIAL**.

**`AUD10-M1E-P1-01` — Uncommitted Phase-1 authentication still permits deletion of incompatible study evidence.**

Independent extensions established two remaining deficiencies.

1. **Digest-only parent adoption.** The fallback still accepts a same-ID prefix prediction with a different study-input digest, and an inapplicable prefix prediction on an ordinary job. Both constructions deleted the staged evidence, requeued the job, completed three-variant archives and passed both verifier modes. A stronger construction containing both genuine interrupted predictions and a separate readable, incompatible prefix temporary produced the same result.

2. **Readable wrong-study JSON temporaries.** Genuine production-format job, commitment and publication-marker temporaries belonging to another synthetic study were deleted across all four cleanup callers, including identity-resolved parent adoption. All **30/30** tested constructions lost the foreign evidence. The **24/24** applicable non-exception constructions subsequently completed three-variant archives and passed both verifier modes.

These are direct extensions of the existing targeted requirement to preserve foreign or incompatible uncommitted staging evidence. They do not establish a scientific defect, a cryptographic primitive failure, a production sealed execution or a failure of the pre-freeze launch lock.

The separate pre-M3 P2 is **CLOSED**.

### Independent verification summary

| Acceptance evidence | Result |
|---|---:|
| Submitted file SHA-256 commitments | **13/13 MATCH** |
| Live scientific manifest commitments | **2/2 MATCH** |
| Normalized executable generator AST | **MATCH** |
| Combined adjudicator and sealed-runner pytest | **90/90 PASS** |
| Isolated `-k astra_m1j` | **1/1 PASS** |
| Original wrong-study prediction alone | **8/8 preserved** |
| Original wrong-study prediction alongside genuine interruption | **8/8 preserved** |
| Additional digest-only different-ID controls | **4/4 preserved** |
| Original unrecognized foreign-file constructions | **8/8 preserved** |
| Genuine partial production-write recovery | **8/8 PASS** |
| Extended incompatible-prefix digest-only controls | **3/3 evidence losses** |
| Readable foreign JSON temporary constructions | **30/30 evidence losses** |
| Extended visible temporary-file rejection | **168/168 rejected** |
| Hidden temporary-file rejection | **56/56 rejected** |
| Empty staging-root rejection | **4/4 rejected** |
| Leftover publisher-lock rejection | **4/4 rejected** |
| Offline type-preserving commitment comparisons | **12/12 rejected** |
| Missing and extra individual commitments | **16/16 rejected** |
| Genuine surviving-publisher schedules | **4/4 PASS** |
| Linux parent-death-signal schedules | **4/4 PASS** |
| Protected recovery operations during active publication | **16/16 refused** |
| Same-attempt concurrent schedules | **4/4 PASS** |
| Standalone and interrupted-worker controls | **12/12 PASS** |
| Previously failing surviving-marker discrepancies | **16/16 rejected twice** |
| Genuine post-marker-crash manifest contradictions | **4/4 rejected twice** |
| Complete-live unledgered negative matrix | **54/54 rejected twice** |
| Reconstruction and ledgered-remnant negative matrix | **72/72 rejected twice** |
| Post-install staged mutations | **4/4 rejected** |
| Payload conflicts | **35/35 rejected twice** |
| Matching-remnant clean controls | **16/16 PASS** |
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

### Consolidated open severity

| Scope | P0 | P1 | P2 |
|---|---:|---:|---:|
| M1 development-unlock blockers | **0** | **1** | **0** |
| Pre-M3 sealed-unseal hardening | **0** | **0** | **0** |
| **Total distinct open findings** | **0** | **1** | **0** |

**Scientific, statistical, DGP, protocol, manifest, development-adjudicator and production-estimator defects established — 0.**

---

## 1. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `e5eec10f39ea879b7d00692399d3e1c5ae4b2546` |
| M1i ancestor | `cfac77ba07f448c20e0cbccc9dbda497cc525c10` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival-to-M1j `oci/` diff | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| M1i-to-M1j requested immutable path diff | **0 bytes** |
| D / A / P / M / L / R / T / J individual content changes | **None** |
| Archival legacy runner diff | **0 bytes** |
| M1i-to-M1j changed files | 6 |
| Remediation delta | 2,906 insertions, 92 deletions |
| `rmtree` occurrences in S | **0** |
| `shutil` occurrences in S | **0** |
| Executable `os.unlink` sites in S | 10 |
| Executable `os.rmdir` sites in S | 4 |
| Uncommitted-cleanup callers in S | 4 |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted by audit | **0 / 0 / 0** |
| Other audit-created files under `/data1/ken/pcori_dev/` | **0** |
| Interpreter | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Required environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits | **0** |
| Production sealed execution / claim acquisition | **0 / 0** |
| Production sealed claim registry | Absent before and after |
| Prohibited prose-suite access | **0** |
| Protected sealed disclosures in this report | **0** |
| `/tmp/pytest_astra_r10_m1j` | Removed, absence verified |
| `/tmp/astra_r10_m1j` and all nested audit/test directories | Removed, absence verified |

The independently recomputed working-tree provenance commitment is

`3dd930c53bdf4fd29288c5960830160759f808fa0317c3bbe146ea86d571c9ac`

The preceding external Audit #1i report independently reproduced SHA-256

`7f57360f30dd74b2f2bc74afeb8b514d779ecea5114c26be6caf7616b8d63cdd`

### 1.1 Execution methodology

I reviewed Audit #1i, the six-file remediation delta, current publication and recovery implementation, governance requirements and registered regression tests.

Independent custody experiments exercised the actual claim, publication, installation, cleanup, ledger, recovery and verification functions against synthetic archives confined to `/tmp`.

The experiments reused the repository's synthetic study, prediction, record and mock-rescoring fixtures. Independent harnesses supplied the mutation, interruption, scheduling, authentication, evidence-snapshot and acceptance logic.

Worker experiments replaced the estimator factory with supplied prediction providers. These providers performed no parameter learning or causal estimation.

Where production study resolution was relevant, I separately exercised the actual nested resolver definitions from S:7817–7849 using synthetic laws and studies. No production sealed law was sampled during custody experiments.

Genuine publication interruptions used child-process termination through `os._exit(137)`. Publisher-survival and parent-death-signal experiments used spawned process-pool workers.

The scientific numerical battery was limited to its non-fitting portion through T:1798.

### 1.2 Audit-harness corrections

Two initial harness assumptions required correction.

- The first remnant harness checked ledger membership after parent adoption had already mutated the supplied ledger mapping. I corrected it to capture membership before adoption and account for the verified, previously ledgered tasks returned to the worker queue.
- An initial positive abstention fixture had inconsistent fold metadata for its synthetic study. I replaced it with a verifier-valid synthetic abstaining baseline and established successful structural and full verification before performing the type mutations.

The affected matrices were rerun successfully after those corrections.

### 1.3 Registered test execution

| Execution | Result | Elapsed |
|---|---:|---:|
| Combined adjudicator and sealed-runner pytest | **90 passed** | 491.14 s |
| Isolated `-k astra_m1j` | **1 passed, 89 deselected** | 44.54 s |
| Sealed dry-run plan | **PASS** | — |

Every pytest invocation used the required `-o cache_dir=/tmp/pytest_astra_r10_m1j`, with separate temporary test directories.

**Registered regression verdict — PASS.**

---

## 2. Artifact and manifest commitments

### 2.1 SHA-256 registry and citation key

I independently hashed each submitted working-tree file and verified equality with its pinned Git blob. For the eight immutable artifacts, I additionally verified direct equality with the corresponding M1i blobs.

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
| S | `scripts/swarm/run_r10_sealed_eval.py` | `c04af4f54df8a037685c12e570567621eb00c34854aeaeed44d52ece5c52b74a` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `efc6f5d44f08ff1eee82019f4bd920f98384b9a8bbcb5c484d4655ff5436c0e2` | MATCH |
| H | `docs/swarm/round10/honesty_r10.md` | `c3f563625616c8a335ac637977228ead2717fa6cdfd2d8f0bfb4630fb52de07c` | MATCH |
| G | `docs/swarm/honesty_guard_log.md` | `b97b08f133d55ad95d139ff014631823e77e38ab804ff292d2bd20ebf258e289` | MATCH |
| E | `docs/swarm/round10/astra_audit_01i_m1.md` | `7f57360f30dd74b2f2bc74afeb8b514d779ecea5114c26be6caf7616b8d63cdd` | MATCH |

**13/13 submitted file commitments match.**

The additional changed governance document, `docs/swarm/round10/internal_audit_01_m1.md`, independently reproduced SHA-256

`3e4231e9a422b5b361901a877e6058b63ad578eb9691f3288f6ce1e1ca47e57e`

### 2.2 Remediation-delta scope

| Changed file | Insertions | Deletions |
|---|---:|---:|
| G | 34 | 0 |
| E | 1,574 | 0 |
| H | 27 | 14 |
| `docs/swarm/round10/internal_audit_01_m1.md` | 48 | 0 |
| S | 405 | 78 |
| K | 818 | 0 |
| **Total** | **2,906** | **92** |

The executable remediation is confined to S and K. The remaining changes comprise governance and audit documents.

The registered sealed-runner test additions preserve the previous test source.

**Remediation scope preservation — PASS.**

### 2.3 Live scientific manifests

I recomputed both live manifests, removed each self-reported digest and independently serialized the remaining document using sorted canonical JSON, compact separators and prohibited nonfinite numbers.

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Both results also match the digests returned by the live manifest functions.

The registered manifest coverage, balance and scientific separation checks passed.

D:4266–4316. T:399–480.

### 2.4 Normalized executable generator AST

I independently parsed both generator Git blobs under Python 3.13.7, removed only the `_eval_numeric_law` documentation-string node and hashed the resulting AST dumps.

| Check | Result |
|---|---|
| M1i normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| M1j normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| Normalized executable AST equality | **Exact** |
| Generator source delta | **0 bytes** |
| Scientific manifest drift | **None** |

**Artifact and manifest commitment verdict — 15/15 PASS, with exact normalized executable AST preservation.**

---

## 3. Complete two-item Audit #1i remediation disposition matrix

| Finding | Severity and scope | Disposition | Quantitative independent evidence |
|---|---|---|---|
| **AUD10-M1E-P1-01** | P1 — M1 development unlock | **PARTIAL** | Original different-ID prediction failures corrected across 8/8 alone and 8/8 genuine-interruption constructions, plus 4/4 additional digest-only controls. All prior committed-marker, remnant, conflict and installation regressions passed. However, 3/3 extended incompatible-prefix constructions lost evidence through digest-only adoption. Readable foreign JSON temporaries were deleted in 30/30 constructions across all callers. Applicable replacement archives subsequently passed both verifiers. S:1755–1799,1828–1864,1886–1938,1962–1980,1985–2084,2396–2409,3651–3662,3910–3924,4934–4981,7817–7859. K:6204–6224,6690–6865. |
| **AUD10-M1G-P2-01** | P2 — Pre-M3 sealed-unseal hardening | **CLOSED** | All 168 visible temporary-file checks, 56 hidden temporary checks, four empty staging-root checks and four leftover-lock checks rejected. Offline Boolean-to-integer and integer-to-float substitutions rejected 12/12. Missing and extra individual commitments rejected 16/16. Canonical receipts and legitimate operational diagnostics retained. Automatic cleanup removed 42/42 abandoned temporaries with 16/16 independently observed exclusive-lock protections. S:598–659,662–805,807–840,6231–6238,6597–6615,6703–6710,6831–6836. K:6958–7011. |

**Disposition summary — one CLOSED, one PARTIAL, zero unchanged OPEN.**

The previously closed `AUD10-M1G-P1-01` remains **CLOSED**.

---

## 4. AUD10-M1E-P1-01 — Study-authenticated uncommitted cleanup

**Disposition — PARTIAL, M1 BLOCKER**

### 4.1 Remediation architecture

The old `_is_recognized_uncommitted_stage_filename` implementation has been removed.

Its replacement comprises:

- `_verify_uncommitted_npz_entry` at S:1755–1799.
- `_cleanup_uncommitted_stage_dir` at S:1802–2084.
- Expanded study-identity and digest arguments at all four call sites.
- An optional parent `study_identity_resolver`.
- Production nested study-object, digest and identity resolvers at S:7821–7849.

The NPZ helper reads prediction metadata and checks the suite, variant, law, draw, control, expected seed, embedded study name, applicable expected study ID and applicable expected study-input digest.

The inventory helper defers prefix prediction processing until full prediction entries have been examined.

It then applies cross-role checks before entering its deletion loop.

These changes correct the specific previously demonstrated different-ID prediction failures.

### 4.2 Four-caller identity propagation

| Cleanup route | Full-study ID | Full digest | Applicable prefix ID | Applicable prefix digest | Prefix eligibility |
|---|---|---|---|---|---|
| Direct publication | Supplied | Supplied | Supplied | Supplied when available | Paired prediction supplied |
| Standalone resumed worker | Derived | Derived | Derived | Derived | Derived from law and study |
| Pre-publication exception handler | Derived | Derived | Derived | Derived | Derived from law and study |
| Parent with production resolver | Derived | Derived | Derived | Derived | Derived from law and study |
| Parent, direct digest-only invocation | **Unavailable** | Supplied | **Inferred or unavailable** | **Unavailable** | **Variant/control fallback** |

Relevant implementation sites:

- Direct publication at S:2396–2409.
- Worker identity derivation at S:3370–3383.
- Resumed-worker cleanup at S:3651–3662.
- Exception cleanup at S:3910–3924.
- Parent adoption interface at S:4588–4625.
- Parent fallback and cleanup at S:4934–4981.
- Production resolver at S:7817–7859.
- Deterministic prefix-study construction at R:571–595.

The production resolver returned the correct full and applicable prefix identities and digests in the synthetic controls.

**Consistent enforcement across every supported invocation remains incomplete.**

### 4.3 Wildcard study-name fallback

The original unconditional filename-only recognition fallback is gone.

However, two variable-study-name capture expressions remain.

| Expression | Definition | Applicable use |
|---|---|---|
| `full_digest_re` | S:1848–1850 | S:1962–1980 |
| `pref_digest_re` | S:1862–1864 | S:1991–1995,2027–2049 |

The replacement full-prediction fallback additionally verifies the supplied full-study digest. This is a substantive improvement over M1i.

The prefix fallback remains weaker because no expected prefix digest is available in the direct digest-only construction.

The governance checklist expressly requires removal of the wildcard study-name fallback and exact study-specific identity propagation across the four callers.

H:270. G:1821,1826.

**Literal wildcard-removal acceptance criterion — NOT SATISFIED.**

The independent experiments below establish a corresponding behavioral deficiency.

### 4.4 Read-only inventory and deletion order

The new cleanup implementation performs its inventory and applicable metadata checks before the deletion loop.

| Operation | Citation | Assessment |
|---|---|---|
| Directory-type validation | S:1822–1827 | Present |
| Exact full/prefix filename construction | S:1838–1864 | Present when identity supplied |
| Per-entry file-type and marker rejection | S:1873–1885 | Present |
| Staged job and commitment JSON inspection | S:1886–1935 | Partial |
| JSON temporary recognition | S:1936–1938 | **Filename-only acceptance** |
| Full prediction metadata verification | S:1940–1983 | Present |
| Deferred prefix verification | S:1985–2051 | Conditional |
| Cross-role study checks | S:2053–2078 | Conditional |
| First uncommitted-file unlink | S:2080–2082 | After inventory |
| Empty per-job directory retirement | S:2083–2084 | Bounded |

No destructive unlink precedes the completed inventory pass.

The remaining problem is that the inventory pass accepts some entries without sufficient evidence of study compatibility.

**Validate-before-delete sequencing — PASS.**

**Complete study/digest authentication before deletion — PARTIAL.**

---

## 5. Independent Phase-1 evidence experiments

### 5.1 Original Audit #1i §5.12 — Wrong-study prediction alone

I created isolated synthetic claims and used the registered prediction writer to create a valid-format prediction belonging to a different synthetic study.

For each caller, I exercised ordinary and prefix jobs, repeated the applicable refusal and compared staged file bytes, inodes and nanosecond modification times.

| Cleanup route | Ordinary | Prefix |
|---|---|---|
| Direct publication | REFUSED ×2, preserved | REFUSED ×2, preserved |
| Standalone resumed worker | REFUSED ×2, preserved | REFUSED ×2, preserved |
| Pre-publication exception cleanup | Structured error, preserved twice | Structured error, preserved twice |
| Identity-resolved parent adoption | REFUSED ×2, preserved | REFUSED ×2, preserved |
| Additional digest-only parent adoption | REFUSED ×2, preserved | REFUSED ×2, preserved |

**Original four-route matrix — 8/8 PASS.**

**Including additional digest-only controls — 10/10 PASS.**

For exception-handler repetitions, I retained the first structured error separately and reintroduced the same preserved staging directory during a second synthetic failure. I also confirmed that ordinary fresh re-entry refuses the existing error and staging evidence.

### 5.2 Original Audit #1i §5.12 — Wrong-study prediction alongside genuine interrupted staging

For each applicable construction:

1. Acquire an isolated synthetic claim.
2. Begin actual production-helper publication of supplied synthetic predictions.
3. Terminate the publishing child through `os._exit(137)` after the applicable prediction write.
4. Confirm absence of the publication marker and live artifacts.
5. Retain every genuine interrupted staging file.
6. Add a second production-format prediction belonging to another study.
7. Exercise the cleanup route twice.
8. Compare every staged file's bytes, inode and modification time against its original snapshot.

| Cleanup route | Ordinary | Prefix |
|---|---|---|
| Direct publication | REFUSED ×2, all preserved | REFUSED ×2, all preserved |
| Standalone resumed worker | REFUSED ×2, all preserved | REFUSED ×2, all preserved |
| Pre-publication exception cleanup | Structured error, all preserved twice | Structured error, all preserved twice |
| Identity-resolved parent adoption | REFUSED ×2, all preserved | REFUSED ×2, all preserved |
| Additional digest-only parent adoption | REFUSED ×2, all preserved | REFUSED ×2, all preserved |

| Acceptance criterion | Result |
|---|---:|
| Original four-route negative constructions | **8/8 PASS** |
| Additional digest-only negative constructions | **2/2 PASS** |
| Different-study evidence lost | **0** |
| Genuine interrupted files lost | **0** |
| Unexpected staged inode changes | **0** |
| Unexpected staged modification-time changes | **0** |

The four previously failing M1i different-ID constructions are corrected.

**Audit #1i §5.12 exact prediction reproductions — PASS.**

### 5.3 Original foreign-file constructions

I independently repeated the ordinary and prefix tests with an unrecognized foreign file alongside genuine interrupted prediction files.

| Route | Ordinary | Prefix |
|---|---|---|
| Direct publication | Preserved | Preserved |
| Resumed worker | Preserved | Preserved |
| Exception cleanup | Preserved | Preserved |
| Identity-resolved parent | Preserved | Preserved |
| Additional digest-only parent | Preserved | Preserved |

**8/8 original constructions passed, plus 2/2 additional digest-only controls.**

All expected structured exception results were retained.

### 5.4 Clean legitimate Phase-1 recovery

I repeated genuine initial prediction interruptions without foreign evidence.

| Route | Ordinary | Prefix |
|---|---|---|
| Direct publication retry | PASS | PASS |
| Standalone resumed worker | PASS | PASS |
| Pre-publication exception cleanup | Correct structured error | Correct structured error |
| Identity-resolved parent adoption | PASS | PASS |
| Digest-only parent adoption | PASS | PASS |

The eight applicable non-exception recoveries completed three-variant archives and passed both structural and full mock-oracle verification.

The two exception controls removed legitimate uncommitted staging and retained correct pre-publication failure accounting.

### 5.5 Genuine partially written production temporaries

I independently interrupted production writers while they were constructing the actual temporary files.

NPZ interruptions occurred before ZIP finalization. JSON interruptions occurred after writing a proper prefix of the serialized bytes.

| Interrupted temporary | Ordinary | Prefix |
|---|---|---|
| Applicable prediction NPZ | PASS | PASS |
| Staged job JSON | PASS | PASS |
| Staged commitment JSON | PASS | PASS |
| Staged publication-marker JSON | PASS | PASS |

**8/8 genuine partial-write controls recovered through the identity-resolved path.**

All eight completed three-variant archives and passed both verifier modes.

An additional digest-only invocation against an unreadable full-prediction temporary refused cleanup and preserved the evidence. Exact identity resolution then recovered successfully.

This is a meaningful limitation of the digest-only interface. Without a readable full prediction or an independently supplied study ID, the helper cannot confirm the filename's study identity.

S:1769–1777,1943–1980.

The tested identity-aware recovery path satisfies the legitimate partial-write requirement.

---

## 6. Residual AUD10-M1E-P1-01 evidence losses

### 6.1 Digest-only parent adoption lacks an authenticated prefix digest

The parent initializes `exp_pref_dig_u` to `None` at S:4940.

Without the optional identity resolver or relevant task metadata, it remains unavailable through the cleanup invocation at S:4969–4980.

For digest-only prefix entries, the helper infers the full study's ID from authenticated full prediction metadata and checks that the prefix uses the same ID.

S:2001–2005,2027–2049.

The subsequent cross-role checks require the expected prefix length and a prefix digest different from the full prediction digest.

S:2058–2074.

Those checks leave an important distinction unresolved. A different study input can legitimately have the same study ID and the same query length, with a different input digest.

The conditional digest comparison at S:1791–1794 cannot authenticate that prefix when the expected prefix digest is unavailable.

### 6.2 Same-ID, different-input prefix experiment

I constructed a second synthetic study with the original study ID and different factual inputs.

I independently constructed its prefix using the registered development prefix-slicing function and confirmed that its prefix digest differed from both the genuine full-study digest and genuine prefix digest.

The foreign prefix prediction was written through the registered prediction writer.

The directory contained an authentic interrupted full prediction and the incompatible prefix prediction.

| Cleanup route | Result |
|---|---|
| Direct publication | REFUSED, both preserved |
| Standalone resumed worker | REFUSED, both preserved |
| Pre-publication exception cleanup | Structured error, both preserved |
| Identity-resolved parent adoption | REFUSED, both preserved |
| Digest-only parent adoption | **ACCEPTED, both deleted** |

The digest-only parent requeued the job.

The resulting replacement archive completed successfully and passed both structural and full mock-oracle verification.

**Different-input prefix evidence preservation through direct digest-only parent adoption — FAIL.**

### 6.3 Inapplicable prefix experiment

I repeated the experiment using an ordinary synthetic candidate job for which no prefix prediction was applicable.

A genuine interrupted full prediction was accompanied by a valid-format same-study prefix prediction.

The prefix was incompatible with the job's expected publication inventory.

| Cleanup route | Result |
|---|---|
| Direct publication | REFUSED |
| Standalone resumed worker | REFUSED |
| Pre-publication exception cleanup | Structured error, preserved |
| Identity-resolved parent adoption | REFUSED |
| Digest-only parent adoption | **ACCEPTED, evidence deleted** |

The applicable fallback initializes prefix eligibility from candidate variant and factual control alone.

S:4937–4940.

The identity-aware path establishes the applicable law and study conditions at S:7836–7849.

The digest-only replacement archive again completed and passed both verifier modes.

**Prefix-eligibility consistency across supported parent invocations — FAIL.**

### 6.4 Different-input prefix alongside genuine full and prefix predictions

I independently strengthened the construction to retain both genuine interrupted predictions.

A second publishing child was interrupted immediately before replacement of a fully written, readable prefix NPZ temporary for the incompatible synthetic study input.

The temporary was transferred unchanged into the genuine interrupted staging inventory.

The resulting inventory contained:

- The genuine full prediction.
- The genuine prefix prediction.
- A separate readable prefix temporary belonging to different factual inputs under the same study ID.

| Recovery configuration | Result |
|---|---|
| Identity resolver, first attempt | REFUSED, all preserved |
| Identity resolver, second attempt | REFUSED, all preserved |
| Explicit complete task identities and digests, first attempt | REFUSED, all preserved |
| Explicit complete task identities and digests, second attempt | REFUSED, all preserved |
| Direct digest-only adoption | **ACCEPTED, all three deleted** |
| Subsequent three-variant completion | PASS |
| Structural verification | PASS |
| Full mock-oracle verification | PASS |

This construction also demonstrates that the cross-role logic does not require compatible prefix digests across multiple readable entries when the expected prefix digest is unavailable.

**Extended digest-only incompatible-prefix constructions — 3/3 evidence losses.**

### 6.5 Production resolver controls

I separately executed the actual M1j nested resolver definitions at S:7817–7849 against synthetic law objects.

| Independent construction | Ordinary | Prefix |
|---|---|---|
| Clean interrupted staging | Recovered and verified | Recovered and verified |
| Different study ID | Refused twice | Refused twice |
| Inapplicable or incompatible prefix | Refused twice | Refused twice |
| Wrong full-study digest | Refused twice | Refused twice |

The production resolver produces the required scientific identities and digests.

The digest-only deficiency is confined to the supported parent invocation without equivalent identity information. The next finding also affects the production identity-resolved route.

### 6.6 Readable wrong-study JSON temporaries

The uncommitted cleanup helper defines a filename grammar for job, commitment and publication-marker JSON temporaries.

S:1836.

The matching branch at S:1936–1938 immediately adds a matching entry to the deletion list and continues.

That branch does not inspect readable JSON content, embedded study identity, study digest or applicable prefix information.

This is materially different from the ordinary staged job and commitment processing at S:1886–1935.

The production JSON writer creates and synchronizes its temporary file before replacement.

S:321–347.

Therefore, genuine pre-replacement interruptions can leave a fully readable JSON temporary containing complete study identity information.

### 6.7 Independent production-format JSON temporary experiment

For each synthetic job, I generated an authentic interrupted publication containing its legitimate prediction evidence.

A separate publishing child used a different synthetic study, with the same job identity and applicable synthetic claim, and terminated immediately before replacing the selected JSON destination.

I verified that the resulting temporary:

- Was produced by the actual registered publication and durable-write code.
- Was fully readable as JSON.
- Contained the different synthetic study ID.
- Contained the different study-input digest.
- Had not undergone artificial editing of its serialized bytes.

I then placed that temporary unchanged beside the genuine interrupted prediction evidence.

The experiments covered ordinary and prefix jobs, all four cleanup callers and both parent identity configurations.

| Cleanup route | Wrong-study job temporary | Wrong-study commitment temporary | Wrong-study marker temporary | Total evidence losses |
|---|---:|---:|---:|---:|
| Direct publication | 2/2 | 2/2 | 2/2 | **6/6** |
| Standalone resumed worker | 2/2 | 2/2 | 2/2 | **6/6** |
| Pre-publication exception cleanup | 2/2 | 2/2 | 2/2 | **6/6** |
| Identity-resolved parent adoption | 2/2 | 2/2 | 2/2 | **6/6** |
| Additional digest-only parent adoption | 2/2 | 2/2 | 2/2 | **6/6** |
| **Total** | **10/10** | **10/10** | **10/10** | **30/30** |

All 30 constructions deleted the staged directory and its foreign JSON evidence.

| Subsequent outcome | Result |
|---|---:|
| Applicable non-exception replacement archives | **24/24 completed** |
| Structural verification of replacement archives | **24/24 PASS** |
| Full mock-oracle verification of replacement archives | **24/24 PASS** |
| Exception-handler structured error accounting | **6/6 retained** |
| Exception-handler foreign JSON evidence preservation | **0/6** |

I additionally repeated the wrong-study job-temporary construction using the actual production resolver definitions.

Both ordinary and prefix constructions deleted the foreign evidence and subsequently completed through both verification modes.

**Readable foreign JSON temporary preservation — FAIL across all four callers.**

### 6.8 Distinguishing legitimate partial writes from foreign evidence

The positive and negative experiments establish that the relevant distinction is practicable.

| Entry | Required disposition | M1j observed |
|---|---|---|
| Genuine truncated production temporary with established ownership | Recover | PASS |
| Readable genuine full prediction | Recover | PASS |
| Readable genuine prefix prediction with authenticated identity | Recover | PASS |
| Different-ID prediction | Refuse and preserve | PASS |
| Same-ID prefix with incompatible inputs and supplied prefix digest | Refuse and preserve | PASS |
| Same-ID prefix with incompatible inputs and digest-only parent | Refuse and preserve | **FAIL** |
| Inapplicable prefix with digest-only parent | Refuse and preserve | **FAIL** |
| Readable wrong-study JSON temporary | Refuse and preserve | **FAIL** |

The current JSON-temporary branch treats the entire filename class as disposable, including readable documents carrying affirmative evidence of a different study.

### 6.9 Severity and governance determination

The residual finding concerns the same cleanup helper, the same four replacement callers, the same Phase-1 staging inventory and the same evidence-preservation property that governed Audit #1i.

The applicable acceptance requirements remain explicit.

- Audit #1i §5.13 requires foreign staging evidence preservation across cleanup and exception paths.
- Audit #1i §5.14 requires consistent recognition across all four callers and refusal of incompatible predictions.
- Audit #1i §12A requires repeat refusal and preservation of unexpected evidence.
- H:270 requires exact full and applicable prefix identities and preservation of wrong-study or incompatible staging.
- G:1821,1826 requires study-specific cleanup across the four callers.

The findings establish actual evidence deletion before publication verification. Subsequent successful verification cannot recover evidence that was already removed.

The demonstrations do **not** establish:

- Loss of an externally ledgered production prediction.
- A substituted scientific endpoint.
- An incorrect fitted causal estimate.
- A cryptographic primitive failure.
- A bypass of the M3 freeze requirement.
- Production sealed execution.

Nevertheless, the explicitly targeted M1 evidence-preservation requirement remains incomplete.

**`AUD10-M1E-P1-01` — PARTIAL, P1 retained.**

---

## 7. Preservation of prior AUD10-M1E-P1-01 closures

### 7.1 Recursive deletion and destructive-call inventory

Independent AST enumeration confirmed the following executable call counts.

| Operation | Count |
|---|---:|
| `os.unlink` | 10 |
| `os.rmdir` | 4 |
| `rmtree` | 0 |
| `shutil` | 0 |
| `_cleanup_uncommitted_stage_dir` calls | 4 |

| Location | Operation | Assessment |
|---|---|---|
| S:341,391,447 | Durable and ordinary temporary exception cleanup | Existing ownership controls |
| S:587 | Quiescence lockfile retirement | Exclusive parent finalization |
| S:634 | Abandoned installation temporary removal | Exclusive parent cleanup |
| S:831 | Empty shared staging-root retirement | Parent-owned |
| S:1478 | Failed prediction temporary cleanup | Existing ownership controls |
| S:1733 | Authenticated staged payload retirement | Individually checked |
| S:1749 | Publication-marker retirement | Marker-last |
| S:1751 | Empty committed job-directory retirement | Bounded |
| S:2081 | Uncommitted staging-entry retirement | **Residual recognition deficiency** |
| S:2083 | Empty uncommitted job-directory retirement | Bounded |
| S:4984 | Empty shared staging-root retirement during adoption | Parent-owned |
| S:7967 | Aggregate commitment temporary cleanup | Existing ownership controls |

Recursive deletion remains completely removed.

### 7.2 Surviving publication-marker authentication

The centralized marker validator checks strict inventory, canonical timestamps, applicable byte commitments, strict integer fields, runtime representation and complete expected identity and provenance fields.

S:1608–1664,2087–2141.

The committed-bundle recovery path constructs and checks its expected marker before live installation.

S:2567–2825, particularly S:2776–2815.

I independently repeated the previously failing surviving-marker contradictions.

| Marker discrepancy | Parent ordinary | Parent prefix | Worker ordinary | Worker prefix |
|---|---|---|---|---|
| Contradictory manifest commitment | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Contradictory study ID | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Contradictory runtime | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Unknown additional marker field | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |

**16/16 previously failing constructions rejected twice.**

All contradictory staging and existing live evidence remained intact.

### 7.3 Genuine post-marker-crash manifest contradictions

I terminated publishing children immediately after the durable publication-marker operation and before live installation.

After confirming marker presence and absence of live artifacts, I introduced the contradictory manifest commitment.

| Recovery route | Ordinary | Prefix |
|---|---|---|
| Parent synchronous adoption | REJECT ×2 | REJECT ×2 |
| Standalone worker recovery | REJECT ×2 | REJECT ×2 |

**4/4 PASS.**

No conflicting staging evidence was removed.

### 7.4 Expanded remnant matrix

| Recovery branch | Parent | Worker | Total |
|---|---:|---:|---:|
| Complete live, unledgered | 27/27 | 27/27 | **54/54** |
| Missing-commitment reconstruction | 9/9 | 9/9 | **18/18** |
| Previously ledgered | 27/27 | 27/27 | **54/54** |
| **Total** | **63/63** | **63/63** | **126/126** |

Each negative construction was refused twice across separate claim recoveries.

The conflicting staged files and existing live artifacts retained their original bytes, inodes and modification times.

The original eight alternate-branch negative remnants are included in the applicable reconstruction and ledgered coverage.

S:2144–2216,2827–3069,3421–3540,4649–4785.

**Complete-live and alternate-branch evidence authentication — PASS retained.**

### 7.5 Post-install staged mutation controls

I introduced contradictory staging evidence after final live installation, immediately upon entry to ordered cleanup.

| Mutation | Ordinary | Prefix |
|---|---|---|
| Altered marker manifest | REJECT | REJECT |
| Altered staged job bytes | REJECT | REJECT |

All four mutations were refused at cleanup and again during subsequent recovery attempts.

**4/4 PASS.**

S:1667–1752,2279–2308.

### 7.6 Payload-conflict matrix

| Construction | Ordinary | Prefix |
|---|---:|---:|
| Live copy differs from surviving marker | 3/3 | 4/4 |
| Staged copy differs alongside correct live copy | 3/3 | 4/4 |
| Both copies absent | 3/3 | 4/4 |
| Live discrepancy after staged payload retirement | 3/3 | 4/4 |
| Live absence after staged payload retirement | 3/3 | 4/4 |
| **Total rejected twice** | **15/15** | **20/20** |

**35/35 PASS.**

The remaining evidence was preserved through both refusals.

### 7.7 Matching-remnant positive controls

| Recovery construction | Parent | Worker |
|---|---:|---:|
| Missing commitment, no staged remnant | 2/2 | 2/2 |
| Missing commitment, matching staged copies | 2/2 | 2/2 |
| Previously ledgered, matching marker and copies | 2/2 | 2/2 |
| Complete unledgered, matching marker and copies | 2/2 | 2/2 |
| **Total** | **8/8** | **8/8** |

**16/16 positive controls completed three-variant archives and passed both verifier modes.**

The committed-marker, reconstruction and ledgered-remnant closures remain intact.

---

## 8. AUD10-M1G-P2-01 — Completed-archive cleanliness and offline commitment equality

**Disposition — CLOSED**

### 8.1 Complete temporary filename policy

S:642–644 now recognizes the `.tmp` substring case-insensitively within filenames.

The root and artifact-directory inventory checks apply that predicate at S:691,710,730,748,758,778,798.

I independently exercised six visible filename forms at the archive root and each of six artifact-directory locations, across ordinary and prefix archives, under both verifier modes.

| Visible temporary form | Root rejections | Artifact-directory rejections |
|---|---:|---:|
| `.tmp.<number>.<number>` | 4/4 | 24/24 |
| `.tmp123` | 4/4 | 24/24 |
| `.tmp~` | 4/4 | 24/24 |
| `.TMP9` | 4/4 | 24/24 |
| Mixed-case `.tMp-other` | 4/4 | 24/24 |
| Terminal `.tmp` | 4/4 | 24/24 |
| **Total** | **24/24** | **144/144** |

**168/168 visible temporary-file verifier calls rejected.**

The eight extended root cases previously accepted in Audit #1i are among these successful negative controls.

Legitimate non-temporary filename controls remained accepted by the predicate.

### 8.2 Hidden temporary-file matrix

I independently introduced two production-shaped hidden temporary forms into seven archive locations.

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

### 8.3 Empty staging-root and publisher-lock inventory

| Construction | Structural | Full |
|---|---|---|
| Empty staging root, ordinary | REJECT | REJECT |
| Empty staging root, prefix | REJECT | REJECT |
| Leftover publisher lock, ordinary | REJECT | REJECT |
| Leftover publisher lock, prefix | REJECT | REJECT |

**4/4 staging-root checks and 4/4 leftover-lockfile checks rejected.**

S:674–696,6231–6238.

### 8.4 Strict type-preserving commitment comparison

S:647–659 implements recursive type-preserving equality.

The implementation:

- Requires identical Python types for decoded JSON values.
- Requires equal mapping-key inventories.
- Recursively compares mapping values and ordered list contents.
- Rejects nonfinite floating-point values.
- Applies scalar equality after checking type.

The completed-archive verifier invokes the helper for individual-to-aggregate commitment equality at S:6703–6710.

S:6831–6836 additionally requires Boolean consistency between the commitment, authenticated prediction and job decision.

The independent unit checks rejected Boolean/integer conflation, integer/float conflation, nested Boolean/integer substitutions and nonfinite values.

### 8.5 Pinned-offline mutation matrix

I first completed ordinary and prefix synthetic three-variant archives containing both released and abstaining commitment controls.

The unmodified archives passed both registry-backed and pinned-offline structural and full verification.

I then mutated only the selected individual commitment. The aggregate commitment file, expected aggregate digest and pinned claim receipt remained unchanged.

The external registry was unavailable to the offline verifier.

| Individual commitment mutation | Ordinary structural | Ordinary full | Prefix structural | Prefix full |
|---|---|---|---|---|
| `abstained: false → 0` | REJECT | REJECT | REJECT | REJECT |
| `abstained: true → 1` | REJECT | REJECT | REJECT | REJECT |
| Integer count → equivalent floating-point value | REJECT | REJECT | REJECT | REJECT |

All twelve calls rejected specifically at the individual-to-aggregate commitment disagreement.

**12/12 type-preserving offline mutation checks passed.**

The earlier four Boolean-to-integer failures are corrected.

### 8.6 Commitment and prefix inventories

| Invalid inventory | Rejections |
|---|---:|
| Missing individual commitment, registry available | **4/4** |
| Missing individual commitment, pinned offline | **4/4** |
| Extra individual commitment, registry available | **4/4** |
| Extra individual commitment, pinned offline | **4/4** |
| Extra prefix prediction | **4/4** |
| Missing required prefix prediction | **2/2** |

S:6575–6615,6703–6710.

The restored archives passed both verification modes.

### 8.7 Quiescent abandoned-temporary cleanup

I independently introduced recognized abandoned installation temporaries at seven locations and exercised three distinct recovery/finalization boundaries.

| Cleanup point | Ordinary | Prefix |
|---|---:|---:|
| Interrupted claim acquisition | 7/7 | 7/7 |
| Parent synchronous adoption | 7/7 | 7/7 |
| Pre-scoring finalization | 7/7 | 7/7 |
| **Total** | **21/21** | **21/21** |

**42/42 abandoned installation temporaries were removed.**

During finalization, I independently attempted non-blocking shared-lock acquisition immediately before each protected unlink.

| Exclusive ownership observation | Result |
|---|---:|
| Temporary removal protected by exclusive lock | **14/14** |
| Final lockfile removal protected by exclusive lock | **2/2** |
| **Total** | **16/16** |

All shared-lock attempts were refused while the exclusive owner performed the applicable deletion.

S:526–595,598–639,807–840,4999–5001,5562–5567.

### 8.8 Canonical receipt and operational diagnostics

The canonical `one_shot_execution_claim.json` receipt and legitimate `operational_errors/*.error.json` diagnostics survived the independent cleanliness controls.

Their original contents, inodes and modification times were retained during the relevant read-only verifier and finalizer tests.

The finalizer retired the recognized abandoned temporary files and quiescence lock without removing those legitimate artifacts.

S:185,603–604,669–672,786–805.

### 8.9 Final disposition

All requested completed-archive temporary-file policy, offline type-equality and individual-commitment inventory corrections are independently verified.

The previously established automatic cleanup and diagnostic-preservation closures remain intact.

**`AUD10-M1G-P2-01` CLOSED.**

---

## 9. AUD10-M1G-P1-01 — Cross-attempt publisher quiescence

**Disposition — CLOSED retained**

### 9.1 Publisher and recovery ownership

The publisher-lifetime shared guard remains implemented at S:482–523.

The exclusive recovery guard remains implemented at S:526–595.

The publisher guard covers both worker execution at S:3319–3324 and direct publication at S:2365–2366.

Parent synchronous adoption acquires exclusive ownership at S:4599–4614.

The exclusive guard prevents recovery from proceeding while an active publisher retains shared ownership.

### 9.2 Genuine surviving-publisher parent-death schedules

I independently created synthetic claims containing an already committed sibling and a candidate publication.

A spawned pool worker paused at each of the two applicable publication boundaries. Its claim-owning parent terminated through `os._exit(137)`.

The surviving-publisher experiments omitted the optional parent-death signal so that the lock's independent behavior could be observed directly.

| Schedule | Recovery while active | Active evidence preserved | Subsequent completion |
|---|---|---|---|
| Ordinary, after shared-root check | REFUSED | Yes | PASS |
| Prefix, after shared-root check | REFUSED | Yes | PASS |
| Ordinary, before first live replacement | REFUSED | Yes | PASS |
| Prefix, before first live replacement | REFUSED | Yes | PASS |

Each surviving publisher remained active during attempts to perform all four protected operations.

| Protected operation | Fail-closed refusals |
|---|---:|
| Interrupted claim acquisition | 4/4 |
| Direct abandoned-temp cleanup | 4/4 |
| Direct pre-scoring finalization | 4/4 |
| Direct synchronous adoption | 4/4 |
| **Total** | **16/16** |

All 16 operations identified active publication and preserved the archive and synthetic external-registry file snapshots.

After publisher release, recovery authenticated and adopted the original completed candidate publication.

The original claim identity, publication nonce and existing sibling artifacts were retained.

**4/4 surviving-publisher schedules completed through both verifier modes.**

### 9.3 Production parent-death-signal schedules

I repeated the four schedules with the actual production initializer and expected-parent-PID propagation.

S:460–478,3319–3324.

All four paused workers terminated following abrupt parent death, with the expected Linux termination signal observed.

| Schedule | Recovery action | Result |
|---|---|---|
| Ordinary, pre-publication | Authorized synthetic retry | PASS |
| Prefix, pre-publication | Authorized synthetic retry | PASS |
| Ordinary, active live installation | Authenticated adoption | PASS |
| Prefix, active live installation | Authenticated adoption | PASS |

All four retained their previously committed siblings and passed both verifier modes.

**4/4 parent-death-signal controls passed.**

### 9.4 Same-attempt concurrent publication

I independently paused one publisher after the shared-root operation, completed and ledgered its sibling, then resumed the paused publisher.

| Schedule | Ordinary | Prefix |
|---|---|---|
| Shared root initially absent | PASS | PASS |
| Shared root initially present | PASS | PASS |

The shared staging root remained available to the paused publisher.

All four schedules preserved the previously completed sibling artifacts and passed structural and full archive verification.

**4/4 concurrent schedules passed.**

### 9.5 Standalone and interrupted-worker controls

| Construction | Ordinary | Prefix |
|---|---|---|
| Standalone resumed worker, absent root | PASS | PASS |
| Standalone resumed worker, existing root | PASS | PASS |
| Interruption after root check, no sibling | PASS | PASS |
| Interruption after root check, completed sibling | PASS | PASS |
| Interruption after job-directory creation, no sibling | PASS | PASS |
| Interruption after job-directory creation, committed staged sibling | PASS | PASS |

**12/12 controls passed.**

Each completed archive passed both verifier modes.

### 9.6 Final disposition

The previously demonstrated cross-attempt publisher-lifecycle failures remain corrected.

**`AUD10-M1G-P1-01` CLOSED retained.**

---

## 10. Publication, durability and diagnostic regression preservation

### 10.1 Individual staging-cleanup interruptions

Each independent publishing child terminated at its selected actual filesystem boundary.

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
| Original committed publication recovered | **13/13** |
| Existing installed artifacts preserved | **46/46** |
| Clean three-variant completion | **13/13** |
| Structural verification | **13/13** |
| Full mock-oracle verification | **13/13** |

S:1667–1752,2218–2308.

**Individual cleanup interruption verdict — PASS.**

### 10.2 Post-commit exception recovery

I independently exercised eight exception boundaries for each job type, covering live installation, commitment installation, synchronized temporary replacement and ordered cleanup.

| Acceptance criterion | Result |
|---|---:|
| Correct post-commit classification | **16/16** |
| Original publication evidence retained | **16/16** |
| Existing relevant installed artifacts preserved | **45/45** |
| Operational diagnostic persisted | **16/16** |
| Authenticated recovery | **16/16** |
| Clean three-variant completion | **16/16** |
| Structural verification | **16/16** |
| Full mock-oracle verification | **16/16** |

The post-commit error path preserved the original successful publication evidence and avoided replacing it with an error job.

S:3846–3908.

**`AUD10-M1F-P1-01` CLOSED retained.**

### 10.3 Secondary diagnostic-write failure

I injected the primary commitment-installation failure and a secondary `OSError` during operational-diagnostic replacement.

| Acceptance criterion | Ordinary | Prefix |
|---|---|---|
| Original committed publication retained | PASS | PASS |
| Original operational failure retained | PASS | PASS |
| Post-commit classification | PASS | PASS |
| `operational_error_persisted=False` | PASS | PASS |
| `operational_error_path=None` | PASS | PASS |
| Secondary persistence error populated | PASS | PASS |
| Authenticated recovery and both verifier modes | PASS | PASS |

**2/2 PASS.**

**`AUD10-M1G-P2-02` CLOSED retained.**

### 10.4 Genuine pre-publication exception controls

| Failure location | Ordinary | Prefix |
|---|---|---|
| Before first staged prediction write | PASS | PASS |
| Before publication-marker replacement | PASS | PASS |

All four valid clean-staging controls retained:

- A structured live job error.
- `error_phase="pre_publication"`.
- `committed_publication_preserved=False`.
- Absence of a falsely represented successful commitment.

**4/4 PASS.**

The independently established wrong-study JSON temporary deficiency remains separately accounted for within the existing targeted P1.

### 10.5 Adjacent publication boundaries

| Interruption boundary | Ordinary | Prefix |
|---|---|---|
| Before first staged write | PASS | PASS |
| After per-job directory creation | PASS | PASS |
| After staged full prediction | PASS | PASS |
| After staged prefix prediction | N/A | PASS |
| After staged job JSON | PASS | PASS |
| After staged commitment JSON | PASS | PASS |
| After publication-marker commitment | PASS | PASS |
| After live full prediction | PASS | PASS |
| After live prefix prediction | N/A | PASS |
| After live job JSON | PASS | PASS |
| After live commitment JSON | PASS | PASS |
| After completed cleanup | PASS | PASS |
| **Total** | **10/10** | **12/12** |

The matrix produced 11 authorized pre-commit retries and 11 authenticated post-commit adoptions.

All 22 completed archives passed both verification modes.

**22/22 PASS.**

### 10.6 Durable-write interruption matrix

I independently interrupted every applicable staged and installed write at three production durability boundaries.

| Boundary | Ordinary | Prefix |
|---|---:|---:|
| After temporary synchronization, before replacement | 7/7 | 9/9 |
| After replacement, before directory synchronization | 7/7 | 9/9 |
| After directory synchronization | 7/7 | 9/9 |
| **Total** | **21/21** | **27/27** |

| Acceptance criterion | Result |
|---|---:|
| Durable-write recovery | **48/48** |
| Authorized pre-commit retries | **23** |
| Authenticated post-commit adoptions | **25** |
| Previously installed artifacts preserved | **41/41** |
| Initial abandoned installation temporaries | 7 |
| Residual completed-archive temporaries | **0** |
| Clean three-variant completion | **48/48** |
| Structural verification | **48/48** |
| Full mock-oracle verification | **48/48** |

All seven genuine abandoned live-directory temporaries were retired during recovery.

S:321–397,1378–1520,2218–2308,2465–2511.

**48/48 PASS, zero residual installation temporaries.**

### 10.7 Consolidated regression result

| Matrix | Cases | Passed |
|---|---:|---:|
| Individual cleanup interruptions | 13 | 13 |
| Post-commit exceptions | 16 | 16 |
| Diagnostic-storage failures | 2 | 2 |
| Pre-publication controls | 4 | 4 |
| Adjacent publication boundaries | 22 | 22 |
| Durable-write interruptions | 48 | 48 |
| **Total** | **105** | **105** |

The applicable completed archives contained no residual hidden or temporary entries.

**Publication-boundary regression preservation — PASS.**

---

## 11. Progress, nonce turnover and external ledger custody

### 11.1 Genuine process-termination matrix

I independently exercised actual process termination during initial ledger recording, progress reconciliation and nonce turnover.

| Recovery matrix | Completed archives | Structural | Full |
|---|---:|---:|---:|
| Single turnover interruptions | 9/9 | 9/9 | 9/9 |
| Ordered turnover interruption pairs | 9/9 | 9/9 | 9/9 |
| Combined progress and turnover interruptions | 16/16 | 16/16 | 16/16 |
| Mid-Phase-1 reconciliation interruptions | 18/18 | 18/18 | 18/18 |
| **Total** | **52/52** | **52/52** | **52/52** |

All 104 required verifier calls passed.

The independent harness checked preservation of:

- The original completed-job ledger entry.
- The original claim identity.
- The original emission nonce.
- Installed-artifact contents, inodes and modification times.
- The existing ledger prefix through subsequent three-variant completion.

S:4232–4385,4456–4535,5004–5130,5395–5576.

**M1b-03 closure retained.**

### 11.2 Negative ledger custody

I independently modified the external synthetic ledger-head document during interrupted recovery and completed-archive verification.

| Invalid condition | Resume | Structural | Full |
|---|---|---|---|
| Unrelated nonce history | REJECT | REJECT | REJECT |
| Greater-than-one nonce jump | REJECT | REJECT | REJECT |
| Contradictory progress-chain commitment | REJECT | REJECT | REJECT |
| Unknown ledger-head field | REJECT | REJECT | REJECT |
| Timestamp predating claim acquisition | REJECT | REJECT | REJECT |
| Invalid timestamp | REJECT | REJECT | REJECT |

**18/18 negative custody checks rejected.**

The restored archive passed both verification modes.

The registered ledger-loss, truncation, excess-tail, recovery-history, timestamp and claim-identity tests also passed.

S:4537–4586,5004–5130,5733–5940.

K:857–1089,1533–1623,1882–1989,2422–2515,2616–2898.

---

## 12. Scientific and statistical regression preservation

### 12.1 Registered numerical pairwise battery

**`AUD10-M1F-P2-01` CLOSED retained.**

The generator, registered scientific tests, protocol and mathematical manifest remain byte-identical to M1i.

I independently executed the non-fitting portion of the numerical battery and instrumented the applicable comparison counts.

| Diagnostic family | Independent comparisons | Result |
|---|---:|---|
| Population registered pairwise | 378 | **378/378 PASS** |
| Finite-draw registered pairwise | 4,536 | **4,536/4,536 PASS** |
| Remaining finite-draw proper-subset and displayed-value comparisons | 6,480 | **6,480/6,480 PASS** |
| **Complete finite-draw battery** | **11,016** | **11,016/11,016 PASS** |

The existing numerical assertions and non-fitting controls through T:1798 passed at their registered thresholds.

The fitted-model section beginning at T:1809 was excluded.

T:1088–1798, particularly T:1276–1282,1325–1337,1695–1719.

**Historical scientific `P0-01` closure retained.**

### 12.2 Genuine development unavailable-EIF scoring

**`AUD10-M1F-P2-02` CLOSED retained.**

The registered integration test generated production-shaped development records using supplied predictions.

I independently copied the completed temporary fixture, reloaded its records and rebuilt the applicable job manifests and run metadata for each mutation.

| Development record inventory | Result |
|---|---:|
| Development laws | 30 |
| Candidate records | 144 |
| Historical V35 records | 120 |
| Historical R9 records | 120 |
| **Total** | **384** |

The clean development fixture returned `11111` and `promotion_eligible=True` through both scoring paths.

For each applicable development record and role, I removed only the mandatory `eif_se_n` field while preserving the remaining oracle representation.

| Role | In-memory rejection | Disk rejection | Fresh mapping rejection |
|---|---:|---:|---:|
| Candidate | 8/8 | 8/8 | 8/8 |
| Historical V35 | 8/8 | 8/8 | 8/8 |
| Historical R9 | 8/8 | 8/8 | 8/8 |
| **Total** | **24/24** | **24/24** | **24/24** |

All 48 scoring mutations produced `00000` and `promotion_eligible=False`.

All 24 fresh mapping comparisons identified the omitted field.

After restoration, both scoring paths again returned `11111` and `promotion_eligible=True`.

R:2855–2890,4391–4408,4446–4465.

J:3163–4001,4135–4216.

**Historical scientific `P0-03` and shared `P1-03` closures retained.**

### 12.3 Scope of scientific certification

The independent evidence supports preservation of the registered mathematics, scientific manifest commitments, numerical controls and development record-scoring contracts.

This audit conducted zero causal estimator fits.

It makes no certification of fitted causal performance, candidate superiority, historical fitted-regression outcomes or production sealed performance.

---

## 13. Governance, production defaults, firewall and secrecy

### 13.1 Permanent retirement guards

I independently recomputed the ten retired generator source SHA-256 commitments against the governance registry and their archival Git objects.

I exercised the permanent execution guard for each retired suite with an empty law roster.

| Check | Result |
|---|---:|
| Retired generator source commitments | **10/10 MATCH** |
| Retirement-registry membership | **10/10 MATCH** |
| Permanent execution refusals | **10/10 PASS** |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Archival legacy runner diff | **0 bytes** |
| Retired estimator executions | **0** |

L:61–86,1300–1334. H:108–123.

**Permanent retirement governance — PASS.**

### 13.2 Production defaults and frozen goldens

I independently constructed the bare V35 configuration and sealed-runner baseline factories without fitting them.

| Commitment | Recomputed value | Result |
|---|---|---|
| Bare V35 algorithmic configuration | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Sealed-runner V35 factory | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Frozen R9 configuration | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| Production default | `V35_BASE` | PRESERVED |
| Frozen v2 payloads | 4/4 | **BIT-EXACT** |

The frozen v2 test independently compares production encoding with its reference byte representation and precommitted digest values.

R:1352–1391. S:108–117,3282–3317.

`tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`.

The production estimator tree remains exactly identical to the Round 9 archival tree.

### 13.3 AST firewall

I independently enumerated the generator's top-level declarations, checked direct identifier registration and applicable string protection, and ran the production source audit.

| Check | Result |
|---|---:|
| Scientific declarations independently enumerated | 117 |
| Direct forbidden-identifier registration | **117/117** |
| Applicable string protection | **117/117** |
| Production pipeline Python files checked | **31** |
| AST violations | **0** |
| Registered negative firewall fixtures | PASS |

A:183–216,2960–2985. T:2379–2453.

**AST firewall — PASS.**

### 13.4 Encoder, tokenizer and live provenance

I exercised live provenance capture with manifest generation enabled and independently compared its commitments with the frozen expectations.

| Commitment | Result |
|---|---|
| Raw tokenizer JSON | MATCH |
| Combined tokenizer bundle | MATCH |
| Encoder weights | MATCH |
| Generator SHA-256 | MATCH |
| Live sealed manifest SHA-256 | MATCH |
| Exact Git HEAD | MATCH |
| Git dirty flag | False |
| Estimator tree | MATCH |
| Working-tree provenance | MATCH |

**5/5 scientific and encoder provenance commitments match.**

S:90–117,932–1089.

### 13.5 Public-material secrecy

The disclosure review covered all six M1i-to-M1j changed public files and the wider archival-to-M1j changed public inventory.

The protected generator supplied the confidential reference inventory and was excluded from the public-file target set.

| Review | Result |
|---|---:|
| M1i-to-M1j changed public files | 6 |
| Archival-to-M1j changed public files | 22 |
| Protected rendered-language four-gram intersections | **0** |
| Protected root literal intersections in the registered screen | **0** |
| Complete protected lexical phrase intersections in the screen | **0** |
| Protected clinical code intersections in the screen | **0** |
| Rendered numeric context/query overlap | **0 across registered checks** |
| Attributable protected disclosures identified | **0** |
| Protected disclosures in this report | **0** |

I manually examined the contexts of incidental unit-pattern matches in historical and theoretical material. They were generic or historical examples without an attributable disclosure of the protected Round 10 configuration.

T:571–645.

This is scoped negative evidence over the reviewed inventory. It does not establish exhaustive semantic disjointness outside that inventory.

**Public-material secrecy — PASS.**

### 13.6 Dry-run plan and strict pre-freeze launch lock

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
| Independently recomputed live manifest | MATCH |
| Encoder and tokenizer provenance | MATCH |
| Frozen-estimator authorization | **False** |
| Reason | `PENDING_M3_FREEZE_COMMIT` |
| Production claim registry | Absent |
| Production claim acquisition | None |
| Production sealed execution | None |

The placeholder remains at S:108.

The frozen-estimator validation requires a valid pinned commit at S:1200–1215.

The production driver performs frozen-provenance validation before claim acquisition at S:7669–7693.

The dry-run branch returns without launching evaluation at S:8177–8209.

The independent live provenance check and dry-run plan both refused frozen-estimator authorization for the expected unpinned placeholder.

**Strict pre-freeze sealed launch lock — PASS.**

### 13.7 Development-sweep isolation

The development runner obtains its development law roster at R:526–531.

The development execution and adjudication paths obtain that roster at R:2066,3889–3914,7842–7879.

The inspected development runner contains no import or execution of the Round 10 sealed runner.

P:155–157 separately governs M1 development authorization, M2 development work and M3 production sealed authorization.

The residual evidence-preservation deficiency does not compromise these isolation or launch restrictions.

---

## 14. Consolidated open severity register

### 14.1 M1 development-unlock blockers

#### P0 — None

**0 open M1-scope P0 findings.**

| Prior finding | Disposition |
|---|---|
| `P0-01` | CLOSED retained. Generator source, normalized executable AST and numerical controls verified. |
| `P0-03` / shared `P1-03` | CLOSED retained. Genuine development unavailable-EIF representation and all-role scoring verified. |

#### P1 — One targeted finding

| ID | Status | Finding | Required acceptance evidence |
|---|---|---|---|
| **AUD10-M1E-P1-01** | **PARTIAL** | Different-ID prediction failures from Audit #1i are corrected. Direct digest-only parent adoption still deletes incompatible prefix evidence in 3/3 extended constructions. Readable foreign JSON temporaries were deleted in 30/30 constructions across all four callers and both parent configurations. | Require sufficient independent evidence of the applicable full and prefix identities, digests and prefix eligibility before destructive cleanup. Authenticate readable staged JSON temporaries before deletion. Preserve legitimate partial-write recovery, structured exception accounting and every existing positive and negative regression matrix. |

**1 open M1-scope P1 finding.**

Previously targeted P1 closures remain intact.

| Finding | Disposition |
|---|---|
| `AUD10-M1G-P1-01` | **CLOSED retained** |
| `AUD10-M1F-P1-01` | **CLOSED retained** |

#### P2 — None

**0 open M1-scope P2 findings.**

### 14.2 Pre-M3 sealed-unseal hardening

#### P0 — None

**0 open pre-M3 P0 findings.**

#### P1 — None

**0 separate pre-M3 P1 findings.**

The remaining Phase-1 evidence-preservation issue is registered once under its existing M1 finding.

#### P2 — None

**0 open pre-M3 P2 findings.**

| Finding | Disposition |
|---|---|
| `AUD10-M1G-P2-01` | **CLOSED**. General temporary-file policy and type-preserving offline commitment comparison independently verified. |
| `AUD10-M1G-P2-02` | **CLOSED retained**. Secondary operational-diagnostic persistence failures correctly reported. |

The absence of open pre-M3 findings does not authorize sealed execution. The separate mandatory freeze and unsealing requirements remain in force.

### 14.3 Consolidated severity determination

| Governance scope | P0 | P1 | P2 | Gate status |
|---|---:|---:|---:|---|
| M1 development unlock | 0 | **1** | 0 | **BLOCK** |
| Pre-M3 sealed-unseal hardening | 0 | 0 | 0 | **Standing HOLD remains active** |

### 14.4 Governance scope separation

I apply the supplied M1/pre-M3 boundary explicitly.

| Gate criterion | Independent result |
|---|---|
| Scientific benchmark and executable mathematics | PASS |
| Registered protocol and scientific manifests | PASS |
| Anti-cheating firewall | PASS |
| Development sweep and adjudicator | PASS |
| Permanent retired-suite locks | PASS |
| Production default and archival estimator tree | PASS |
| Strict `PENDING_M3_FREEZE_COMMIT` launch block | PASS |
| Prior cross-attempt publisher-quiescence closure | PASS |
| Original Audit #1i different-ID prediction reproductions | PASS |
| Complete targeted Phase-1 evidence-preservation closure | **INCOMPLETE** |
| Completed-archive temporary and offline equality hardening | **CLOSED — separate pre-M3 scope** |
| Zero remaining M1-scope P1 blockers | **FAIL** |

The development-unlock block rests exclusively on the independently demonstrated remaining instances of `AUD10-M1E-P1-01`.

An unrelated future sealed-verification or sealed-performance issue would be governed separately under the pre-M3 hold. The present failures occur within the specific uncommitted evidence-preservation correction required for M1j.

---

## 15. Required acceptance evidence for the next remediation pin

The remaining remediation can remain concentrated in S and K.

### 15.1 Complete the study-specific destructive cleanup contract

The next pin should establish the following.

1. Obtain sufficient independent full-study and applicable prefix-study identity information before classifying entries for deletion.
2. Require authenticated prefix eligibility and prefix-input digest whenever readable prefix evidence exists.
3. Remove the permissive study-name fallback or make the identity-deficient invocation refuse destructive cleanup whenever ownership cannot be established.
4. Require compatibility across all readable entries for the same prediction role, including temporaries.
5. Inspect readable staged JSON temporaries for applicable job, study and digest contradictions.
6. Preserve the entire staging inventory when any incompatible entry is established.
7. Retain genuine partial-write recovery when exact ownership is established.
8. Preserve structured pre-publication error accounting.

### 15.2 Mandatory new negative regression constructions

| Construction | Required outcome |
|---|---|
| Same-ID prefix with different factual inputs and different prefix digest | Refuse and preserve |
| Inapplicable prefix accompanying an ordinary prediction | Refuse and preserve |
| Genuine full and prefix predictions alongside a readable incompatible same-ID prefix temporary | Refuse and preserve |
| Readable wrong-study job JSON temporary | Refuse and preserve |
| Readable wrong-study commitment JSON temporary | Refuse and preserve |
| Readable wrong-study publication-marker temporary | Refuse and preserve |
| Repeated recovery against retained conflicting evidence | Refuse again without modification |
| Exception handling with conflicting temporary evidence | Preserve evidence and correct structured error accounting |
| Genuine truncated own-production temporaries | Recover through the supported authenticated path |
| Applicable positive recovery | Complete three variants and pass both verifier modes |

The JSON-temporary cases should exercise ordinary and prefix jobs across all four callers, including both parent identity configurations.

The existing successful different-ID prediction regressions should remain mandatory.

### 15.3 Preserve all existing custody corrections

| Existing acceptance evidence | Minimum retained result |
|---|---:|
| Registered combined pytest | 90/90, plus new regressions |
| Genuine surviving-publisher schedules | 4/4 |
| Production parent-death-signal schedules | 4/4 |
| Same-attempt concurrent schedules | 4/4 |
| Standalone/interrupted-worker controls | 12/12 |
| Previously failing marker contradictions | 16/16 rejected twice |
| Genuine interrupted-marker contradictions | 4/4 rejected twice |
| Complete unledgered negative matrix | 54/54 rejected |
| Reconstruction and ledgered negative matrix | 72/72 rejected |
| Post-install staged mutations | 4/4 rejected |
| Original foreign-file constructions | 8/8 preserved |
| Original different-ID prediction constructions | 16/16 preserved |
| Payload conflicts | 35/35 rejected |
| Matching-remnant clean controls | 16/16 |
| Individual cleanup interruptions | 13/13 |
| Post-commit exception recovery | 16/16 |
| Secondary diagnostic-write failures | 2/2 |
| Pre-publication controls | 4/4 |
| Adjacent publication boundaries | 22/22 |
| Durable-write interruptions | 48/48 |
| Residual completed-archive installation temporaries | 0 |
| Progress and nonce turnover | 52/52 |
| Negative ledger custody | 18/18 rejected |
| Recursive deletion occurrences | 0 |

### 15.4 Preserve the completed pre-M3 P2 correction

Retain all verified protections for:

- Extended visible and hidden temporary naming forms.
- Empty staging-root rejection.
- Leftover publisher-lock rejection.
- Missing and extra individual commitment rejection.
- Type-preserving individual-to-aggregate commitment comparison.
- Registry-backed and pinned-offline verification.
- Exclusive quiescent cleanup.
- Canonical claim receipt preservation.
- Operational diagnostics and accurate diagnostic-storage failure reporting.

### 15.5 Immutable commitments

Preserve D, A, P, M, L, R, T, J, the archival `oci/` tree, the frozen historical goldens, production default and both live scientific manifest commitments.

The independent evidence provides no basis for modifying the scientific benchmark, protocol, development adjudicator or production estimator implementation.

---

## 16. Final independent disposition

Milestone 1j makes substantial, independently verified improvements.

The original different-study-ID prediction failures from Audit #1i are corrected across every requested caller. The complete temporary-file policy and strict offline commitment-type comparison are corrected. The previous publisher-quiescence, committed-marker, ledger, durability and diagnostic closures remain intact.

All 90 registered tests passed.

The scientific, statistical, numerical, manifest, firewall, retirement, production-default and pre-freeze launch-lock checks passed.

The remaining M1 decision turns on the existing targeted evidence-preservation requirement.

**The direct digest-only parent path deleted incompatible prefix evidence in three independently exercised constructions. Readable wrong-study JSON temporaries were deleted in all 30 independently exercised constructions across the four cleanup callers and both parent configurations.**

The latter deficiency also reproduced with the actual production study-identity resolver definitions operating on synthetic studies.

These outcomes prevent certification that the targeted uncommitted cleanup contract is complete.

The separate pre-M3 P2 is closed. The standing sealed-unseal veto remains mandatory regardless of that closure.

# **Final Gate 1j verdict — BLOCK**

## **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

| Authorization | Disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[R10_DEV_UNLOCK]` | **WITHHELD** |
| `[VETO/HOLD: R10_DEV_UNLOCK]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE through M2 and M3 Pre-Freeze Audit #3** |
| Production sealed execution authorization | **NONE** |

**Outstanding M1 severity — 0 P0, 1 P1, 0 P2.**

**Separate pre-M3 hardening — 0 P0, 0 P1, 0 P2.**

**Scientific, DGP, protocol, manifest, adjudicator and production-estimator defects established — 0.**

**Final execution integrity — exact pinned HEAD, zero-byte archival estimator-tree diff, zero-byte immutable scientific artifact diff, zero-byte pre/post repository status, zero protected workspace changes, zero estimator fits, zero production sealed claims, zero protected report disclosures, and all audit-created temporary directories and pytest cache removed.**