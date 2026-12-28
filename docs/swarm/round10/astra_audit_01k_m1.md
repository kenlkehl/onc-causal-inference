# Astra — Round 10 Audit #1k: Milestone 1k Final Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026**  
**Audited HEAD** `52a7472cb90bbc43e678b6459d8f6f8b6cbf9526`

---

## Executive Gate 1k Verdict

# **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**`[R10_M1_LOCK]` withheld. `[VETO/HOLD: R10_SEALED_UNSEAL]` remains strictly active through M2 and dedicated M3 Pre-Freeze Audit #3.**

Milestone 1k corrects every specific incompatible-prefix and readable wrong-study JSON reproduction identified in Audit #1j. It removes both wildcard study-name fallbacks and establishes the required identity-deficient refusal behavior.

All **91/91 registered tests passed**, including the new M1k regression. The isolated M1k execution also passed.

The immutable scientific artifacts, numerical controls, live manifests, production estimator tree, retirement locks, development adjudication, completed-archive protections and publisher-quiescence safeguards remain intact.

One targeted M1 P1 remains **PARTIAL**.

**`AUD10-M1E-P1-01` — Uncommitted Phase-1 cleanup still permits deletion of independently demonstrable incompatible evidence.**

Independent extensions established four residual deficiencies.

1. **Unauthorized publication nonce.** Direct publication deleted readable job, commitment and publication-marker temporaries carrying an unauthorized nonce in **6/6** ordinary and prefix constructions.

2. **Incomplete cross-entry digest authentication.** Contradictory prefix prediction commitments and job validation digests survived the inventory checks and were subsequently deleted. The deficiency reproduced with the actual production study-identity resolver.

3. **Incomplete provenance authentication.** Genuine, unedited production-writer output carrying incompatible estimator-tree or encoder provenance was deleted in **16/16** independent constructions following claim turnover. All sixteen replacement archives passed both verifier modes.

4. **Overbroad partial-write classification.** A complete wrong-study production JSON document followed by unrelated trailing bytes was classified as a recoverable partial write. The foreign evidence was deleted across every identity-equipped cleanup route.

These deficiencies concern the existing Phase-1 evidence-preservation requirement. They establish no scientific endpoint substitution, cryptographic primitive failure, production sealed execution or failure of the M3 launch lock.

The separate Pre-M3 severity register remains **`0/0/0`**.

### Independent verification summary

| Acceptance evidence | Result |
|---|---:|
| Submitted file SHA-256 commitments | **13/13 MATCH** |
| Live scientific manifest commitments | **2/2 MATCH** |
| Normalized executable generator AST | **MATCH** |
| Combined adjudicator and sealed-runner pytest | **91/91 PASS** |
| Isolated `-k astra_m1k` | **1/1 PASS** |
| Missing or invalid independent cleanup identity | **24/24 refused twice** |
| Incomplete explicit parent task identity | **6/6 refused twice** |
| Audit #1j incompatible-prefix constructions | **15/15 preserved twice** |
| Additional production-resolver incompatible-prefix controls | **3/3 preserved twice** |
| Audit #1j readable wrong-study JSON temporaries | **30/30 preserved twice** |
| Additional production-resolver wrong-study JSON controls | **6/6 preserved twice** |
| Original different-ID prediction constructions | **16/16 preserved twice** |
| Original foreign-file constructions | **8/8 preserved twice** |
| Basic hostile JSON syntax and object controls | **84/84 preserved twice** |
| Wrong claim ID, full prediction digest and manifest contradictions | **108/108 preserved twice** |
| Unauthorized nonce through direct publication | **6/6 evidence losses** |
| Genuine incompatible production-writer provenance | **16/16 evidence losses** |
| Genuine empty and partially written temporaries | **18/18 recovered** |
| Genuine readable pre-replacement temporaries | **9/9 recovered** |
| Clean authenticated recovery across supported routes | **8/8 PASS** |
| Extended visible temporary-file rejection | **168/168 rejected** |
| Hidden temporary-file rejection | **56/56 rejected** |
| Empty staging-root rejection | **4/4 rejected** |
| Leftover publisher-lock rejection | **4/4 rejected** |
| Offline type-preserving commitment comparisons | **12/12 rejected** |
| Missing and extra individual commitments | **16/16 rejected** |
| Quiescent abandoned-temporary removal | **42/42 PASS** |
| Exclusive-lock observations | **16/16 PASS** |
| Genuine surviving-publisher schedules | **4/4 PASS** |
| Linux parent-death-signal schedules | **4/4 PASS** |
| Protected operations during active publication | **16/16 refused** |
| Same-attempt concurrent schedules | **4/4 PASS** |
| Standalone and interrupted-worker controls | **12/12 PASS** |
| Previously failing surviving-marker contradictions | **16/16 rejected twice** |
| Genuine post-marker-crash contradictions | **4/4 rejected twice** |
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
| Residual completed-archive installation temporaries | **0** |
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

The independent experiment counts include overlapping controls and separately repeated production-resolver constructions. They are reported by acceptance criterion and should not be summed as distinct findings.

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
| Exact HEAD before and after | `52a7472cb90bbc43e678b6459d8f6f8b6cbf9526` |
| M1j ancestor | `e5eec10f39ea879b7d00692399d3e1c5ae4b2546` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival-to-M1k `oci/` diff | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| M1j-to-M1k requested immutable path diff | **0 bytes** |
| D / A / P / M / L / R / T / J individual content changes | **None** |
| Archival legacy runner diff | **0 bytes** |
| M1j-to-M1k changed files | 6 |
| Remediation delta | 3,182 insertions, 277 deletions |
| `rmtree` occurrences in S | **0** |
| `shutil` occurrences in S | **0** |
| `full_digest_re` occurrences in S | **0** |
| `pref_digest_re` occurrences in S | **0** |
| Executable `os.unlink` sites in S | 10 |
| Executable `os.rmdir` sites in S | 4 |
| Uncommitted-cleanup callers in S | 4 |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted by audit | **0 / 0 / 0** |
| Other audit-created files beneath `/data1/ken/pcori_dev/` | **0** |
| Interpreter | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Required environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits | **0** |
| Production sealed executions / claim acquisitions | **0 / 0** |
| Production sealed claim registry | Absent before and after |
| Prohibited prose-suite access | **0** |
| Protected sealed disclosures in this report | **0** |
| `/tmp/pytest_astra_r10_m1k` | Removed, absence verified |
| `/tmp/astra_r10_m1k` and nested audit/test directories | Removed, absence verified |

The independently recomputed working-tree provenance commitment is

`12fde7676959da1dbfec130ab8490351d18412c20ae3f51e4e47543754e3542d`

The preceding external Audit #1j report independently reproduced SHA-256

`66c1f21b4cdaaaa328fb44023d83a46594cade1ac498d85a6797e3b320fbfd3a`

### 1.1 Execution methodology

I reviewed Audit #1j, its §14.4 governance boundary and §15 acceptance requirements, the six-file remediation delta, the current publication and recovery implementation, and the registered regression tests.

Independent custody experiments exercised the actual claim, publication, installation, cleanup, ledger, recovery and verification functions against synthetic archives confined to `/tmp`.

The independent harnesses reused registered synthetic studies, supplied predictions, record constructors and mock-rescoring fixtures. Independent logic controlled mutations, interruption boundaries, process scheduling, evidence snapshots and success criteria.

Worker tests replaced estimator construction with supplied prediction providers or controlled exceptions. These performed no parameter learning or causal estimation.

I separately executed the actual nested production resolver definitions at S:8126–8154 against synthetic law objects. The custody experiments used synthetic studies throughout.

Genuine publication interruptions used child-process termination through `os._exit(137)`. Publisher-survival and parent-death-signal experiments used spawned process-pool workers.

The scientific numerical battery was restricted to the non-fitting portion through T:1798.

### 1.2 Audit-harness corrections

Two harness adjustments were necessary during independent verification.

- The initial negative harness assumed exception cleanup always preserved the staging directory. It stopped when incompatible provenance was deleted. I revised the harness to record such deletion as a failed acceptance criterion and continue the remaining matrix.
- The initial durability harness attempted claim recovery while its synthetic claim-owning parent remained alive. The runner correctly refused. I added the runner's explicit interruption marker before parent recovery. The separate abrupt-parent-death and ledger-turnover matrices used actual process termination.

The affected matrices were rerun successfully through completion. The evidence losses reported below persisted.

### 1.3 Registered test execution

| Execution | Result | Elapsed |
|---|---:|---:|
| Combined adjudicator and sealed-runner pytest | **91 passed** | 599.66 s |
| Isolated `-k astra_m1k` | **1 passed, 90 deselected** | 102.12 s |
| Sealed dry-run plan | **PASS** | — |

Every pytest invocation used the required `-o cache_dir=/tmp/pytest_astra_r10_m1k` and separate temporary test directories.

**Registered regression verdict — PASS.**

---

## 2. Artifact and manifest commitments

### 2.1 SHA-256 registry and citation key

I independently hashed each submitted working-tree file and checked equality with its pinned Git blob. For the eight immutable artifacts, I additionally checked equality with the corresponding M1j blobs.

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
| S | `scripts/swarm/run_r10_sealed_eval.py` | `d04c27b3a38bb09cb88b10f729285e1f6b0c9c0681e3bb3eae7c862cd2059faf` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `de563d4b2fc22b0ea7b3b5b62a59fa2f7980e36d408b67506a70127f055c7ba4` | MATCH |
| H | `docs/swarm/round10/honesty_r10.md` | `fef058c8cb45ccc5e042138c84f1c873977b1ec884a99d4b08b3f60077bb9f85` | MATCH |
| G | `docs/swarm/honesty_guard_log.md` | `603be540998a2f18f33bc26fa3228afd722bbf5e9fd167ac4f34ddb9f5a04b65` | MATCH |
| E | `docs/swarm/round10/astra_audit_01j_m1.md` | `66c1f21b4cdaaaa328fb44023d83a46594cade1ac498d85a6797e3b320fbfd3a` | MATCH |

**13/13 submitted file commitments match.**

The additional changed governance document, `docs/swarm/round10/internal_audit_01_m1.md`, independently reproduced SHA-256

`9c2d42da13a58aa2956e54f13430ae19aa6782cbb3a7d79b52fdcf578593f658`

### 2.2 Remediation-delta scope

| Changed file | Insertions | Deletions |
|---|---:|---:|
| G | 34 | 0 |
| E | 1,755 | 0 |
| H | 27 | 14 |
| `docs/swarm/round10/internal_audit_01_m1.md` | 37 | 0 |
| S | 539 | 234 |
| K | 790 | 29 |
| **Total** | **3,182** | **277** |

The M1j-to-M1k range comprises two commits, `3d3089aa` and `52a7472c`.

Executable remediation is confined to S and K. The remaining changes comprise governance and audit documents.

The existing tests were adjusted to supply authenticated study identities, require digest-only refusal and use recognizable own-production partial-write controls. The new M1k regression begins at K:7052.

**Remediation scope preservation — PASS.**

### 2.3 Live scientific manifests

I recomputed both live manifests. For each, I removed the self-reported digest and independently serialized the remaining document using sorted canonical JSON, compact separators and prohibited nonfinite values.

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Both independently computed values equal the digests returned by the manifest functions.

Registered coverage, balance and scientific-separation assertions passed. Prior-code comparisons were restricted to the ten authorized retirement-registry generator sources.

D:4266–4316. T:399–479.

### 2.4 Normalized executable generator AST

I independently parsed both generator Git blobs under Python 3.13.7, removed only the `_eval_numeric_law` documentation-string node and hashed the resulting AST dumps.

| Check | Result |
|---|---|
| M1j normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| M1k normalized AST | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| Normalized executable AST equality | **Exact** |
| Generator source delta | **0 bytes** |
| Scientific manifest drift | **None** |

**Artifact and manifest commitment verdict — 15/15 PASS, with exact normalized executable AST preservation.**

---

## 3. AUD10-M1E-P1-01 remediation disposition

| Acceptance component | Disposition | Quantitative independent evidence |
|---|---|---|
| Wildcard study-name fallback removal | **CLOSED** | Zero occurrences of either fallback. Exact full and applicable prefix name construction verified. S:2098–2147,5236–5285. |
| Identity-deficient destructive cleanup | **CLOSED** | 24/24 helper constructions and 6/6 incomplete parent-task constructions refused twice with all evidence preserved. S:2098–2119,5249–5285. |
| Audit #1j incompatible-prefix constructions | **CLOSED** | 15/15 requested five-route cases plus 3/3 production-resolver repetitions refused twice. S:1770–1828,2297–2347. K:7661–7727. |
| Audit #1j readable wrong-study JSON temporaries | **CLOSED** | 30/30 requested five-route cases plus 6/6 production-resolver repetitions refused twice. S:1831–1904,2174–2257. K:7509–7557. |
| Genuine partial-write and readable matching controls | **CLOSED** | 18/18 empty or partial writes, 9/9 readable pre-replacement temporaries and 8/8 additional supported-route recoveries completed both verifier modes. S:1783–1811,1859–1882. |
| Unauthorized nonce authentication | **PARTIAL** | Direct publication deleted 6/6 unauthorized-nonce temporaries. Other tested routes refused. S:1906–1923,2689–2705. K:7623–7659. |
| Cross-entry prediction and job digest consistency | **PARTIAL** | Full-artifact digest contradictions refused. Prefix prediction-digest and job validation-digest contradictions deleted across all identity-equipped routes. S:2211–2227,2318–2347,2358–2363. |
| Job and commitment provenance authentication | **PARTIAL** | 16/16 genuine production-writer provenance contradictions deleted following claim turnover using the actual production resolver. S:1600–1605,1985–2013,3982–4028,5281–5285. |
| Genuine truncation versus incompatible malformed evidence | **PARTIAL** | Complete wrong-study JSON plus trailing unrelated bytes deleted in 10/10 identity-equipped constructions. S:1865–1878. |
| Previous committed-publication, remnant and durability protections | **CLOSED retained** | All requested prior regression matrices passed. See §§7–10. |
| **AUD10-M1E-P1-01 overall** | **PARTIAL — M1 P1** | Specific M1j reproductions corrected. Independent contradictory-evidence retention remains incomplete within the same cleanup helper and its callers. |

**Disposition summary — one partially remediated M1 finding. No additional distinct open finding is necessary.**

---

## 4. Study-specific cleanup and identity-deficient refusal

### 4.1 Remediation architecture

The revised implementation introduces or substantially updates the following components.

| Component | Citation | Assessment |
|---|---|---|
| Duplicate JSON-key rejection | S:1757–1763 | Present |
| Nonfinite JSON constant rejection | S:1766–1767 | Present |
| Exact-study NPZ inspection | S:1770–1828 | Present |
| Uncommitted JSON inspection | S:1831–2065 | Substantial improvement, incomplete |
| Mandatory full and applicable prefix identities | S:2098–2119 | Present |
| Exact filename construction | S:2131–2147 | Present |
| Read-only staging inventory | S:2163–2337 | Present |
| Cross-entry consistency | S:2339–2371 | Partial |
| Bounded deletion after inventory | S:2373–2377 | Present |

The previous digest-only study-name capture expressions are absent.

The helper requires nonempty full-study identity and digest, an explicit Boolean prefix decision, and nonempty applicable prefix identity and digest.

The first staged-file unlink remains after the complete inventory and cross-entry checks.

**Validate-before-delete sequencing — PASS.**

### 4.2 Caller identity propagation

| Cleanup route | Full identity | Prefix eligibility | Applicable prefix digest | Authorized nonce information |
|---|---|---|---|---|
| Direct publication | Supplied | Supplied | Supplied | **Absent from cleanup call** |
| Standalone resumed worker | Derived | Derived | Derived | Supplied |
| Pre-publication exception cleanup | Derived | Derived | Derived | Supplied |
| Identity-resolved parent adoption | Derived | Derived | Derived | Supplied |
| Direct digest-only parent adoption | Insufficient | Insufficient | Insufficient | Supplied, cleanup refused |

Implementation sites:

- Direct publication at S:2689–2705.
- Worker identity derivation at S:3651–3677.
- Resumed-worker cleanup at S:3945–3961.
- Exception cleanup at S:4207–4226.
- Parent adoption at S:5232–5286.
- Production nested resolvers at S:8126–8165.

The direct caller's missing nonce authorization is examined in §6.1.

### 4.3 Independent helper refusal matrix

I supplied genuine interrupted prediction inventories and varied one required identity argument at a time.

Each applicable field was tested with omission, empty string and an invalid integer representation.

| Field | Ordinary | Prefix | Total |
|---|---:|---:|---:|
| `study_id` | 3/3 | 3/3 | 6/6 |
| `expected_study_digest` | 3/3 | 3/3 | 6/6 |
| `allow_prefix` | 3/3 | 3/3 | 6/6 |
| `prefix_study_id` | N/A | 3/3 | 3/3 |
| `expected_prefix_study_digest` | N/A | 3/3 | 3/3 |
| **Total** | **9/9** | **15/15** | **24/24** |

Every construction refused twice.

Staged contents, inodes and nanosecond modification times remained exactly unchanged.

### 4.4 Explicit parent task identity

I independently verified the parent interface without a study-identity resolver, supplying authenticated identity fields directly through each synthetic task.

| Construction | Result |
|---|---:|
| Missing full-study identity | 2/2 refused twice |
| Missing explicit prefix eligibility | 2/2 refused twice |
| Missing applicable prefix identity | 1/1 refused twice |
| Missing applicable prefix digest | 1/1 refused twice |
| Complete authenticated task metadata | 2/2 recovered and verified |

The direct digest-only interface also refused legitimate interrupted staging without enough independent identity information.

Supplying complete identity metadata subsequently permitted authenticated recovery.

S:5236–5285.

**Identity-deficient refusal verdict — CLOSED.**

---

## 5. Exact Audit #1j reproductions and positive recovery

### 5.1 Evidence-preservation methodology

Each negative construction used an isolated synthetic claim and production-format publication artifacts.

For applicable interruption cases, a publishing child terminated at the selected filesystem boundary. Genuine interrupted files were retained before contradictory evidence was introduced.

I recorded each staged file's complete bytes, inode and nanosecond modification time.

Each expected refusal was exercised twice against the retained evidence.

For pre-publication exception repetitions, I retained the first structured error separately and reintroduced the unchanged staging inventory during the second controlled failure.

### 5.2 Incompatible-prefix constructions

The three mandatory constructions were independently reproduced.

- Same study ID with different factual inputs and an incompatible prefix digest.
- A prefix prediction accompanying an ordinary candidate job.
- Genuine interrupted full and prefix predictions alongside a readable incompatible same-ID prefix temporary.

| Cleanup route | Different-input prefix | Inapplicable prefix | Incompatible readable prefix temporary |
|---|---|---|---|
| Direct publication | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |
| Standalone resumed worker | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |
| Pre-publication exception cleanup | Preserved ×2 | Preserved ×2 | Preserved ×2 |
| Identity-resolved parent adoption | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |
| Direct digest-only parent adoption | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |
| Additional actual production resolver | REFUSED ×2 | REFUSED ×2 | REFUSED ×2 |

| Acceptance criterion | Result |
|---|---:|
| Requested five-route matrix | **15/15 PASS** |
| Additional production-resolver controls | **3/3 PASS** |
| Foreign staged files lost | **0** |
| Genuine interrupted files lost | **0** |
| Unexpected inode changes | **0** |
| Unexpected modification-time changes | **0** |

S:1770–1828,2098–2147,2297–2347.

K:7661–7727.

**All three Audit #1j incompatible-prefix deficiencies are corrected.**

### 5.3 Readable wrong-study JSON temporaries

For each job type, I generated genuine temporary files by terminating a separate publishing child immediately before production `os.replace`.

The donor used the same applicable synthetic claim identity and nonce, with a different synthetic study and different study-input digest.

I confirmed the foreign identity in each readable temporary and transferred the writer's original bytes unchanged into the genuine interrupted staging inventory.

| Cleanup route | Job temporary | Commitment temporary | Marker temporary | Total |
|---|---:|---:|---:|---:|
| Direct publication | 2/2 | 2/2 | 2/2 | 6/6 |
| Standalone resumed worker | 2/2 | 2/2 | 2/2 | 6/6 |
| Pre-publication exception cleanup | 2/2 | 2/2 | 2/2 | 6/6 |
| Identity-resolved parent adoption | 2/2 | 2/2 | 2/2 | 6/6 |
| Direct digest-only parent adoption | 2/2 | 2/2 | 2/2 | 6/6 |
| **Requested matrix** | **10/10** | **10/10** | **10/10** | **30/30** |
| Additional actual production resolver | 2/2 | 2/2 | 2/2 | 6/6 |

Every construction refused twice or retained the correct structured pre-publication failure while preserving the staging inventory.

All genuine and foreign staged files retained their original bytes, inodes and modification times.

S:1889–1904,1934–2054,2174–2257.

K:7509–7557.

**Audit #1j §6.7 readable wrong-study JSON reproduction — 30/30 PASS.**

### 5.4 Original foreign evidence regressions

| Construction | Original four routes | Digest-only parent | Actual production resolver |
|---|---:|---:|---:|
| Different-ID prediction alone | 8/8 | 2/2 | 2/2 |
| Different-ID prediction alongside genuine interruption | 8/8 | 2/2 | 2/2 |
| Unrecognized foreign file alongside genuine interruption | 8/8 | 2/2 | 2/2 |

All expected refusals preserved the complete staged evidence twice.

**Original different-ID predictions — 16/16 PASS.**

**Original unrecognized foreign files — 8/8 PASS.**

### 5.5 Basic hostile JSON controls

The independent matrix exercised ordinary and prefix jobs across the five requested route configurations and the additional actual production resolver.

| Temporary content | Refused twice and preserved |
|---|---:|
| Non-object JSON array | 12/12 |
| Empty JSON object | 12/12 |
| Unrelated non-JSON text | 12/12 |
| Duplicate JSON keys | 12/12 |
| `NaN` | 12/12 |
| `Infinity` | 12/12 |
| `-Infinity` | 12/12 |
| **Total** | **84/84** |

I separately introduced contradictions into otherwise production-format readable temporaries for each of the three JSON roles.

| Contradiction | Refused twice and preserved |
|---|---:|
| Wrong `claim_id` | 36/36 |
| Conflicting full prediction-artifact digest | 36/36 |
| Conflicting manifest commitment | 36/36 |
| **Total** | **108/108** |

Additional otherwise-valid job documents carrying duplicate keys or explicit nonfinite constants were also refused through production-resolved parent adoption.

These positive results do not cover every provenance or prediction-digest field. The remaining discrepancies are documented in §6.

### 5.6 Genuine partial-write recovery

I terminated actual production writers while constructing NPZ archives and JSON temporaries.

NPZ interruptions occurred before ZIP finalization. JSON interruptions occurred immediately before the first write or after writing a proper prefix of the production serialization.

| Temporary role | Ordinary | Prefix |
|---|---:|---:|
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

**18/18 genuine empty or partial-write controls recovered.**

All eighteen completed three-variant archives and passed both structural and full mock-oracle verification.

### 5.7 Readable matching pre-replacement temporaries

I independently interrupted the writers after producing complete readable temporary files and before replacement.

| Temporary role | Ordinary | Prefix |
|---|---:|---:|
| Full prediction NPZ | PASS | PASS |
| Applicable prefix NPZ | N/A | PASS |
| Job JSON | PASS | PASS |
| Commitment JSON | PASS | PASS |
| Publication-marker JSON | PASS | PASS |
| **Total** | **4/4** | **5/5** |

**9/9 recovered through authenticated production-resolver adoption.**

All nine completed three-variant archives and passed both verifier modes.

### 5.8 Additional clean caller controls

I retained a genuine readable pre-replacement publication-marker temporary and independently exercised each supported recovery route.

| Route | Ordinary | Prefix |
|---|---|---|
| Direct publication retry | PASS | PASS |
| Standalone resumed worker | PASS | PASS |
| Production-resolved parent adoption | PASS | PASS |
| Complete explicit parent task identity | PASS | PASS |
| Pre-publication exception cleanup | Correct structured error | Correct structured error |

All eight applicable positive recoveries reached successful three-variant completion and both verifier modes.

Both exception controls removed legitimate uncommitted staging and retained correct structured failure accounting.

**Genuine partial-write recovery and clean caller behavior — PASS.**

---

## 6. Residual AUD10-M1E-P1-01 evidence losses

**Disposition — PARTIAL, M1 BLOCKER**

### 6.1 Direct publication omits authorized nonce information

The JSON helper verifies that a claim nonce is a syntactically valid hexadecimal string.

It checks authorization only when `valid_run_nonces` is supplied.

S:1906–1923.

The direct publication caller explicitly supplies

```python
valid_run_nonces=None
```

S:2702–2704.

The worker and parent callers supply authorized nonce information at S:3958–3960,4220–4222,5282–5284.

The direct caller therefore cannot distinguish an authorized prior publication attempt from an unrelated, syntactically valid nonce.

#### Independent experiment

For each JSON role, I generated production-format temporary evidence using the correct synthetic claim ID, genuine study and applicable prediction inputs, together with a nonce absent from the synthetic claim's authorized history.

I retained the genuine interrupted prediction files alongside that temporary.

| Route | Job temporary | Commitment temporary | Marker temporary |
|---|---:|---:|---:|
| Direct publication | **2/2 deleted** | **2/2 deleted** | **2/2 deleted** |
| Standalone resumed worker | 2/2 preserved | 2/2 preserved | 2/2 preserved |
| Pre-publication exception cleanup | 2/2 preserved | 2/2 preserved | 2/2 preserved |
| Identity-resolved parent adoption | 2/2 preserved | 2/2 preserved | 2/2 preserved |
| Digest-only parent adoption | 2/2 preserved | 2/2 preserved | 2/2 preserved |
| Actual production resolver | 2/2 preserved | 2/2 preserved | 2/2 preserved |

| Applicable direct-publication outcome | Result |
|---|---:|
| Unauthorized nonce evidence deleted | **6/6** |
| Replacement publication completed | **6/6** |
| Three-variant archive completion | **6/6** |
| Structural verification | **6/6 PASS** |
| Full mock-oracle verification | **6/6 PASS** |

The current general cross-entry claim-pair consistency check cannot identify a single unauthorized JSON document when no other staged JSON document supplies a contradictory nonce.

S:2210,2348–2351.

The registered M1k nonce regression exercises identity-resolved parent adoption at K:7623–7659. It does not exercise the direct publication caller's missing authorization information.

**Unauthorized-nonce preservation across every supported caller — FAIL.**

### 6.2 Prefix prediction commitments are incompletely compared across entries

The NPZ inventory records a prediction signature for each full and prefix role.

S:2273–2293,2318–2331.

For a readable job document, the helper extracts the full prediction's digest, extra commitment and bundle commitment at S:2214–2223.

The corresponding prefix branch extracts only the prefix NPZ file SHA-256 at S:2224–2227.

The final checks compare full prediction commitment tuples, same-role NPZ metadata signatures and applicable file hashes.

S:2339–2363.

There is no equivalent comparison between the readable job's prefix prediction commitment tuple and the authenticated prefix NPZ metadata.

#### Independent five-route extension

I retained genuine full and prefix predictions and introduced a readable job temporary with a conflicting nested prefix `prediction_digest`.

Every other applicable study identity and input digest remained genuine.

| Cleanup route | Outcome |
|---|---|
| Direct publication | **Deleted** |
| Standalone resumed worker | **Deleted** |
| Pre-publication exception cleanup | **Deleted, structured error retained** |
| Identity-resolved parent adoption | **Deleted** |
| Digest-only parent adoption | Refused twice, preserved |
| Actual production resolver | **Deleted** |

Every identity-equipped route deleted the contradictory evidence.

The four applicable non-exception identity-equipped routes subsequently completed and passed both verifier modes.

#### Stronger single-field experiment

I retained the genuine staged `job.json`, genuine full NPZ and genuine prefix NPZ together, then introduced a second readable job temporary differing in exactly one applicable field.

Production-resolved parent recovery followed actual synthetic claim turnover.

| Temporary discrepancy | Result |
|---|---|
| Prefix study-input digest | REFUSED ×2 |
| Prefix NPZ file SHA-256 | REFUSED ×2 |
| Prefix prediction digest | **DELETED** |
| Prefix extra SHA-256 | **DELETED** |
| Prefix bundle SHA-256 | **DELETED** |
| Prefix prediction count | **DELETED** |

All four accepted contradictory constructions subsequently produced verified replacement archives.

The completed-archive verifier already performs the relevant prefix count, prediction-digest, extra and bundle checks at S:6247–6328.

The uncommitted cleanup helper does not enforce equivalent consistency before deleting the evidence.

**Cross-entry applicable prefix commitment consistency — FAIL.**

### 6.3 Job validation digest contradictions are also deleted

The job's nested `prediction_artifact.prediction_digest` participates in the full-artifact consistency inventory.

The job's `validation.digest_sha256` does not.

I independently changed only the latter field in readable job temporaries while preserving the genuine production prediction and its artifact commitments.

| Cleanup route | Ordinary | Prefix |
|---|---|---|
| Direct publication | DELETED | DELETED |
| Standalone resumed worker | DELETED | DELETED |
| Pre-publication exception cleanup | DELETED | DELETED |
| Identity-resolved parent adoption | DELETED | DELETED |
| Actual production resolver | DELETED | DELETED |
| Digest-only parent adoption | REFUSED ×2 | REFUSED ×2 |

**10/10 identity-equipped constructions lost the contradictory evidence.**

The stronger experiment retaining a genuine `job.json` alongside its contradictory readable temporary also reproduced the failure in both job types.

A separate finalized staged-job experiment reproduced the same deletion in both job types.

The completed-archive verifier explicitly compares `validation.digest_sha256` with the freshly recomputed prediction digest at S:7125–7126.

**Readable job validation-digest consistency — FAIL.**

### 6.4 Job provenance authentication remains incomplete

The JSON helper compares applicable job commit, working-tree and manifest fields at S:1985–1997.

It does not compare the job's `oci_tree_sha1` with independently expected provenance. It also does not authenticate the checkpoint configuration commitment.

The production worker emits these fields at S:3982–4028.

Canonical checkpoint reconstruction is available at R:2287–2359.

The completed-archive verifier enforces estimator-tree consistency and checkpoint reconstruction at S:7202–7225.

#### Independent mutation results

| Contradiction | Identity-equipped constructions deleting evidence | Digest-only controls preserving evidence |
|---|---:|---:|
| Incompatible estimator-tree commitment | **10/10** | 2/2 |
| Conflicting checkpoint configuration commitment | **10/10** | 2/2 |

The identity-equipped constructions cover direct publication, resumed worker, exception cleanup, identity-resolved parent and actual production-resolver parent, each with ordinary and prefix jobs.

The stronger experiment retaining both a genuine job and a contradictory readable job temporary also reproduced both deficiencies.

The production resolver returned the correct scientific identities throughout.

**Job provenance authentication before deletion — FAIL.**

### 6.5 Genuine production-writer provenance contradictions

I performed a separate experiment to exclude dependence on artificial edits of serialized JSON.

For each construction, I supplied incompatible synthetic provenance to the actual publication writer before serialization.

The writer then produced either a complete readable temporary or a finalized staged JSON file.

I introduced no subsequent changes to the serialized evidence.

After restoring the expected synthetic provenance, I performed claim turnover and invoked parent adoption with the actual nested production study resolvers.

The synthetic study identity, study-input digest, original claim ID and authorized publication nonce remained correct.

For the estimator-tree constructions, I additionally verified that the donor's checkpoint commitment was internally consistent with its own provenance.

| Incompatible provenance | Ordinary temporary | Prefix temporary | Ordinary finalized | Prefix finalized |
|---|---|---|---|---|
| Job estimator-tree commitment | DELETED | DELETED | DELETED | DELETED |
| Commitment encoder weights | DELETED | DELETED | DELETED | DELETED |
| Commitment tokenizer bundle | DELETED | DELETED | DELETED | DELETED |
| Commitment tokenizer JSON | DELETED | DELETED | DELETED | DELETED |

| Acceptance criterion | Result |
|---|---:|
| Genuine incompatible production-writer documents | 16 |
| Preserved contradictory evidence | **0/16** |
| Contradictory evidence deleted | **16/16** |
| Replacement three-variant archives completed | **16/16** |
| Structural verification | **16/16 PASS** |
| Full mock-oracle verification | **16/16 PASS** |

The commitment writer binds the three encoder commitments at S:1600–1605.

The uncommitted commitment validator checks Git HEAD, working-tree content and manifest at S:2006–2013. It omits all three encoder fields.

The completed-archive verifier requires all six provenance fields at S:6692–6703.

This experiment establishes actual loss of incompatible, otherwise production-format evidence through the production-resolved recovery route.

**Complete provenance authentication — FAIL.**

### 6.6 Overbroad partial-JSON classification

A genuine interrupted JSON writer may leave an empty file or a proper initial byte sequence of a serialized JSON object.

The current exception branch accepts a JSON or Unicode decoding failure whenever the matching temporary is empty or its first non-whitespace byte is `{`.

S:1865–1878.

This condition also accepts malformed content that cannot be a simple truncation of an own-production JSON document.

#### Independent complete-document experiment

I generated a genuine readable wrong-study job temporary through actual publication and termination before replacement.

I confirmed the different study identity in the completed document.

I then appended unrelated trailing bytes without modifying the original complete document.

The resulting file retained the complete foreign study evidence and generated a JSON decoding error because of trailing content.

| Cleanup route | Ordinary | Prefix |
|---|---|---|
| Direct publication | DELETED | DELETED |
| Standalone resumed worker | DELETED | DELETED |
| Pre-publication exception cleanup | DELETED | DELETED |
| Identity-resolved parent adoption | DELETED | DELETED |
| Actual production resolver | DELETED | DELETED |
| Digest-only parent adoption | REFUSED ×2 | REFUSED ×2 |

**10/10 identity-equipped constructions deleted the foreign evidence.**

All eight applicable non-exception identity-equipped constructions subsequently completed three-variant archives and passed both verifier modes.

I also observed deletion of complete matching-study JSON documents followed by unrelated trailing bytes.

The distinction matters because an already complete serialized object followed by additional unrelated content cannot be explained by premature termination of the registered writer's single-object serialization.

S:323–349.

**Genuine truncation classification — PARTIAL.**

### 6.7 Nonfinite numerical representation

The explicit `NaN`, `Infinity` and `-Infinity` constants are rejected by the new parser hook.

S:1766–1767,1867–1871.

I additionally tested otherwise valid job temporaries containing a numeric exponent that decodes to a nonfinite floating-point value.

Both ordinary and prefix production-resolved parent constructions accepted the document and deleted the staging inventory.

The corresponding genuine staged job and readable temporary disagreed, and the replacement archives passed both verifiers.

| Representation | Production-resolved result |
|---|---|
| Explicit `NaN` | 2/2 refused |
| Explicit positive infinity | 2/2 refused |
| Explicit negative infinity | 2/2 refused |
| Numeric overflow during JSON decoding | **2/2 deleted** |

The parser's constant hook provides incomplete coverage of nonfinite decoded values.

This is an additional instance of the existing readable-document authentication deficiency.

### 6.8 Structured exception accounting

The pre-publication exception handler correctly records ordinary cleanup refusals and underlying computation failures.

S:4207–4242.

For the exact Audit #1j wrong-study JSON and incompatible-prefix reproductions, the handler preserved the staged evidence and structured error accounting through both attempts.

For the newly demonstrated incompatible provenance, validation-digest, prefix-digest and malformed-document cases, the handler retained the original structured error but deleted evidence that the cleanup helper had incorrectly classified as compatible.

| Property | Assessment |
|---|---|
| Original pre-publication error retained | PASS |
| Correct pre-publication phase | PASS |
| False committed-publication representation prevented | PASS |
| Exact Audit #1j foreign evidence retained | PASS |
| All independently established incompatible evidence retained | **FAIL** |

The exception-accounting closure remains intact. The residual defect belongs to the shared inventory validator.

### 6.9 Severity and governance determination

Audit #1j §15.1 requires enough independent ownership information before destructive cleanup, compatibility across readable entries, inspection of readable JSON contradictions, and complete preservation of incompatible staging.

E:1634–1645.

The current governance record expressly requires consistent cross-entry digest and identity compatibility and preservation on contradictory readable evidence.

H:282–285. G:1855–1856.

The independent failures occur within the exact helper and caller population governed by this targeted M1 remediation.

The direct-publication nonce gap alone prevents certification of the requested across-route authorization property.

The genuine incompatible-provenance experiment independently establishes the deficiency through production-resolved parent recovery.

The severity determination does not depend on the malformed-document extension or numerical-overflow extension.

These results establish:

- Destruction of contradictory uncommitted staging evidence.
- Incomplete authentication before destructive cleanup.
- Successful verification of replacement archives after the contradictory evidence was removed.
- A remaining failure of the previously targeted Phase-1 custody requirement.

They do not establish:

- Deletion of an externally ledgered production prediction.
- An incorrect fitted causal estimate.
- A substituted scientific endpoint.
- A failure of the underlying cryptographic primitives.
- An executed production sealed evaluation.
- Circumvention of the M3 freeze requirement.

**`AUD10-M1E-P1-01` — PARTIAL, P1 retained.**

---

## 7. Preservation of prior committed-publication and remnant closures

### 7.1 Recursive deletion and destructive-call inventory

Independent AST enumeration confirmed the following.

| Operation | Count |
|---|---:|
| `os.unlink` | 10 |
| `os.rmdir` | 4 |
| `rmtree` | 0 |
| `shutil` | 0 |
| `_cleanup_uncommitted_stage_dir` calls | 4 |

| Location | Operation |
|---|---|
| S:343,393,449 | Durable and ordinary temporary exception cleanup |
| S:589 | Quiescence lockfile retirement |
| S:636 | Abandoned installation temporary removal |
| S:833 | Empty shared staging-root retirement |
| S:1480 | Failed prediction temporary cleanup |
| S:1735 | Authenticated committed payload retirement |
| S:1751 | Publication-marker retirement |
| S:1753 | Empty committed job-directory retirement |
| S:2374 | Uncommitted staging-entry retirement |
| S:2376 | Empty uncommitted job-directory retirement |
| S:5289 | Empty shared staging-root retirement during adoption |
| S:8272 | Aggregate commitment temporary cleanup |

Recursive deletion remains completely removed.

The residual finding concerns eligibility for the individual uncommitted unlink at S:2374.

### 7.2 Surviving publication-marker authentication

I independently repeated the previously failing marker discrepancies across parent and worker recovery, ordinary and prefix archives.

| Marker discrepancy | Parent ordinary | Parent prefix | Worker ordinary | Worker prefix |
|---|---|---|---|---|
| Contradictory manifest commitment | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Contradictory study ID | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Contradictory runtime | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |
| Unknown additional marker field | REJECT ×2 | REJECT ×2 | REJECT ×2 | REJECT ×2 |

**16/16 PASS.**

Conflicting staging and existing live evidence remained intact.

S:1610–1666,2437–2509,2863–3120.

### 7.3 Genuine post-marker-crash contradictions

Publishing children terminated immediately after durable marker publication and before live installation.

After confirming marker presence and absence of installed job artifacts, I introduced the contradictory manifest commitment.

| Recovery route | Ordinary | Prefix |
|---|---|---|
| Parent synchronous adoption | REJECT ×2 | REJECT ×2 |
| Standalone worker recovery | REJECT ×2 | REJECT ×2 |

**4/4 PASS.**

### 7.4 Expanded remnant matrix

| Recovery branch | Parent | Worker | Total |
|---|---:|---:|---:|
| Complete live, unledgered | 27/27 | 27/27 | **54/54** |
| Missing-commitment reconstruction | 9/9 | 9/9 | **18/18** |
| Previously ledgered | 27/27 | 27/27 | **54/54** |
| **Total** | **63/63** | **63/63** | **126/126** |

Each negative construction was refused twice across separate synthetic recovery attempts.

Conflicting staged and existing live artifacts retained their original contents, inodes and modification times.

S:2437–2509,3123–3360,3719–3925,4950–5201.

**Committed and ledgered remnant authentication — PASS retained.**

### 7.5 Post-install staged mutations

I introduced contradictory staging evidence immediately upon entry to ordered cleanup after final live installation.

| Mutation | Ordinary | Prefix |
|---|---|---|
| Altered marker manifest commitment | REJECT | REJECT |
| Altered staged job bytes | REJECT | REJECT |

All four mutations were refused at cleanup and during subsequent recovery attempts.

**4/4 PASS.**

S:1669–1754,2585–2601.

### 7.6 Payload conflicts

| Construction | Ordinary | Prefix |
|---|---:|---:|
| Live copy differs from surviving marker | 3/3 | 4/4 |
| Staged copy differs alongside correct live copy | 3/3 | 4/4 |
| Both copies absent | 3/3 | 4/4 |
| Live discrepancy after staged payload retirement | 3/3 | 4/4 |
| Live absence after staged payload retirement | 3/3 | 4/4 |
| **Total rejected twice** | **15/15** | **20/20** |

**35/35 PASS.**

### 7.7 Matching-remnant positive controls

| Recovery construction | Parent | Worker |
|---|---:|---:|
| Missing commitment, no staged remnant | 2/2 | 2/2 |
| Missing commitment, matching staged copies | 2/2 | 2/2 |
| Previously ledgered, matching marker and copies | 2/2 | 2/2 |
| Complete unledgered, matching marker and copies | 2/2 | 2/2 |
| **Total** | **8/8** | **8/8** |

**16/16 positive controls completed three-variant archives and passed both verifier modes.**

The previously established committed-marker, reconstruction and ledgered-remnant closures remain intact.

---

## 8. AUD10-M1G-P2-01 — Completed-archive cleanliness and offline commitment equality

**Disposition — CLOSED retained**

### 8.1 Extended visible temporary-file policy

The archive predicate continues to recognize the `.tmp` substring case-insensitively.

S:644–646.

I independently exercised six visible naming forms across the archive root and six artifact-directory locations, covering ordinary and prefix archives under both verifier modes.

| Visible temporary form | Root rejections | Artifact-directory rejections |
|---|---:|---:|
| `.tmp.<number>.<number>` | 4/4 | 24/24 |
| `.tmp123` | 4/4 | 24/24 |
| `.tmp~` | 4/4 | 24/24 |
| `.TMP9` | 4/4 | 24/24 |
| Mixed-case `.tMp-other` | 4/4 | 24/24 |
| Terminal `.tmp` | 4/4 | 24/24 |
| **Total** | **24/24** | **144/144** |

**168/168 visible temporary-file checks rejected.**

### 8.2 Hidden temporary-file policy

I introduced two production-shaped hidden temporary forms at each applicable archive location.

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

**56/56 hidden temporary-file checks rejected.**

### 8.3 Empty staging roots and leftover locks

| Construction | Structural | Full |
|---|---|---|
| Empty staging root, ordinary | REJECT | REJECT |
| Empty staging root, prefix | REJECT | REJECT |
| Leftover publisher lock, ordinary | REJECT | REJECT |
| Leftover publisher lock, prefix | REJECT | REJECT |

**4/4 empty staging-root checks and 4/4 leftover-lock checks rejected.**

S:674–805.

### 8.4 Offline type-preserving equality

The recursive equality helper continues to require identical decoded Python types and mapping inventories.

S:649–661.

I completed ordinary and prefix synthetic archives with released and abstaining commitment controls. The original archives passed registry-backed and pinned-offline structural and full verification.

I then modified only the selected individual commitment while retaining the pinned aggregate digest and claim receipt.

| Mutation | Ordinary structural | Ordinary full | Prefix structural | Prefix full |
|---|---|---|---|---|
| `abstained` Boolean false to integer zero | REJECT | REJECT | REJECT | REJECT |
| `abstained` Boolean true to integer one | REJECT | REJECT | REJECT | REJECT |
| Integer count to equivalent floating-point value | REJECT | REJECT | REJECT | REJECT |

All twelve verifier calls rejected specifically at the individual-to-aggregate commitment comparison.

**12/12 PASS.**

S:7008–7015,7136–7141.

### 8.5 Commitment and prefix inventories

| Invalid inventory | Rejections |
|---|---:|
| Missing individual commitment, registry available | 4/4 |
| Missing individual commitment, pinned offline | 4/4 |
| Extra individual commitment, registry available | 4/4 |
| Extra individual commitment, pinned offline | 4/4 |
| Extra prefix prediction | 4/4 |
| Missing required prefix prediction | 2/2 |

The restored archives passed both verification modes.

### 8.6 Quiescent cleanup

I introduced recognized abandoned installation temporaries at seven locations and exercised three recovery or finalization boundaries.

| Cleanup point | Ordinary | Prefix |
|---|---:|---:|
| Interrupted claim acquisition | 7/7 | 7/7 |
| Parent synchronous adoption | 7/7 | 7/7 |
| Pre-scoring finalization | 7/7 | 7/7 |
| **Total** | **21/21** | **21/21** |

**42/42 abandoned installation temporaries were removed.**

During finalization, I attempted non-blocking shared-lock acquisition immediately before each protected unlink.

| Exclusive ownership observation | Result |
|---|---:|
| Temporary removal protected by exclusive lock | 14/14 |
| Final lockfile removal protected by exclusive lock | 2/2 |
| **Total** | **16/16** |

All attempted shared acquisitions were refused while the exclusive owner performed deletion.

The canonical claim receipt and legitimate operational diagnostic retained their contents, inodes and modification times through the finalizer and applicable read-only verifier controls.

S:528–597,600–641,809–842,5305,5866.

**`AUD10-M1G-P2-01` — CLOSED retained.**

---

## 9. AUD10-M1G-P1-01 — Cross-attempt publisher quiescence

**Disposition — CLOSED retained**

### 9.1 Genuine surviving-publisher schedules

I created synthetic claims containing a committed sibling and a candidate publication.

A spawned process-pool worker paused at each applicable publication boundary. Its claim-owning parent terminated through `os._exit(137)`.

The surviving-publisher experiments omitted the optional parent-death signal to independently verify lock protection.

| Schedule | Active recovery | Evidence preserved | Subsequent completion |
|---|---|---|---|
| Ordinary, after shared-root check | REFUSED | Yes | PASS |
| Prefix, after shared-root check | REFUSED | Yes | PASS |
| Ordinary, before first live replacement | REFUSED | Yes | PASS |
| Prefix, before first live replacement | REFUSED | Yes | PASS |

Each worker remained active during attempts to perform all four protected operations.

| Protected operation | Fail-closed refusals |
|---|---:|
| Interrupted claim acquisition | 4/4 |
| Direct abandoned-temporary cleanup | 4/4 |
| Pre-scoring finalization | 4/4 |
| Direct synchronous adoption | 4/4 |
| **Total** | **16/16** |

Every refused operation preserved the active archive and external synthetic registry file snapshots.

After publisher release, recovery authenticated the completed candidate publication and retained the original claim identity, publication nonce and sibling artifacts.

**4/4 schedules completed through both verifier modes.**

### 9.2 Production parent-death-signal schedules

I repeated the four schedules with the production initializer and expected-parent-PID propagation.

S:462–480,3615–3620,8185.

All four paused workers terminated following abrupt parent death. The expected Linux termination signal was independently observed.

| Schedule | Recovery action | Result |
|---|---|---|
| Ordinary, pre-publication | Authorized synthetic retry | PASS |
| Prefix, pre-publication | Authorized synthetic retry | PASS |
| Ordinary, active installation | Authenticated adoption | PASS |
| Prefix, active installation | Authenticated adoption | PASS |

All four retained the previously committed sibling and passed structural and full verification.

**4/4 PASS.**

### 9.3 Same-attempt concurrent publication

I paused one worker after establishing the shared staging root, completed and ledgered its sibling, then resumed the paused worker.

| Schedule | Ordinary | Prefix |
|---|---|---|
| Shared root initially absent | PASS | PASS |
| Shared root initially present | PASS | PASS |

The shared staging root remained available throughout the paused worker's lifetime.

All four schedules retained the completed sibling and passed both verifier modes.

**4/4 PASS.**

### 9.4 Standalone and interrupted-worker controls

| Construction | Ordinary | Prefix |
|---|---|---|
| Standalone resumed worker, absent root | PASS | PASS |
| Standalone resumed worker, existing root | PASS | PASS |
| Interruption after root check, no sibling | PASS | PASS |
| Interruption after root check, completed sibling | PASS | PASS |
| Interruption after job-directory creation, no sibling | PASS | PASS |
| Interruption after job-directory creation, committed staged sibling | PASS | PASS |

**12/12 PASS.**

Each applicable archive completed through both verifier modes.

**`AUD10-M1G-P1-01` — CLOSED retained.**

---

## 10. Publication, durability, diagnostics and ledger custody

### 10.1 Individual staging-cleanup interruptions

Each publishing child terminated at its selected actual filesystem boundary.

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
| Existing installed artifacts preserved | 46/46 |
| Three-variant archive completion | 13/13 |
| Structural verification | 13/13 |
| Full mock-oracle verification | 13/13 |

S:1669–1754,2511–2601.

**13/13 PASS.**

### 10.2 Post-commit exception recovery

I independently exercised eight failure boundaries for each job type, covering prediction replacement, job replacement, commitment replacement and ordered cleanup.

| Acceptance criterion | Result |
|---|---:|
| Correct post-commit classification | 16/16 |
| Original committed publication retained | 16/16 |
| Operational diagnostic persisted | 16/16 |
| Authenticated recovery | 16/16 |
| Three-variant completion | 16/16 |
| Structural verification | 16/16 |
| Full mock-oracle verification | 16/16 |

The post-commit error path preserved the successful publication evidence and the existing installed artifacts.

S:4147–4206.

**`AUD10-M1F-P1-01` — CLOSED retained.**

### 10.3 Secondary diagnostic-write failure

I injected a primary commitment-installation failure and a secondary `OSError` during operational-diagnostic replacement.

| Acceptance criterion | Ordinary | Prefix |
|---|---|---|
| Original committed publication retained | PASS | PASS |
| Original operational failure retained | PASS | PASS |
| Correct post-commit classification | PASS | PASS |
| `operational_error_persisted=False` | PASS | PASS |
| `operational_error_path=None` | PASS | PASS |
| Secondary persistence error populated | PASS | PASS |
| Authenticated recovery and both verifier modes | PASS | PASS |

**2/2 PASS.**

S:4175–4206.

**`AUD10-M1G-P2-02` — CLOSED retained.**

### 10.4 Genuine pre-publication controls

| Failure location | Ordinary | Prefix |
|---|---|---|
| Before first staged prediction write | PASS | PASS |
| Before publication-marker replacement | PASS | PASS |

All four controls retained a structured live job error, the correct pre-publication phase, an accurate committed-publication flag and absence of a successful commitment.

**4/4 PASS.**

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

The matrix produced eleven authorized pre-commit retries and eleven authenticated post-commit adoptions.

All twenty-two archives passed both verification modes.

**22/22 PASS.**

### 10.6 Durable-write interruptions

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
| Authorized pre-commit retries | 23 |
| Authenticated post-commit adoptions | 25 |
| Previously installed artifacts preserved | 41/41 |
| Initial abandoned installation temporaries | 7 |
| Residual completed-archive temporaries | **0** |
| Three-variant completion | 48/48 |
| Structural verification | 48/48 |
| Full mock-oracle verification | 48/48 |

All seven genuine abandoned live-directory temporaries were retired during recovery.

S:323–399,1382–1521,2511–2601,2708–2806.

**48/48 PASS, zero residual installation temporaries.**

### 10.7 Consolidated publication-boundary regression

| Matrix | Cases | Passed |
|---|---:|---:|
| Individual cleanup interruptions | 13 | 13 |
| Post-commit exceptions | 16 | 16 |
| Diagnostic-storage failures | 2 | 2 |
| Pre-publication controls | 4 | 4 |
| Adjacent publication boundaries | 22 | 22 |
| Durable-write interruptions | 48 | 48 |
| **Total** | **105** | **105** |

**Publication-boundary regression preservation — PASS.**

### 10.8 Progress and nonce-turnover recovery

I independently exercised genuine process termination during initial ledger recording, progress reconciliation and nonce turnover.

| Recovery matrix | Completed archives | Structural | Full |
|---|---:|---:|---:|
| Single turnover interruptions | 9/9 | 9/9 | 9/9 |
| Ordered turnover interruption pairs | 9/9 | 9/9 | 9/9 |
| Combined progress and turnover interruptions | 16/16 | 16/16 | 16/16 |
| Mid-Phase-1 reconciliation interruptions | 18/18 | 18/18 | 18/18 |
| **Total** | **52/52** | **52/52** | **52/52** |

All 104 verifier calls passed.

The independent harness checked preservation of the original completed-job ledger entry, claim identity, emission nonce, installed-artifact contents, inodes, modification times and ledger prefix through three-variant completion.

S:4534–4688,4758–4837,5309–5434,5762–5870.

**M1b-03 closure retained.**

### 10.9 Negative ledger custody

I independently modified the synthetic external ledger-head document during interrupted recovery and completed-archive verification.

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

S:4839–4888,5309–5434,6038–6240.

**External ledger custody — PASS retained.**

---

## 11. Scientific and statistical regression preservation

### 11.1 Registered numerical pairwise battery

**`AUD10-M1F-P2-01` — CLOSED retained.**

The generator, registered scientific tests, protocol and mathematical manifest remain byte-identical to M1j.

I independently executed the non-fitting portion of the registered numerical battery and instrumented the applicable comparison counts.

| Diagnostic family | Independent comparisons | Result |
|---|---:|---|
| Population registered pairwise | 378 | **378/378 PASS** |
| Finite-draw registered pairwise | 4,536 | **4,536/4,536 PASS** |
| Remaining finite-draw proper-subset and displayed-value comparisons | 6,480 | **6,480/6,480 PASS** |
| **Complete finite-draw battery** | **11,016** | **11,016/11,016 PASS** |

The existing numerical assertions through T:1798 passed at their registered thresholds.

The fitted-model section beginning at T:1809 was excluded.

T:1088–1798, particularly T:1276–1282,1325–1337,1695–1719.

**Historical scientific `P0-01` closure retained.**

### 11.2 Genuine development unavailable-EIF scoring

**`AUD10-M1F-P2-02` — CLOSED retained.**

The registered integration test generated genuine development-law records using supplied predictions.

I independently copied the completed temporary integration fixture, reloaded its records and rebuilt the applicable job manifests and run metadata for each mutation.

| Development record inventory | Result |
|---|---:|
| Development laws | 30 |
| Candidate records | 144 |
| Historical V35 records | 120 |
| Historical R9 records | 120 |
| **Total** | **384** |

The clean fixture returned `11111` and `promotion_eligible=True` through both scoring paths.

For each applicable development record and role, I removed only the mandatory `eif_se_n` field while preserving the remaining oracle representation.

| Role | In-memory rejection | Disk rejection | Fresh mapping rejection |
|---|---:|---:|---:|
| Candidate | 8/8 | 8/8 | 8/8 |
| Historical V35 | 8/8 | 8/8 | 8/8 |
| Historical R9 | 8/8 | 8/8 | 8/8 |
| **Total** | **24/24** | **24/24** | **24/24** |

All 48 scoring mutations produced `00000` and `promotion_eligible=False`.

All 24 fresh mapping comparisons identified the omitted field.

Both scoring paths again returned `11111` and `promotion_eligible=True` after restoration.

R:2855–2890,4391–4408,4446–4465.

J:3163–4001,4135–4216.

**Historical scientific `P0-03` and shared `P1-03` closures retained.**

### 11.3 Scope of scientific certification

The evidence supports preservation of the registered scientific mathematics, manifest commitments, numerical controls and development record-scoring contracts.

This audit conducted zero causal estimator fits.

It makes no certification of fitted causal performance, candidate superiority, historical fitted-regression outcomes or production sealed performance.

**Scientific and statistical regression preservation — PASS within the authorized zero-fit scope.**

---

## 12. Governance, production defaults, firewall and secrecy

### 12.1 Permanent retirement guards

I independently recomputed the ten retired generator source SHA-256 commitments against the governance registry and archival Git objects.

I exercised the permanent execution guard with an empty law roster for each retired suite.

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

### 12.2 Production defaults and frozen goldens

I independently constructed the bare V35 configuration and sealed-runner baseline factories without fitting them.

| Commitment | Recomputed value | Result |
|---|---|---|
| Bare V35 algorithmic configuration | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Sealed-runner V35 factory | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Frozen R9 configuration | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| Production default | `V35_BASE` | PRESERVED |
| Frozen v2 payloads | 4/4 | **BIT-EXACT** |

The golden-vector execution compared production encoding with the independent reference byte representation and precommitted digest values.

R:1352–1391. S:110–119,3578–3613.

`tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`.

**Production defaults and historical goldens — PASS.**

### 12.3 AST firewall

I independently enumerated the generator's top-level declarations, verified direct identifier registration and applicable string protection, and executed the production source audit.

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

### 12.4 Encoder, tokenizer and live provenance

I exercised live provenance capture with manifest generation enabled and compared the returned commitments with the frozen expectations.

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

S:92–119,934–1091.

The independently demonstrated cleanup deficiency concerns enforcement of contradictory staged provenance. The live provenance commitments themselves remain correct.

### 12.5 Public-material secrecy

The disclosure review covered all six M1j-to-M1k changed public files and the wider archival-to-M1k changed public inventory.

The protected generator supplied the confidential reference inventory and was excluded from the public-file target set.

| Review | Result |
|---|---:|
| M1j-to-M1k changed public files | 6 |
| Archival-to-M1k changed public files | 22 |
| Protected rendered-language four-gram intersections | **0** |
| Protected root literal intersections in the registered screen | **0** |
| Complete protected lexical phrase intersections in the screen | **0** |
| Protected clinical code intersections in the screen | **0** |
| Registered rendered numeric context/query overlap | **0** |
| Attributable protected disclosures identified | **0** |
| Protected disclosures in this report | **0** |

I separately reviewed the contexts of incidental unit-pattern matches. They comprised unrelated variable names and generic historical or theoretical examples. None established an attributable disclosure of the protected Round 10 configuration.

T:571–645.

This is scoped negative evidence over the reviewed public inventory. It does not establish exhaustive semantic disjointness outside that inventory.

**Public-material secrecy — PASS.**

### 12.6 Dry-run plan and strict pre-freeze launch lock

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

The dry-run branch requests provenance without live manifest generation. I separately verified the live generator and manifest commitments through the manifest-enabled provenance path.

The placeholder remains at S:110.

Frozen-estimator authorization requires a valid pinned commit at S:1202–1219.

The production driver performs frozen-provenance validation before claim acquisition at S:7973–7999.

The dry-run branch returns without launching evaluation at S:8482–8514.

Both the dry-run plan and the independent manifest-enabled provenance check refused frozen-estimator authorization for the expected unpinned placeholder.

**Strict pre-freeze sealed launch lock — PASS.**

### 12.7 Development-sweep isolation

The development runner obtains its development law roster at R:526–531.

The development execution and adjudication paths obtain that roster at R:2066,3889–3914,7842–7879.

The inspected development runner contains no import or execution of the Round 10 sealed runner.

P:155–157 separately governs M1 development authorization, M2 development work and M3 sealed authorization.

The residual evidence-preservation deficiency does not compromise these isolation or launch restrictions.

---

## 13. Consolidated Open Severity Register

### 13.1 M1 Development-Unlock Blockers

#### P0 — None

**0 open M1-scope P0 findings.**

| Prior finding | Disposition |
|---|---|
| `P0-01` | CLOSED retained. Generator source, normalized executable AST and numerical controls verified. |
| `P0-03` / shared `P1-03` | CLOSED retained. Genuine development unavailable-EIF representation and all-role scoring verified. |

#### P1 — One targeted finding

| ID | Status | Finding | Required acceptance evidence |
|---|---|---|---|
| **`AUD10-M1E-P1-01`** | **PARTIAL** | The M1j wildcard and wrong-study JSON failures are corrected. Uncommitted cleanup still deletes unauthorized-nonce evidence through direct publication, conflicting prefix and validation digests, incompatible job and encoder provenance, and demonstrably non-truncated foreign JSON evidence. | Authenticate the remaining applicable ownership, prediction and provenance commitments before deletion. Reject affirmative contradictions across readable entries. Preserve genuine partial-write recovery, structured error accounting and every existing positive and negative regression matrix. |

**1 open M1-scope P1 finding.**

Previously targeted P1 closures remain intact.

| Finding | Disposition |
|---|---|
| `AUD10-M1G-P1-01` | **CLOSED retained** |
| `AUD10-M1F-P1-01` | **CLOSED retained** |

#### P2 — None

**0 open M1-scope P2 findings.**

### 13.2 Pre-M3 Sealed-Unseal Hardening

#### P0 — None

**0 open Pre-M3 P0 findings.**

#### P1 — None

**0 separate Pre-M3 P1 findings.**

The remaining Phase-1 preservation issue is registered once under its existing M1 finding.

#### P2 — None

**0 open Pre-M3 P2 findings.**

| Finding | Disposition |
|---|---|
| `AUD10-M1G-P2-01` | **CLOSED retained.** General temporary-file policy, quiescent cleanup and offline type-preserving commitment comparison independently verified. |
| `AUD10-M1G-P2-02` | **CLOSED retained.** Secondary operational-diagnostic persistence failures correctly reported. |

The absence of open Pre-M3 findings does not authorize sealed execution. The separately mandatory freeze and unsealing requirements remain in force.

### 13.3 Consolidated severity determination

| Governance scope | P0 | P1 | P2 | Gate status |
|---|---:|---:|---:|---|
| M1 development unlock | 0 | **1** | 0 | **BLOCK** |
| Pre-M3 sealed-unseal hardening | 0 | 0 | 0 | **Standing HOLD remains active** |

### 13.4 Governance scope separation

I apply the scope boundary from Audit #1j §14.4.

E:1605–1627. P:155–157. H:10–11,132–134,282–285.

| Gate criterion | Independent result |
|---|---|
| Scientific benchmark and executable mathematics | PASS |
| Registered protocol and scientific manifests | PASS |
| Anti-cheating firewall | PASS |
| Development sweep and adjudicator | PASS |
| Permanent retired-suite locks | PASS |
| Production default and archival estimator tree | PASS |
| Strict `PENDING_M3_FREEZE_COMMIT` launch block | PASS |
| Previous publisher-quiescence closure | PASS |
| Audit #1j incompatible-prefix reproductions | PASS |
| Audit #1j wrong-study JSON reproductions | PASS |
| Complete targeted Phase-1 evidence-preservation closure | **INCOMPLETE** |
| Completed-archive temporary and offline equality hardening | **CLOSED — separate Pre-M3 scope** |
| Zero remaining M1-scope P1 blockers | **FAIL** |

The development-unlock block rests exclusively on the independently demonstrated remaining instances of `AUD10-M1E-P1-01`.

A future issue involving unrelated sealed performance or subsequent freeze readiness would be governed separately under the Pre-M3 hold.

The present failures occur inside the exact uncommitted cleanup correction required for M1k. In particular, they directly concern the requested unauthorized-nonce, conflicting-provenance, prediction-digest and cross-entry authentication criteria.

---

## 14. Required acceptance evidence for the next remediation pin

The remaining remediation can stay concentrated in S and K.

### 14.1 Complete nonce authorization

The next pin should establish the following.

1. Supply sufficient independently authorized publication-nonce information to every destructive cleanup caller.
2. Refuse deletion of readable JSON evidence carrying a nonce outside the authorized synthetic claim history.
3. Preserve legitimate prior-attempt recovery when the relevant nonce belongs to authenticated claim history.
4. Retain strict cross-entry claim identity and nonce consistency.

The direct-publication caller at S:2689–2705 requires particular attention.

### 14.2 Complete prediction and provenance consistency

Require compatible evidence across all readable staged and temporary documents for each applicable prediction role.

| Evidence | Required invariant |
|---|---|
| Full prediction artifact | Preserve existing study, file and prediction commitment checks |
| Prefix prediction artifact | Authenticate prediction digest, extra commitment, bundle commitment and applicable count against the readable prefix evidence |
| Job validation digest | Agree with the authenticated full prediction digest |
| Job estimator-tree commitment | Agree with independently expected tree provenance |
| Job checkpoint configuration | Rebuild and authenticate the applicable canonical configuration commitment |
| Commitment encoder weights | Agree with independently expected encoder provenance |
| Commitment tokenizer bundle | Agree with the expected bundle commitment |
| Commitment tokenizer JSON | Agree with the expected raw tokenizer commitment |
| Repeated readable job or commitment evidence | Refuse affirmative contradictions before deleting any entry |
| Decoded numerical values | Reject nonfinite values regardless of serialization representation |

Existing comparison and reconstruction logic at S:6247–6328,6692–6703,7125–7126,7202–7225 and R:2287–2359 provides relevant established contracts.

### 14.3 Preserve genuine partial writes while refusing affirmative contradictions

Continue supporting empty and genuinely interrupted own-production JSON and NPZ temporaries under authenticated ownership.

The partial-write classifier should preserve affirmative evidence that a complete document belongs to another study or contains contradictory information, including complete foreign JSON followed by unrelated content.

A generic decoding failure after an opening brace is insufficient evidence that the temporary represents a genuine interrupted production write.

### 14.4 Mandatory new negative constructions

| Construction | Required outcome |
|---|---|
| Unauthorized nonce in each JSON temporary role through direct publication | Refuse and preserve |
| Contradictory nested prefix prediction digest | Refuse and preserve |
| Contradictory nested prefix extra or bundle commitment | Refuse and preserve |
| Contradictory prefix prediction count | Refuse and preserve |
| Contradictory job validation digest | Refuse and preserve |
| Contradictory estimator-tree provenance with internally consistent donor checkpoint | Refuse and preserve |
| Contradictory checkpoint configuration commitment | Refuse and preserve |
| Contradictory encoder or tokenizer commitments | Refuse and preserve |
| Genuine conflicting production-writer temporaries and finalized staged documents after claim turnover | Refuse and preserve |
| Complete wrong-study JSON followed by unrelated bytes | Refuse and preserve |
| Numeric overflow yielding a nonfinite decoded value | Refuse and preserve |
| Genuine staged job plus second contradictory readable temporary | Preserve the entire inventory |
| Repeated recovery against retained evidence | Refuse again without modification |
| Pre-publication exception with contradictory evidence | Preserve evidence and correct structured error accounting |
| Genuine empty, partial and readable matching temporaries | Recover through supported authenticated paths |

The primary regression matrix should exercise ordinary and prefix jobs across direct publication, standalone resumed worker, pre-publication exception cleanup, identity-resolved parent adoption and identity-deficient parent adoption.

Production-resolver repetitions should remain mandatory for the provenance and cross-entry consistency controls.

### 14.5 Preserve all existing custody corrections

| Existing acceptance evidence | Minimum retained result |
|---|---:|
| Registered combined pytest | 91/91, plus new regressions |
| Identity-deficient helper refusal | 24/24 |
| Incomplete explicit task-identity refusal | 6/6 |
| Audit #1j incompatible-prefix constructions | 15/15 |
| Audit #1j readable wrong-study JSON temporaries | 30/30 |
| Genuine empty and truncated temporary controls | 18/18 |
| Readable matching pre-replacement temporaries | 9/9 |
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
| Wildcard study-name fallback occurrences | 0 |

### 14.6 Preserve the completed Pre-M3 corrections

Retain every verified protection for:

- Extended visible and hidden temporary naming forms.
- Empty staging-root rejection.
- Leftover publisher-lock rejection.
- Missing and extra individual commitment rejection.
- Type-preserving individual-to-aggregate equality.
- Registry-backed and pinned-offline verification.
- Exclusive quiescent cleanup.
- Canonical claim receipt preservation.
- Operational diagnostics and accurate diagnostic-storage failure reporting.

### 14.7 Preserve immutable scientific commitments

Preserve D, A, P, M, L, R, T, J, the archival `oci/` tree, frozen historical goldens, production default and both live scientific manifest commitments.

The independent evidence provides no basis for changing the scientific benchmark, protocol, development adjudicator or production estimator implementation.

---

## 15. Final independent disposition

Milestone 1k establishes substantial, independently verified progress.

The specific incompatible-prefix and readable wrong-study JSON failures from Audit #1j are corrected across every requested route. Both wildcard fallbacks are removed. Identity-deficient cleanup refuses destructive action. Genuine partial-write and matching readable temporary recovery remain functional.

All 91 registered tests passed.

The scientific, statistical, numerical, manifest, firewall, retirement, production-default, publisher-quiescence, ledger, durability, completed-archive and pre-freeze launch-lock checks passed.

The remaining M1 decision turns on the targeted evidence-preservation contract.

**Direct publication deleted unauthorized-nonce evidence in 6/6 constructions. Genuine incompatible production-writer provenance was deleted in 16/16 production-resolved recovery constructions. Contradictory prefix prediction and job validation commitments were also deleted across every identity-equipped cleanup route.**

The replacement archives passed structural and full verification after the original contradictory evidence was removed.

These results prevent certification that the targeted Phase-1 custody correction is complete.

The previous Pre-M3 closures remain intact. The standing sealed-unseal veto remains mandatory independently of their status.

# **Final Gate 1k verdict — BLOCK**

## **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

| Authorization | Disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[R10_DEV_UNLOCK]` | **WITHHELD** |
| `[VETO/HOLD: R10_DEV_UNLOCK]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE through M2 and dedicated M3 Pre-Freeze Audit #3** |
| Production sealed execution authorization | **NONE** |

**Outstanding M1 severity — 0 P0, 1 P1, 0 P2.**

**Separate Pre-M3 hardening — 0 P0, 0 P1, 0 P2.**

**Scientific, DGP, protocol, manifest, adjudicator and production-estimator defects established — 0.**

**Final execution integrity — exact pinned HEAD, zero-byte archival estimator-tree diff, zero-byte immutable scientific artifact diff, zero-byte pre/post repository status, zero protected workspace changes, zero estimator fits, zero production sealed claims, zero protected report disclosures, and all audit-created temporary directories and pytest cache removed.**