# Astra — Round 10 Audit #1f: Milestone 1f Final Remediation & Re-Audit

**Independent external scientific, statistical and cryptographic-custody audit**  
**28 December 2026 · Audited HEAD `bc77a5a981535d0556af2f59b59a909ffb65bec1`**

## Executive Gate 1f Verdict

# **BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE**

**`[R10_M1_LOCK]` withheld. `[VETO/HOLD: R10_SEALED_UNSEAL]` remains strictly active through M2 and M3 Pre-Freeze Audit #3.**

Milestone 1f successfully resolves both outstanding P0 findings, including the production structural-wall EIF incompatibility. All four specifically requested secondary P2 remediations also pass.

The independent re-audit established the following.

- **12/12** artifact and manifest commitments match.
- **85/85** combined pytest cases and **61/61** isolated test-function selections pass.
- **24/24** genuine structural-wall draws pass canonical EIF authentication, serialization and fresh evaluation.
- The complete 120-study development integration experiment returns **`11111` and `promotion_eligible=True`** through both in-memory and disk scoring.
- **378/378** population and **4,536/4,536** finite-draw registered pairwise comparisons pass.
- All **52/52** previously established progress and nonce-turnover recovery cases remain successful.
- All **22/22** ordinary and prefix publication-boundary cases and **48/48** individual durable-write interruption cases complete successfully.

Development unlock nevertheless remains blocked by two independently reproduced publication-recovery defects.

1. **AUD10-M1E-P1-01 remains PARTIAL.** Termination during recursive staging cleanup can leave the publication marker alongside an incomplete staged copy. Five independently interrupted archives became persistently unrecoverable despite every installed artifact matching its committed SHA-256.
2. **AUD10-M1F-P1-01 is newly OPEN.** A recoverable installation exception enters the worker's general error handler, which writes an incompatible error record into the live job location. All six tested ordinary and prefix constructions subsequently failed recovery.

Both defects occur after the publication commitment has been established. Neither requires an estimator fit, fabricated prediction, altered production authorization or unauthorized sealed execution.

### Consolidated severity

| Scope | P0 | P1 | P2 |
|---|---:|---:|---:|
| M1 development-unlock blockers | **0** | **2** | 0 |
| Secondary pre-M3 hardening | 0 | 0 | **2** |
| **Total distinct open findings** | **0** | **2** | **2** |

The two new P2 observations concern explicit unavailable-EIF field presence and complete finite-draw regression-test registration. Neither invalidates the demonstrated scientific or production scoring corrections.

---

## 1. Execution integrity

| Check | Independently observed result |
|---|---|
| Audited repository | `/data1/ken/pcori_dev/r10-freeze` |
| Exact HEAD before and after | `bc77a5a981535d0556af2f59b59a909ffb65bec1` |
| Audit #1e ancestor | `c144396069f35340ef7883e7d93d0a506a6115e0` confirmed |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` confirmed |
| Archival-to-M1f `git diff … -- oci` | **0 bytes** |
| `HEAD:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `5a8fd576:oci` | `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| `git status --porcelain --ignored` pre / post | **0 / 0 bytes** |
| Repository files created / modified / deleted | **0 / 0 / 0** |
| Other files created, modified or deleted under `/data1/ken/pcori_dev/` | **0** |
| Interpreter | `~/thisenv/bin/python3.13`, Python 3.13.7 |
| Environment | `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| Estimator fits | **0** |
| Production sealed executions / claims | **0 / 0** |
| Production sealed claim | Absent at inspection |
| Prohibited prose-suite access | **0** |
| Protected sealed disclosures in this report | **0** |
| Pytest cache | `/tmp/pytest_astra_r10_m1f` removed, absence verified |
| Independent temporary archives | Disposable `/tmp` directories, removed after testing |

The Audit #1e report independently reproduced SHA-256 `6b159274a16f07fb9c25eebdaa125c15a5098d82c3012a0da8d98e42353feb4e`.

I reviewed the previous report, the mathematical revisions and the production and test changes across the **12-file remediation delta**, comprising 4,231 insertions and 198 deletions.

The execution environment required sandbox escalation for temporary-file operations and offline dependencies. All audit-created fixtures and archives remained outside the protected workspace.

### 1.1 Test execution

| Execution | Result |
|---|---:|
| Combined adjudicator and sealed-runner pytest | **85/85 passed** |
| Isolated adjudicator test-function selections | **38/38 passed** |
| Isolated sealed-runner test-function selections | **23/23 passed** |
| Total isolated `-k` selections | **61/61 passed** |
| Regenerated and validated factual studies | **360/360** |
| Reproducibility and query-prefix checks | **60/60** |
| Capture-shift full/prefix distinctions | **12/12** |
| Numeric control transformations | **72/72** |
| Production numeric-parser spans | **290,880/290,880** |
| Genuine structural-wall draws | **24/24** |
| Real development factual studies | **120/120** |
| Additional development numeric controls | **24/24** |
| Existing progress/turnover recovery matrix | **52/52** |
| Negative progress and custody checks | **18/18 rejected** |
| Sealed dry-run plan | Successful, 768 planned jobs |

The combined pytest invocation completed in **281.08 seconds**. Every pytest invocation used the prescribed cache directory.

I separately executed the non-fitting numerical, parser, reference, reproducibility, symmetry, treatment-reversal and firewall checks. The fitted portions of the scientific-performance tests were excluded.

---

## 2. Artifact and manifest commitments

### 2.1 File commitments and citation key

I computed SHA-256 directly over the working-tree files and verified byte equality with the corresponding pinned Git objects.

The following abbreviations identify repository-relative files throughout this report.

| Ref | Artifact | Recomputed SHA-256 | Result |
|---|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | MATCH |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | MATCH |
| P | `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | MATCH |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | MATCH |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `8c06f814eecde6b5b109f98e018eb592b54c1aae01134148d6a024bced6fed47` | MATCH |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `18dfb2c7fb0b603fc6e73addbf5d7543f43f619c59547ddcae81afc69359f3de` | MATCH |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `d5020a7247a1c86e110b574ae7f07884619a0cbff7b1c0d6584f22144fdb02c5` | MATCH |
| J | `tests/test_r10_adjudicator.py` | `7b0b22caedbc4b143f485b6f1716a750372baa557f059310629234d70d73f8da` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `3728aac37a9d3f25aa2b6ab1538754efed1f3ebf5014d1a38dab5eeb46c94f3f` | MATCH |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | MATCH |

### 2.2 Live manifests

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | MATCH |
| Sealed evaluation | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | MATCH |

Independent canonical JSON serialization reproduced both returned digests. Both vocabulary commitments matched the documentation.

Historical manifest tables at M1c, M1d and M1e contain these same two scientific commitments.

D:4237–4316. M:21–30. S:90–105.

### 2.3 Executable generator immutability

The M1e-to-M1f generator delta consists of 16 inserted and 19 removed lines inside the `_eval_numeric_law` documentation string.

I parsed both Git blobs independently, removed only that function's documentation-string node and compared the complete resulting AST dumps.

| Check | Result |
|---|---|
| Documentation strings differ | Confirmed |
| Normalized executable AST equality | **Exact** |
| Shared normalized AST SHA-256 | `eaf72280cc7f26c1c51b11dae74987a1fadbcf65288959062dc9fce355fd9fa8` |
| Executable generator changes | **0** |
| Scientific manifest changes | **0** |

**Artifact and manifest commitment verdict — 12/12 PASS.**

---

## 3. Complete seven-item Audit #1e remediation disposition matrix

| ID | Severity | Disposition | Independent evidence |
|---|---|---|---|
| **P0-01** | P0 | **CLOSED** | Five distinct simultaneous involutions, strict observable-subfield inclusions, all three witnesses and the conditional neutral event verified. 262,144-state finite witness construction, 378/378 population and 4,536/4,536 finite-draw pairwise comparisons passed. Executable AST and both manifests preserved. A secondary registration note remains. P:45. M:64. D:2314–2342. T:1271–1397,1398–1477,1671–1701. |
| **P0-03 / shared P1-03** | P0/P1 | **CLOSED** | All 24 genuine wall draws pass canonical authority and cross-role checks. All 120 development studies and 24 controls pass the integrated scoring fixture. Both scoring paths return `11111` and promotion eligibility. All requested invalid denominator, calibration, copied-baseline and provenance cases fail closed. R:1928–1959,2566–2600,2855–2890,4046–4068,4365–4499,4866–4881. S:2251–2263,5400–5413. J:3790–4027. |
| **AUD10-M1E-P1-01** | P1 | **PARTIAL** | All 22 adjacent publication-boundary scenarios, 48 durable-write interruptions and both direct job-without-commitment recoveries pass. However, five of nine interruptions during recursive staging cleanup produce persistent recovery refusal with every live file intact. S:1164–1206,1384–1394,1506–1517,1570–1576,3150–3175. K:3010–3541. |
| **AUD10-M1E-P2-01** | P2 | **CLOSED** | Exact adjacent float64 S2 ATE discrepancies rejected for both strict variants and both profiles. Independent bidirectional extension passed 8/8 cases. R:2935–2944,3267–3273. J:4040–4071. `oci/swarm_pipeline/schema.py:1627–1640`. |
| **AUD10-M1E-P2-02** | P2 | **CLOSED** | Correct prefix NPZ with stale checkpoint commitment independently rejected by structural-only verification and full rescore. Positive prefix archives pass. S:5128–5173. R:2340–2358. |
| **AUD10-M1E-P2-03** | P2 | **CLOSED** | Mutated job, rebuilt jobs manifest and removed `run_meta.json` rejected in all three real development role directories and on both synthetic profiles. R:2374–2387,2441–2449,6708–6727. J:4105–4133. |
| **AUD10-M1E-P2-04** | P2 | **CLOSED — M1 scope** | Coordinated conflicting manifest expectations rejected on both profiles. Both explicit and implicit genuine development law authorities reject inconsistent expectations. Missing Gate 6 candidate configuration or tree evidence rejects promotion. R:3889–3928,6440–6458,7528–7556. J:4072–4104. Future M3 baseline implementation equivalence remains pending. |

**Disposition summary — six CLOSED, one PARTIAL, zero unchanged OPEN among the seven submitted items.**

Additional findings from this audit appear in §§7 and 9.

---

## 4. P0-01 — Exact invariant-information contract

**Disposition — CLOSED**

### 4.1 All five required mathematical corrections

| Audit #1e requirement | M1f independent result |
|---|---|
| Separate complete invariant fields from smaller observable fields | **PASS** |
| Define both single-visit subfields and their null-proving transformations | **PASS** |
| Treat the matching-unit event as a restricted neutrality theorem | **PASS** |
| Add all three explicit finite-state strict-inclusion witnesses | **PASS** |
| Preserve executable mathematics and the scientific commitments | **PASS** |

P:45. M:64. D:2314–2342. T:1398–1477.

### 4.2 Five simultaneous involutions

The corrected definition is

\[
\mathcal I(\tau)
=
\{E\in\mathcal B(\Omega):\tau^{-1}(E)=E\}.
\]

The protocol now distinguishes five transformations acting simultaneously across the three measurement roles.

| Transformation | Observable subfield established as null |
|---|---|
| \(\tau_{\mathrm{dec},r}\) | \(\mathcal G_1,\mathcal G_5^{(e)}\) |
| \(\tau_{\mathrm{dec},e}\) | \(\mathcal G_1,\mathcal G_5^{(r)}\) |
| \(\tau_{\mathrm{unit}}\) | \(\mathcal G_2\) |
| \(\tau_{\mathrm{dig}}\) | \(\mathcal G_3^{\mathrm{punct}},\mathcal G_3\) |
| \(\tilde\tau_{\mathrm{disp}}\) | \(\mathcal G_4^{\mathrm{add}},\mathcal G_4^{\mathrm{sym}}\) |

The shared recent-decimal transformation for classes 1 and 5e is now explicit.

The conditional display exchange preserves the unit assignments and operates only on roles requiring display exchange. The resulting mapping remains measure preserving through exchangeability of the displayed pairs conditional on unit assignment.

For each centered response \(Z=T-\bar T\), the registered transformation satisfies

\[
Z\circ\tau=-Z.
\]

For an invariant event \(E\),

\[
\int_E Z\,dP
=
\int_{\tau^{-1}E} Z\circ\tau\,dP
=
-\int_E Z\,dP.
\]

Consequently,

\[
\mathbb E[Z\mid\mathcal I(\tau)]=0
\quad\text{a.s.}
\]

The tower property establishes the corresponding conditional-mean result for every stated observable subfield.

The mathematical argument establishes conditional-mean neutrality. It does not require full distributional independence of every target from every excluded statistic.

### 4.3 Independent finite-state witnesses

I constructed a closed finite state space using two attainable mantissa values per role and all binary decimal and unit assignments.

The resulting state space contained **262,144 states**.

All five transformations were distinct, bijective and involutive on this state space.

| Witness | Independent result |
|---|---|
| \(W_1=B_{1,e}\) | Invariant under the recent-decimal transformation. Changing the early indicator preserves \(\mathcal G_1\) and changes the witness in 262,144 constructed comparisons. |
| \(W_2=\mathbf1\{U_{1,e}=U_{2,e}\}\) | Invariant under simultaneous unit complementation. Complementing one role preserves the displayed class-2 generator and changes the witness in 262,144 comparisons. |
| \(W_3=\mathbf1\{(M_{1,r}-M_{1,e})(M_{2,r}-M_{2,e})>0\}\) | Simultaneous reversal preserves the witness. Single-role reversal preserves the unordered-pair generator and changes the witness in 65,536 comparisons. |

These constructions establish proper inclusion for the three previously disputed generators.

The remaining displayed strict inclusions also hold.

- The punctuation-only field discards unordered mantissa information.
- The single-visit fields omit invariant information about the other visit.
- The additive and symmetric contrast fields lose information on states where their contrasts vanish, while the complete display-exchange field retains further distinguishing information.

T:1342–1397 confirms the joint feature invariance checks for the registered additive and same-sign families.

### 4.4 Conditional neutral-subspace theorem

The revised matching-unit event is

\[
A_{\mathrm{same}}
=
\{U_{j,e}=U_{j,r}\ \forall j\}.
\]

The independent finite enumeration places **32,768 of 262,144 states** in this event, matching the stated probability \(1/8\) under the registered independent fair unit assignments.

All target responses evaluated on the event were neutral within numerical precision.

The independent population simulation identified **186,486 neutral rows among 1,500,000 generated rows**. Every applicable neutral-row check passed.

For any observable sigma-algebra \(\mathcal H\),

\[
\mathbb E[T-\bar T\mid \mathcal H,A_{\mathrm{same}}]=0.
\]

The protocol correctly presents this as a restricted theorem. The event introduces no additional global fixed-point field.

The permission criterion is now internally consistent. Formal exclusion means measurability with respect to at least one complete invariant field. A statistic supported solely on the neutral event is automatically invariant under the conditional display-exchange transformation, which acts identically there.

### 4.5 Expanded independent registered pairwise battery

The population calculations used independent audit randomness and **250,000 rows per numeric law**. I separately reconstructed the displayed measurements from factual histories across all 36 numeric draws and evaluated the canonical single-visit expressions in both context and query partitions.

| Registered pairwise diagnostic | Population max \(r^2\) | Context max \(r^2\) | Query max \(r^2\) |
|---|---:|---:|---:|
| Class 1 retained-column interaction | 0.00002637 | 0.012134 | 0.043165 |
| Class 2 retained-column interaction | 0.00002606 | 0.009493 | 0.036364 |
| Class 3 punctuation × unit | 0.00004058 | 0.009445 | 0.038839 |
| Class 4 first additive interaction | 0.00002475 | 0.008546 | 0.042250 |
| Class 4 second additive interaction | 0.00002014 | 0.007160 | 0.039586 |
| Class 5 recent-visit canonical interaction | 0.00002466 | 0.006894 | 0.047630 |
| Class 5 early-visit canonical interaction | 0.00003156 | 0.007265 | 0.026150 |

| Screen | Comparisons | Result |
|---|---:|---|
| Population, \(r^2\leq0.001\) | 378 | **378/378 PASS** |
| Context, \(r^2\leq0.05\) | 2,268 | **2,268/2,268 PASS** |
| Query, \(r^2\leq0.085\) | 2,268 | **2,268/2,268 PASS** |

An independent target-reflection experiment across the six numeric laws and five transformations passed **30/30** checks. The maximum absolute discrepancy between reflected-pair response averages and neutral responses was approximately \(5.69\times10^{-12}\).

### 4.6 Permitted diagnostics and runtime controls

| Diagnostic | Factual population maximum \(r^2\) | Randomized population maximum \(r^2\) | Randomized context maximum \(r^2\) | Randomized query maximum \(r^2\) |
|---|---:|---:|---:|---:|
| Cyclic categorical transition | 0.286492 | 0.00003435 | 0.028619 | 0.072924 |
| Three-column mixed interaction | 0.465439 | 0.00005339 | 0.017248 | 0.066346 |
| Two-column \(F_{\rm raw}\) | 0.131432 | 0.00003041 | 0.011400 | 0.043206 |

The two-column proxy remains below its registered population ceiling of 0.20.

Additional results follow.

- **162/162** randomized population comparisons passed.
- **1,944/1,944** randomized finite-draw comparisons passed.
- All three blinded scalar diagnostics collapsed as specified, with raw width variation retained.
- **72/72** runtime transformations preserved study identity, treatment and observed outcomes.
- All inspected replacement locations and within-unit permutation multisets reconciled.
- **290,880/290,880** factual measurement spans passed production recognition and canonical-value reconciliation.
- Both registered rendered four-gram intersection checks passed across all 36 numeric draws.
- The original 58-family three-tier non-fitting checks, smoothness checks, independent reference calculations and treatment reversal passed.

D:2266–2313,2350–2419,3588–3754. T:1088–1477,1478–1780,1933–1943,2036–2086,2283–2356.

### 4.7 Secondary observation — AUD10-M1F-P2-01

**Incomplete identity between the registered population and finite-draw pairwise batteries.**

T:1276–1282 and T:1325–1331 register all seven population expressions.

The finite-draw block at T:1671–1701 adds the punctuation interaction and two single-visit interactions. It does not explicitly repeat all four of the other population pairwise formulas. Its two single-visit expressions also use displayed values, whereas the population expressions use canonical values.

Both versions are measurable within the intended single-visit fields. I evaluated both independently, and all comparisons passed.

This is a regression-test completeness issue. The independent results establish the requested scientific result at this pin.

**Recommended pre-M3 correction:** register the same seven mathematical expressions in the finite-draw loop, retaining the additional displayed-value checks if desired.

**P0-01 CLOSED.**

---

## 5. P0-03 and shared P1-03 — Canonical structural-wall EIF availability

**Disposition — CLOSED**

### 5.1 Production representation

The revised producer computes explicit canonical availability before constructing the successful record.

| Independently authenticated law state | Canonical `eif_se_n` | `eif_se_available` |
|---|---|---|
| Structurally identified with valid reference denominator | Positive finite number | `True` |
| Genuine structural non-identification with legitimate unavailable variance | `None` / JSON `null` | `False` |

The production law reference preserves the legitimate mathematical infinite-variance convention. The record layer converts that state into consistent transport evidence.

D:2744–2760,4218. R:1928–1931,1951–1959,2566–2600.

The scorer independently reconstructs structural status and denominator availability from the law authority. Submitted structural flags alone cannot establish eligibility for the unavailable representation.

R:4001–4068,4365–4404,4436–4457.

### 5.2 All genuine structural-wall draws

I regenerated the actual applicable studies, produced independently evaluated prediction records and exercised both serialization conventions. I separately regenerated each study for the fresh calculation.

The sealed producer's record-evaluation and fresh-evaluation portions were exercised in memory with supplied prediction objects. No worker estimator call or production sealed publication occurred.

| Check | Result |
|---|---:|
| Genuine unavailable-variance reference | **24/24** |
| Independent repeat study digest equality | **24/24** |
| Canonical development and sealed producer representation | **24/24** |
| Development JSON `null` round-trip | **24/24** |
| Sealed JSON `null` round-trip | **24/24** |
| Independently recovered canonical authority | **24/24** |
| Historical V35 released-metric and coherence validation | **24/24** |
| Individual three-role canonical comparisons | **72/72** |
| Pairwise cross-role oracle comparisons | **72/72** |
| Three-role fresh evaluator comparisons | **72/72** |

The original M1e failure was deterministic across all 24 draws. That failure no longer reproduces.

R:2855–2890,4046–4068,4365–4499,4501–4515,4668–4704. S:2251–2263,2463–2499,5342–5365,5400–5413,5521–5538.

### 5.3 Complete development producer/consumer integration

I performed two complementary experiments.

The first used manually constructed, constant-query legacy predictions across all real development studies. The second constructed schema-valid synthetic predictions over the genuine development laws for the candidate and both baseline roles.

| Development check | Result |
|---|---:|
| Factual studies | **120/120** |
| Structurally identified factual studies | **112/112** |
| Genuine structural-wall studies | **8/8** |
| Legacy positive-alpha collapsed-query routing | **120/120** |
| Legacy released-metric acceptance | **120/120** |
| Legacy hard-coherence acceptance | **120/120** |
| Paired numeric ablation records | **24/24** |
| Candidate records | **144/144** |
| Historical V35 records | **120/120** |
| Historical R9 records | **120/120** |
| Complete production-shaped record set | **384/384** |

The scorecard results were independently reproduced.

| Scoring path | Gates 1–5 | Promotion eligible |
|---|---|---|
| `score_records()` with genuine development authority | **`11111`** | **True** |
| JSON disk `compute_dev_scorecard()` | **`11111`** | **True** |
| Restored disk evidence after negative checks | **`11111`** | **True** |
| Passing synthetic `dev` profile | **`11111`** | **True** |
| Passing synthetic `d8_strict` profile | **`11111`** | **True** |

J:3163–3788,3790–4027. R:3859–3891,4501–4515,4791–4832,6440–6458,6708–6745.

The integration used synthetic prediction and Gate 6 evidence. These results establish that the adjudicator can accept genuine oracle conventions. They provide no evidence of fitted candidate performance.

### 5.4 EIF availability negative checks

I exercised each of the three role maps independently under both threshold profiles.

| Invalid condition | Independent result |
|---|---:|
| Unavailable structural status supplied for F4 | **6/6 rejected** |
| Unavailable structural status supplied for another identified law | **6/6 rejected** |
| Raw positive infinity supplied on a wall | **6/6 rejected** |
| String infinity supplied on a wall | **6/6 rejected** |
| Zero denominator supplied on a wall | **6/6 rejected** |
| Fabricated positive finite denominator supplied on a wall | **6/6 rejected** |
| Raw positive infinity supplied on F4 | **6/6 rejected** |
| String infinity supplied on F4 | **6/6 rejected** |
| Zero denominator supplied on F4 | **6/6 rejected** |
| Fabricated positive finite denominator supplied on F4 | **6/6 rejected** |
| **Total** | **60/60 rejected** |

Every construction returned **`00000` with promotion ineligible**.

An additional ten candidate-side checks against genuine development law authority also returned `00000`.

The distinction between mathematical infinity at truth generation and explicit canonical unavailability in submitted records is enforced in the tested scoring paths.

### 5.5 Prior F4, calibration and dispersion mutations

| Mutation | Dev | Strict |
|---|---|---|
| F4 positive infinity | `00000` | `00000` |
| F4 string infinity | `00000` | `00000` |
| F4 zero denominator | `00000` | `00000` |
| F4 fabricated finite denominator | `00000` | `00000` |
| Remove applicable `binary_slope0` | `00000` | `00000` |
| Remove applicable `binary_slope1` | `00000` | `00000` |
| Remove applicable `binary_citl0` | `00000` | `00000` |
| Remove applicable `binary_citl1` | `00000` | `00000` |
| False zero `q_ptp` | `00000` | `00000` |
| False zero `q_mu0_ptp` | `00000` | `00000` |
| False zero `q_mu1_ptp` | `00000` | `00000` |

**22/22 mandatory prior mutation checks passed.**

These overlap the expanded denominator matrix above.

R:2650–2890,4866–4881. J:2884–2915.

### 5.6 Copied-baseline and provenance regression checks

I independently reconstructed the copied maps, reconciled the applicable derived metrics and rebuilt checkpoint commitments.

| Construction | Dev | Strict |
|---|---|---|
| Genuine passing fixture | `11111` | `11111` |
| Exact copied baseline | `00000` | `00000` |
| Equivalent JSON endpoint `14.0 → 14` | `00000` | `00000` |
| Equivalent endpoint through disk scoring | `00000` | `00000` |
| Empty released reason | `00000` | `00000` |
| Arbitrary released reason | `00000` | `00000` |
| Single SE perturbation \(10^{-10}\) | `00000` | `00000` |
| Single CI perturbation \(10^{-10}\) | `00000` | `00000` |
| Reconciled ATE perturbation \(10^{-12}\) | `00000` | `00000` |
| Single arm-entry perturbation \(10^{-14}\) | `00000` | `00000` |
| Git root tree supplied as execution commit | `00000` | `00000` |
| Substituted baseline oracle with reconciled errors and coverage | `00000` | `00000` |

**22/22 negative profile-specific constructions rejected.**

The numerical distinctness predicate remains effective. It compares actual point predictions using outcome-scale normalization and requires material divergence on the applicable common released draws.

R:312–355,406–471,4712–4767. J:2787–2883.

### 5.7 Secondary observation — AUD10-M1F-P2-02

**Score-only adjudication accepts an absent unavailable-EIF field.**

The canonical producer emits an explicit `eif_se_n: null`.

The released-metric and canonical comparison predicates retrieve this value through `.get("eif_se_n")`. Consequently, an absent field and an explicit null are indistinguishable in the unavailable branch.

R:2855–2888,4387–4404,4445–4457.

I removed only this field from an otherwise valid wall record, preserving the independently authenticated structural status and availability flag.

| Construction | Result |
|---|---|
| Synthetic candidate, dev | `11111`, eligible |
| Synthetic candidate, strict | `11111`, eligible |
| Genuine development candidate map, memory / disk | `11111` / `11111`, eligible |
| Genuine development V35 map, memory / disk | `11111` / `11111`, eligible |
| Genuine development R9 map, memory / disk | `11111` / `11111`, eligible |
| Fresh recursive oracle comparison | Rejected because key sets differ |

All six real-development role/path combinations retained promotion eligibility. The disk experiment used internally reconciled test-directory commitments to isolate record-schema behavior.

The omitted field carries no numerical denominator on these genuinely unavailable draws. No false structural classification or invalid F4 scaling was established. Full fresh comparison already detects the omission through exact mapping-key equality at S:2490–2499.

**Recommended pre-M3 correction:** require explicit presence of the canonical EIF field on successful records whenever independent authority specifies it, including unavailable records.

**P0-03 and the shared P1-03 production blocker are CLOSED.**

---

## 6. AUD10-M1E-P1-01 — Two-phase worker publication

**Disposition — PARTIAL, M1 BLOCKER**

### 6.1 Implemented improvements

The revised publisher stages the following artifacts before exposing completed output.

1. Full prediction NPZ.
2. Applicable prefix NPZ.
3. Job JSON.
4. Individual emission commitment.
5. Durable publication-bundle marker.

The second phase installs the committed artifacts into their live locations and then removes staging.

S:1164–1394.

The publisher refuses a fresh publication over previously installed artifacts. The installer validates staged digests, permits an identical existing destination and refuses conflicting bytes.

S:330–382,956–968,1263–1293.

The parent-side recovery helper now considers previously installed prediction artifacts before scheduling fresh execution.

S:3088–3175,3236–3269,6070–6092.

These changes repair the two specific publication failures demonstrated in Audit #1e §8.1.

### 6.2 Independent fault-injection method

I used genuine child processes and `os._exit(137)` after selected operations performed by the production publication and durability helpers.

Each experiment used an isolated temporary claim registry, a synthetic study and supplied prediction arrays.

For successful recovery cases I independently checked:

- Claim and original nonce continuity.
- Adoption versus fresh retry counts.
- Preservation of already installed prediction contents and file identities.
- Completion of all three synthetic variants.
- Structural-only verification.
- Full verification with synthetic oracle and scorer hooks.
- Archive snapshot equality before and after verification.

No estimator was constructed for these publication experiments.

### 6.3 All adjacent publication boundaries

| Interruption point | Ordinary | Prefix | Recovery behavior |
|---|---|---|---|
| Before staging | PASS | PASS | Clean retry |
| After per-job staging directory creation | PASS | PASS | Clean retry |
| After staged full NPZ | PASS | PASS | Clean retry |
| After staged prefix NPZ | N/A | PASS | Clean retry |
| After staged job JSON | PASS | PASS | Clean retry |
| After staged individual commitment | PASS | PASS | Clean retry |
| After bundle commitment | PASS | PASS | Adopt |
| After live full NPZ installation | PASS | PASS | Adopt |
| After live prefix installation | N/A | PASS | Adopt |
| After live job installation | PASS | PASS | Adopt |
| After live individual commitment | PASS | PASS | Adopt |
| After completed staging cleanup | PASS | PASS | Adopt |
| **Total** | **10/10** | **12/12** | **22/22** |

All 22 archives completed and passed both verification modes.

**44/44 verifier calls passed.**

The distinction between uncommitted staging and committed publication is correctly enforced at these boundaries.

A pre-commit staging interruption can schedule fresh work when no live artifact exists. Once the bundle is committed, the tested normal recovery paths adopt the original emission.

### 6.4 Durable-write interruption expansion

I additionally interrupted each staged and installed file at three separate durability boundaries.

| Boundary | Ordinary | Prefix |
|---|---:|---:|
| After temporary-file synchronization, before replacement | 7/7 | 9/9 |
| After replacement, before directory synchronization | 7/7 | 9/9 |
| After directory synchronization | 7/7 | 9/9 |
| **Total** | **21/21** | **27/27** |

**48/48 additional archives completed, with 96/96 verifier calls passing.**

### 6.5 Direct recovery and refusal cases

| Construction | Ordinary | Prefix |
|---|---|---|
| Live prediction and job, missing individual commitment, no staging | PASS | PASS |
| Live prediction without job or matching bundle | REJECT | REJECT |
| Second recovery attempt against orphan evidence | REJECT | REJECT |
| Completed archive with leftover staging entry, structural verification | REJECT | REJECT |
| Completed archive with leftover staging entry, full verification | REJECT | REJECT |
| Installed prediction identity preserved during adoption | PASS | PASS |

Both direct job-without-commitment cases completed three-variant archives and passed both verifier modes.

The prior prediction-only silent overwrite defect did not reproduce.

S:1625–1754,3214–3269,4507–4513. K:3543–3627.

### 6.6 Remaining interruption window — Recursive staging cleanup

**Severity — P1, M1 blocker**

The installation sequence finishes all live file installations at S:1176–1199.

It then calls `shutil.rmtree(job_stage_dir)` at S:1201. This is a sequence of individual filesystem deletions.

I interrupted the child immediately after each individual staging-file removal during this operation, including the removals inside prefix-job cleanup.

| Cleanup interruption | Ordinary | Prefix |
|---|---|---|
| After first file removal | **FAIL** | **FAIL** |
| After second file removal | **FAIL** | **FAIL** |
| After third file removal | PASS | **FAIL** |
| After fourth file removal | PASS | PASS |
| After fifth file removal | N/A | PASS |
| **Recovered** | **2/4** | **2/5** |
| **Persistent failures** | **2/4** | **3/5** |

The exact deletion ordering is filesystem dependent. The observed result establishes a reachable interruption state on the audited environment.

I repeated the five failing constructions independently.

| Evidence in failing archives | Result |
|---|---:|
| Publication marker survived | **5/5** |
| Live full prediction SHA-256 matched bundle | **5/5** |
| Live job SHA-256 matched bundle | **5/5** |
| Live commitment SHA-256 matched bundle | **5/5** |
| Applicable live prefix SHA-256 matched bundle | **3/3** |
| Total installed artifact SHA-256 comparisons | **18/18 matched** |
| Completed ledger entries at interruption | **0** |
| First recovery attempt | **5/5 refused** |
| Second recovery attempt | **5/5 refused** |
| Installed artifacts preserved across both refusals | **18/18** |

The recovery failures reported an incomplete staged bundle or missing staged prefix.

### 6.7 Causal mechanism

The recovery path at S:3150–3175 gives a surviving publication marker precedence over the complete-live-checkpoint branch.

The selected helper at S:1506–1517 requires each staged full prediction, job and commitment file to remain present. The prefix branch at S:1570–1576 similarly requires its staged prefix.

A normal interruption during recursive cleanup can therefore produce this state:

- Complete, byte-correct live publication.
- Surviving publication marker.
- Partially deleted staging directory.
- No completed-job ledger entry.

The recovery helper refuses this state before it can adopt the successfully installed publication.

Repeated recovery reproduces the refusal because the underlying artifact state remains unchanged.

The repository test at K:3173–3178 injects its cleanup crash only after the entire recursive deletion has returned. It cannot exercise this intermediate state.

### 6.8 Required remediation

Make the transition from committed staging to completed installation recoverable throughout cleanup.

An acceptable implementation should:

1. Authenticate every installed artifact against the publication commitment before retiring staging evidence.
2. Establish a durable transition to a completed-installation state before recursive deletion begins.
3. Recognize a valid completed installation during interrupted cleanup.
4. Preserve the original claim, nonce, emission identity and installed bytes.
5. Continue refusing incomplete or conflicting evidence.
6. Test interruption after every individual cleanup operation for both ordinary and prefix jobs.
7. Complete and verify each recovered three-variant archive in both modes.

The existing 22 adjacent-boundary and 48 durable-write checks should remain mandatory regressions.

**AUD10-M1E-P1-01 remains PARTIAL.**

---

## 7. New finding — AUD10-M1F-P1-01

### Post-commit installation exceptions can replace successful job evidence with a contradictory error record

**Severity — P1, M1 blocker**

This finding is independent of the abrupt-process-termination defect in §6.

The production worker wraps prediction evaluation and publication in a common exception handler at S:2245–2359.

When publication raises an exception, the handler constructs a structured error record and writes it to the same live job path at S:2429.

That path may already be committed to a different, successful job record.

### 7.1 Independent exception-path verification

I exercised the production publisher and the isolated production exception-handler body using synthetic records, with no estimator invocation.

I introduced a transient installation error at three locations for each job type.

| Transient error location | Ordinary | Prefix |
|---|---|---|
| Before initial live prediction installation | **Recovery refused** | **Recovery refused** |
| During individual commitment installation | **Recovery refused** | **Recovery refused** |
| After final commitment installation, before successful return | **Recovery refused** | **Recovery refused** |

**6/6 constructions produced contradictory job evidence and refused recovery.**

In each case, the committed staged job remained successful while the live job JSON represented an error.

The subsequent adoption helper correctly detected a conflict between the live job and the bundle's committed job digest.

S:1605–1609.

### 7.2 Consequence

The general error handler can invalidate an otherwise recoverable publication. A temporary storage exception after publication commitment becomes a persistent custody failure.

In the later cases, the error handler also replaces an already installed successful job record.

The production parent subsequently refuses successful completion when worker errors exist, as required at S:6213–6217. The recovery protocol must still preserve the committed evidence needed to resume.

### 7.3 Required remediation

Separate pre-publication computation errors from post-commit installation and cleanup errors.

Once the publication commitment exists:

- Preserve the committed job record and installed artifacts.
- Record operational error diagnostics separately from committed evidence.
- Permit subsequent authenticated publication completion or adoption.
- Retain fail-closed treatment of genuinely conflicting artifacts.

Add tests covering the six demonstrated exception conditions through successful recovery and both verification modes.

**AUD10-M1F-P1-01 OPEN.**

---

## 8. M1b-03 — Existing progress and turnover recovery

**Disposition — CLOSED retained**

### 8.1 Independent matrix

I independently repeated the established recovery matrix using child-process termination, actual durable-write helpers and synthetic archives.

| Recovery matrix | Archives completed | Structural verification | Full verification |
|---|---:|---:|---:|
| Single turnover interruptions | 9/9 | 9/9 | 9/9 |
| Ordered turnover interruption pairs | 9/9 | 9/9 | 9/9 |
| Combined progress and turnover interruptions | 16/16 | 16/16 | 16/16 |
| Mid-Phase-1 reconciliation interruptions | 18/18 | 18/18 | 18/18 |
| **Total** | **52/52** | **52/52** | **52/52** |

All **104/104** verifier calls passed.

An additional nine ordered-pair experiments starting with an empty ledger also completed successfully. These distinguished mirror repair from a subsequent turnover mirror write.

### 8.2 Progress and turnover details

The existing compliant sequence remains effective.

- Durable append of the completed-job entry.
- Independent reconciliation of lagging progress anchors.
- Completion of the progress phase before turnover.
- Adoption or creation of the applicable turnover nonce.
- Verification of the persisted claim, ledger head and local mirror.

S:2956–3035,3293–3420,3725–3843.

The consolidated results preserve all previously repaired progress/turnover combinations.

### 8.3 Negative custody checks

| Invalid condition | Resume | Structural | Full |
|---|---|---|---|
| Unrelated nonce | REJECT | REJECT | REJECT |
| Greater-than-one nonce jump | REJECT | REJECT | REJECT |
| Contradictory progress-chain anchor | REJECT | REJECT | REJECT |
| Unknown ledger-head field | REJECT | REJECT | REJECT |
| Timestamp predating the claim | REJECT | REJECT | REJECT |
| Invalid timestamp | REJECT | REJECT | REJECT |

**18/18 negative checks failed closed.**

The registered excess-tail, external-ledger loss, claim identity and timestamp regression tests also passed.

S:2678–2887,3037–3087. K:857–1089,1533–1623,1882–1989,2422–2515,2616–2898.

The original M1b-03 correction operates correctly within its established scope. The outstanding publication findings occur earlier in the lifecycle.

---

## 9. Secondary pre-M3 P2 remediation

### 9.1 AUD10-M1E-P2-01 — Exact strict S2 equality

**CLOSED**

The revised score-only validation applies exact equality between the constant query CATE vector and reported ATE.

R:2935–2944,3267–3273.

This matches `oci/swarm_pipeline/schema.py:1634`.

I shifted the reported ATE to the adjacent representable float64 value in each direction, preserved the constant CATE vector and reconciled derived prediction metrics.

| Variant | Profile | Upward 1 ULP | Downward 1 ULP |
|---|---|---|---|
| `round10_unified` | dev | `00000` | `00000` |
| `round10_unified` | strict | `00000` | `00000` |
| `round9_unified` | dev | `00000` | `00000` |
| `round9_unified` | strict | `00000` | `00000` |

**8/8 rejected.**

The legacy V35 collapsed-query behavior remains valid across the independent 120-study experiment.

### 9.2 AUD10-M1E-P2-02 — Structural prefix checkpoint identity

**CLOSED**

I constructed a complete three-variant synthetic archive containing valid prefix prediction bytes and an independently stale checkpoint digest.

| Construction | Structural verification | Full verification |
|---|---|---|
| Correct prefix and checkpoint | PASS | PASS |
| Valid prefix with stale checkpoint | REJECT | REJECT |

Both rejection messages identified the checkpoint commitment mismatch.

The revised structural loading path reconstructs checkpoint identity using the available prefix digest and provenance.

S:5128–5173. R:2321–2358.

### 9.3 AUD10-M1E-P2-03 — Mandatory completed-directory metadata

**CLOSED**

The revised loader requires completed score-only metadata and its recorded jobs-manifest aggregate.

| Removed metadata after record mutation and manifest rebuild | Result |
|---|---|
| Genuine development candidate directory | REJECT |
| Genuine development historical V35 directory | REJECT |
| Genuine development historical R9 directory | REJECT |
| Synthetic dev candidate directory | REJECT |
| Synthetic strict candidate directory | REJECT |

**5/5 rejected.**

Restoring the original records and aggregate metadata restored the positive scorecards.

R:2362–2387,2441–2449,6708–6727. J:4105–4133.

### 9.4 AUD10-M1E-P2-04 — Independent manifest authority and candidate configuration

**CLOSED for M1**

| Construction | Dev | Strict |
|---|---|---|
| Uniform conflicting manifest across roles with matching caller expectation and independent law authority | `ValueError` | `ValueError` |
| Uniform candidate configuration substitution with missing Gate 6 configuration evidence | `ValueError` | `ValueError` |
| Missing Gate 6 estimator-tree evidence | `ValueError` | `ValueError` |

The implicit and explicitly supplied genuine development law rosters also independently rejected conflicting manifest expectations.

The scorer now reconciles available independent manifest authority before accepting a caller expectation.

R:3889–3928.

Promotion eligibility requires the authenticated Gate 6 report to bind the candidate's configuration and estimator tree.

R:6440–6458,7528–7556.

### 9.5 Future M3 candidate-freeze qualification

The current estimator tree remains byte-identical to the Round 9 archival tree.

The production freeze constant remains `PENDING_M3_FREEZE_COMMIT`.

At M3, after candidate implementation changes, the independent audit must establish that the historical V35 and R9 baseline implementations remain equivalent to their archival implementations when executed from any newly authorized candidate tree.

R:442–463. S:106–113,1972–2006,6228–6248.

This is a prospective freeze requirement. It does not reopen the repaired M1 manifest or configuration finding.

---

## 10. Regression verification of prior closures

### 10.1 Audit #1 closures

| ID | M1f result |
|---|---|
| **P0-02** | **CLOSED retained.** All 72 numeric transformations preserve study identity, treatment, observed outcomes, replacement localization and applicable permutation multisets. D:3588–3754. |
| **P1-01** | **CLOSED retained.** Direct scientific identifier registration covers 117/117 declarations. All 31 production pipeline files pass AST auditing with zero violations. A:183–216,2960–2985. T:2360–2429. |
| **P1-02** | **CLOSED retained.** All 290,880 factual spans passed production parser recognition and canonical-value reconciliation. T:1478–1565. |
| **P1-09** | **CLOSED retained.** No attributable protected disclosure identified in the scoped changed/public scan. Both rendered four-gram checks passed across 36/36 numeric draws. T:624–646. |
| **P1-10** | **CLOSED retained.** Four strict v2 reference payloads reproduce their exact bytes and golden SHA-256 values. `tests/test_r9_track_b_feasibility_bounds_support.py:2682–2688,3174–3182`. |
| **P2-01** | **CLOSED retained.** Canonical timestamp acceptance and rejection cases pass, including independent negative custody checks. S:431–469. K:815–856. |
| **P2-02** | **CLOSED retained.** RMST normalization and zero-range calibration guard regressions pass. R:1158–1205. J:1607–1628. K:1173–1196. |
| **P2-04** | **CLOSED retained.** Both law inventories retain 28 structurally identified and 25 operationally ATE-feasible laws. Matched blinded support holds for all applicable traps. T:399–436. |

### 10.2 Audit #1c closures

| ID | M1f result |
|---|---|
| **M1b-01** | **CLOSED retained.** Registered smoothness, mapped-join, canonicalization and analytic-reference checks pass. D:2350–2375. T:1088–1176. |
| **M1b-02** | **CLOSED retained.** Nine-probe evidence authentication, contradictory-attestation rejection and repeated normalization regressions pass. J:2220–2344. R:7045–7329,7415–7648. |
| **P2 control wording** | **CLOSED retained.** The runtime blinding operation and punctuation-preserving mathematical field remain distinguished. P:45,77. |
| **P2 ledger metadata** | **CLOSED retained.** All 18 independent negative nonce, progress, metadata and timestamp checks fail closed. S:3037–3087. |

### 10.3 Audit #1d closure

| ID | M1f result |
|---|---|
| **P2-03** | **CLOSED retained.** The six-lock generator documentation, registered learnability threshold and whole-visit symmetry descriptions remain synchronized. D:2314–2342,2350–2375. T:10–11. |

**All 13 prior scoped closures are retained.**

### 10.4 Audit #1e closures and former residuals

| ID | M1f result |
|---|---|
| **P1-04** | **CLOSED.** Material strict-state mutations and adjacent-float discrepancies rejected. |
| **P1-05** | **CLOSED retained.** Wall dimensions, masks, Manski evidence and contradictory interval regressions pass. |
| **P1-06** | **CLOSED retained.** Canonical prefix verification retained. Structural-only checkpoint residual repaired. |
| **P1-07** | **CLOSED retained.** Exclusive missing/error accounting and malformed-record regression cases pass. |
| **P1-08** | **CLOSED for M1.** Completed-directory metadata, independent manifest and Gate 6 configuration residuals repaired. |
| **M1b-03** | **CLOSED retained.** All 52 original recovery scenarios and 18 negative checks pass. |
| **AUD10-M1D-P2-01** | **CLOSED retained.** Independent legacy collapsed-query routing passed across 120/120 development studies. |

J:2916–3156,4029–4133. K:1990–2161,2422–3010.

---

## 11. Governance, firewall and immutable defaults

### 11.1 AST firewall, retirement and historical goldens

| Check | Result |
|---|---|
| Direct scientific identifier registration | **117/117** |
| Production pipeline AST scan | **31/31** |
| AST violations | **0** |
| Active/new pipeline modules free of `np.empty(` | **26/26** |
| Retired generator SHA-256 commitments | **10/10 matched** |
| Retired-suite empty-roster execution guards | **10/10 rejected** |
| `ACTIVE_FRESH_SEALED_SUITES` | `frozenset()` |
| `ACTIVE_SUITE_SPECS` | `{}` |
| Frozen v2 golden payloads | **4/4 bit-exact** |
| Estimator-tree delta | **0 bytes** |
| Bare production default | **V35_BASE preserved** |

The permanent retirement guards were exercised with empty law rosters. No retired study execution or estimator fit occurred.

L:61–86,1300–1334. `docs/swarm/round10/honesty_r10.md:114–123`. R:1352–1391.

### 11.2 Configurations, tokenizer custody and Probe-6

| Commitment | Independently recomputed SHA-256 | Result |
|---|---|---|
| Bare V35 default configuration | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` | MATCH |
| Frozen R9 default configuration | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` | MATCH |
| Frozen V35 Probe-6 record | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` | MATCH |
| Raw Probe-6 source | `45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f` | MATCH |
| Raw tokenizer JSON | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` | MATCH |
| Combined tokenizer bundle | `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` | MATCH |
| Encoder weights | `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd` | MATCH |

The bare constructor and sealed-runner V35 factory returned identical algorithmic configuration commitments.

The two R9-02 tokenizer conventions remain distinct and independently authenticated.

A:4210–4235,4328–4358. S:96–115,488–495,586–620. K:727–810.

### 11.3 Public-material secrecy

The public-file review excluded protected generator implementation material from the disclosure inventory and excluded prohibited prose-suite material from inspection.

| Scan | Result |
|---|---:|
| M1e-to-M1f changed public artifacts | 11 |
| Archival-to-M1f changed public artifacts | 18 |
| Wider tracked source/text inventory | 1,069 |
| Attributable protected disclosure in changed public materials | **0** |
| Protected rendered-language four-gram matches in changed public materials | **0** |
| Numeric context/query rendered four-gram intersections | **0 across 36/36 draws** |
| Protected disclosures in this report | **0** |

The broader lexical inventory produced isolated short identifiers and pre-existing terminology coincidences. Contextual review of changed public materials established no attributable protected configuration disclosure.

This is scoped negative evidence. It does not establish exhaustive semantic disjointness across every historical or external artifact.

### 11.4 Dry-run and provenance

`python scripts/swarm/run_r10_sealed_eval.py --dry-run-plan` completed successfully under the specified offline interpreter.

| Check | Result |
|---|---|
| Planned jobs | 768 |
| Exact Git HEAD | MATCH |
| Working tree | Clean |
| Archival estimator-tree identity | MATCH |
| Generator and manifest pins | MATCH |
| Separately recomputed live generator and manifest | MATCH |
| Encoder and tokenizer commitments | MATCH |
| Production frozen-estimator authorization | **False** |
| Reason | `PENDING_M3_FREEZE_COMMIT` |
| Production sealed claim | Absent |
| Production sealed execution | None |

The ordinary dry-run intentionally captures provenance without generating a live manifest. I independently exercised the live provenance capture separately.

The read-only provenance predicate accepted an isolated, explicitly matching current-tree expectation and rejected altered estimator-tree, Git-object and encoder evidence. The default production freeze expectation remained unpinned and refused authorization.

S:497–655,693–900,6372–6404.

**The pre-freeze launch constraint remains effective.**

---

## 12. Consolidated open severity register

### 12.1 M1 development-unlock blockers

#### P0 — None

Both previously outstanding P0 findings are closed at this pin.

The corrected scientific information contract and genuine structural-wall oracle conventions pass the independent acceptance experiments.

#### P1 — Two

| ID | Status | Finding | Required acceptance evidence |
|---|---|---|---|
| **AUD10-M1E-P1-01** | **PARTIAL** | Recursive staging cleanup exposes committed, fully installed jobs to persistent recovery failure. Five independently demonstrated unreachable completions, with all 18 live artifact hashes matching. | Recover interrupted cleanup at every individual removal boundary, preserving claim and emission identity and passing subsequent three-variant completion and both verification modes. |
| **AUD10-M1F-P1-01** | **OPEN** | General worker exception handling writes conflicting job evidence following committed-publication installation errors. Six independently reproduced refusals. | Preserve committed publication evidence across installation exceptions, separate operational diagnostics and demonstrate authenticated recovery without re-fitting. |

The two findings concern different failure mechanisms. Correcting recursive cleanup alone leaves the exception-handling conflict unresolved.

#### P2 — None

No P2 finding independently blocks development unlock.

### 12.2 Secondary pre-M3 hardening

#### P0 — None

#### P1 — None

#### P2 — Two

| ID | Finding | Required correction |
|---|---|---|
| **AUD10-M1F-P2-01** | The finite-draw regression loop does not explicitly reproduce every registered population pairwise expression. Both independently evaluated batteries pass. | Register identical seven-expression coverage in the finite-draw context and query loops. |
| **AUD10-M1F-P2-02** | Score-only validation accepts a missing unavailable-EIF key where the canonical producer emits explicit null. Full fresh mapping comparison rejects its absence. | Require explicit canonical field presence and add matching in-memory, disk and fresh-comparison regressions. |

All four original `AUD10-M1E-P2-01..04` items are closed within their M1 scope.

The separate M3 candidate-freeze implementation-equivalence review remains scheduled.

---

## 13. Required acceptance evidence for the next remediation pin

The outstanding correction can remain narrowly focused on publication recovery and regression-test completeness.

### A. Committed publication cleanup

- Preserve authenticated adoption during every individual recursive cleanup interruption.
- Demonstrate the complete ordinary and prefix cleanup matrices.
- Preserve the original installed artifacts and emission identity.
- Maintain fail-closed refusal of orphaned or contradictory evidence.
- Preserve all previously passing publication-boundary and durable-write cases.

### B. Worker exception handling

- Preserve committed successful job evidence following installation exceptions.
- Keep operational diagnostics separate from committed job artifacts.
- Exercise the demonstrated six exception conditions through authenticated recovery.
- Complete each recovered archive and pass both verification modes.

### C. Secondary consistency

- Register all seven pairwise expressions identically across population and finite-draw tests.
- Require explicit unavailable-EIF field presence in successful records.
- Preserve all genuine structural-wall, positive-finite denominator and copied-baseline regression results.

### D. Immutable scientific and governance commitments

- Preserve the normalized executable generator AST.
- Preserve both live scientific manifest commitments.
- Preserve the archival estimator tree and production default until authorized development.
- Retain the existing 52-case progress/turnover matrix and negative custody checks.
- Maintain zero estimator fits during independent remediation verification.

No generator-law modification is warranted by the present evidence.

---

## 14. Final independent disposition

Milestone 1f closes the substantive mathematical inconsistency and restores production compatibility for legitimate structural non-identification evidence.

The complete development integration experiment now demonstrates that authenticated real-law conventions can satisfy the adjudicator across both scoring paths. The mandatory F4, calibration, strict-state, baseline distinctness and provenance defenses remain effective.

The decisive remaining issue is the one-shot publication lifecycle.

**A successfully committed and completely installed synthetic job can still become persistently unrecoverable during ordinary staging cleanup.** A separate installation-exception path can also replace successful job evidence with an incompatible error record.

These are independently reproduced custody failures. The passing 85-test suite and the preserved ledger recovery matrix do not cover the demonstrated states.

No fitted causal performance, candidate superiority, fitted numeric learnability, historical fitted-regression outcome or production sealed performance is certified by this audit.

# **Final Gate 1f verdict — BLOCK**

| Authorization | Disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[VETO/HOLD: R10_DEV_UNLOCK]` | **ACTIVE** |
| `[VETO/HOLD: R10_SEALED_UNSEAL]` | **STRICTLY ACTIVE through M2 and M3 Pre-Freeze Audit #3** |
| Production sealed execution authorization | **NONE** |

**Outstanding M1 severity — 0 P0, 2 P1, 0 P2.**

**Separate pre-M3 hardening — 0 P0, 0 P1, 2 P2.**

**Final execution integrity — exact pinned HEAD, zero-byte archival estimator-tree diff, zero-byte pre/post repository status, zero repository changes, zero estimator fits, zero production sealed claims, zero protected report disclosures and temporary pytest cache removed.**