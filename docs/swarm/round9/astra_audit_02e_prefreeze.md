# Astra — Round 9 Pre-Freeze Re-Audit #2e

**Milestone 3e · Independent scientific, statistical and verification audit**

| Determination | Verdict |
|---|---|
| **A. Technical, Scientific & Custody Readiness** | **BLOCK** |
| **B. Authorization for one-shot unsealing** | **[HOLD: R9_SEALED_UNSEAL]** |
| Open technical P0 defects | **2** |
| Open technical P1 defects | **5** |
| Open technical P2 defects | **3** |
| Audit #2d findings | 3 CLOSED, 8 PARTIAL, 0 wholly unrepaired |
| Frozen estimator tree | PASS |
| Sweep 9 artifact reconciliation | PASS |
| Development Gate 3 | FAIL — MB and ECE |
| Prospective governance exception | Recognized |
| Recorded R9 sealed executions | 0 |
| Repository cleanliness before and after audit | PASS |

**The internal M3e conclusion that all eleven technical findings are closed is not sustained by independent verification.**

The remediation successfully addresses the original counterexamples in several important areas. However, I reproduced two residual custody blockers, four residual P1 defects, and a new P1 regression involving rejection of mathematically valid identification bounds.

No sealed, retired-suite or prose estimator was fitted or executed during this audit.

---

## 1. Repository identity and frozen custody

### 1.1 Independent verification

| Check | Result |
|---|---|
| Exact requested HEAD | `b6e58b7fe9a4efa8594842eec260fc105ab4e58c` |
| Frozen estimator baseline | `147df08238716801f06d75069a187ffcf817fdd0` |
| Initial `git status --porcelain --ignored` | Empty |
| Final `git status --porcelain --ignored` | Empty |
| Baseline-to-HEAD estimator and benchmark diff | 0 bytes |
| Audit #2d-to-HEAD specified Track A diff | 0 bytes |
| Both frozen Git subtree object identities | MATCH |
| Shared live frozen provenance | `(True, 'ok')` |
| Dedicated live frozen provenance | `(True, 'ok')` |
| Estimator-tree equality | True |
| Direct generator SHA-256 | MATCH |
| Development and sealed manifest commitments | MATCH |
| Retired execution locks | 9/9 rejected |
| Shared ACTIVE registry | Empty |
| External live one-shot claim registry | Absent |
| Recorded R9 sealed executions | 0 |

The independently recomputed worktree commitment at the requested HEAD is

```text
5822285abb2f402569fac3c39990410b0de243cacd8c6ec5b08fe5a297792172
```

The direct generator SHA-256 is

```text
1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783
```

The earlier worktree commitment beginning `4e98a9bb` correctly describes `57976bb8`. HEAD subsequently changed only the three governance documents.

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:94–115,278–417,419–535`, `scripts/swarm/run_sealed_eval.py:61–83,1048–1155,1315–1323`, `docs/swarm/round9/dgp_manifest_r9.md:25–26`.

### 1.2 Protocol immutability and confidentiality

I independently compared the threshold-profile AST against both `2bbeba8a` and `7efe116e`. It is identical. Both dedicated production scoring call sites retain `d8_strict`.

The protocol diff against Audit #2d is empty. Against `c8370880`, the only two changed specification lines remain lines 22 and 184.

The confidentiality scan found zero newly introduced sealed law-ID occurrences across all 22 files changed since Audit #2d. The active estimator source contained zero such occurrences.

I inspected tracked inventories and relevant execution-record directories across all nine registered worktrees. An additional artifact-name scan across the freeze, implementation, swarm and prose worktrees also found zero matching execution artifacts. An optional unrestricted recursive scan of unrelated directories was discontinued after the targeted checks completed.

These findings support **zero recorded executions**. They cannot establish the absence of unrecorded activity elsewhere.

**Evidence:** `docs/swarm/round9/protocol_r9.md:131–176,186`, `scripts/swarm/run_r9_dev_sweep.py:90–210`, `scripts/swarm/run_r9_sealed_eval.py:2677,3151`.

---

## 2. Complete Audit #2d closure matrix

| Finding | Status | Independent assessment |
|---|---|---|
| P0-01D — Authoritative verification | **PARTIAL** | Original attacks rejected. Unanchored receipts, contradictory metadata and jointly modified Gate 6 evidence can still receive authoritative certification. |
| P0-02D — One-shot execution | **PARTIAL** | Original concurrency and directory attacks repaired. Recovery can recreate an empty output directory and re-enter execution after completed work. |
| P1-01D — Structural authentication | **PARTIAL** | All 272 omissions rejected. Additional impossible evidence and unauthenticated arm bounds survive. |
| P1-02D — ESS and leverage | **PARTIAL** | Original numerical attacks repaired. Impossible positive ESS, effective rank and IPW combinations remain admissible. |
| P1-03D — Gate 6 authentication | **PARTIAL** | Original corruptions rejected. Reference manipulation and mixed candidate identity remain possible. |
| P1-04D — Positivity coding invariance | **PARTIAL** | Original complementary copies repaired. New balanced-predictor regression and multilevel recoding failure reproduced. |
| P1-05D — Sweep provenance and CITL | **CLOSED** | All 112 jobs, 64 binary arms and deterministic artifacts reconcile exactly. |
| P2-01D — AST alias analysis | **PARTIAL** | All requested mutations rejected. A generator-returned alias escapes standalone Layer 2. |
| P2-02D — LOO qualification | **PARTIAL** | Global penalty qualification corrected. Fixed-penalty self-dependence remains under leverage clipping. |
| P2-03D — Version declarations | **CLOSED** | All five states and all required negative cases pass. Historical R5 artifacts preserved. |
| P2-04D — Invalid file commitment | **CLOSED** | Original malformed digest corrected. All full-length commitments reconcile at their documented revisions. |

Two additional findings are recorded separately below as P1-01E and P2-01E.

---

## 3. Remaining P0 custody blockers

### P0-01D — Authoritative verification still accepts materially modified evidence

**Severity: P0 blocker**

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:1421–1464,1811–1927,1990–2026,2148–2158,2215–2247,2301–2310,2587–2605,2655–2718,2736–2777`.

#### Original counterexample replay

I executed the synthetic note-bearing fixture and structural tamper tests in isolated temporary directories.

| Modification | Independent result |
|---|---|
| Paired runtime substitution `1.9, 0.1` | REJECT |
| Removed individual and aggregate runtimes | REJECT |
| Removed individual runtimes alone | REJECT |
| Injected Gate 6 error `999` | REJECT |
| Removed claim nonce, PID, hostname or timestamps | REJECT |
| Unrelated text-control entry | REJECT |
| Altered text-control R² to `0.999` | REJECT |
| Removed submitted note indicators and controls | REJECT |
| Falsified note indicators and removed controls | REJECT |
| Altered error count, job count or suite in run metadata | REJECT |
| Caller-supplied abbreviated roster | REJECT |
| Injected verification hooks | Non-authoritative |

These repairs are genuine.

#### New full-roster counterexamples

I constructed a separate 432-job synthetic inventory with genuine serialized prediction objects, synthetic note-bearing studies, independent emission commitments and completed temporary claims.

The study-generation, evaluation and scoring dependencies were replaced in memory with synthetic equivalents. The verifier itself executed its production control flow without caller-supplied verification hooks. This isolates the verifier's acceptance logic without accessing sealed studies.

| Synthetic evidence submitted | Full-argument candidate validations | `authoritative_sealed_verified` |
|---|---:|---:|
| Clean control | 224 | True |
| Contradictory run timing and omitted execution metadata | 224 | **True** |
| False job suite, false study ID, nonempty error and missing prediction artifact | 224 | **True** |
| Changed claim ownership with inaccessible registry | 224 | **True** |
| Jointly altered Gate 6 error and reference | 224 | **True** |

The independently retained emission commitment remained unchanged throughout these modifications.

**The most consequential defect is the unanchored execution receipt.**

At lines 1917–1927, the verifier compares registry documents only when the corresponding files exist. If neither registry path exists, it returns `True` after checking the receipt's internal structure.

I changed the synthetic receipt's nonce, hostname and PID after removing access to its retained registry. Authoritative certification survived. I also independently reproduced acceptance with fabricated claim output and registry locations.

The receipt is therefore capable of authenticating its own creation history in an offline environment.

Additional omissions include:

- Job-level `suite`, `study_id`, `error` and `traceback` are absent from the deterministic comparison roster.
- `prediction_artifact` is checked only when supplied.
- Execution timing is checked for nonnegative duration and ordered timestamps without consistency between the two.
- `workers` and `n_resumed` remain optional.
- Gate 6 is reconstructed from submitted evidence without independent commitment to its reference values.

The timing counterexample reported a one-second timestamp interval and a calendar duration of \(10^{12}\) seconds.

**Required closure:** Require an independently retained completed-claim commitment for authoritative offline verification, bind all consequential execution metadata and Gate 6 evidence to immutable commitments, and enforce complete job records and lifecycle consistency.

---

### P0-02D — Recovery still permits re-execution of previously completed work

**Severity: P0 blocker**

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:113–115,196–232,1225–1270,1532–1568,1644–1750,1759–1809,2946–2953,3095–3174`.

#### Original seven-step experiment

I replayed the exact sequence using real temporary files, OS locks and synthetic provenance.

| Operation | Result |
|---|---|
| Initial acquisition in A | Accepted |
| Ordinary second acquisition in A | Rejected |
| First concurrent resume A | Rejected |
| Second concurrent resume A | Rejected |
| Fresh acquisition in B | Rejected |
| Complete A | Accepted |
| Fresh acquisition in C | Rejected |

A separate child process also failed to acquire the held non-blocking exclusive lock.

Additional successful checks included:

- Atomic `O_CREAT | O_EXCL` creation.
- Real `LOCK_EX | LOCK_NB` enforcement.
- Rejection of live-owner recovery.
- Rejection of mismatched output directory and provenance.
- Successful dead-PID and explicit-interruption recovery.
- Permanent rejection following completed status.
- File and containing-directory synchronization on observed lifecycle transitions.

#### New recovery counterexample

I then tested an interrupted synthetic run containing a scorecard, emission inventory and completed job evidence.

1. Acquire the external claim.
2. Establish the synthetic job checkpoint and scored output.
3. Record an interruption.
4. Preserve the existing output under a different temporary path.
5. Resume using the original, now absent, output path and unchanged provenance.

Recovery succeeded. The recreated output directory contained **one file**, the new claim receipt.

I instrumented the worker with a sentinel that stops before estimator construction. The worker reached that sentinel, establishing that it would have begun computing the previously completed job again.

No estimator was constructed or fitted in this experiment.

Separately, a fresh claim against a prepopulated temporary output directory accepted an existing job whose emission timestamp preceded the claim. The worker reported `resumed=True` despite this being a fresh acquisition.

The underlying issues are:

- Acquisition creates the output directory before recovery validation at line 1560.
- The external claim retains no immutable per-job completion inventory.
- Worker checkpoint reuse is independent of the claim nonce and execution state.
- Missing or inconsistent checkpoints fall through to estimator construction.
- The scorecard is written before the claim is completed. Exceptions in this interval can create resumable status after results exist.

I also obtained recovery with `interrupted_utc="invalid"` because the positive-interruption branch checks only for a nonempty string.

Finally, synchronization of the newly created registry directory's own parent was absent from the observed fsync sequence. File and immediate directory synchronization passed. Physical crash durability was not experimentally established.

**Required closure:** Preserve immutable external progress and completion evidence across interruption, reject missing previously completed checkpoints, prohibit fresh adoption of unrelated existing output, and establish a non-replayable terminal state before releasing scored results.

---

## 4. Remaining P1 scientific and verification defects

### P1-01D — Structural evidence remains incompletely authenticated

**Evidence:** `oci/swarm_pipeline/schema.py:508–537,695–748,984–1000,1366–1405,1771–1777,2068–2109,2140–2142,3094–3187,3379–3437`.

#### Independent omission matrix

I reconstructed the 160-row RMST demotion fixture and independently enumerated the requested combinations.

| Mutation | Full validation rejected | Strict v3 rejected |
|---|---:|---:|
| Single deletion | 16/16 | 16/16 |
| Single null substitution | 16/16 | 16/16 |
| Double deletion | 120/120 | 120/120 |
| Double null substitution | 120/120 | 120/120 |
| **Total** | **272/272** | **272/272** |

Both interfaces rejected the specified narrowed interval, incorrect stratified width and null-regime contradiction.

The legitimate legacy sensitivity-bound fixture remained valid. Its inconsistent counterpart was rejected.

#### Residual contradictions

| Additional synthetic mutation | Full validation | Strict v3 |
|---|---|---|
| Training supported count `999` | ACCEPT | ACCEPT |
| Training overlap diagnostic `999` | ACCEPT | ACCEPT |
| Training extreme fraction `999` | ACCEPT | ACCEPT |
| Unsupported training count `999` | ACCEPT | ACCEPT |
| Inconsistent fold demotion flags | REJECT | ACCEPT |
| Negative targeting weights | REJECT | ACCEPT |
| Inconsistent horizon classes | REJECT | ACCEPT |
| Non-nesting identified-set CI | REJECT | ACCEPT |
| Entire identification-bounds section removed with narrowed top-level interval | ACCEPT | REJECT |

The strongest additional counterexample concerns the four reported RMST arm-bound fields.

I independently substituted `[0.0, 0.01]` into each arm-bound field while retaining the original score evidence. All four modifications passed both interfaces, and **all four produced exactly the original strict v3 digest**.

The original synthetic arm interval was approximately `[0.18, 0.685]`.

These fields are produced at `oci/swarm_pipeline/stratified_bounds.py:2090–2094`, checked for basic ordering at `schema.py:994–996`, and omitted from the authenticated digest payload.

The dedicated runner's separate extra-payload hash provides additional protection against post-emission modification. The schema and digest contract itself remains incomplete.

---

### P1-02D — Impossible numerical feasibility evidence survives

**Evidence:** `oci/swarm_pipeline/feasibility.py:60–86,493–521,775–805,967–984`; `oci/swarm_pipeline/schema.py:2790–2828,2889–3024,3039–3055`.

The repaired upper bound is mathematically correct:

\[
ESS_{\max}=
\frac{1}{m^2+(1-m)^2/(n-1)}.
\]

For \(n=80\) and \(m=0.10\), this gives exactly \(49.375\).

| Synthetic check | Both interfaces |
|---|---|
| ESS `80`, maximum share `0.10` | REJECT |
| ESS `49.375`, maximum share `0.10` | ACCEPT |
| ESS `49.4`, maximum share `0.10` | REJECT |
| ESS `3.4`, maximum share `0.30` | REJECT |
| ESS `3.5714285714`, maximum share `0.30` | ACCEPT |
| Positive leave-one-out ESS `0.5` | REJECT |
| Orphan ESS ratio | REJECT |
| Inconsistent effective-rank ratio | REJECT |

All **four frozen v2 golden SHA-256 vectors remain byte-exact**.

The original internally adjusted 15/145 fabrication is rejected when the original arm-specific Riesz ESS remains present. After consistently adjusting the remaining Riesz diagnostics, strict v3 accepts it while factual validation correctly rejects it. A standalone digest lacks independent treatment observations, which limits count authentication.

Additional defects remain.

| Numerical mutation | Full validation | Strict v3 |
|---|---|---|
| Positive leave-one-out ESS `1e-10` with matching ratio | ACCEPT | ACCEPT |
| Positive effective rank `0.5` with matching ratio | ACCEPT | ACCEPT |
| IPW ESS `0`, positive arm population | ACCEPT | ACCEPT |
| IPW ESS `1`, maximum share `1`, arm population `80` | ACCEPT | ACCEPT |

The effective-rank implementation computes

\[
r_{\mathrm{eff}}=\frac{(\sum_j\lambda_j)^2}{\sum_j\lambda_j^2}.
\]

For a nonzero positive-semidefinite spectrum, this is at least one.

The IPW counterexamples also contradict the actual producer, which clips propensities and constructs strictly positive bounded arm weights. Eighty such observations cannot have zero ESS or a normalized maximum share of exactly one.

The validator currently distinguishes positive ESS from numerical zero using a `1e-9` threshold. This contradicts the unrestricted positive-ESS claim in the theory notes.

---

### P1-03D — Gate 6 evidence and candidate identity remain insufficiently bound

**Evidence:** `scripts/swarm/run_r9_dev_sweep.py:2919–2941,3344–3357,3406–3418,3420–3476,3761–3828,4106–4149`; `benchmarks/swarm_bench_v1/anti_cheating.py:3553–3597,3601–3625,3941–3955,4430`.

The raw M3e input is correctly stamped and has SHA-256

```text
946830ebb157a959e79b4a996eb5a9e9232f6a164f7900a7239c0a19b0c7ed37
```

Both `_normalize_gate6_report` and `_load_gate6_json` rejected every requested original variation.

| Mutation | Both interfaces |
|---|---|
| Error `999` with unchanged passing verdict | REJECT |
| Probe 6 baseline `999` | REJECT |
| Five null Probe 6 rows | REJECT |
| False aggregate accuracy condition | REJECT |
| Missing candidate commit | REJECT |
| Missing variant | REJECT |
| Mismatched candidate identity | REJECT |

The normalized committed artifact reconciles exactly with the raw report. The recorded nine-probe evidence supports PASS.

#### New numerical counterexamples

For the public small-sample binary probe, independent reconstruction gives

\[
SE_{\mathrm{EIF}}=0.0720208870352128,\qquad
4.5SE_{\mathrm{EIF}}=0.3240939916584576.
\]

I changed both `ate_err` and `eif_se_n` to `999.0`, retaining the passing verdict and updating the duplicate summary consistently.

**Both ingestion interfaces returned `evidence_verified=True`.**

The normalizer derives the allowable error from the submitted reference. It does not independently authenticate that reference against the public probe design.

I additionally obtained acceptance for:

- A nonzero query-batch component of `5e-13` accompanying a reported maximum of zero, despite the frozen exact-zero criterion.
- A treatment-swap component exceeding its threshold by `5e-10`, accompanied by a reported maximum exactly at the threshold.
- Fractional probe counts `9.9` and `9.8`, accepted through integer conversion.

The committed report itself has correct independently regenerated reference values.

#### Candidate identity mismatch

Using temporary copies of the 112 development records, I introduced two distinct synthetic candidate commit identities while retaining the real M3e run metadata and Gate 6 report.

The actual `--score-only` path completed successfully.

| Resulting field | Value |
|---|---|
| Distinct candidate job identities | 2 |
| Scorecard candidate prefix | `aaaaaaaa` |
| Jobs-manifest candidate prefix | `aaaaaaaa` |
| Gate 6 candidate prefix | `009d0959` |
| Gate 6 PASS | True |
| Gate 6 evidence verified | True |

The scorecard takes the first candidate record's identity. Gate 6 expectations are independently derived from CLI arguments or run metadata.

This is a reproducible authentication gap. The actual committed Sweep 9 inventory is uniform.

---

### P1-04D — New balanced-predictor positivity regression

**Evidence:** `oci/swarm_pipeline/joint_support.py:936–966,976–1006,1027–1085`; `docs/swarm/round9/theory_notes_r9.md:233`.

#### Original XOR and complementary-copy fixtures

All four requested XOR copy counts reproduced the expected unsupported counts, with exact reversal and treatment-swap agreement.

| Copies | Arm-0 unsupported validation counts |
|---:|---|
| 1 | `[60,60,60,60,60]` |
| 28 | `[60,60,60,60,60]` |
| 33 | `[60,60,60,60,60]` |
| 50 | `[60,60,60,60,60]` |

The independent 600-row, 70-noisy-predictor fixture also passed every original representation.

| Representation | Arm-0 unsupported counts |
|---|---|
| Original | `[42,43,46,48,43]` |
| Column reversal | `[42,43,46,48,43]` |
| Identical duplicates | `[42,43,46,48,43]` |
| Added complementary copies | `[42,43,46,48,43]` |
| Half complemented | `[42,43,46,48,43]` |

All corresponding treatment swaps and validation masks agreed exactly. Two additional ordinary multilevel and mixed-binary fixtures also passed.

#### New regression against Audit #2d HEAD

I constructed a balanced version of the noisy-predictor fixture.

The reproducible synthetic construction uses 600 rows, five modulo-index folds, the same repeated 180/120 split and XOR treatment as Audit #2d. For each of 70 predictor columns, `default_rng(0)` selects six of the 36 zero-valued rows within each fold of the first half without replacement, flips them to one, and repeats the resulting half.

Every noisy predictor is therefore exactly balanced within each training fold. There are 71 distinct columns including the original half indicator.

I loaded the `2bbeba8a` implementation directly from Git into memory and compared both versions.

| Implementation | Arm 0 | Arm 1 |
|---|---|---|
| Audit #2d HEAD | `[60,60,60,60,60]` | `[60,60,60,60,60]` |
| M3e HEAD | **`[0,0,0,0,0]`** | **`[0,0,0,0,0]`** |

**Six hundred validation-mask entries changed.**

The new implementation assigns exactly `0.5` to both levels of every balanced binary predictor. Consequently, the tied-class summary becomes constant and the entire over-budget predictor class disappears from interaction screening.

Changing just one selected value per predictor per fold restored the original unsupported counts.

This is a genuine regression introduced by the M3e representation fix.

#### Additional coding sensitivity

A separate three-level synthetic XOR fixture produced:

| Equivalent level coding | Unsupported counts per arm |
|---|---|
| `[0,1,2]` | `[60,60,60,60,60]` |
| `[0,1,10000000]` | `[20,20,20,20,20]` |
| `[0,10000000,1]` | `[60,60,60,60,60]` |

The implementation rounds normalized values to six decimal places before constructing canonical partitions. Distinct categories can therefore merge under an injective recoding.

The universal relabeling-invariance claim is unsupported.

---

### P1-01E — New strict-schema regression rejects valid producer-generated bounds

**Severity: P1 major, newly introduced**

**Evidence:** `oci/swarm_pipeline/schema.py:1551–1558,2140–2142,3355–3367,3393–3424`; `oci/swarm_pipeline/stratified_bounds.py:1321–1349,1906–1925`.

This defect affects legitimate predictions independently of tamper detection.

#### Binary boundary counterexample

I generated a synthetic 160-row binary study with alternating treatment, deterministic two-fold stratification, and eight standard-normal predictors from `default_rng(0)`.

The first predictor was capped at zero in the treated arm, yielding 36 genuinely unsupported treated-arm observations. Control outcomes were one, and treated outcomes followed the sign of the second predictor.

I used the production stratified-bound constructor with explicit fold-local partitions.

| Quantity | Result |
|---|---:|
| Mean arm-0 score | 1.0000083646499172 |
| Maximum arm-0 score | 1.0006405473662359 |
| Correctly clipped arm-0 bound | `[1.0,1.0]` |
| Audit #2d full validation | PASS |
| Audit #2d strict v3 | PASS |
| M3e full validation | **REJECT** |
| M3e strict v3 | **REJECT** |

The new validator uses the maximum individual augmented score as a lower bound on the physical outcome horizon.

Individual augmented inverse-probability scores can exceed the physical outcome range. The producer correctly clips their mean. The new validator incorrectly rejects that clipping.

#### RMST scale counterexample

I also rescaled the original RMST demotion fixture while recomputing the bounds using the production constructor.

| Horizon | Full validation | Strict v3 |
|---:|---|---|
| 1 | PASS | PASS |
| `1e-10` | PASS | PASS |
| `1e-14` | **REJECT** | **REJECT** |
| `1e-30` | **REJECT** | **REJECT** |
| 1000 | PASS | PASS |

At `1e-14`, the producer emitted a valid interval approximately `[-5.05e-15,5.05e-15]` with no crossover fallback.

Both previous interfaces accepted it.

The new fallback reconstruction uses a scale estimate bounded below by one, whereas the producer uses the actual horizon.

**Scientific impact:** The new validation logic can invalidate otherwise legitimate estimator outputs. This requires correction before the one-shot evaluation.

---

## 5. P1-05D — Sweep 9 and calibration provenance

**Status: CLOSED**

**Evidence:** `scripts/swarm/run_r9_dev_sweep.py:494–678,1190–1205,3620–3675`; `docs/swarm/round9/dev_sweeps/round9_unified_m3e/jobs_sha256_manifest.json:2–120`, `run_meta.json:2–10`, `scorecard.json:153–214`.

I independently read and hashed all 112 job files in the sibling inventory.

| Verification | Result |
|---|---|
| Job JSON files | 112/112 MATCH |
| Successful jobs | 112/112 |
| Full-argument validation recorded | 112/112 |
| Strict digest success recorded | 112/112 |
| Recorded state issues | 0 |
| Distinct candidate commits | 1 |
| Released binary arms replayed | 64/64 |
| Null slopes | 0 |
| Null CITLs | 0 |
| Degenerate arms | 0 |
| Slope discrepancies | 0 |
| CITL discrepancies | 0 |
| Maximum absolute calibration discrepancy | 0.0 |
| Maximum independently reconstructed KKT residual | `2.5673411746e-9` |
| Forced CITL KKT failure | `degenerate=True` |

The exact single candidate commit is

```text
009d095974026cdd03cc03a9cb5783c8fea48b98
```

The independently reconstructed aggregate commitment is

```text
e20c399deea990a3dc211c5e579146978042786bf6952323d7438f37cf5e6492
```

All six committed companion files matched their sibling copies byte-for-byte.

The regenerated scorecard JSON agreed exactly after restoring its original generation timestamp and manifest fields. Markdown and per-law CSV regeneration agreed byte-for-byte. The normalized Gate 6 artifact agreed exactly. The run metadata reconciled with the recorded inventory, candidate identity, counts and timing fields.

The original P1-05D provenance and calibration defect is resolved.

### Development results

| Gate | Independent result |
|---|---|
| 1 — ATE | PASS |
| 2 — CATE | PASS |
| 3 — Arm calibration | **FAIL** |
| 4 — Feasibility and bounds | PASS |
| 5 — Multimodal robustness | PASS |
| 6 — Recorded public probes | PASS |

Gate 3 passes 16 of 18 subchecks.

| Binary metric | Independent reconstruction | Dev criterion | Verdict |
|---|---:|---:|---|
| Marginal bias | 0.026699703830 | ≤0.025 | FAIL |
| Fractional-decile ECE | 0.044213592168 | ≤0.040 | FAIL |
| Mean calibration slope | 1.092126139451 | 0.75–1.30 | PASS |

I reconstructed ECE independently using interpolation of cumulative residual mass across equal-mass bin boundaries.

The recorded Probe 6 noisy mean PEHE is `0.332668082702`, below its independently authenticated paired ceiling of `0.387037030298`.

---

## 6. Remaining P2 findings

### P2-01D — Standalone alias analysis remains incomplete

**Status: PARTIAL**

**Evidence:** `benchmarks/swarm_bench_v1/anti_cheating.py:1011–1054,1056–1186,1958,2837–2873`; `tests/test_adversarial_healthcare_r9_dgps.py:2712–2777`.

| In-memory mutation | Full firewall | Standalone Layer 2 |
|---|---|---|
| Positional NumPy output | REJECT | REJECT |
| Augmented assignment | REJECT | REJECT |
| Container-held alias | REJECT | REJECT |
| NumPy copy operation | REJECT | REJECT |
| Flat iterator write | REJECT | REJECT |
| Loop-bound alias | REJECT | REJECT |
| Comprehension mutation | REJECT | REJECT |
| Structural pattern capture | REJECT | REJECT |
| Lambda-returned alias | REJECT | REJECT |
| Stored bound mutator | REJECT | REJECT |
| Additional nested-def returned alias | REJECT | REJECT |
| **Generator-yielded alias** | **REJECT** | **MISS** |

The additional synthetic mutation uses a nested generator yielding the protected array, followed by mutation through its loop variable.

The new nested-function handling propagates `ast.Return` expressions. It does not equivalently propagate yielded aliases.

The full firewall rejected the additional case with two violations.

I also verified zero violations across the 36-file estimator perimeter, zero active `np.empty(` calls, and zero benchmark imports across the 26 active pipeline modules.

The residual severity remains P2 because the full production commitment protects this region.

### P2-02D — Fixed-penalty LOO qualification remains incorrect

**Status: PARTIAL**

**Evidence:** `oci/swarm_pipeline/round3_components.py:3655–3731`; `docs/swarm/round9/theory_notes_r9.md:121,233,394–403`.

The revised global ridge-selection qualification is accurate.

I reproduced the original experiments.

| Design | Original focal propensity | Flipped focal propensity |
|---|---:|---:|
| Constant | 0.521739130435 | 0.521739130435 |
| Standard-normal, 24 × 4 | 0.454760256395 | 0.502375578474 |

The second difference remains `0.047615322079`.

However, the theory notes also assert elimination of focal self-dependence for any fixed ridge penalty.

I tested 24 alternating treatments with a single predictor equal to the first coordinate vector.

| Quantity | Result |
|---|---:|
| Unclipped focal leverage | 0.912878787879 |
| Implemented leverage ceiling | 0.90 |
| Selected ridge penalty in both experiments | 0.1 |
| Original focal propensity | 0.454545454545 |
| Flipped focal propensity | 0.583333333333 |
| Absolute shift | **0.128787878788** |
| Exact unclipped LOO value in both cases | 0.521739130435 |

The capped leverage prevents exact cancellation even when the selected penalty is unchanged.

I found no corresponding outcome dependence. This remains a mathematical qualification and reporting defect.

The additional theory claims at lines 233 and 402 also require revision in light of the positivity and schema counterexamples above.

### P2-03D — Shared artifact version declaration

**Status: CLOSED**

**Evidence:** `scripts/swarm/run_sealed_eval.py:2126–2167,2582–2641`; `tests/test_r9_sealed_runner.py:1899–2178`.

I expanded the shared merger regression to exercise all seven modes across all five canonical states.

| Case | Result |
|---|---|
| Genuine dual-v3 | 5/5 ACCEPT |
| Genuine v2-only | 5/5 ACCEPT |
| Contradictory v2 declaration | 5/5 REJECT |
| Invalid version declaration | 5/5 REJECT |
| Missing version declaration | 5/5 REJECT |
| v3 digest substituted into v2 | 5/5 REJECT |
| v2 digest substituted into v3 | 5/5 REJECT |

All 35 cases produced the expected outcome.

Historical R5 verification used the four existing shard files and existing prediction archives. Oracle replay and text-control fitting were disabled.

**48/48 historical prediction artifacts verified successfully.** Authoritative certification correctly remained false.

### P2-04D — Invalid internal commitment

**Status: CLOSED**

| Commitment inventory | Independent result |
|---|---|
| Internal Section 6, historical M3d revision | 11/11 MATCH |
| Internal Section 7, M3e revision and current files | 15/15 MATCH |
| Current honesty file commitments | 6/6 MATCH |
| Historical M1j file commitments | 8/8 MATCH |
| Entry 42 full-length commitments | MATCH |
| Historical worktree commitments | MATCH |
| Frozen public Probe 6 digests | MATCH |
| Retired generator commitments | 9/9 MATCH |
| Historical retired manifests with correct dependencies | 9/9 MATCH |

All 78 full-length hexadecimal commitments inspected across the specified sections and documents have exactly 64 characters.

The original malformed theory-notes digest is corrected at `internal_audit_03_prefreeze.md:144`.

Historical commitments were checked against their explicitly named revisions. Five of the eleven Section 6 files still have the same bytes at HEAD. The other six have legitimate subsequent revisions.

**Evidence:** `docs/swarm/round9/internal_audit_03_prefreeze.md:123–148,181–200,213`, `docs/swarm/round9/honesty_r9.md:65–86,96–104`, `docs/swarm/honesty_guard_log.md:1405–1424`.

### P2-01E — Two historical manifest notes mislabel earlier recomputations as current

**Severity: P2 minor, newly recorded**

**Evidence:** `docs/swarm/round9/honesty_r9.md:102–103`.

The two historical manifest commitments are correct. I recovered both using the complete dependency trees from their respective closing commits.

The abbreviated recomputations described as “current HEAD” correspond to the earlier `f6421215` dependency tree.

| Historical suite | Documented current prefix | Actual M3e prefix |
|---|---|---|
| R6 | `86d12c64bf01` | `58133f374e30` |
| R7 | `3ca66a5d3e7b` | `eb1269b45403` |

The underlying retired generator files remain unchanged. The discrepancy results from subsequent changes to hashed schema dependencies.

---

## 7. Leakage and conceptual-overfitting assessment

I independently exercised the synthetic Track A isolation and query-batch regressions.

| Diagnostic | Maximum observed change |
|---|---:|
| Excluded-fold factual calibration quantities | 0.0 |
| Outer-fold propensity after held-out outcome perturbation | 0.0 |
| Outer-fold arm-0 prediction | 0.0 |
| Outer-fold arm-1 prediction | 0.0 |
| Both outer-fold Riesz predictions | 0.0 |
| Reversed-query arm-0 prediction | 0.0 |
| Reversed-query arm-1 prediction | 0.0 |
| Reversed-query CATE | 0.0 |

Singleton, duplicated and subset query tests also passed.

**Evidence:** `tests/test_r9_track_a_audit2a_fixes.py:278–327,631–696,938–1084`, `tests/test_r9_track_b_feasibility_bounds_support.py:2602–2663`.

I found no demonstrated outcome leakage or deliberate benchmark shortcut in these checks. The Track A implementation is unchanged from Audit #2d.

The newly demonstrated support-screening regression and validation failures prevent an unconditional scientific clearance. Finite synthetic testing also cannot establish universal absence of conceptual overfitting.

I did not rerun the complete historical regression battery, the public estimator-probe suite, or any retired estimator suite. Public probe authentication used existing evidence and independently regenerated public reference quantities.

---

## 8. Final determinations

### Determination A — Technical, Scientific & Custody Readiness

# **BLOCK**

The outstanding defect inventory, grouped by underlying technical obligation, is:

| Severity | Findings | Count |
|---|---|---:|
| P0 blocker | P0-01D, P0-02D | **2** |
| P1 major | P1-01D, P1-02D, P1-03D, P1-04D, P1-01E | **5** |
| P2 minor | P2-01D, P2-02D, P2-01E | **3** |
| **Total open technical findings** | | **10** |

Sweep 9 is convincingly reconciled. The frozen estimator identity and protocol commitments are independently established.

The remaining custody, mathematical-validation and support-screening defects independently preclude technical clearance.

### Determination B — Overall Gate 3 authorization

I explicitly recognize the **USER Sign-Off Authority Prospective Dev-Only Gate-3 `bin_mb`/`bin_ece` Governance Exception dated 2026-12-27 09:31 EST**, previously recognized in Audit #2d and documented at:

- `docs/swarm/round9/internal_audit_03_prefreeze.md:166–169,216–219`
- `docs/swarm/round9/honesty_r9.md:244–250`
- `docs/swarm/honesty_guard_log.md:1393–1397,1422–1424`

The development calibration failures are transparently reported. The numerical promotion thresholds remain unchanged. The exception resolves the specified development-gate governance issue subject to its technical prerequisites.

**Seven technical P0/P1 findings remain open.** The exception's zero-open-P0/P1 condition is therefore unsatisfied.

No further development performance tuning is warranted for this disposition. Remediation should address the identified technical defects while preserving the prospective governance commitments.

The checkout remained spotless throughout the audit. The live claim registry remains absent. No sealed execution was initiated.

**External Astra Gate 3e co-signature is withheld.**

# [HOLD: R9_SEALED_UNSEAL]