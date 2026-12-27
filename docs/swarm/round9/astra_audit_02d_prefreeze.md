# Astra — Round 9 Pre-Freeze Re-Audit #2d

**Milestone 3d · Independent scientific, statistical and verification audit**

| Determination | Verdict |
|---|---|
| **A. Technical, Scientific & Custody Readiness** | **BLOCK** |
| **B. Authorization for one-shot unsealing** | **[HOLD: R9_SEALED_UNSEAL]** |
| Frozen estimator tree | PASS |
| Development Gate 3 | FAIL — MB and ECE |
| Explicit prospective governance exception | Recognized, conditions unmet |
| Recorded R9 sealed executions | 0 |
| Repository cleanliness before and after audit | PASS |

The remediation materially improves the estimator and verification infrastructure. However, I independently reproduced **two remaining P0 custody blockers**, additional P1 scientific and authentication defects, and several P2 limitations.

The internal conclusion that all 16 technical obligations are closed is not sustained by the independent evidence.

---

## 1. Repository identity and custody

### 1.1 Freeze verification

| Check | Independent result |
|---|---|
| Requested HEAD | `2bbeba8a9d1ebaa12b979adaa85c28f9ba0ee244` |
| Frozen estimator baseline | `6988244dac52c3254b53d521aded413a50e811a0` |
| Initial `git status --porcelain --ignored` | Empty |
| Final `git status --porcelain --ignored` | Empty |
| Estimator/benchmark diff against baseline | 0 bytes |
| Shared live frozen provenance | `(True, 'ok')` |
| Dedicated live frozen provenance | `(True, 'ok')` |
| Estimator-tree equality | True |
| Direct generator SHA-256 | MATCH |
| Live development and sealed manifest commitments | MATCH |
| Historical M1j file commitments | 8/8 MATCH |
| Retired-suite locks | 9/9 PASS |
| Shared ACTIVE registry | Empty |
| Historical R5 artifacts | 48/48 verified, non-authoritative |

The independently computed worktree commitment is

```text
807d72405507cf95e8572082dff27d39fcfd647244085c172117a82cb52556ef
```

The direct generator SHA-256 is

```text
1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783
```

Both Git subtree object identities independently match the frozen baseline.

The current HEAD changes only the three governance documents relative to `2c25c9fa`. The estimator and benchmark implementation remained unchanged.

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:217–463`, `scripts/swarm/run_sealed_eval.py:61–106,1048–1155,1315–1323`, `docs/swarm/round9/dgp_manifest_r9.md:25–26`.

### 1.2 Confidentiality and audit integrity

- No estimator was fitted on any retired, sealed, or prose suite.
- Historical R5 verification used existing artifacts exclusively, with oracle replay and text-control fitting disabled.
- The confidentiality scan found zero newly introduced sealed law-ID occurrences across the 70 files changed since M1j. One pre-existing test-comment occurrence was already present at M1j.
- Available execution records and artifact inventories support zero recorded R9 sealed executions. They cannot establish the absence of unrecorded execution elsewhere.
- All Python checks used `PYTHONDONTWRITEBYTECODE=1`. Synthetic artifact and claim tests used in-memory filesystem simulation.

No repository files were created, modified or deleted.

---

## 2. Complete Audit #2c closure matrix

The following classification distinguishes successful replay of the original counterexamples from closure of the underlying technical obligation.

| Obligation | Status | Independent finding |
|---|---|---|
| P0-02C — AST firewall | **PARTIAL** | All original mutations rejected. Three novel standalone Layer-2 escapes remain. |
| P0-03C — Factual authentication | **PARTIAL** | Original combined omission rejected. Strict v3 still accepts incomplete or internally inconsistent evidence. |
| P0-04C — Runner verification | **PARTIAL** | Version-specific digest checks repaired. Dedicated authoritative certification remains bypassable. |
| P1-01C — Binary midpoint isolation | **CLOSED** | Exact zero excluded-fold changes, including fitted candidates and winsorization. |
| P1-02C — Feasibility domains | **PARTIAL** | Original extremes rejected. Additional mathematically impossible positive metrics accepted. |
| P1-03C — Gate 6 ingestion | **PARTIAL** | Roster enforcement repaired. Numerical evidence and candidate provenance remain insufficiently authenticated. |
| P1-04C — One-shot execution | **PARTIAL** | CLI and baseline repaired. Exclusive execution remains directory-dependent. |
| P1-05C — Efficiency claims | **CLOSED** | Principal mathematical and reporting corrections verified. |
| P1-05B — Adaptive screening | **CLOSED** | Deterministic cutoff reversal independently reproduced. |
| P2-01C — Gibbs scaling and gain | **CLOSED** | Scale invariance and both gain branches verified. |
| P2-02C — LOO propensity | **PARTIAL** | Constant-design correction verified. Adaptive tuning retains treatment self-dependence. |
| P2-03C — Clipped derivative | **CLOSED** | Exact zero derivative and finite difference at the specified boundary. |
| P2-04C — Fold counts | **CLOSED** | Two-fold production and validation parity verified. |
| P2-05C — Tied support | **PARTIAL** | Requested XOR fixtures pass. New complementary-copy counterexample fails. |
| P2-06C — Protocol reporting | **CLOSED** | Two specification-line changes and zero threshold changes confirmed. |
| P2-03B — Numerical safeguards | **CLOSED** | Non-tight Tan checks and historical multimodal parity verified. |
| New adjudicator fix | **PARTIAL** | Numerical recovery succeeds. Sweep 8 contains mixed adjudicator outputs and missing CITL values. |

**Total across the original 16 obligations: 8 CLOSED, 8 PARTIAL, 0 wholly unrepaired.**

Partial status does not necessarily preserve the original severity. The remaining defects are classified below.

---

## 3. Remaining P0 blockers

### P0-01D — Authoritative offline verification accepts incomplete and modified evidence

**Severity: P0 blocker**

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:1328–1365,1475–1515,1667–1681,1738–1741,1858–1912,1931–1948,1997–2003,2023–2036,2062–2076,2105–2123`.

I independently reran both Audit #2c synthetic verification fixtures, using the committed test construction at `tests/test_r9_sealed_runner.py:698–832,846–1179`.

The original remediation works on several important paths.

| Synthetic modification | Result |
|---|---|
| Default verification with altered ECE and false estimator-tree match | REJECT |
| Altered numeric Gate 3 scorecard | REJECT |
| Modified NPZ prediction array | REJECT |
| Modified job prediction array | REJECT |
| Modified diagnostics | REJECT |
| False estimator-tree match | REJECT |
| Single inconsistent runtime | REJECT |
| Missing independent commitment hash | Non-authoritative |
| Missing exact roster with injected oracle | Non-authoritative |
| Structural verification without oracle recomputation | Non-authoritative |

However, further in-memory variations produced the following results while retaining the original independent commitment hash and expected job roster.

| Additional modification | `authoritative_sealed_verified` |
|---|---:|
| Change paired job runtimes from `1.0, 1.0` to `1.9, 0.1` | **True** |
| Remove both runtimes and the aggregate runtime | **True** |
| Insert Gate 6 evidence containing an error of `999` | **True** |
| Remove claim nonce, PID, hostname and both lifecycle timestamps | **True** |
| Add an unrelated text-control entry | **True** |
| Change run metadata to claim 300 errors, zero committed jobs and a different suite | **True** |

The strongest counterexample uses an actual note-bearing synthetic `FactualStudy`, with full-argument validation and oracle recomputation.

| Text-control variation | Result |
|---|---|
| Correct note indicator with missing controls | REJECT |
| Complete synthetic controls | Authoritative |
| Alter control R² values to `0.999` | **Authoritative** |
| Remove both submitted note indicators and all required control entries | **Authoritative** |

The underlying mechanism is consequential.

- Required text-control coverage is constructed from submitted job metadata at lines 1858–1859.
- Fresh oracle note availability is checked only when the submitted field exists at lines 1997–2003.
- The field is absent from `_ALL_DETERMINISTIC_JOB_KEYS`.
- The scorecard comparison explicitly drops Gate 6 at line 1364.
- Runtime recomputation reuses submitted runtime values.
- Claim verification omits essential lifecycle fields.
- Caller-provided job keys can suppress independent canonical-roster reconstruction.

The resulting authoritative flag certifies substantially more than the verifier establishes.

**Required closure:** Derive text-control coverage independently from reconstructed studies, require exact evidence inventories, authenticate consequential control values and execution metadata, enforce canonical production verification independently of optional test hooks, and include Gate 6 in the authenticated scorecard contract.

### P0-02D — One-shot execution claim does not establish global exclusivity

**Severity: P0 blocker, elevated from P1-04C**

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:188–196,1368–1473,2291–2295,2386–2389,2499–2510,2544–2558`.

The following improvements are genuine.

- Removed CLI estimator-baseline override.
- Removed `--force`.
- Mandatory 40-hex expected HEAD for execution.
- Hardcoded frozen estimator baseline.
- Initial claim acquisition uses `O_CREAT|O_EXCL`.
- Existing completed claim prevents same-directory recovery.
- Mismatched recovery provenance is rejected.

The committed lifecycle regression passes.

However, the claim is scoped to the caller-selected output directory.

My independent in-memory claim experiment gave the following sequence under identical provenance.

| Operation | Result |
|---|---|
| Initial acquisition in directory A | Accepted |
| Ordinary second acquisition in A | Rejected |
| Resume A while original claimant remains active | **Accepted** |
| Second resume A while claimant remains active | **Accepted** |
| Fresh acquisition in directory B | **Accepted** |
| Complete directory A | Accepted |
| Fresh acquisition in directory C | **Accepted** |

Recovery counts progressed `0 → 1 → 2` without establishing interruption or abandonment of the original owner.

Additionally, initial acquisition syncs the file but does not sync its parent directory. Recovery and completion use replacement writes without equivalent durability guarantees.

The test establishes a local claim lifecycle. It does not establish a durable, exclusive one-shot authorization across execution locations or concurrent recovery.

No sealed execution was attempted.

**Required closure:** Bind execution to one independently controlled, suite-specific authorization record outside caller-selected output directories. Require exclusive recovery ownership, evidence of interrupted execution, and durable state transitions.

---

## 4. Remaining P1 scientific and verification defects

### P1-01D — Strict v3 evidence authentication remains incomplete

**Residual of P0-03C.**

**Evidence:** `oci/swarm_pipeline/schema.py:806–817,1081–1113,1161–1188,1293–1297,1368–1373,1437–1459,2137–2141,3031–3092`; `tests/test_r9_track_b_feasibility_bounds_support.py:4137–4294`.

I reconstructed the 160-row synthetic RMST demotion fixture.

The authentic interval was `[-0.505, 0.505]`, with width `1.010`.

The original combined attack exchanged unsupported factual scores, removed the pre-fallback arm bound, dropped horizon/class and primary score vectors, and narrowed the interval to `[-0.010, 0.010]`.

**Both full validation and strict v3 rejected that combined attack.**

I then ran 272 single- and double-omission combinations involving 16 structural evidence fields, testing both key deletion and null substitution.

| Check | Rejections |
|---|---:|
| Full factual validation | 272/272 |
| Strict v3 digest | 266/272 |

The six strict-digest exceptions were null combinations involving the two context support masks and fold IDs.

Further results were as follows.

| Mutation | Full validation | Strict v3 |
|---|---|---|
| Factual score exchange alone | REJECT | ACCEPT |
| Narrowed interval with original pre-fallback evidence restored | REJECT | ACCEPT |
| Incorrect reported stratified width | REJECT | ACCEPT |
| Null regime with narrowed interval | REJECT | ACCEPT |

A digest without external factual inputs cannot independently authenticate factual row identity. It can, however, reject missing structural evidence and internal arithmetic contradictions.

The production full-argument validation path provides important protection. Accordingly, I downgrade the residual defect to P1.

The legitimate legacy `regime=None` sensitivity-bound fixture passes, and its malformed counterpart is rejected.

### P1-02D — Mathematically impossible ESS and leverage combinations survive

**Residual of P1-02C.**

**Evidence:** `oci/swarm_pipeline/feasibility.py:60–86,793–805,967–984`; `oci/swarm_pipeline/schema.py:1551–1557,2813–2825,2870–2967`; `tests/test_r9_track_b_feasibility_bounds_support.py:4296–4360`.

The original extreme numerical attacks are repaired.

| Modification | Validation | Strict v3 |
|---|---|---|
| `ess_arm0=1e8` | REJECT | REJECT |
| `n_eff_cate_overlap=1e7` | REJECT | REJECT |
| Direct 15/145 count substitution | REJECT | REJECT |
| Inconsistent ESS ratio | REJECT | REJECT |
| Excessive effective rank | REJECT | REJECT |
| Leverage below the reciprocal ESS bound | REJECT | REJECT |
| Internally adjusted 15/145 count fabrication | REJECT | ACCEPT |
| Inconsistent effective-rank ratio | REJECT | ACCEPT |

**New counterexample.** Starting from the valid balanced S3 fixture, I retained arm size 80 and ESS 80, then changed only the maximum weight share to `0.10`.

Both full validation and strict v3 accepted the result.

For normalized nonnegative weights with maximum share \(m\),

\[
\sum_i w_i^2\ge m^2+\frac{(1-m)^2}{n-1}.
\]

Consequently,

\[
ESS\le
\frac{1}{0.10^2+0.90^2/79}
=49.375.
\]

The accepted ESS of 80 is impossible.

I also obtained acceptance from both interfaces for a positive leave-one-out ESS of `0.5` with its corresponding ratio, and for a non-null ESS ratio with the underlying ESS removed.

All **four frozen v2 golden digest vectors remain byte-exact**.

### P1-03D — Gate 6 roster verification does not authenticate probe evidence

**Residual of P1-03C.**

**Evidence:** `scripts/swarm/run_r9_dev_sweep.py:3358–3517,3770–3799`; `benchmarks/swarm_bench_v1/anti_cheating.py:4262–4368,4427–4479`.

The normalizer now rejects shortened rosters, altered names, nonmandatory probes, missing required keys, incorrect baseline hashes and incorrect baseline HEADs.

I independently supplied the following variations of the actual development report.

| Variation | Result |
|---|---|
| Missing probe | REJECT |
| Nonmandatory probe | REJECT |
| Altered probe name | REJECT |
| Altered Probe 6 baseline digest | REJECT |
| Altered Probe 6 baseline HEAD | REJECT |
| Empty details | REJECT |
| Probe error `999` with unchanged passing Boolean | **PASS** |
| Baseline numerical value `999`, five null evidence rows and false aggregate accuracy condition | **PASS** |
| Missing source commit and variant, supplied expected identity | **PASS** |

The latter three cases returned `roster_verified=True`.

The normalizer validates key presence and selected identifiers, but does not independently derive the verdict from the evidence. It also fills missing candidate identity from the expected identity at lines 3501–3508.

This affects the actual provenance interpretation. The raw committed Gate 6 input contains neither candidate commit nor variant. The normalized report adds the candidate commit.

The recorded nine-probe numerical results nevertheless support their reported PASS. I independently verified the frozen Probe 6 baseline, exact public roster, accuracy conditions, and noisy mean PEHE of `0.33266808` against its paired ceiling of `0.38703703`.

### P1-04D — Redundant predictor coding can erase fold-local positivity walls

**Residual of P2-05C, elevated to P1.**

**Evidence:** `oci/swarm_pipeline/joint_support.py:929–978,1001–1059`; `docs/swarm/round9/theory_notes_r9.md:233`; `tests/test_r9_track_b_feasibility_bounds_support.py:4400–4467`.

The requested XOR experiment is repaired.

| Copies per predictor | Arm-0 unsupported validation counts |
|---:|---|
| 1 | `[60,60,60,60,60]` |
| 28 | `[60,60,60,60,60]` |
| 33 | `[60,60,60,60,60]` |
| 50 | `[60,60,60,60,60]` |

Reversal and treatment-swap checks agree. The committed distinct-column fixture also passes.

I constructed a more demanding tied-class fixture using 600 synthetic observations, five folds, one binary predictor, and 70 distinct noisy binary predictors.

The construction is reproducible with `default_rng(0)`, a binary vector consisting of 300 zeros followed by 300 ones, a repeated 180/120 binary split, XOR treatment, and a shared `300×70` Bernoulli noise matrix with probability `0.1`, repeated across the two halves.

| Representation | Arm-0 unsupported counts |
|---|---|
| Original 70 predictors | `[42,43,46,48,43]` |
| Column reversal | `[42,43,46,48,43]` |
| Identical duplicate copies | `[42,43,46,48,43]` |
| Add complementary copies | **`[0,0,0,0,0]`** |
| Complement half the predictors | **`[0,0,0,0,0]`** |

Across both arms, **444 validation-mask entries changed**.

The implementation deduplicates by canonical training partitions, then averages raw normalized member values. Complementary copies of the same partition average to a constant. This destroys the over-budget cluster summary.

The resulting change affects support classification and potentially identification bounds. The claimed zero redundant-copy sensitivity is false.

### P1-05D — Sweep 8 contains mixed adjudicator provenance

**New adjudicator finding.**

**Evidence:** `scripts/swarm/run_r9_dev_sweep.py:494–678,1190–1205,3301–3345`; `docs/swarm/round9/dev_sweeps/round9_unified_iter5b/jobs_sha256_manifest.json:2–4,50,62–63,119`; `docs/swarm/round9/internal_audit_03_prefreeze.md:155–164`.

The Newton-Raphson implementation itself works on the specified development counterexample.

I independently replayed all 64 released binary arm calibrations from the stored prediction and oracle arrays.

| Target calibration | Independent result |
|---|---:|
| Arm 0 slope | 0.879853621316 |
| Arm 1 slope | 0.873482481238 |
| Arm 1 initial L-BFGS-B status | 2 |
| Arm 1 final maximum KKT residual, including CITL | \(4.70\times10^{-11}\) |
| Degenerate arms under fresh adjudication | 0 |
| Maximum KKT residual across all 64 arms | \(2.57\times10^{-9}\) |

Constant predictions against varying truth, NaN predictions and infinite predictions were correctly flagged.

However, all 112 disk jobs identify commit `5892b115`. The adjudicator correction was committed subsequently at `df8eccca`.

Comparing the stored calibration values with the two implementations produced the following results.

- The pre-fix implementation reproduced all but **two** stored slope/CITL fields.
- The current implementation differed in **56** stored slope/CITL fields.
- Maximum finite slope discrepancy was approximately `4.23e-7`.
- Two stored CITL values were null despite successful current recomputation.

The affected development jobs are `r9_dev_f5_negctrl_small_n_valid__d1__factual.json:2359–2360` and its `d2` counterpart at the same lines, in the sibling Sweep 8 inventory.

Fresh CITLs were respectively `1.030375285917` and `−0.242341301512`.

This evidence is consistent with selectively refreshing the previously failing calibration while retaining older adjudication outputs elsewhere.

There is an additional fail-closed defect at `run_r9_dev_sweep.py:662–671`. A failed CITL KKT check produces a NaN CITL but does not contribute to `degenerate`.

**Scientific impact:** Replacing every binary calibration result in memory with the current implementation changed the aggregate slope from `1.092126149118` to `1.092126139451`. All six gate verdicts remained unchanged.

The numerical correction is supported. The claim of a uniformly adjudicated, completely provenance-bound Sweep 8 is not.

---

## 5. Additional P2 findings

### P2-01D — Standalone AST alias analysis remains incomplete

**Evidence:** `benchmarks/swarm_bench_v1/anti_cheating.py:1054–1173,1427–1479,1834–1851`; `tests/test_adversarial_healthcare_r9_dgps.py:2712–2768`.

I independently reconstructed every normalized five-element commitment for all five reviewed historical revisions. The reconstructed set exactly equals the allowlist.

The current tuple has prefixes

```text
c119ef29  8ef2b44f  f75d9480  c49fc058  932e9ab9
```

All 36 clean perimeter files passed. All 26 active pipeline modules contain zero active `np.empty(` calls and zero benchmark imports.

| In-memory source mutation | Full firewall | Standalone Layer 2 |
|---|---|---|
| Audit #2c positional NumPy output | REJECT | REJECT |
| Audit #2c augmented assignment | REJECT | REJECT |
| Audit #2c container-held alias | REJECT | REJECT |
| NumPy copy operation | REJECT | REJECT |
| Flat iterator write | REJECT | REJECT |
| Loop-bound alias | REJECT | REJECT |
| Comprehension mutation | REJECT | REJECT |
| Structural pattern capture | REJECT | **MISS** |
| Lambda-returned alias | REJECT | **MISS** |
| Stored bound mutator method | REJECT | **MISS** |

Each of the ten mutations generated two full-firewall violations.

The complete function commitment successfully protects the reviewed production region. The standalone alias detector remains an incomplete defense.

### P2-02D — Adaptive LOO propensity retains treatment self-dependence

**Evidence:** `oci/swarm_pipeline/round3_components.py:3655–3731`; `docs/swarm/round9/theory_notes_r9.md:121`.

The original constant-design experiment now gives exactly

\[
\hat e_0=12/23=0.5217391304347826
\]

before and after flipping the focal treatment. The difference is `0.0`.

With 24 alternating treatments and a `24×4` standard-normal design from `default_rng(0)`, flipping only the first treatment produced

| Quantity | Value |
|---|---:|
| Original focal propensity | 0.454760256395 |
| Modified focal propensity | 0.502375578474 |
| Absolute change | **0.047615322079** |

The leave-one-out ridge formula corrects the fixed-penalty intercept. Global selection of the ridge penalty still uses the focal treatment through the aggregate leave-one-out objective.

This is a treatment self-influence qualification. I found no corresponding outcome dependence in the direct screening basis.

### P2-03D — Shared artifact version declaration remains permissive

**Evidence:** `scripts/swarm/run_sealed_eval.py:650–683,2124–2144,2555–2596`; `tests/test_r9_sealed_runner.py:1643–1899`.

Across S1-A, S1-B, S1-C, S2 and S3, I verified all ten genuine dual-v3/v2-only merge cases and rejection of all ten cross-version digest substitutions.

I additionally repacked the synthetic dual-digest artifacts while retaining the correct scalar digests and refreshing their synthetic file commitments.

All five states accepted each of the following NPZ metadata declarations.

- Primary version falsely declared as v2.
- Primary version declared as an invalid string.
- Primary version omitted.

The merger infers the primary version from digest presence. It does not require consistency with the explicit metadata declaration.

### P2-04D — Invalid internal file commitment

`docs/swarm/round9/internal_audit_03_prefreeze.md:143` contains a **65-character** hexadecimal value for `theory_notes_r9.md`.

The actual SHA-256 is

```text
b9a50573b5a151059c41edc41a85b4eb9d27930aed99bb4686740c9790688aa4
```

The correct value appears in `docs/swarm/round9/honesty_r9.md:73`.

Ten of the eleven listed internal Section 6 file commitments match exactly. All six current honesty-document commitments and eight historical M1j commitments match.

---

## 6. Verified scientific closures

### 6.1 Inner-fold and query isolation

**Evidence:** `oci/swarm_pipeline/unified_v3.py:12648–12716,14483–14516,14566–14623,15560–15584`; `tests/test_r9_track_a_audit2a_fixes.py:938–1084`.

I separately instrumented the production calibration function in memory to capture candidate factual probabilities and fitted normalization weights.

| Excluded-fold perturbation diagnostic | Maximum shift |
|---|---:|
| Held-out Stage-A midpoint | 0.0 |
| Calibration-training midpoint | 0.0 |
| Training propensity | 0.0 |
| Split-specific ATE contrast | 0.0 |
| Training outcomes | 0.0 |
| Training-only winsorized weights | 0.0 |
| Identity factual candidate predictions | 0.0 |
| Intercept factual candidate predictions | 0.0 |

The captured training weights also matched independent reconstruction of the 98th-percentile winsorization exactly.

Additional synthetic outer-fold perturbation by `+1e5` yielded exactly zero change in held-out propensity, control-arm predictions and treated-arm predictions.

Singleton and reversed query batches yielded exactly zero changes in both arm predictions and CATE.

I found no demonstrated outer-validation outcome leakage, query-outcome leakage, or deliberate benchmark shortcut in these checks.

### 6.2 Adaptive projector cutoff

**Evidence:** `oci/swarm_pipeline/round3_components.py:2317–2329`; `tests/test_r9_track_a_audit2a_fixes.py:807–860`.

The deterministic `seed=283` fixture produced

| Quantity | Result |
|---|---:|
| Treatment-direction statistic | 7.1404230181 |
| Residual-direction statistic | 7.3101969373 |
| Raw chi-square tail | 0.0068564412 |
| Two-direction corrected tail | 0.0137128825 |
| One-direction output dimension | 5 |
| Two-direction output dimension | 4 |

The production screening decision reverses correctly across the `0.01` cutoff.

### 6.3 Gibbs, derivative, fold and optimization checks

| Check | Independent numerical result | Evidence |
|---|---|---|
| Gibbs scale invariance | Maximum difference `0.0` at `1e-10` on independent fixture | `unified_v3.py:4427–4448,4479–4502` |
| Gain at \(r=0.5\) | 0.16 | Same |
| Gain at \(r=1\) | 1.0 | Same |
| Gain at \(r=2\) | 3.0 | Same |
| Clipped midpoint derivative at logit −13 | Analytic `0.0`, numerical `0.0` | `unified_v3.py:12538–12566` |
| Two folds at 20 and 22 rows | Production, validation and strict v3 pass | `unified_v3.py:16702,16761`, `schema.py:559–567` |
| Non-tight Tan loss | `0.468750 → 0.402596855` | `round3_components.py:1396–1420` |
| Non-tight projected gradient | `5.56e-6` | Same |
| Artificially successful bad optimizer result | Rejected, fallback activated | Same |

The corrected Gibbs gain is verified as

\[
G(r)=\frac{\mathrm{den}}{\sum w_p}
\begin{cases}
4r^4/(1+r^2)^2,&0<r\le1,\\
2r-1,&r>1.
\end{cases}
\]

### 6.4 Historical multimodal parity

I loaded the historical `c8370880` implementation directly from Git into memory and replayed the multimodal synthetic fixture against HEAD.

| Metric | HEAD | Historical |
|---|---:|---:|
| ATE | 0.695323279611 | 0.695323279611 |
| SE | 0.210674397471 | 0.210674397471 |
| CATE range | 5.836809700197 | 5.836809703530 |

Maximum arm discrepancy was `2.25e-9`. Maximum overall numerical discrepancy was `4.49e-9`.

Both satisfy the committed tolerances at `tests/test_r9_track_a_audit2a_fixes.py:110–205`. Literal floating-point identity is not established.

---

## 7. Sweep 8 reconciliation and scientific reporting

### 7.1 Artifact integrity

I independently read and hashed the sibling development job inventory.

| Artifact | Verification |
|---|---|
| Job JSON inventory | 112/112 MATCH |
| Successful job records | 112/112 |
| Reported full-argument validation | 112/112 |
| Reported strict digest success | 112/112 |
| Recorded state issues | 0 |
| Aggregate manifest | MATCH |
| Gate 6 source commitment | MATCH |
| Mandatory probe roster | 9/9 PASS |
| Scorecard JSON reconstruction | Exact deterministic agreement |
| Scorecard Markdown | Byte-exact agreement |
| Per-law CSV | Byte-exact agreement |

The aggregate job commitment is

```text
69104b03add9742e242b741199beb37b437309c14d9926dede22b0e03b4bb9c5
```

These results establish consistency with the committed inventory. The mixed calibration provenance described in P1-05D remains material.

**Evidence:** `docs/swarm/round9/dev_sweeps/round9_unified_iter5b/jobs_sha256_manifest.json:2–119`, `gate6_probes.json:2–4,167–168,343–345`, `scorecard.md:13–28,45–60`, `scripts/swarm/run_r9_dev_sweep.py:3301–3355`.

### 7.2 Gate results

| Gate | Result |
|---|---|
| 1 — ATE | PASS |
| 2 — CATE | PASS |
| 3 — Arm predictions | **FAIL** |
| 4 — Feasibility and bounds | PASS |
| 5 — Multimodal robustness | PASS |
| 6 — Recorded public probes | PASS |

Gate 3 passes 16 of 18 subchecks.

| Binary metric | Independent result | Dev criterion | Verdict |
|---|---:|---:|---|
| Marginal bias | 0.026699703830 | ≤0.025 | **FAIL** |
| ECE | 0.044213592168 | ≤0.040 | **FAIL** |
| Mean calibration slope, stored | 1.092126149118 | 0.75–1.30 | PASS |
| F1 Brier improvement | 6.2574% | ≥5% | PASS |
| Degenerate arms after fresh calibration | 0 | 0 | PASS |

I independently reconstructed fractional-decile ECE using cumulative residual mass and interpolation over equal-mass bin boundaries.

**Evidence:** `scorecard.json:153–214`, `run_r9_dev_sweep.py:454–491,2156–2161,2274–2282`.

### 7.3 Efficiency-reference corrections

The corrected scientific interpretation is substantially supported.

| Quantity | Sweep 7 | Sweep 8 |
|---|---:|---:|
| Seven regular-law mean MB | 0.02023539 | 0.02025646 |
| Seven regular-law mean ECE | 0.03912922 | 0.03908380 |
| Individually passing MB | 5/7 | 5/7 |
| Individually passing ECE | 3/7 | 3/7 |
| Individually passing both | 3/7 | 3/7 |

The independently reconstructed references are

| Reference | Value |
|---|---:|
| Symmetric EIF, regular laws | 0.01686168 |
| Symmetric EIF, combined | 0.02556367 |
| Empirical balanced CS reference | **0.02265842** |
| Empirical propensity-agnostic CS reference | **0.02265665** |
| Exact small-sample \(V_0\) | 0.01183689156 |
| Exact small-sample \(V_1\) | 0.01165712183 |
| Exact small-sample CS reference | 0.08577268579 |
| Exact small-sample symmetric EIF | 0.08647760825 |

Concavity gives

\[
\frac{\sqrt{V_0}+\sqrt{V_1}}{2}
\leq \sqrt{\frac{V_0+V_1}{2}}.
\]

The symmetric expression therefore bounds the Gaussian arm-average approximation from above. Its use requires the stated asymptotic assumptions.

The empirical CS reference rounds to `0.02266`, below the development MB threshold. Neither reference establishes finite-sample impossibility. ECE requires separate analysis.

The corrected aggregate and individual pass counts are accurate.

**Evidence:** `docs/swarm/round9/theory_notes_r9.md:661–674`, `internal_audit_03_prefreeze.md:111–116,164`, `honesty_r9.md:231,240`, `docs/swarm/honesty_guard_log.md:1370–1371,1382`.

### 7.4 Protocol immutability

Git independently reports exactly two removed and two added lines against `c8370880`, at `protocol_r9.md:22,184`.

The protocol diff against Audit #2c is empty.

The numerical threshold-profile AST commitment is identical between `7efe116e` and HEAD. No dev or `d8_strict` threshold relaxation was observed.

The reporting corrections at `honesty_r9.md:68,229,238` and `honesty_guard_log.md:1354,1370,1388` are supported.

---

## 8. Verification limitations

This audit independently established the affirmative counterexamples above without accessing sealed outcomes or running prohibited estimators.

The following qualifications remain relevant.

- The development JSON inventory supports metric reconstruction but does not contain every original full prediction object required to repeat every factual validation.
- Gate 6 was reconciled against recorded public-probe evidence and frozen baseline commitments. I did not rerun the complete public probe estimator suite.
- Historical R5 verification was restricted to existing artifacts.
- The complete legacy regression package and retired R8 replay are not independently certified.
- Synthetic claim testing verifies control flow and exclusivity semantics. It does not establish physical filesystem crash durability.
- The tested leakage checks passed. An unconditional guarantee of zero conceptual overfitting cannot be inferred from finite development experiments.

None of these limitations eliminates the demonstrated blockers.

---

## 9. Final determinations

### Determination A — Technical, Scientific & Custody Readiness

# **BLOCK**

The frozen tree and live provenance checks pass. The original midpoint leakage counterexample is repaired, the optimization corrections are substantially supported, and the development results reconcile against the committed artifacts.

However, authoritative verification still accepts materially incomplete evidence. Execution claims remain reusable across output locations and concurrent recovery. Additional feasibility, support-screening, Gate 6 and adjudicator-provenance defects remain open.

The required condition of **zero open technical P0/P1 defects is false**.

### Determination B — Prospective Gate 3 governance exception

I recognize the explicit USER Sign-Off Authority exception dated **2026-12-27 09:31 EST**, documented in

- `docs/swarm/round9/internal_audit_03_prefreeze.md:166–168`
- `docs/swarm/round9/honesty_r9.md:234–240`
- `docs/swarm/honesty_guard_log.md:1393–1397`

The exception legitimately resolves the governance question surrounding the two specified development calibration failures, subject to its stated conditions.

I confirm that the numerical promotion thresholds remain unchanged, Gate 3 is transparently reported as failed, and the subsequent adjudicator change leaves the frozen estimator tree unchanged.

The exception does not waive the unresolved scientific and custody defects. Its technical prerequisites remain unmet.

Further development tuning is unnecessary for the present disposition. The next remediation should address the identified verification, authorization, mathematical-consistency and provenance defects while preserving the frozen development results and prospective governance commitments.

**External Astra Gate 3d co-signature is withheld.**

# [HOLD: R9_SEALED_UNSEAL]