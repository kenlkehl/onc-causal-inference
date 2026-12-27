# Astra — Round 9 Audit #2b
## Pre-Freeze Final Gate 3 Scientific and Statistical Audit

| Audit attribute | Result |
|---|---|
| Frozen candidate | `14895d96cde5c476dfd78b3c26144c9d86c2bea2` |
| Worktree | `/data1/ken/pcori_dev/r9-freeze` |
| Branch reference | `swarm/bounds-and-hillclimb` |
| Final checkout integrity | `git_dirty=False` |
| Recorded sealed executions | `0` |
| Benchmark estimator fits performed during this audit | `0` |
| **Gate 3 verdict** | **BLOCK** |
| **One-shot unsealing authorization** | **WITHHELD** |

---

# 1. Executive summary

**The frozen candidate does not satisfy the conditions for unsealing `adv_r9_sealed`.**

I independently verified substantial improvements across the M1j benchmark infrastructure, Iter-3 pipeline repairs, Iter-4 calibration changes, and integrated prediction-state machinery. Several important counterexamples from Audit #2a now pass exactly.

However, I reproduced remaining defects involving identification-bound validity, fold provenance, permutation invariance, authoritative evaluation custody, and the mathematical relationship between calibration selection and deployment.

The committed Iter-4 development scorecard also fails three mandatory development gates. I verified that the pipeline source at the scorecard commit is identical to the frozen candidate.

## 1.1 Open findings

The following counts group related defects by their required remediation, avoiding double-counting findings shared between Parts A and B.

| Severity | Open findings | Gate consequence |
|---|---:|---|
| **P0** | **6** | Independently sufficient to block unsealing |
| **P1** | **6** | Independently sufficient to block unsealing |
| P2 | 3 | Additional corrective work |
| **Total** | **15** | **BLOCK** |

The most consequential results are:

1. A synthetic independent-censoring distribution produces an RMST identification interval that excludes the true population RMST.
2. A permutation of 18 binary covariates changes 142 held-out positivity classifications.
3. Missing Regime C authentication fields allow altered factual identification scores to pass full validation and strict digest construction.
4. The sealed runner cannot round-trip and authenticate the implemented R9 prediction representation.
5. The new binary midpoint calibrator can select a transformation that improves its internal objective while substantially worsening deployed predictions.
6. The committed development evidence explicitly reports failures in Gates 1, 2 and 3.

## 1.2 Audit conduct

I maintained read-only operation throughout. Verification used source inspection, Git object reads, in-memory synthetic fixtures, mathematical replays, in-memory AST mutations, governance checks and the authorized historical R5 merger replay.

I performed no benchmark estimator fits and created no audit files in the repositories.

I used the specified Python environment and thread/offline restrictions. Historical sources were loaded directly from Git into memory. Synthetic artifact and merger tests used memory-backed storage.

The worktree is a detached checkout at the exact requested commit, which is also the current tip of the named branch. Final tracked, staged and untracked checks were clean.

**Evidence boundary.** The zero-execution finding is supported by the committed governance and lock evidence. This audit cannot establish the absence of executions on arbitrary external systems. I did not rerun the prohibited benchmark controls, retired estimator suites, or unrestricted full regression suite.

### Citation conventions

The following abbreviations identify exact source files.

| Abbreviation | File |
|---|---|
| P | `docs/swarm/round9/protocol_r9.md` |
| T | `docs/swarm/round9/theory_notes_r9.md` |
| M | `docs/swarm/round9/dgp_manifest_r9.md` |
| H | `docs/swarm/round9/honesty_r9.md` |
| L | `docs/swarm/honesty_guard_log.md` |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` |
| R | `scripts/swarm/run_sealed_eval.py` |
| D | `scripts/swarm/run_r9_dev_sweep.py` |
| X | `tests/test_adversarial_healthcare_r9_dgps.py` |
| XA | `tests/test_r9_track_a_audit2a_fixes.py` |
| XB | `tests/test_r9_track_b_feasibility_bounds_support.py` |
| U | `oci/swarm_pipeline/unified_v3.py` |
| S | `oci/swarm_pipeline/schema.py` |
| SB | `oci/swarm_pipeline/stratified_bounds.py` |
| R3 | `oci/swarm_pipeline/round3_components.py` |
| AC | `oci/swarm_pipeline/arm_calibration.py` |
| J | `oci/swarm_pipeline/joint_support.py` |
| F | `oci/swarm_pipeline/followup_support.py` |

Other pipeline filenames below are relative to `oci/swarm_pipeline/`.

---

# 2. Complete closure matrix

**CLOSED** means the original defect was resolved within the verified scope. **PARTIAL** means the named regression improved but the governing requirement remains incompletely satisfied. New findings receive their own severity classifications in Section 3.

## 2.1 Part A — M1j closures deferred from Audit #1i

| Finding | Status | Independent verification |
|---|---|---|
| P0-D01 — Numeric-note population and fitted controls | **CLOSED** | X:1207–1271,1492–1555,1626–1798. Shared display rounding precedes population transformations and rank construction. Tie regression passed. P:32–45 and M:88 agree on the empirical tolerance, pooled mean, auxiliary split diagnostics and fitted-control targets. |
| P0-D02 — Static benchmark linter | **PARTIAL** | A:1214–1216,1262–1514,1598–1718,1787–1863,1933–2015. Original mutation categories rejected. Production scan returned zero violations. Three additional behavior-changing mutations passed. See P0-02B below. |
| P0-D04 — Runner and authoritative merger | **PARTIAL** | R:1708–1766,1933–2060,2223–2244,2291–2305,2516–2525. Ordinary unpinned caller ledger does not certify. Prediction-less ACTIVE merge refused. Remaining custody, nested-schema and v2 interoperability failures reproduced. Historical replay passed 48/48. |
| P1-D08 — Numerical guard and omitted residual | **CLOSED** | R3:1583–1684, T:576–582. Explicit guard stability and finite omitted-residual uncertainty formula verified. Physical-arm and 32,768-row regression passed. Qualification to fixed retained subspaces is present. |
| P1-D09 — Bounds and prediction authentication | **PARTIAL** | S:524–558,624–795,1074–1257,1737–1841. Four golden vectors and five-state integration pass. Regime C and fold-provenance omissions remain accepted. |
| P2-N01 — Per-entry normal-range qualification | **CLOSED** | T:159–165 explicitly applies the float64 normal-range condition to each nonzero original and transformed entry, with separate location, spacing and zero-vector requirements. |
| P2-D03 — Governance and clean lock | **CLOSED** | L:1276–1310, H:82–90. External honesty commitment verified. Both generator manifests and all nine retired-generator commitments matched. Final checkout clean. |

**Part A result — 4 CLOSED, 3 PARTIAL.**

### Numeric-control synchronization

The population test retains the prescribed 58-family battery and independent evaluation/reference samples. The empirical MC tolerance is appropriately distinguished from a population proof.

The pooled mean threshold, auxiliary split-mean diagnostics and individual comparison ceiling agree across P:37–45, M:88 and X:1492–1555.

The fitted-control target matrix is also synchronized.

| Control group | Targets |
|---|---|
| Naive text and patient-literal digit masking | Propensity, baseline outcome, CATE |
| Unit-blind and value-blind tree controls | Propensity, baseline outcome, CATE |
| Unit-blind spline and paired value-randomization controls | Propensity, baseline outcome, CATE |
| Leading-digit, decimal-stripped and token-count controls | Propensity |
| Date-free chronology | Visit ordering |

I verified implementation and specification consistency without executing fitted benchmark controls.

### Static-linter verification

I exercised the Audit #1i mutation families against the actual production sources using in-memory source substitution.

| Audit #1i category | Result |
|---|---|
| i. Reverse dispatch arguments or metadata | Rejected |
| ii. Reverse validation indexing | Rejected |
| iii. Replace fold index | Rejected |
| iv. Substitute returned arm contents | Rejected |
| v. Zero returned prediction array | Rejected |
| vi. Pre-bind fold result | Rejected |
| vii. Decorate trusted producer | Rejected |
| viii. Substitute executor import | Rejected |
| ix. Supply arbitrary parser namespace | Rejected |
| x. Mutate lazy exports externally | Rejected |
| xi. Replace block-feature binding or merge behavior | Rejected |
| xii. Substitute dataclasses provenance or relative schema import | Rejected |

The complete production inventory contained 31 Python files. The scanner reported **zero violations**, and the 26 active modules contained **zero active `np.empty(` occurrences** under P:173.

These results establish meaningful regression coverage. The additional accepted mutations in Section 3 prevent complete closure.

### Governance reconciliation

I recomputed the ten artifact commitments recorded for M1j at L:1287–1296 against their historical Git objects. All ten matched.

Eight remain byte-identical at the frozen candidate. The two changed artifacts are the synchronized theory notes and the updated legacy partition test. The latter uses the production partition helper at `tests/test_unified_v35.py:2110`, consistent with U:930,12769,12809 and P:176.

Both current generator manifests matched their recorded commitments. All nine retired generator hashes matched.

---

## 2.2 Part B — Audit #2a P0 findings

| Finding | Status | Independent verification |
|---|---|---|
| P0-01 — Validation censoring leakage | **CLOSED** | F:276–306,734–755,844–913,1101–1152,1311–1608. Exact 1,000-row perturbation produced zero training classification flips. Five inner folds verified. Interior-peak tree interval recovered both endpoints of the attainable prediction range. |
| P0-02 — Positivity partition leakage | **CLOSED** | J:683–854,918–1080, U:18288–18399, SB:1561–1591. Held-out treatment flip preserved training partitions. Fold-local preprocessing and additive predicate combination verified. Missing explicit partitions rejected in authoritative mode. Separate permutation defect remains. |
| P0-03 — RMST coarsening | **PARTIAL** | SB:284–328,454–481,514–554,626–734. Original product-distribution counterexample and untied-time fixture pass. A new near-tie independent-censoring counterexample invalidates the bound. |
| P0-04 — Bare V35_BASE historical isolation | **PARTIAL** | XA:61–129. Matched historical and frozen synthetic outputs agree. The committed end-to-end golden test fails at XA:124. |
| P0-05 — Permutation invariance | **PARTIAL** | U:2543–2620, R3:1979–2002, SB:165–210. Original Hadamard screen discrepancy is zero. SVD reversal agrees to numerical precision with radial clipping. J:965 introduces a separate order-dependent support cutoff. |
| P0-06 — S1 factual and fold authentication | **PARTIAL** | XB:3641–3671, S:524–558,738–795. All five original Regime A mutations rejected with supplied seed. Missing provenance and optional authentication paths remain exploitable. |

### Exact Audit #2a counterexample results

| Replay | Observed result |
|---|---|
| Follow-up validation censoring perturbation | **0 training classification flips** |
| Nonmonotone tree on the requested interval | Reachable prediction range `[0,1]` |
| Positivity validation treatment perturbation | Training partition unchanged |
| Independent-censoring RMST product fixture | `0.5166666666666666` |
| Corresponding survival probability | `0.3333333333333332` |
| Untied jump recovery | `0.101`, `0.110` |
| Threefold replication | Passed |
| Hadamard 512 nonlinear boost reversal | Maximum discrepancy `0.0` |
| Hadamard 64 SVD training-Gram reversal | Maximum discrepancy approximately `2.84×10⁻¹⁴` |
| Regime A five negative mutations | **5/5 rejected by full validation** |

The SVD result is consistent with floating-point rotational equivalence. It does not establish a literal bit-exact zero discrepancy.

The tie-safe selection helper retained or excluded the full 257-member tied class under the tested budgets. No partial-class selection occurred.

### Historical V35_BASE comparison

I loaded the M1j pipeline sources from `c8370880` directly into memory and compared the Audit #2a synthetic multimodal cohort using matched sequential worker settings. I also exercised the frozen default constructor.

| Output | M1j | Frozen HEAD |
|---|---:|---:|
| ATE | 0.692924589737 | 0.692924589737 |
| ATE SE | 0.210768692683 | 0.210768692683 |
| Query CATE range | 5.830541662032 | 5.830541662032 |
| First query propensity | 0.584193100040 | 0.584193100040 |
| First query control outcome | −0.632010741827 | −0.632010741827 |
| First query treated outcome | 0.174126462448 | 0.174126462448 |

The historical feature-selection helper again selected `[1,9,59,69]`.

The reviewed opt-in boundaries include `phrase_adjustment.py:101–157,198,294`, `featurizer_v2.py:1807,1967–2000,2106,3816`, `neural_numeric.py:768–788,968–990,2836,3233–3234`, `neural_text.py:760,887`, R3:104–112,1323–1335,3789, `wide_screen.py:426–439,481`, and U:985–997,1501,19729–19751.

The historical behavioral regression is substantially repaired. The committed golden test nevertheless expects a different ATE, SE, contrast range and arm predictions. Its first numeric assertion fails reproducibly.

---

## 2.3 Part B — Audit #2a P1 and P2 findings

| Finding | Status | Independent verification |
|---|---|---|
| P1-01 — Outcome-adaptive propensity | **PARTIAL** | T:120–121 documents training-only outcome adaptation. XA:197 isolation fixture passed. Outcome-adaptive propensity still enters direct cross-modal screening through residual directions at R3:1670–1684,3858–3877. |
| P1-02 — CATE amplification and ranking | **PARTIAL** | XA:249 passed. Post-selection amplification removed. U:14083–14128,14632–14741 exposes full outer-training nuisance predictions to the purportedly inner-only bagging calculation. |
| P1-03 — Beta calibration KKT | **CLOSED** | AC:181–274, XA:307–357. Exact constrained fixture produced both slopes at 3, intercept approximately 4.471443618, objective 0.087644237 and negligible projected gradient. Constant outcome 17 preserved. |
| P1-04 — Deployment projection | **CLOSED** | U:18615–18639, AC:938–955, XA:359. Binary midpoint preservation, RMST logit-moment projection and constant-contrast dispatch verified. A separate Iter-4 calibration-selection defect is open. |
| P1-05 — I2/I3 feasibility and arbitration | **CLOSED** | `feasibility.py:793–794,910–911,967–984,1218–1296`, U:18148–18174, XB:3673–3706. Constant-manual fallback and deciding IPW ESS verified. All four golden vectors retained. |
| P1-06 — Training-only support metrics | **PARTIAL** | SB:1189–1204,1243–1258,1318–1382, XB:3707–3720. Empty-validation-U replay passed. Genuine RMST demotion can still contradict the validator. |
| P1-07 — Sparse numeric anchors | **CLOSED** | `neural_numeric.py:2506,2553–2564,3190–3197,3233`, XA:408–488. One-anchor wide-range replay retained all requested values. Same-day variation and scale-relative tightness tests passed. |
| P1-08 — Screening calibration | **PARTIAL** | U:1206–1325, R3:2092–2100,3399–3429, `wide_screen.py:431–435`. Weighted Schur complement, occupied-rank F mapping, ordinary two-direction correction and centered sphericity verified. Adaptive projector still uses an unadjusted maximum. |
| P1-09 — Released-state authentication | **PARTIAL** | S:1392–1544,1619–1633,1737–1846, XB:3722–3764. Seven original mutations rejected. Missing nullable keys and unknown version rejected. Negative weights and negative ESS still accepted. |
| P2-01 — Numerical conventions | **PARTIAL** | `feasibility.py:60–73`, SB:984–996, U:985–997. Kish fixture and exception-safe context reset pass. An absolute scale floor remains in the Imbens–Manski guard. |
| P2-02 — Theory and integration | **PARTIAL** | XB:3105–3189 and `tests/test_r9_adjudicator.py:512–920` exercised. Five-state test passed. Adjudicator omits invocation seed in full validation, and theory still overstates several guarantees. |

**Part B result — 6 CLOSED, 11 PARTIAL.**

### Additional numerical reproductions

- The deciding overlap-IPW ESS fixture returned approximately `6.5764`, replacing the inappropriate nominal value of `50`.
- The empty-validation-U fixture produced identical 14-key training records. Unsupported-arm ESS was `15`, measured Rao–Blackwell ESS ratio was `1`, and the fallback horizon was `0.5`.
- The original 45-observed-training-patient numeric-anchor reproduction returned standardized values approximately `[0,3.3202,3.3202,3.3202,-3.3202]`. The missingness-enriched committed fixture also passed.
- Four weights of `4×10⁻¹³` produced Kish ESS `4.0`.

### Authentication mutation matrix

| Mutation | Full validation plus strict digest |
|---|---|
| Altered effective fold seed | Rejected |
| Reversed context fold IDs | Rejected |
| Missing regime | Rejected |
| Artificially narrowed Manski CI | Rejected |
| Complemented factual outcome | Rejected |
| Missing released coherence error | Rejected |
| Both bounded context arms shifted outside domain | Rejected |
| Inverted structural query support | Rejected |
| Inconsistent unseen-capture alias | Rejected |
| Impossible stream absolute shift | Rejected |
| Nonfinite pre-collapse alpha | Rejected |
| Nonfinite propensity weight | Rejected |
| Deleted context projections | Rejected |
| Missing identification-bound section | Rejected |
| Missing nullable `skip_reason` | Rejected |
| Missing nullable LRT `streams` or `best_observed` | Rejected |
| Unknown digest version | Rejected |
| Negative finite propensity stacking weight | **Accepted** |
| Negative finite feasibility ESS | **Accepted** |
| Missing effective fold seed | **Accepted** |
| Omitted Regime C horizon vectors with altered row scores | **Accepted** |

Standalone strict digest construction remains weaker than factual validation. It accepted the five original Regime A alterations and the first five original released-state semantic inconsistencies. A digest alone therefore cannot serve as the factual authentication gate.

---

# 3. Remaining and newly introduced findings

## 3.1 P0 — Mandatory blockers

### P0-01B — Mandatory development acceptance criteria failed

**Evidence:** P:135,142,150,173–176,186, H:101, D:97–118,1820–1825,1957–1962,2145–2180.

The committed scorecard at `docs/swarm/round9/dev_sweeps/round9_unified_iter4/scorecard.md:1–25` reports the following failures. The numerical values are independently reconciled against its companion `scorecard.json:48–51,76,101,122,156–166,180–200,548`.

| Development criterion | Observed | Required | Result |
|---|---:|---:|---|
| Gate 1 pooled F4 RMS bias | 0.833021 | ≤ 0.80 | FAIL |
| Gate 2 conditional CATE slope | 1.459392 | ≤ 1.30 | FAIL |
| Gate 3 F1 binary Brier improvement | 3.143% | ≥ 5% | FAIL |
| Gate 3 binary ECE | 0.046088 | ≤ 0.040 | FAIL |
| Gate 3 binary marginal bias | 0.027133 | ≤ 0.025 | FAIL |
| Gates 4 and 5 | Passed | Pass | PASS |
| Gate 6 | Unpopulated | Required evidence | Unverified |

`git diff cb2227a9 HEAD -- oci benchmarks` returned no differences.

The required internal pre-freeze audit document is also absent from the frozen tracked inventory. The committed parity regression fails, and a complete passing eight-probe and legacy-regression package has not been established by this audit.

**Required fix.** Resolve the failed development criteria under the existing thresholds. Produce complete candidate-specific regression, invariance, Probe 6, legacy replay and sign-off evidence on a new clean commit.

### P0-02B — Trusted AST region remains behaviorally mutable

**Evidence:** A:1384–1514, U:15146–15159,16802–16808,16890–16901.

Three independent mutations of the real production source returned zero linter violations.

| Location | In-memory mutation | Consequence |
|---|---|---|
| U:15156 | Return the treated query prediction in the control slot | Replaces producer semantics |
| U:16806 | Reverse validation-block rows in the dispatch dictionary | Breaks row correspondence |
| U:16897 | Alias and overwrite the already-assigned control OOF array | Corrupts authenticated predictions |

The shape and selected assignments of the trusted region are checked more thoroughly than before. The complete producer behavior and post-assignment alias writes remain incompletely constrained.

There is a further specification discrepancy at `oci/longitudinal/tinyoncbert.py:2127–2130` and A:1787–1799. The actual parser call accepts a positional `argv`, while P:184 specifies exact zero-argument invocation. Arbitrary namespace injection is now rejected.

**Required fix.** Authenticate the complete reviewed producer, argument construction, dispatch and consumer region through normalized AST commitments. Include alias mutation and the three accepted cases above in the negative fixtures. Reconcile the reviewed CLI invocation exactly.

I found no evidence of intentional exploitation in the current estimator.

### P0-03B — Authoritative merger custody and R9 wire compatibility remain incomplete

**Evidence:** R:78–105,419–424,478–544,1708–1766,1889,1933–1949,2030–2060,2223–2244,2291–2305,2516–2525, S:2031–2056,2082.

#### A. Custody

The ordinary caller-only unpinned ledger correctly failed authoritative certification.

However, an ACTIVE registry entry containing an `emission_commitments` pathname without an independently committed SHA-256 was accepted as pinned at R:1743–1751.

I demonstrated authoritative certification through this path. A mutable pathname provides insufficient content authentication.

#### B. Metadata and nested structures

The 96-key ACTIVE record schema rejected extra fields. Negative record runtime and VRAM were rejected. A diagnostic discrepancy of `10⁻¹²` was rejected under exact comparison.

Additional synthetic ACTIVE tests demonstrated the following accepted records.

- Negative shard wall time.
- An `oof_selection` mapping containing a string in place of its alpha-score structure.
- An RMST support diagnostic containing only an unrelated string-valued field.

R:2047–2056 checks JSON-mapping admissibility without enforcing the complete nested semantic schemas. The MIL mode/configuration checks at R:2223–2242 are materially stronger.

#### C. R9 wire incompatibility

An actual synthetic R9 S1-A prediction was serialized to an in-memory NPZ and reloaded through the production functions.

| Round-trip check | Result |
|---|---|
| Explicit v2 artifact field emitted | No |
| Reloaded default digest matches emitted prediction hash | No |
| Reloaded strict v2 payload reconstructible | No |
| `CausalPrediction.digest_v2` exists | No |
| Merger requires that method when v2 is mandatory | Yes |

The implemented interface is `digest(..., version="v2", strict=True)`. R:2298–2303 calls a different, unavailable interface.

The ACTIVE registry also remains empty and the existing runner configuration is not a completed authoritative R9 execution configuration. These safeguards must remain locked until interoperability is demonstrated.

**Required fix.** Require an independent content digest for every authoritative ledger source. Preserve and reconstruct the complete typed R9 prediction payload. Require explicit v2 verification for every R9 artifact and record. Validate all nested domains and shard metadata. Demonstrate successful authenticated round trips across all five prediction states.

### P0-04B — Near-tied event and censoring times invalidate RMST bounds

**Evidence:** SB:295–328,454–481,514–554,626–734.

The original coarsening defect is substantially repaired. The implementation still treats distinct event and censoring times within an absolute tolerance as tied in several risk-set and integration operations.

I constructed the following independent empirical product distribution using only synthetic data.

```python
T = np.tile([0.5, 0.5, 0.750001, 0.750001], 50)
C = np.tile([0.5-eps, 0.75, 0.5-eps, 0.75], 50)

observed = np.minimum(T, C)
event = (T <= C).astype(int)
Z = np.zeros((200, 0))
cap = np.full(200, 0.75)
```

Training and evaluation distributions are identical. All rows belong to the evaluated arm. Event and censoring times are independent by construction.

| Censoring-time gap | Estimated restricted mean | Estimated survival | Resulting interval |
|---|---:|---:|---|
| `0` | 0.6250 | 0.50 | `[0.625,0.750]` |
| `5×10⁻¹³` | **0.6875** | **0.75** | **`[0.6875,0.875]`** |
| `10⁻⁹` | 0.6250 | 0.50 | `[0.625,0.750]` |

The exact full-horizon population mean is `0.6250005`.

**The middle interval excludes the true mean.**

This is a direct identification-bound failure under empirical independence, without nuisance-model estimation uncertainty.

**Required fix.** Implement consistent exact jump ordering throughout event hazards, censoring hazards, risk sets, survival evaluation and martingale integration. Use a separately specified numerical convention for genuinely equivalent representable times if needed. Add near-tie, exact-tie and adjacent-representable-time product-distribution regressions.

### P0-05B — Fold-local positivity depends on covariate ordering

**Evidence:** J:949–978, particularly J:965.

The fold-local screen takes the first 16 discrete columns when generating pairwise support predicates.

I reproduced the issue with the following synthetic study.

```python
rng = np.random.default_rng(4)
x = rng.integers(0, 2, (600, 18)).astype(float)
a = rng.binomial(1, 0.5, 600)
a[(x[:, 0] == 1) & (x[:, 1] == 1)] = 1
folds = np.arange(600) % 5
```

I used zero binary outcomes and identical rowwise query data under the corresponding column transformation.

| Input ordering | Unsupported validation counts by fold, arm 0 |
|---|---|
| Original | `[28,26,27,37,24]` |
| Reversed | `[0,0,0,0,0]` |

**142 validation classifications change.**

Reversing columns moves the informative pair outside the coordinate-based cap. This can alter the support partitions supplied to the identification estimator.

**Required fix.** Replace positional truncation with an invariant candidate budget, including complete tied-class handling. Add both direct support-partition and end-to-end abstention regressions for the 18-column fixture.

### P0-06B — Factual authentication can be bypassed through missing evidence

**Evidence:** S:524–558,624–652,1074–1180,1222–1257, D:786–819, XB:3139–3159.

The original five Regime A mutations now fail when the caller supplies the correct invocation seed.

The validation path nevertheless permits missing effective seed or fold-count metadata. The development adjudicator does not pass the invocation seed at D:795–804.

I reproduced internally consistent replacement fold identifiers generated from a substituted seed when validation omitted the external seed.

The more serious defect concerns Regime C.

1. Generate a synthetic RMST abstention prediction.
2. Construct fold-local identification bounds with unsupported rows for one arm.
3. Exchange two factual unsupported-row score pairs while preserving their aggregate.
4. Validate using the original factual arrays, horizon and invocation seed.
5. Repeat after setting all four per-row horizon and horizon-class vectors to `None`.

The altered scores were rejected with the horizon vectors present. **Full validation and strict digest construction accepted them after the vectors were removed.**

S:1119 checks the Regime C vectors conditionally on at least one being present. All-null vectors avoid this dispatch. Removing the primary row-score vectors also left an accepted path.

**Required fix.** Require the complete state-dependent authentication evidence. Reconstruct fold count and fold IDs from independently supplied invocation parameters. Require all four Regime C horizon vectors, all primary score vectors, training metrics and applicable fallback evidence. Make adjudication fail closed when these inputs are unavailable.

---

## 3.2 P1 — Important statistical and implementation defects

### P1-01B — Direct Riesz screening inherits outcome-adaptive information

**Evidence:** T:120–121, U:13072–13125,13143–13165, R3:1670–1684,2092–2100,3858–3877.

The pipeline correctly restores the unscreened manual design and removes direct outcome-trained MIL blocks from the balancing basis.

However, the outcome-adaptive propensity anchor is subsequently used to construct the treatment-residual direction. That direction participates in cross-modal feature screening.

Consequently, direct basis selection can depend indirectly on training outcomes.

The validation-outcome isolation regression passed. I observed no corresponding evidence of outer-validation outcome leakage.

**Required fix.** Use a separate outcome-independent propensity for direct-basis screening or explicitly revise the direct-screening contract and establish the appropriate statistical justification. Test basis selection under training-outcome perturbations at fixed covariates and treatment.

### P1-02B — Bagged-risk ranking does not satisfy its stated inner-fold construction

**Evidence:** T:257–261, U:11341–11348,11632–11636,14083–14128,14632–14741,15136–15145.

The former post-selection CATE multiplier has been removed. The original outer-OOF eligibility and null guard remain visible at U:10040–10058.

The new ambiguity estimator is described as using wholly inner-training-fitted CATE directions. U:14102–14109 passes the full outer-training propensity and arm nuisance predictions into the external prediction slots of these inner experts.

The T-learner contribution explicitly uses these arm predictions.

In an isolated replay of the actual centering and T-learner expressions, holding the inner-training predictions fixed and varying only the supplied external nuisance predictions changed the centered external direction from `[0.05,0.05]` to `[0.15,-0.05]`.

This establishes a dependency outside the claimed inner fitting boundary.

Additional mathematical limitations remain.

- The continuous ambiguity equality applies to a common ensemble of squared-error predictions. The implemented variance proxy uses different training sizes and overlapping fits.
- The binary correction is a local curvature approximation evaluated using reference probabilities. It has no exact general equality with deployed log loss.
- The selected weight enters further projection and calibration steps that can change the final contrast.

For illustration, equal-weight binary forecasts `0.05` and `0.45` have a positive-label log-loss ambiguity of approximately `0.510826`. The corresponding midpoint quadratic approximation is approximately `0.106667`.

**Required fix.** Generate external nuisance predictions independently from each `itr_m` fit. Evaluate the ranking against the actual deployed transformation using nested held-out comparisons. Qualify the variance term as a surrogate and authenticate the ranking diagnostic.

### P1-03B — Iter-4 midpoint calibration selects a different objective from deployment

**Evidence:** T:87, U:12147–12337,15007–15056,18615–18716.

The smooth logit-shift objective has useful numerical properties. Its factual probabilities differ from those produced by the subsequent arithmetic midpoint reconstruction and moment projection.

I constructed five identical synthetic folds. Each contains the full factorial combination of:

- Midpoints `0.2` and `0.8`.
- Contrasts `−0.32` and `+0.32`.
- Treatments `0` and `1`.
- One hundred rows per cell with exact event proportions equal to the original factual arm probability.

Propensity and both target arm moments equal `0.5`.

The original arithmetic arm probabilities are exactly calibrated within every cell.

| Quantity | Identity | Selected calibration |
|---|---:|---:|
| Internal surrogate NLL | 0.427744 | 0.410682 |
| Actual projected factual NLL | **0.410681** | **0.567494** |
| Actual projected Brier loss | **0.134400** | **0.139581** |
| Projected contrast range | 0.640000 | 0.532766 |

The selected temperature was approximately `1.351043`.

The synthetic treatment-swap and singleton checks were exact. Outcome-complement discrepancy was approximately `1.28×10⁻¹⁰`.

The substantive problem is the selected transformation. The internal scoring rule favors a candidate that degrades already-calibrated delivered probabilities and changes the projected contrast.

**Required fix.** Compare candidates through the complete deployed inverse transformation and moment projection using appropriately held-out data. Apply Brier and NLL guards to those deployed probabilities. Re-evaluate the post-selection calibration order and qualify the contrast-preservation claim.

### P1-04B — Genuine RMST demotion cannot always be reconstructed from the 14 metrics

**Evidence:** SB:1235–1258,1298–1304,1318–1331, S:663–680, T:389.

The training-only measurements in the original Audit #2a fixture are repaired.

A separate inconsistency remains. The production rule demotes an RMST support partition with censoring when fewer than five arm observations remain at risk at the horizon. The validator reconstructs eligibility without this count.

I constructed 160 alternating-treatment observations with two deterministic folds. Within each fold and arm, 36 observations experienced an event at `0.3`, one was censored at `0.6`, and three reached the horizon.

The local record has 40 arm observations, censoring survival `0.75`, ESS ratio `1`, and no residual support wall.

Production demotes because three observations remain at risk. The validator reconstructs eligibility and rejects the genuine demotion.

**Required fix.** Authenticate the at-risk count and censoring condition, or reconstruct them from authenticated factual and partition data. Synchronize production, theory, validation and golden-vector versioning.

### P1-05B — Adaptive two-direction screening remains uncorrected

**Evidence:** R3:2092–2100,2160–2167,2266–2301,2547–2557,3399–3429, T:610,615.

The ordinary fixed-block procedure correctly applies the two-direction multiplicity correction.

The adaptive projector selects the maximum across treatment and propensity-residual directions and returns the single-direction chi-square tail.

A deterministic in-memory replay of the production adaptive projector used 128 alternating-treatment rows, 24 Gaussian columns, a constant lower-order design and `default_rng(9)`.

| Statistic | Result |
|---|---:|
| Treatment-direction statistic | 4.407459 |
| Residual-direction statistic | 7.315082 |
| Returned tail probability | 0.006838 |
| Two-direction Bonferroni probability | 0.013676 |

The implementation crosses the `0.01` screening cutoff. The corresponding two-direction correction does not.

T:610 appropriately acknowledges adaptive dependence. The implementation and other exact multiplicity claims remain inconsistent across screening branches.

**Required fix.** Apply a consistent direction-selection correction where applicable, or explicitly remove inferential calibration claims for adaptive screening and validate a separately specified heuristic admission rule.

### P1-06B — Released-state semantic domains remain incomplete

**Evidence:** S:1392–1456,1480–1544,1737–1799,1842–1855, U:9971–9972.

The seven historical S2 validation mutations now fail. Missing required nullable fields and unknown digest versions also fail.

I additionally reproduced acceptance of:

- A propensity stacking weight of `−5`.
- An authenticated feasibility ESS of `−100`.
- An unexpected parent-level OOF diagnostic key that disappears during canonical payload construction.

The first two survive the combined full-validation and strict-digest procedure. The last yields an unchanged digest.

The newly emitted bagging ambiguity diagnostic is also absent from the canonical OOF payload at S:1786–1797.

**Required fix.** Enforce simplex, nonnegativity, admissible ESS and other semantic domains before hashing. Close nested raw schemas. Include new consequential selection diagnostics through an explicitly versioned authentication contract.

---

## 3.3 P2 — Defensive hardening and synchronization

### P2-01B — Tiny-horizon critical-value floor

SB:989 fixes the minimum scale at `10⁻¹²`.

With proportional interval width and standard errors, the Imbens–Manski critical value remained approximately `1.681477` over ordinary scales and down to `10⁻¹⁵`. At horizon `10⁻³⁰`, it became approximately `1.959964`.

Use normalized dimensionless calculations or a consistently relative guard.

### P2-02B — Stale historical golden vector

XA:123–128 asserts values inconsistent with both independently loaded historical M1j and frozen HEAD in the specified environment.

Regenerate the reference through a documented historical-source replay. Preserve the current historical comparison evidence and explain any environment dependence. Do not silently bless current outputs as a replacement historical reference.

The failing regression also contributes to the P0 candidate-acceptance blocker.

### P2-03B — Numerical and theoretical guarantees remain overstated

AC:255 accepts either optimizer success or the projected KKT check. R3:1344–1354 has a similar success-or-gradient condition. Tight tolerances alone do not establish all asserted first-order conditions.

U:4531–4536 overstates the calibration consequences of log-odds pooling. A synthetic set of three identical underconfident predictors produced unchanged pooled probabilities to `1.11×10⁻¹⁶`, with calibration slope approximately `2.5932`.

T:120,257–261 should distinguish mathematical properties of the underlying losses from guarantees about the complete adaptive fitted pipeline.

Require projected-gradient checks where exact optimization is asserted. Qualify universal calibration, finite-sample unbiasedness, minimax and exact ensemble-risk statements.

---

# 4. Iter-4 delta assessment

I reviewed the complete pipeline delta from `d0297c63` through `14895d96`. It changes three pipeline files, with 451 insertions and 93 deletions.

| Iter-4 addition | Assessment |
|---|---|
| Logit-space arm stacking | U:4525–4554,13568–13860. Positive-ridge logistic simplex objective is convex with the implemented bounded inputs. Rowwise evaluation is appropriate. Universal calibration improvement is unsupported. |
| Precision-scaled calibration ridge | AC:501–528,596–634. Effective-class-size scaling and direct slope bounds are coherent regularization choices. The specific empirical schedule requires validation. |
| DOF-tiered selection | AC:557–575. Thresholds agree with T:71. Permitted positive Brier slack means selection can worsen weighted Brier. These thresholds do not independently establish selection-adjusted statistical significance. |
| Smooth binary midpoint calibration | U:12147–12337. Well-behaved surrogate optimization. Deployment-objective discrepancy reproduced in P1-03B. |
| Post-selection Stage 4 | U:18646–18716. Occurs after alpha selection. Final projection can change delivered contrasts. Existing OOF ranking does not authenticate final deployed risk. |
| Continuous Gibbs temperature | U:4414–4468,14679–14690. Proper unscaled R-loss is used. The `4*l0/n` schedule is implemented. The claimed exact minimax interpretation is insufficiently established for dependent cross-fitted adaptive experts. |
| Unanchored binary/RMST simplex | U:14691–14704,14783–14797. Positive covariance gate and convex aggregation verified. Positive covariance alone does not establish improvement over the null predictor. |
| Binary bagging ambiguity | U:9946–9972. Finite, clipped second-order approximation. Inner-fit dependency and deployment-risk limitations remain open. |
| Direct-full and light-ridge Riesz | R3:3715–3736,3902–3956,4109–4168. Sample-size activation, selected dimension limits and nested/refit branches inspected. Outcome-adaptive residual screening remains consequential. |
| Tight intercept penalty | R3:1323–1360. Smaller intercept penalty is implemented consistently in objective and gradient. Penalization and box constraints qualify exact balance claims. |
| Small-sample propensity floor | U:12441–12449,12762,12872,13560. Adaptive arm-prevalence floor is implemented in the opt-in path. The explanatory fixed-floor comment is stale. |

The fold-local encounter and modality-presence representations are consistent with their training-split interfaces at `encounter_features.py:331,638–680`, `modality_presence.py:186–267`, and U:13143–13154.

### Conceptual overfitting assessment

I found no direct evidence that Iter-4 contains sealed-suite-specific identifiers, hidden split selection or intentional benchmark-oracle access.

The statistical risk of development-set adaptation remains material. Iter-4 introduces multiple thresholds, candidate grids, effective-size schedules and post-selection transformations. The existing development failures show that these adaptations have not established the required generalization properties.

The appropriate response is further development-only remediation under the established protocol, followed by a new independent freeze audit.

---

# 5. Independent verification matrix

| Verification activity | Result |
|---|---|
| Requested HEAD and branch tip equality | PASS |
| Final tracked/staged/untracked cleanliness | PASS |
| Historical M1j artifact commitments | 10/10 matched at historical commit |
| Current generator manifests | 2/2 matched |
| Retired generator hashes | 9/9 matched |
| External honesty commitment | PASS |
| Recorded sealed execution count | 0 |
| Production static scan | 31 files, 0 violations |
| Active `np.empty(` inventory | 0 |
| Original static-linter mutation families | Rejected |
| Additional behavioral AST mutations | **3 accepted** |
| Numeric display-rounding regression | PASS |
| Historical R5 non-blind merger replay | **48/48 verified** |
| R5 authoritative status | Correctly false |
| Standard unpinned caller custody test | PASS |
| Unhashed registry pathname custody test | **FAIL** |
| R9 authenticated artifact round trip | **FAIL** |
| Original censoring perturbation | PASS |
| Original positivity perturbation | PASS |
| Original RMST independent product | PASS |
| New RMST near-tie product | **FAIL** |
| Historical multimodal estimator comparison | PASS |
| Committed historical golden regression | **FAIL** |
| Hadamard nonlinear reversal | PASS |
| Hadamard SVD reversal | Numerical agreement |
| Discrete-support reversal | **FAIL** |
| Original five S1 mutations | 5/5 rejected |
| Original seven S2 mutations | 7/7 rejected |
| Additional semantic and missing-evidence mutations | **FAIL** |
| Four frozen digest vectors | 4/4 passed |
| Canonical five-state integration fixture | PASS |
| Singleton, duplicated, subset and permuted S3 queries | PASS |
| Physical-arm and numerical-guard fixtures | PASS |
| Beta KKT and constant-outcome fixtures | PASS |
| Sparse numeric-anchor fixture | PASS |
| Empty-validation-U fixture | PASS |
| RMST demotion reconstruction | **FAIL** |
| Adaptive two-direction screening | **FAIL** |
| Iter-4 deployed midpoint counterexample | **FAIL** |
| Synthetic development adjudicator tests | 16 cases passed |
| Committed Iter-4 development Gates 1–3 | **FAIL** |
| Full mandatory eight-probe and legacy package | Unverified |

The historical R5 merger replay used existing archived prediction artifacts, the retired-regression-only authorization path, and an in-memory output sink. Oracle rescoring, historical manifest and provenance verification passed. No retired estimator was fitted.

The five-state integration fixture exercised the actual `round9_unified()` factory with its synthetic CPU and neural-disabled test configuration at XB:3105–3189. It does not establish completion of the full production configuration's mandatory invariance suite.

---

# 6. Final Gate 3 authorization statement

| Authorization prerequisite | Status |
|---|---|
| Clean frozen commit | Satisfied |
| Preserved benchmark and retired-generator integrity | Satisfied |
| Recorded zero sealed executions | Satisfied |
| Zero open Part A P0/P1 findings | **Unsatisfied** |
| Zero open Part B P0/P1 findings | **Unsatisfied** |
| Passing development acceptance criteria | **Unsatisfied** |
| Complete authenticated R9 runner integration | **Unsatisfied** |
| Complete passing regression and invariance evidence | **Unsatisfied** |

**Final verdict — BLOCK.**

Commit `14895d96cde5c476dfd78b3c26144c9d86c2bea2` has **6 open P0 and 6 open P1 findings** under the consolidated classification in this report.

I withhold `[APPROVED: R9_SEALED_UNSEAL]`.

`adv_r9_sealed` must remain sealed at zero executions. A new clean candidate must resolve the outstanding authentication, statistical-validity, invariance and development-acceptance failures before independent re-audit.

**Astra — Independent External Scientific and Statistical Auditor**  
**Round 9 Audit #2b — Pre-Freeze Final Gate 3**  
**Disposition — NOT AUTHORIZED**