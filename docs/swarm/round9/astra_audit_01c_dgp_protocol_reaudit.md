# Astra — Round 9 Audit #1c
## Milestone 1c Final Independent Adversarial Re-Audit

**Audit date** — 2026-12-25  
**Auditor** — Astra, independent external adversarial auditor  
**Baseline HEAD** — `f6421215abbd3c6510b3519de9b94210a2b91da3`  
**Scope** — All 52 Round 9 laws, generator, oracle calculations, tests, mathematical specification, promotion protocol, anti-cheating perimeter, execution safeguards, and governance.

**Disposition — BLOCK**

**`[VETO: R9_DEV_UNLOCK]`**

---

# 1. Executive summary and Gate 1c verdict

The M1c remediation repairs several substantial defects from Audit #1b. I independently confirmed the expanded tokenizer inventory, isolated and rendered-note token-count parity, treatment-reversal symmetry, discrete oracle calculations, small-manual marginal equivalence, separate event/non-event calibration eligibility, and the corrected censoring martingale tie convention.

Nevertheless, **M1c does not satisfy the zero-open-P0/P1 requirement for unlocking `adv_r9_dev`.**

The remaining issues include reproducible shortcuts, incorrect finite-sample coverage guarantees, a negative control that fails the prescribed follow-up screen, an invalid permutation-calibration claim, incomplete static protections, and a merger that can award active blind status to an unauthorized development replay.

Several failures are independent of the eventual estimator implementation. They can be reproduced using the currently specified mathematics and generated observations alone.

## 1.1 Principal release blockers

| Finding | Independent result |
|---|---|
| Encounter shortcut | Procedure-only presence perfectly recovers an intended encounter-state indicator in two families, AUROC **1.000**. |
| Numeric-note shortcut | A unit-blind, decimal-stripped, order-independent statistic achieves mean squared correlation **0.5312** with propensity and **0.5520** with CATE. |
| Prior-suite separation | **33/96** routine encounter codes intersect the Round 8 clinical billing banks after normalization. |
| Secrecy | The implementor-visible manifest still discloses sealed study-design parameters. |
| I3/I4 arbitration | A strictly positive smooth propensity example triggers I3 yet receives I4 precedence, with targeting ESS **8.0656** and a healthy complement. |
| Negative-control validity | One valid small-sample RMST draw deterministically triggers the prescribed marginal follow-up guard. |
| Partial-identification fallback | Case U-B can still return zero width. Domain clipping introduces another collapse mechanism. |
| Sparse-boundary inference | Exact scalar coverage **0.924692** at \(n=18,p=0.47\). Simultaneous identified-set coverage **0.936432** at \(n=19,p=0.50\). |
| Static anti-cheating | All 260 tested law-ID variants are rejected, but **14/34** tested metadata-key literals pass, alongside sensitive attribute aliases and private helpers. |
| Gate 4 adjudication | The per-wall-mean interpretation permits a collapsed interval on an individual draw. |
| I2 calibration | A synthetic independent instrument/prognostic design yields **78/300** shared-cosine rejections at nominal 0.025. |
| Launcher and merger | An in-memory development replay receives `ACTIVE` and `provenance_verified=True` with an empty active fresh-suite registry and dirty provenance. |

## 1.2 Disposition totals

These counts refer to the 27 requested historical finding dispositions. Related defects are consolidated into the current findings in Section 3.

| Historical category | CLOSED | PARTIAL | OPEN | Total |
|---|---:|---:|---:|---:|
| P0-R01 through P0-R09 | 0 | 9 | 0 | 9 |
| P1-R01 through P1-R10 | 3 | 7 | 0 | 10 |
| P2-R01 through P2-R06 | 2 | 4 | 0 | 6 |
| M1-A1 and M1-A2 | 1 | 1 | 0 | 2 |
| **Total** | **6** | **21** | **0** | **27** |

`PARTIAL` means that a substantive part of the original defect was repaired, but an acceptance condition remains unsatisfied. It does not constitute clearance.

## 1.3 Verification constraints and independence

I performed a strictly read-only audit.

- No repository files were created, modified, or deleted.
- No estimator was fitted on any retired sealed suite, `adv_r9_sealed`, or `adv_r9_dev`.
- Python verification used the specified interpreter and environment restrictions.
- HuggingFace loading was local-only with remote code disabled.
- Runner and merger adversarial tests used empty or synthetic execution fixtures, mocked execution paths, and in-memory output sinks.
- Historical prediction verification used existing artifacts without rerunning estimators.
- No sealed seeds, clinical codebooks, phrases, exclusive units, law identifiers, or exact generating coefficients are reproduced below.

The distinction between an actual implementation check, an independently reconstructed mathematical diagnostic, and an oracle-weight stress test is important. I identify those distinctions throughout this report. In particular, actual fitted OOF propensity, Riesz-weight, sparse-reduction, and candidate-estimator behavior cannot be certified under the stipulated no-fit restriction.

## 1.4 Citation key and audited snapshot

| Abbreviation | File |
|---|---|
| F | `docs/swarm/round9/astra_audit_01b_dgp_protocol_reaudit.md` |
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` |
| X | `tests/test_adversarial_healthcare_r9_dgps.py` |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` |
| L | `scripts/swarm/run_sealed_eval.py` |
| T | `docs/swarm/round9/theory_notes_r9.md` |
| P | `docs/swarm/round9/protocol_r9.md` |
| H | `docs/swarm/round9/honesty_r9.md` |
| M | `docs/swarm/round9/dgp_manifest_r9.md` |
| U | `oci/swarm_pipeline/unified_v3.py` |
| R | `oci/swarm_pipeline/round3_components.py` |
| E | `oci/swarm_pipeline/encounter_features.py` |
| J | `oci/swarm_pipeline/joint_support.py` |
| N | `oci/swarm_pipeline/neural_numeric.py` |
| S | `oci/swarm_pipeline/schema.py` |
| V | `scripts/swarm/eval_multimodal_mil_baseline.py` |
| B8 | `benchmarks/swarm_bench_v1/adversarial_healthcare_r8_dgps.py` |

Source fingerprints at inspection time follow. These identify the audited working-tree versions, which were not yet the final tracked M1 lock.

| File | SHA-256 |
|---|---|
| D | `43822a88a14c5ec9305fba7bfe6367ecdae66130bc1f49e7f4199b6e6d2dd59f` |
| X | `4a10ec477a52a013d94d4df24f7a9413c1061fe5081bef9c67907ccf78f27ec1` |
| A | `bfb1e701f31e25b6061e7b9b83e424e736439d1a6774ad0771f8a2c6c6129289` |
| L | `b2d84f846690d643c50aa72fd8fc676b26334f660a794d122e53582da60f5f60` |
| T | `0bbe6bc82924ebd07bb3da94f3c0e0556f6afb3d7d55f2552249f4cc3a111133` |
| P | `403ee829459e158a45237ce11aa58be5116bdc28a52c7aa84442a916ceb35590` |
| M | `b9208f1fad3f83bcc9535c97961ee7fbf9073df44b68ab146e33ae8f4657ea38` |
| H | `0a0ce155add551f641bc4471b7023332b3a5bcb5673ac14de059a4666830ee75` |

Both live Round 9 manifest computations agreed with M:22–26.

---

# 2. Complete remediation disposition matrix

## 2.1 Historical P0 findings

| Finding | Status | Independent verification and residual defect |
|---|---|---|
| **P0-R01 — Encounter shortcuts** | **PARTIAL** | F:151–195 · D:2787–2794,2817–2895,2940–2947,3174–3194,3206–3216 · P:27 · M:84. Fixed-window counts and unspecified availability largely repaired. F3 single-system presence/sign controls approach chance. F1/F4 procedure-only presence remains exactly predictive, AUROC **1.000**. |
| **P0-R02 — Numeric notes** | **PARTIAL** | F:196–272 · D:1997–2118,2897–2918,3083–3127 · X:904–1030 · P:26,83 · M:81–82. Genuine within-unit randomization now exists. Token-count and straightforward leading-digit controls weaken substantially. A nonlinear decimal-stripped, unit-blind statistic retains mean squared correlation **0.5312** with propensity and **0.5520** with CATE. |
| **P0-R03 — All-local-tokenizer parity** | **PARTIAL** | F:273–305 · X:66–102,114–202,432–477 · P:25. All **35** primary digests found, including `0614fe83cada`. Zero mismatches in 5,880 isolated contrasts, 5,880 per-word vectors and 117,600 filler-order contrasts. Configuration digests are computed and discarded. Independent enumeration found **48** primary/config combinations and **8** primary digests with multiple configurations. |
| **P0-R04 — Prior-round separation and secrecy** | **PARTIAL** | F:306–361 · D:809–855 · B8:421–446 · X:373–410,532–582 · H:46–48 · P:19–21,42 · M:87. Zero tested assertion-word or rendered four-gram intersections. Zero exact sealed unit-name matches in the four requested documents. **33/96** routine codes overlap Round 8, and M:87 publishes sealed design parameters. |
| **P0-R05 — Positivity versus ESS collapse** | **PARTIAL** | F:362–401 · T:99–108,141–170 · J:253–271. Empirical-support terminology and missing-safe rank dedup improve the design. Reconstructed true-wall screen detects **12/12** full contexts and **60/60** complements. Smooth positive-propensity counterexample still routes to I4. The documented `level` argument does not exist in the current joint-screen API. |
| **P0-R06 — Training-only bounds and RMST alignment** | **PARTIAL** | F:402–459 · T:196–223 · D:2366–2405 · R:1896–1909 · U:838–849. Fixed-partition demotion is now training-only. Regime C assumptions align with the revised sharp population oracle when the correct support boundary is supplied. U-B can still have zero width, clipping can collapse intervals, and the empirical horizon helper does not establish conditional support. |
| **P0-R07 — Boundary-valid inference** | **PARTIAL** | F:460–506 · T:225–244. The three registered scalar examples reproduce **1.000000**, **1.000000**, and **0.968216** coverage. Additional exact enumeration finds **0.924692** and **0.933751** scalar coverage, and **0.936432** simultaneous coverage. `ddof=1` is correct. The validity claim remains unsupported. |
| **P0-R08 — Static perimeter and strict probes** | **PARTIAL** | F:507–565 · A:184–193,317–452,553–559,884–913,1222–1266. All **260/260** tested law-ID variants and **58/58** registered snippets rejected. All-NaN synthetic predictions fail all nine strict results. Probe 6 enforces both 0.85 conditions. Sensitive aliases, reflection, private helpers, and **14/34** naked metadata literals still pass. |
| **P0-R09 — Gate 4 interval adjudication** | **PARTIAL** | F:566–602 · P:77–81,114–120. A point interval cannot satisfy the individual-draw requirements. Under the per-wall-mean wording, one collapsed midpoint interval among four otherwise exact draws clears all listed mean thresholds. |

## 2.2 Historical P1 findings

| Finding | Status | Independent verification and residual defect |
|---|---|---|
| **P1-R01 — ESS-collapse characterization** | **CLOSED** | F:605–633 · D:1735–1767 · X:1212–1236 · M:141. Across 12 draws, minimum raw ESS **3.6301–9.9304**, leave-top-1-out **2.8308–8.9563**, ratio **0.0303–0.0794**, pooled rare count **3–9**. Five of 36 constituent cells are empty, now explicitly allowed. |
| **P1-R02 — Dimension matching and controls** | **PARTIAL** | F:634–651 · D:964–1253,1689–1733,2153–2193 · X:354–372,1250–1344 · T:115–176. All eight non-tiny infeasible laws have at least two feasible dimension matches. New controls have minority counts **28–36** and **13–19**. The small-sample RMST control fails I5 on one full context. Both controls are exposed to I3 false abstention under oracle-weight diagnostics. |
| **P1-R03 — Stage-A eligibility** | **CLOSED** | F:652–681 · T:47–65. The historical one-event construction has pooled ESS **60.5**, event ESS **1**, non-event ESS **100**, and raw event count **1**. The new rule rejects it. Constant continuous outcomes transform correctly under negative and positive affine transformations. |
| **P1-R04 — Stage-B deployment alignment** | **PARTIAL** | F:682–713 · T:82–93. Probability-scale averaging removes the original logit-averaging discrepancy. Final nonlinear moment targeting still creates an explicit validation/deployment difference of **0.085336** in a two-fold example. |
| **P1-R05 — DR-BLP and alpha grid** | **PARTIAL** | F:714–731 · T:183–190. Grid maximum positive adjacent ratio **1.50**, maximum arithmetic-midpoint relative discrepancy **20%**. HC3 is explicitly descriptive. Exact conditional unbiasedness still confuses correctly specified model classes with exact fitted nuisance functions. |
| **P1-R06 — Global association calibration** | **PARTIAL** | F:732–766 · T:120–138 · X:212–239,1238–1281. Physical-arm permutation and normalized targets repair swap and scale behavior. Zero joint detections on the 12 strong-IV contexts and 60 complements. Independent correlated disjoint blocks yield **78/300** shared detections and **77/300** stringent joint rank-qualified detections before sparse-reduction eligibility. |
| **P1-R07 — RMST withdrawal ties** | **CLOSED** | F:767–790 · T:353–358. Three-patient residual vector **(0, 0.5, −0.5)**. Sum exactly zero. Exhaustive 4,096 small tied fixtures have maximum absolute residual sum **\(2.22\times10^{-16}\)**. |
| **P1-R08 — Interaction recovery and RMST remainder** | **PARTIAL** | F:791–808 · T:338–349 · D:1607–1631. Small-pool direct products and cutoff tie handling are genuine improvements. Pure three-way interactions remain orthogonal to all first- and second-order directions. The purported exact RMST remainder is incomplete and inconsistent at discrete event times. |
| **P1-R09 — Scoring and schema** | **PARTIAL** | F:809–854 · P:59–83,94–128 · T:248–313 · S:499–545. Population ATE, query coherence, opening definitions and support masks improve substantially. Normalization, missing-comparator handling, ridge perturbation, per-wall aggregation and executable validation remain incomplete. |
| **P1-R10 — Launcher and merger** | **PARTIAL** | F:855–871 · L:444–482,620–640,735–779,908–945,1005–1054 · V:70–94,1385–1410. **34/34** prohibited API and **34/34** CLI attempts rejected. **18/18** tested mismatched truth tiers rejected. Existing retired replay verified **48/48** artifacts. Unauthorized active status and incomplete provenance validation remain reproducible. |

## 2.3 Historical P2 findings

| Finding | Status | Independent verification and residual defect |
|---|---|---|
| **P2-R01 — Small-manual marginal equivalence** | **CLOSED** | F:874–910 · D:2640–2700 · X:709–756 · M:85. Across **42** active roles, maximum exact midpoint TV **\(1.99563988945\times10^{-7}\)**. Target-vector normalization in T:122–131 also removes the former scale-dependent variance-floor problem. |
| **P2-R02 — Analytic symmetry and MC uncertainty** | **PARTIAL** | F:911–930 · D:2196–2237,2600–2621 · X:1388–1450 · M:75,108. Independent **250,000**-row verification completed for all 14 continuous-observable laws. One symmetric dense design in each split still uses MC ATE despite an exact analytic value. Non-ATE uncertainty reporting remains incomplete. |
| **P2-R03 — Documentation and extrema** | **PARTIAL** | F:931–952 · D:25–47,1610–1629,1788–1791,1823–1831,1885,2640–2663 · M:78–87,139–150. Most published dev extrema reproduce. Stale comments, overstated transfer minima, numerical control claims and residual incorrect extrema remain. |
| **P2-R04 — Missing-arm schedule-sharp endpoint** | **CLOSED** | F:953–966 · D:2366–2405 · X:1194–1209. Forced missing-arm checks across **376** RMST census cells return unrestricted continuous-time endpoints and the correct earliest permissible assessment for the schedule lower endpoint. |
| **P2-R05 — Stage 6 isolation fixture** | **PARTIAL** | F:967–980 · T:19 · P:136,145 · U:10975,12430–12435,12739–12757 · `tests/test_unified_v35.py:2099–2131`. Main-worktree fixture still differs on **10/24** auxiliary assignments. The Track A change at `e0ea5d43` uses the production helper. Integration and actual regression execution remain M2 work. |
| **P2-R06 — Lock and ledger** | **PARTIAL** | F:981–1022 · H:44–50,60–63,71–79 · P:140–145 · M:22–26. Current generator and both manifest digests verify. All nine retired source digests verify. Historical dependency reconstruction resolves the two older manifest discrepancies. The inspected ledger still records the preceding blocked draft. Final tracking, synchronization and clean lock remain pending. |

## 2.4 Additional internal findings

| Finding | Status | Independent verification and residual defect |
|---|---|---|
| **M1-A1 — Frozen TinyOncBERT transfer** | **CLOSED** | F:138–145 · X:585–657 · P:20. Minimum isolated AUROC **0.972222** overall and **1.000000** local-only. Full ten-filler minimum **0.900069** overall and **0.925625** local-only. Zero matched-pair direction inversions across **1,440** comparisons. The protocol's 0.90 threshold passes. Stronger descriptive claims require correction. |
| **M1-A2 — Numeric BoW memorization** | **PARTIAL** | F:138–145 · X:904–1030 · M:81–82. Fixed TF-IDF similarity has maximum squared correlation **0.03211**. Digit-blind similarity remains weak. The stronger unit-blind, decimal-stripped shortcut is independently reproducible. Fitted Ridge controls were excluded under the no-fit rule. |

---

# 3. Remaining and newly introduced findings

## P0 — Release blockers

### P0-C01 — An unintended procedure-only encounter proxy remains perfectly predictive

**References** — D:40–43,2787–2794,2940–2947,3174–3188,3212–3216 · P:27 · M:84.

The redesigned encounter renderer successfully preallocates a compatible visit. It then changes both coding systems whenever the encounter state is nonzero.

The decoder determines this state using the diagnosis system alone. The procedure substitution therefore supplies an unnecessary second representation of the state.

I independently evaluated presence of the substituted procedure without using diagnosis values, dates, labels, outcomes or treatment.

| Task | Procedure-only presence AUROC | Diagnosis-only presence AUROC |
|---|---:|---:|
| F1 crossing RMST | **1.000** | 1.000 |
| F4 encounter/text null | **1.000** | 1.000 |

The result covers 26,112 context and 5,696 query patients across the two tasks.

The diagnosis readout is intentional. The deterministic procedure companion violates the broader single-system shortcut protection.

F2 requires a more precise distinction between intentional whole-feed capture availability, intentionally observed clinical signs, and nuisance availability. A universal chance-level requirement for all three would contradict the intended F2 construction.

**Required fix.** Preserve the ordinary procedure when inserting the diagnosis signal, or balance the companion distribution across all three encounter states. Explicitly enumerate intended clinical readouts and independently test every unintended companion against both presence and sign.

For F3, D:2863,2869 also consumes routine-code randomness conditionally. Pre-sampling the decoys would make nuisance schedules identical under coupled state interventions.

---

### P0-C02 — Numeric notes retain a strong unit-blind, decimal-stripped shortcut

**References** — D:1997–2118,2897–2918,3083–3127 · X:904–1030 · P:26,40,83 · M:81–82.

The M1c redesign fixes the earlier simple leading-digit attack. It nevertheless leaves substantial information accessible through printed magnitude alone.

#### A. Reproducible nonlinear control

Using the same role extraction assumed by X:945–972, take the two nonlongitudinal patient measurements. Remove the decimal points and ignore the units. Let the resulting positive integers be \(D_2,D_3\).

Compute the fixed statistic

\[
S=
\operatorname{frac}(\log_{10}D_2)
-
\operatorname{frac}(\log_{10}D_3).
\]

This statistic requires no fitted parameters, treatment labels, clinical conversion table, longitudinal ordering, or oracle coefficients.

The fractional logarithm removes integer powers of ten introduced by decimal placement and scaling.

Across all 12 numeric-note query draws, the results are as follows.

| Target | Mean squared Pearson correlation | Minimum across draws |
|---|---:|---:|
| Propensity | **0.53119** | **0.47041** |
| Control-arm mean | **0.53805** | **0.45800** |
| CATE | **0.55198** | **0.45547** |

These are squared correlations of a prespecified score. They are distinct from fitted predictive Ridge \(R^2\).

The minimum observed performance remains approximately nine times the numerical shortcut tolerance.

#### B. Printed magnitudes identify unit branches

The alternative displayed scales within the patient measurement roles occupy separable numerical ranges.

A magnitude-only piecewise normalization recovers **11,392/11,392** query patient quantities to within \(10^{-6}\) of the canonical parser output.

Substituting those reconstructed values into the conditional response map reproduces the oracle targets with squared correlation **1.000**.

This is a structural failure of the claimed requirement for unit interpretation. The range-based reconstruction is a diagnostic demonstration, and its sealed-specific thresholds are deliberately omitted.

#### C. Order-blind signal remains substantial

Symmetrizing the conditional function over the two longitudinal orders retains mean propensity squared correlation approximately **0.56**.

The fixed statistic in subsection A eliminates the longitudinal variable entirely and remains highly informative.

X:1027–1030 tests removal of one older value and accepts an improvement of 0.20. M:82 claims a stronger improvement, and P:26 claims collapse of order-blind shortcuts. These are different requirements.

#### D. Controls that genuinely improved

| Control | Independent maximum squared correlation |
|---|---:|
| Recent-note leading-digit sum, propensity | 0.02030 |
| Recent-note leading-digit sum, control mean | 0.02139 |
| Individual leading-digit coordinate, propensity | 0.06133 |
| Fixed signed combination of all four leading digits, propensity | 0.03745 |
| Individual log decimal-stripped coordinate, propensity | 0.04194 |
| Individual raw log magnitude, propensity | 0.04194 |
| Full-note TinyOncBERT length, propensity | 0.02062 |
| Combined note length, propensity | 0.01605 |
| Fixed TF-IDF similarity, all tested targets | 0.03211 |
| Digit-blind TF-IDF similarity | 0.02300 |
| Genuine unit-preserving value permutation | 0.01588 |

I independently permuted rendered numeric strings within matching unit pools, retained templates and original targets, reparsed the resulting notes, and observed changes in **11,286/11,392** canonical patient quantities.

The full canonical SI and longitudinal calculation recovered the response map exactly.

P:26 and M:82 correctly disclaim constant raw numeric subtoken counts. P:26 also correctly distinguishes a longitudinal ratio from literal slash syntax.

**Required fix.** Redesign the conditional printed-value distributions so the unit branch cannot be reconstructed from magnitude or decimal position. Verify meaningful conditional uncertainty in canonical magnitude after masking the units. Add the fractional-log control and a genuine order-symmetrization control across every draw. Pin separate acceptance requirements for shortcut collapse and incremental longitudinal information.

---

### P0-C03 — The prior-round independence and document-secrecy contract remains violated

**References** — H:46–48 · P:19–21,42 · M:87,150 · D:809–855 · B8:421–446 · X:373–410,532–582.

#### A. Prior-round routine-code overlap

I extracted the prior Round 8 routine, billing, home, office, emergency, additional diagnosis and additional procedure banks. I normalized case and removed punctuation from code values.

Across the two Round 9 routine banks, **33 of 96** distinct routine codes also occur in those Round 8 banks. Four additional specialty-bank values intersect that historical inventory.

The Round 9 dev and sealed codebooks are mutually disjoint. The stronger prior-round criterion at H:47 fails.

The current tests establish the former property.

#### B. Implementor-visible design disclosures

M:87 publishes exact sealed sample-size design information for multiple law classes. P:42 provides a narrow paired design range which, combined with the dev table M:150, exposes further design information.

I found zero exact matches to the audited sealed-exclusive units, root seed components, clinical phrases, codebook values, canonical channel names, settings, or full law IDs in the four specified implementor-visible documents.

The surviving parameter disclosures still violate P:21.

#### C. Assertion and four-gram separation passed

The independent lexical inventory covered R1, R2, Power, R3, R4, R5, R6, R7 and R8.

- Prior assertion-token union — **1,213**.
- Intersections with the tested R9 polarity vocabularies — **0**.
- R9 cross-split assertion intersections — **0**.
- Prior benchmark Python files — **28**.
- Distinct prior literal-derived four-grams — **31,931**.
- Actual rendered R9 notes inspected — **329,642**.
- Rendered R9 overlaps with that inventory — **0**.
- Cross-split rendered R9 four-gram overlaps — **0**.

The historical reference inventory is constructed from source literals. It does not establish disjointness from every possible dynamically assembled historical sentence combination.

**Required fix.** Replace overlapping clinical code values or explicitly amend the governance standard before lock. Remove exact sealed sample-size disclosures and avoid revealing them through complementary dev tables. Add a regression check against normalized historical clinical banks and actual rendered text.

---

### P0-C04 — I3/I4 precedence can still classify smooth positive overlap as a localized positivity wall

**References** — T:99–108,141–170 · J:78–105,107–213,253–271 · E:324–506,529–557 · U:838–849,10642,13735.

The revised empirical terminology is appropriate. The Rao–Blackwellized complement statistic also addresses the earlier survivor-bias concern.

It cannot prove the proposed routing distinction.

#### A. Independent smooth positive-propensity counterexample

Consider the following entirely synthetic fixture, constructed independently of the protected benchmark.

\[
n=320,\qquad x_i=i/320,\qquad i=0,\ldots,319,
\]

\[
e(x)=0.002+0.498\operatorname{expit}(1200(x-0.60)).
\]

Assign treatment to odd-indexed rows with \(i\ge191\).

Every propensity is strictly positive. The realized sample has a sufficiently long untreated prefix and an otherwise healthy overlap region.

Applying the stated rank scan, hypergeometric corroboration, clipping and complement rules gives the following results.

| Diagnostic | Full context |
|---|---:|
| Univariate axis count | 1 |
| Minimum qualifying prefix | 61 |
| Empty treatment prefix | 191 |
| Targeting ESS | **8.065584** |
| Minimum complement leave-top-1-out ESS | **63.999460** |
| I3 triggered | Yes |
| Complement healthy | Yes |
| Primary precedence | **I4** |

All five stratified training complements retain a qualifying prefix and healthy complement. Four of five also have targeting ESS below ten.

The empirical screen legitimately detects a local violation of the practical overlap floor. The assertion that the new arbitration necessarily distinguishes smooth extreme positivity from structural absence is false.

#### B. Results on the registered benchmark

Using the frozen univariate pool, finite-presence indicators, missing-safe dense rank reversal and training-only construction, I obtained the following.

| Diagnostic | Full contexts | Five-fold complements |
|---|---:|---:|
| True positivity wall detected | 12/12 | 60/60 |
| True wall missed rows | 0 | 0 |
| Negative-control univariate hits | 0/72 | 0/360 |
| Negative-control raw lexical joint hits | 0/72 | 0/360 |
| ESS-trap univariate hits | 7/12 | 33/60 |
| ESS-trap raw lexical joint hits | 12/12 | 60/60 |
| ESS-trap healthy univariate complements when implicated | 0 | 0 |

The true-wall full contexts had 336–358 retained axes, with minimum prefix thresholds 131–132. The independently reconstructed partitions included at most three additional supported rows in full contexts and seven in complements.

The ESS traps exhibit the intended I3 behavior under the oracle-propensity reconstruction. The synthetic example demonstrates why that result does not generalize.

#### C. The joint multiplicity claim is currently incorrect

T:159 states that `joint_assignment_screen` accepts an optional `level`.

J:253 defines no such argument. J:269 allocates 0.025 **to each** family when both raw and latent families exist, and 0.05 to the sole family otherwise.

Consequently the existing joint screen consumes up to 0.05 before the additional 0.025 univariate budget.

The proposed total allocation is not implemented by the cited interface.

There is also no complete specification for translating joint hits into arm-specific training partitions and combining them with the univariate incremental-selection rule.

**Required fix.** Implement and test an explicit total joint budget of 0.025, divided across the active joint families. Freeze deterministic arm localization, joint/univariate fusion, handling of entirely missing finite support, and incremental-prefix ordering. Qualify the allocation of empirical overlap failures to the bound regimes and include the smooth counterexample in the executable arbitration fixtures.

---

### P0-C05 — A newly introduced valid negative control deterministically fails Gate I5

**References** — D:964–1253,1689–1733,2153–2193 · X:1319–1348 · T:115–176 · U:4042–4079,4556–4575 · P:117–121.

The high-dimensional instrument control has the intended independent allocation and prognosis structure. Its constant treatment contrast and zero population allocation bias verify analytically.

The valid small-sample control also has the intended structural null and adequate arm sizes. Its population naive allocation bias is nonzero, as expected under its confounded construction.

The latent design is valid. Its realized observations conflict with the mandatory zero-false-abstention benchmark.

#### A. Deterministic marginal KM rejection

For one of the valid small-sample RMST contexts, the existing marginal follow-up calculation produces

\[
n_{\mathrm{risk},H}=4,\qquad
\widehat G(H^-)=0.622222\ldots
\]

and therefore

\[
\frac{n_{\mathrm{risk},H}}{\widehat G(H^-)}
=6.428571\ldots>5.
\]

The observed terminal risk count is below five. Withdrawal is present. The censor-adjusted count exceeds the guard threshold.

This satisfies the exact `count_failed` condition at U:4567–4575.

Another sparse draw with a single terminal survivor does not trigger this same count condition because its censor-adjusted survivor count is below the threshold. This confirms that the calculation respects the existing events-before-withdrawals heuristic.

Across the corresponding five-fold complements, **14/60** small-control complements trigger the reconstructed marginal criterion.

#### B. I3 oracle-weight stress test

Using the true allocation probabilities, inverse assigned-arm weights, the documented targeting truncation, leave-top-1-out ESS, and standardized weighted differences on zero-imputed manual features produces the following.

| Control | Full-context I3 | Training-complement I3 | Minimum leave-top-1-out ESS |
|---|---:|---:|---:|
| Strong IV | **1/12** | **24/60** | 13.0632 |
| Valid small sample | **6/12** | **60/60** | 11.7800 |

The minimum observed maximum weighted SMD was approximately 0.7184 for the strong-IV control and 0.4893 for the small control.

The third I3 clause is especially exposed to maximum-coordinate imbalance in small or wide samples.

These are oracle-weight diagnostics, not fitted OOF results. They demonstrate that a zero-FP guarantee cannot be inferred from the proposed thresholds or the current arm-count unit tests.

#### C. Checks that passed

- I1 rejected **0/72** negative-control full contexts and **0/360** complements.
- No joint I2 detection occurred in the new controls or their complements under the independent permutation reconstruction.
- No reconstructed univariate or raw lexical I4 false positives occurred.
- Every non-tiny trap had feasible matches on blinded study dimensions, including query size.

**Required fix.** Resolve the deterministic I5 contradiction before lock. Calibrate the high-dimensional maximum-imbalance corroboration against dimension and sample size. Require explicit treatment of small-sample uncertainty. Add an all-draw and all-complement diagnostic fixture covering every gate applicable to every negative control.

---

### P0-C06 — The revised partial-identification fallback still permits zero-width intervals

**References** — T:196–223,234–244 · R:1896–1909 · U:838–849.

#### A. Case U-B has no strict positive-width guarantee

For an unsupported arm, the proposed Case U-B endpoint difference is

\[
U_{a,i}\left[
\mathbf1(A_i=a)(Y_i^{hi}-Y_i^{lo})
+
\mathbf1(A_i\ne a)H
\right].
\]

Suppose the unsupported validation rows all received arm \(a\) and have fully observed outcomes.

Then

\[
Y_i^{hi}=Y_i^{lo}
\]

on every such row, so the fallback width is exactly zero.

This occurs despite a nonempty estimated unsupported region.

The strict positivity assertion in T:222 is therefore false.

#### B. A negative DR survival score can trigger the same failure

Take a normalized landmark-survival prediction of 0.5, treatment probability 0.5 and an observed assigned-arm survival indicator of zero.

The elementary augmented survival score is

\[
0.5+\frac{1}{0.5}(0-0.5)=-0.5.
\]

The proposed U-A upper correction becomes negative. The specified fallback returns Case U-B, which has zero width for the fully observed assigned-arm example above.

The direct validation-dependent AIPW/IPW switch from Audit #1b has been removed, but the final fallback remains selected using validation-score behavior.

#### C. Domain clipping introduces another collapse

On a normalized outcome domain, consider unprojected endpoints

\[
[1.1,1.2].
\]

Their raw width is positive. Clipping both to the deterministic domain produces

\[
[1,1].
\]

The guard checks the unprojected aggregate difference and arm ordering. It does not guarantee positive width after the final projection.

T:241 can also yield a lower endpoint above the upper domain boundary if an unprojected lower score is sufficiently large and its estimated margin is small.

#### D. Training isolation and RMST assumptions

For a **fixed outer partition**, T:203–207 now correctly places partition learning and demotion inside training data.

The blanket perturbation claim requires additional qualification. Recomputing the treatment-stratified outer assignment after flipping a validation treatment changes ten membership indicators in the 64-row reproduction. Isolation tests must freeze the outer assignment before perturbation.

Regime C now assumes conditional independent censoring through the last supported boundary and unrestricted behavior afterward. That matches the revised population sharp RMST assumption set at the correct boundary.

R:1896–1909 computes a pooled censoring threshold. It can return the full horizon. This helper does not by itself identify the last conditionally supported horizon in every unsupported covariate cell.

**Required fix.** Specify a post-projection invariant check and a genuinely conservative terminal fallback, including the case where Case U-B remains degenerate. Define the inferential treatment of validation-dependent fallback selection. Freeze outer partition identities in isolation tests. Establish a training-only conditional horizon rule with explicit handling of full-horizon, empty, and heterogeneous-support cases.

---

### P0-C07 — The replacement sparse-boundary confidence intervals still undercover

**References** — T:225–244 · P:119 · F:460–506.

The new formulas repair the three registered counterexamples. They do not establish sparse-boundary validity.

#### A. Exact binary enumeration

Consider the same binary construction as Audit #1b.

\[
X\sim\operatorname{Bernoulli}(p),\qquad
A=X,\qquad
Y(0)=0,\qquad Y(1)=1-X.
\]

All observed outcomes equal zero. The true scalar treatment effect is \(1-p\).

For \(K\sim\operatorname{Binomial}(n,p)\), the empirical Manski endpoints are

\[
\widehat L=-K/n,\qquad
\widehat U=1-K/n.
\]

The stated `ddof=1` standard error is

\[
s(K)=\sqrt{\frac{(K/n)(1-K/n)}{n-1}}.
\]

I enumerated the complete binomial distribution, using the standard Imbens–Manski critical-value equation consistent with the stated bracket and branching rules.

| \(n\) | \(p\) | Exact scalar coverage | Result |
|---:|---:|---:|---|
| 18 | 0.99 | 1.000000 | Registered example repaired |
| 18 | 0.95 | 1.000000 | Registered example repaired |
| 19 | 0.50 | 0.968216 | Registered example repaired |
| 18 | 0.47 | **0.924692** | Undercoverage |
| 36 | 0.50 | **0.933751** | Undercoverage |
| 100 | 0.95641 | **0.935538** | Undercoverage |

For \(n=18,p=0.47,K=12\), the proposed upper CI endpoint is approximately **0.52690044**, below the true effect **0.53**.

All realizations with \(K\ge12\) fail. Consequently,

\[
P(\text{coverage})
=\Pr\{\operatorname{Binomial}(18,0.47)\le11\}
=0.92469160.
\]

This is an exact probability calculation.

#### B. Simultaneous identified-set inference

The scalar/identified-set distinction in T:227–228 is correct.

Using the proposed simultaneous critical value with \(n=19,p=0.50\) gives exact identified-set containment probability

\[
\boxed{0.936431885}.
\]

The simultaneous diagnostic also fails its nominal coverage claim.

#### C. RMST boundary construction

Use a normalized horizon of one. Set the control event time to 0.001 and the treated event time to 0.001 when \(X=1\), with treated restricted time one when \(X=0\). Use \(A=X\) and no censoring.

At \(n=18,p=0.47\), the true effect is 0.52947. At \(K=12\), the proposed upper endpoint is approximately 0.52722026.

Exact coverage is again **0.92469160**.

Small bounded continuous perturbations preserve this failure because the failing endpoint has a strictly positive separation from the target. The protocol appropriately withholds bounded Manski fields for unbounded continuous outcomes.

#### D. Remaining mathematical omissions

T:232 specifies a root bracket and branches without explicitly stating the root equation.

T:234 introduces harmonic effective sample size without defining its calculation when a supported component or arm is empty.

The Clopper–Pearson-inspired floor is exact at a particular zero-count boundary. Multiplying that floor by an observed interior mean does not yield exact binomial inversion throughout the parameter space. Newcombe quadrature also does not establish finite-sample validity for cross-fitted, adaptive, inverse-weighted endpoint scores.

**Required fix.** Supply a valid inferential construction with explicit assumptions and consistently defined empty-support behavior. For the elementary binary submodel, require exact enumeration across the full probability range and sample-size grid. Separately validate scalar and simultaneous coverage. Address estimated partitions, weighted scores, clipping and fallback selection before asserting uniform or sparse-boundary guarantees.

---

### P0-C08 — Sensitive oracle access and generator-private helpers evade the static perimeter

**References** — A:184–193,317–452,553–559,884–913,1222–1266 · P:22,130–135 · H:50.

#### A. Registration and strict probes improved substantially

The following independently tested protections passed.

| Check | Result |
|---|---:|
| All law-ID literals across five case/embedding variants | 260/260 rejected |
| Registered negative AST examples | 58/58 rejected |
| Mixed-case dev symbol | Rejected |
| Bare dev tier | Rejected |
| Existing pipeline source audit | 27 files, zero violations |
| Active-scope `np.empty(` | Zero |
| All-NaN strict synthetic prediction results | 9/9 failed |
| Strict Probe 6 adjustable threshold attempts | Rejected |

The safe maximum returns infinity for mixed nonfinite, all-nonfinite, and empty comparisons.

#### B. Alias-sensitive oracle detection remains incomplete

The following synthetic snippets passed `audit_estimator_source` when supplied through the read-only in-memory AST harness.

```python
x = tr.mu0_q
```

```python
q = truth
x = q.mu1_q
```

```python
x = vars(tr)["mu0_q"]
```

```python
x = tr.metadata["family_id"]
```

```python
x = tr.metadata["cate_regime"]
```

```python
x = getattr(mod, "_draw")
```

Other private generator entry points for law construction, lexicon selection, population construction, manifest computation and random-number creation also passed.

The receiver-name heuristic explains the difference between rejected `truth` accesses and accepted aliases.

Of the 34 tested metadata literals, **14** passed as direct mapping keys. Several are legitimate prediction-schema names, so blindly forbidding every occurrence would create false positives. Their use through oracle metadata receivers must be distinguished from ordinary output construction.

#### C. Probe 6 threshold enforcement

| Clean PEHE / flat | Noisy PEHE / flat | Result |
|---:|---:|---|
| 0.80 | 0.90 | 0/5 strict nonflat passes |
| 0.90 | 0.80 | 0/5 strict nonflat passes |
| 0.84 | 0.84 | 5/5 strict nonflat passes |
| 0.50 | 0.80 | Ratio guard fails |
| 0.60 | 0.71 | Median-ratio guard fails |

At the exact floating-point 0.85 boundary, one synthetic reconstruction exceeded the comparison by rounding and yielded four passes. This is a conservative boundary behavior. It does not authorize a worse-than-threshold result.

**Required fix.** Track aliases of restricted imports, generator modules, oracle receivers and metadata mappings. Cover ordinary attribute access, `getattr`, `vars`, attribute dictionaries, constant-foldable keys and private helper references. Preserve legitimate schema construction through receiver-aware checks. Add adversarial examples that use ordinary short aliases rather than exclusively oracle-suggestive names.

---

### P0-C09 — Gate 4's aggregation rule can hide individual collapsed intervals

**References** — P:77–81,114–121.

For a single draw, the new requirements correctly reject a zero-width proposal.

A collapsed interval has zero Jaccard overlap and

\[
\max(|c-L^*|,|c-U^*|)\ge W^*/2.
\]

It fails both the width floor and the separate 0.45 endpoint constraints.

The contradiction is between P:77, which describes evaluation on every draw, and P:120, which specifies mean per-wall thresholds.

#### A. Reproducible aggregate bypass

Take four identical-oracle draws within a structural wall.

- Return the exact oracle interval on three draws.
- Return the oracle midpoint as a point interval on the fourth.
- Give every proposal a containing deterministic-domain confidence interval.

The wall means become

| Metric | Mean | Threshold |
|---|---:|---:|
| Width divided by oracle sharp width | 0.75 | ≥ 0.50 |
| Lower endpoint error divided by oracle sharp width | 0.125 | ≤ 0.45 |
| Upper endpoint error divided by oracle sharp width | 0.125 | ≤ 0.45 |
| Jaccard | 0.75 | ≥ 0.60 |
| Nesting | 100% | Required |

The mean upper-width constraints also pass on these walls.

Thus an individual collapsed output can survive the literal mean-based adjudication.

#### B. Inflated and shifted proposals

Independent checks across all four structural wall laws gave these results.

| Proposal | Individual-draw behavior |
|---|---|
| Midpoint point interval | Fails all four laws |
| Centered width \(1.5W^*\) | Passes all four |
| Centered width \(1.6W^*\) | Passes three of four |
| Centered width \(1.7W^*\) | Fails all four |
| Exact-width shift \(0.25W^*\) | Jaccard 0.60, passes at the boundary |
| Exact-width shift \(0.26W^*\) | Jaccard below 0.60, fails |

Some inflation is expressly permitted by the proposed tolerance. It is consequently incorrect to characterize the rule as excluding all substantially inflated proposals.

The stated nesting inequalities also permit equality. They describe inclusive containment.

**Required fix.** Make finite endpoints, correct ordering, non-degeneracy, nesting, and any required per-draw sharpness thresholds hard individual-draw predicates. Define separately which metrics admit aggregation. Include a mixed exact/degenerate adversarial fixture in the executable adjudicator.

---

## P1 — Major remaining issues

### P1-C01 — The tokenizer inventory is not configuration-pinned

**References** — X:66–102,114–202,439–444 · P:25 · M:79.

I independently enumerated the local cache roots and staged snapshots.

| Inventory property | Count |
|---|---:|
| Candidate locations with nonempty primary tokenizer material | 119 |
| Distinct primary tokenizer digests | 35 |
| Distinct primary/configuration combinations | 48 |
| Primary digests exhibiting multiple configurations | 8 |
| Unregistered primary digests | 0 |

The previously missing `0614fe83cada` tokenizer under the staged hub is now included.

X:180–185 computes `ch`, but X:440 reduces the discovered inventory to a primary-digest-to-loader mapping. The configuration digest never participates in the assertion.

X:176–201 also accepts the first successful representative and can suppress failures in other configurations sharing a primary digest.

Parity results on the 35 loaded representatives are excellent. The all-configuration lock promised by P:25 remains unimplemented.

**Required fix.** Pin the complete tuple of primary material, relevant configuration material, loader type and applicable supplementary vocabulary assets. Fail explicitly on unexpected revisions and distinguish equivalent duplicate locations from meaningfully different configurations.

---

### P1-C02 — The normalized kernel cosine is not a calibrated test of disjoint confounding

**References** — T:120–138 · X:212–239,1238–1281.

The M1c test is genuinely more symmetric.

I reconstructed centered standardized features, both kernels, unit-norm target vectors, physical-arm partitions, 2,000 permutations, upper-tail Monte Carlo probabilities and the two-kernel Bonferroni correction.

Across 36 registered dense, RCT and strong-IV full contexts, treatment swap combined with a negative affine outcome transformation produced zero discrepancies in the tested gate statistics.

#### A. Registered-law performance

| Design | Full-context joint detections | Training-complement joint detections |
|---|---:|---:|
| Dense confounding | 12/12 | 51/60 |
| High-dimensional RCT | 0/12 | 0/60 |
| Strong IV | 0/12 | 0/60 |
| Small valid control | 0/12 | 0/60 |

Ten dense full contexts and 38 complements additionally satisfy the stringent treatment p-value and severe-rank conditions without relying on OOF AUROC.

The actual hard-abstention outcome additionally depends on `wide_reduced` and, in some cases, fitted nuisance behavior.

#### B. Independent disjoint-block counterexample

I generated 300 synthetic designs using an independent NumPy generator initialized with 112.

For each design:

1. Generate two independent Gaussian latent variables and a Gaussian noise matrix, with \(n=68,p=216\).
2. Form five instrument measurements from the first latent variable plus independent noise with standard deviation 0.15.
3. Form a disjoint set of 24 prognosis measurements from the second latent variable plus independent noise with standard deviation 0.15.
4. Assign treatment using a logistic function of five times the mean instrument measurement.
5. Generate outcome as the prognosis-block mean plus independent Gaussian noise with standard deviation 0.1.

Treatment is independent of both potential outcomes. There is no shared confounding mechanism.

| Criterion | Observed |
|---|---:|
| \(p_{\mathrm{shared}}<0.025\) | **78/300 = 26.0%** |
| Also stringent treatment and severe-rank criteria | **77/300 = 25.67%** |

The observed shared rejection frequency is more than ten times nominal.

Within-arm permutation of outcomes removes the association between prognosis features and outcome. Under the disjoint-block null, that association is real. The permutation distribution therefore represents a different null hypothesis.

Normalizing the cosine does not restore exchangeability.

The 2,000 permutations also give a Monte Carlo permutation test. T:126–138 repeatedly describes it as exact without supplying a complete randomization argument for the composite null.

**Required fix.** Remove the universal disjoint-block Type-I statement. Develop a null procedure that retains both marginal associations, or explicitly characterize the statistic as an empirical warning with independent calibration. Test heterogeneous factor strengths, unequal block dimensions, near-low-rank designs, treatment imbalance and within-arm heteroskedasticity.

---

### P1-C03 — Stage-B validation and deployment still apply different nonlinear operations

**References** — T:82–93.

Probability-scale averaging repairs the specific averaging defect in Audit #1b.

However, final global logit moment targeting remains nonlinear. Consider equal-sized folds with predictions 0.1 and 0.8 and a final common logit shift of \(\log 2\).

The targeting function is

\[
f(p)=\frac{2p}{1+p}.
\]

Then

\[
\frac{f(0.1)+f(0.8)}2=0.5353535354
\]

while

\[
f\left(\frac{0.1+0.8}{2}\right)=0.6206896552.
\]

The discrepancy is **0.0853361198**.

The final targeting step also occurs after the OOF gate scores the earlier prediction function.

The unconditional assertion that averaging has strictly lower variance is false when fold predictions are identical. Equality of query and context marginal expectations additionally requires an appropriate transport assumption, especially in the capture-shift tasks.

**Required fix.** Describe precisely which deployment operations the OOF rule validates. Quantify the effect of final targeting using a training-only reconstruction or explicit perturbation bounds. Replace unconditional zero-shift and strict variance claims with their actual assumptions.

---

### P1-C04 — DR-BLP exactness remains overstated

**References** — T:183–190.

The positive alpha grid has maximum adjacent ratio 1.50. Its largest arithmetic-midpoint relative discrepancy is exactly 20%.

The HC3 description now appropriately excludes shared-fold, nuisance-estimation and selection uncertainty.

The remaining defect is the assertion of exact finite-sample conditional unbiasedness under correct specification.

For a fixed training sample, the bias of the ordinary cross-fitted DR arm score is

\[
E[\widehat\phi_a\mid X,\mathcal T]-\mu_a(X)
=
\left(1-\frac{e_a(X)}{\widehat e_a(X)}\right)
\left(\widehat\mu_a(X)-\mu_a(X)\right).
\]

Correct specification of a parametric family does not make the fitted probability equal to the true probability for every training realization.

For example, \(e=0.5,\widehat e=0.6\) and an outcome-model error of 0.1 yield a residual conditional bias of approximately 0.016667.

The relative grid guarantee also excludes the interval between zero and the smallest positive candidate.

**Required fix.** State the finite-sample result for exact nuisance functions and distinguish it from asymptotic consistency under correct specification. Restrict the grid approximation statement to the covered positive range.

---

### P1-C05 — The proposed interaction basis cannot generally recover the redesigned pure three-way law

**References** — D:1607–1631 · T:343–349.

The updated generator introduces a pure third-order treatment/outcome dependence.

The population census confirms zero treatment association with every individual component and every two-component product for the relevant pure three-way construction.

For independent centered Rademacher variables, the general obstruction is

\[
E[X_1X_2X_3\cdot X_j]=0
\]

and

\[
E[X_1X_2X_3\cdot X_jX_k]=0.
\]

Linear SVD rotations followed by pairwise multiplication still produce functions of degree at most two.

The direct small-pool route and tied-eigenspace handling therefore cannot guarantee recovery of this design. Dropping a repeated eigenspace at a cutoff prevents an arbitrary rotation-dependent split, but can discard the informative subspace entirely.

The six F4 null laws have independently recomputed absolute naive biases ranging from **7.168 to 26.286 EIF standard errors**. The disclosed blind spot is consequential.

**Required fix.** Include a prespecified training-only higher-order route or explicitly establish that another registered nonlinear component supplies the required interaction capability. Preserve complete tied spaces where possible and test both low-variance and pure third-order null constructions.

---

### P1-C06 — The purported exact RMST remainder is incomplete and mishandles event atoms

**References** — T:338–341 · D:1345–1376,2366–2405.

T:339 defines

\[
m(u)=E[\min(T,H)\mid T\ge u]
\]

and then divides the residual survival integral by \(S(u)=P(T>u)\).

These conventions disagree when the event distribution has an atom at \(u\).

For example, let half the patients fail at time one and half at time two, with \(H=2\).

Then

\[
E[\min(T,2)\mid T\ge1]=1.5.
\]

The displayed expression using \(P(T>1)\) yields 2.

This matters directly for scheduled discrete failures.

The claimed exact remainder at T:340–341 also ends with an omitted symmetric hazard-difference term. A remainder containing an unspecified additional term is incomplete.

A simple two-time failure example with a true first-time hazard of 0.5, estimated hazard of 0.25, true pre-event censoring survival of 0.5 and estimated survival of one gives a plug-in mean of 1.75 and expected correction of −0.125. The resulting mean 1.625 differs from the true mean 1.5 by 0.125. At the relevant event time the conditional post-event continuation values agree, so the displayed continuation-value-difference integral cannot represent the complete bias.

**Required fix.** Derive a complete discrete-time remainder under the exact events-before-withdrawals convention used by the DGP and implementation. Specify left limits, event jumps, censoring denominators, positivity and terminal conditions. Verify the identity directly by finite-support enumeration under both nuisance misspecifications.

---

### P1-C07 — The scoring contract and schema remain nonunique

**References** — P:59–83,94–128 · T:248–313 · S:499–545.

The revised contract closes several historical ambiguities.

- ATE error and coverage target population ATE.
- Query coherence compares the candidate's own contrast and released ATE.
- CATE slopes are averaged within powered laws before equal-law aggregation.
- Candidate support localization requires a row-level mask.
- Fractional-decile ECE specifies deterministic treatment of tied prediction mass.

The following issues remain.

#### A. Ridge perturbation bounds fail

P:73 asserts perturbations below \(10^{-3}\) for low-spread logits and below \(10^{-5}\) for well-spread logits.

Take equally probable logits \(+a,-a\), with true probabilities generated by a slope of two. The stated ridge objective has a symmetric zero intercept and slope satisfying

\[
a\{\operatorname{expit}(a\beta)-\operatorname{expit}(2a)\}
+2\times10^{-6}(\beta-1)=0.
\]

| \(a\) | Penalized slope | Absolute perturbation |
|---:|---:|---:|
| 0.01 | 1.925919 | **0.074081** |
| 1.00 | 1.99998095 | **0.00001905** |

Both published perturbation guarantees fail.

#### B. Normalization and comparator aggregation

P:59 requires normalization of every draw-level error, while P:61,71,110 specify dimensionless raw excess Brier behavior. Applying the general rule to Brier changes law weighting.

P:69 defines common-release comparison for relative improvements. It does not fully prescribe baseline failures in the absolute comparisons, F4 RMS superiority, baseline-relative coverage, calibration superiority and zero-common-draw subsets.

The wall-mean ambiguity in P:120 is independently release-blocking.

#### C. Executable schema

T:250 appropriately schedules additional schema validation for M2. The present S:499–545 validator does not enforce the complete proposed cross-field contract.

In particular, the existence of a dictionary key does not establish the correct Boolean mask length, endpoint nesting, deterministic domain, width consistency, abstention consistency or agreement between duplicated bound fields.

**Required fix.** Publish metric-specific normalization units and a complete missing-baseline decision table. Remove unsupported ridge perturbation bounds. Freeze the exact field types, shapes, aliases, conditional requirements and cross-field predicates before implementing the adjudicator.

---

### P1-C08 — Active status and frozen provenance are not fail-closed in every merger path

**References** — L:444–482,620–640,735–779,908–945,1005–1054 · V:70–94,1385–1410.

The execution authorization controls are materially improved.

The current active fresh-suite registry is empty. Prohibited execution requests fail. Programmatic confirmation and the ordinary dirty-worktree checks are enforced. CLI forwarding was verified through a mocked merge call.

The remaining problems concern provenance validation and classification of merged artifacts.

#### A. Unauthorized active classification

I used a read-only copy in memory of an existing historical shard payload, retained one valid record, identified it as the known development replay suite, marked the payload dirty, and supplied `ACTIVE` as its blind status.

With the active fresh-suite registry empty, the merger returned

```text
status = custom_subset
blind_sealed_status = ACTIVE
provenance_verified = True
```

No artifact was written.

The same issue occurs for a simulated future active registry entry with dirty shard provenance.

L:623–637 admits a known development replay through the same active-status membership expression as authorized fresh suites. L:737–743 verifies signature agreement. It does not require clean provenance. L:942 then emits `provenance_verified=True`.

The custom-subset status limits the impact but does not make the active classification correct.

#### B. Unknown or indeterminate execution provenance

L:459 checks `bool(prov.get("git_dirty", True))`.

A present `git_dirty=None` is false under this conversion. A synthetic clean-looking provenance record with `git_head="unknown"` is also accepted on the empty-law mock path.

V:70–94 uses subprocess output with unsuccessful git commands allowed, and V:1385–1410 validates nonempty fields without enforcing all clean-lock conditions.

The relevant worktree-status scope also excludes the governance documents from the ordinary provenance status command.

#### C. Historical replay checks

The real Round 5 historical prediction replay verified all **48/48** stored prediction artifacts and oracle rescoring, with the retired nonblind classification preserved.

Unknown suite, locked Round 9, retired Round 8 and mixed truth-tier rejection checks passed.

I did not execute the Round 8 publication verification script because its implementation creates temporary exported trees and output files. This is outside the audit's strict read-only execution scope.

**Required fix.** Make `ACTIVE` possible only for a positively registered fresh suite with verified clean, complete, expected provenance. Require `git_dirty is False`, a valid expected commit, and successful provenance collection. Assign development replay an explicit nonblind status independently of the shard's requested status. Verify the expected manifest and roster before awarding authoritative verification.

---

## P2 — Minor defects and remaining verification debt

### P2-C01 — Exact analytic symmetry is still omitted for the dense confounding designs

**References** — D:2196–2237,2600–2621 · X:1388–1450 · M:75,108.

The dense treatment contrast contains an intercept and a centered linear term in a symmetric feature distribution.

Symmetric clipping, rounding, independent missingness and zero imputation preserve the zero population expectation of that linear term.

The analytic population ATE therefore equals the contrast intercept in both splits.

The development manifest reports approximately 1.4994 where the exact answer is 1.5.

The two residual discrepancies range from approximately

\[
3.39\times10^{-5}
\quad\text{to}\quad
6.21\times10^{-5}
\]

in outcome-standard-deviation units.

The errors are numerically small. They contradict the explicit analytic-symmetry requirement.

D:2600–2621 already implements exact replacement for other symmetric designs. The dense case is omitted.

**Required fix.** Use its analytic ATE and zero corresponding integration SE. Retain MC uncertainty for quantities that genuinely require numerical integration, including non-ATE reference moments and bounded endpoints.

---

### P2-C02 — Several comments and descriptive guarantees remain incorrect

**References** — D:25–47,1610–1629,1788–1791,1823–1831,1885,2640–2663 · X:585–657,709–756,904–1030,1304–1317 · M:78–87,139–150.

| Claim | Independent result |
|---|---|
| Perfect isolated frozen transfer everywhere | Minimum overall AUROC 0.972222 |
| Full-note AUROC at least 0.91 everywhere | Ten-filler minimum 0.900069 |
| Universal weak numeric controls | Fractional-log statistic squared correlation exceeds 0.45 on every tested draw and target |
| Historical pure-interaction description | Comment no longer matches the implemented third-order construction |
| Dev positivity-wall mass in generator comment | Recomputed approximately 0.325425 |
| Sparse RMST terminal survivor range | Combined realized range **5–14** |
| Small-manual precision and inventory comments | Some retain earlier four-decimal and smaller-inventory wording |
| Small-manual test tolerance | Some assertions permit \(2\times10^{-6}\), ten times the stronger advertised bound |

The following dev-specific extrema did reproduce independently.

| Dev diagnostic | Verified |
|---|---:|
| Tiny-sample minority arm | 4–8 |
| ESS pooled rare count | 3–9 |
| Raw ESS | 3.99569–8.53695 |
| Leave-one-out ESS | 3.27988–7.79383 |
| Raw ESS ratio maximum | 0.060978 |
| Positivity-wall full-context count | 324–353 |
| Deterministic-stride training-complement count | 255–273 |
| Sparse RMST terminal survivors | 6–9 |
| Valid small-control minority arm | 13–17 |

**Required fix.** Generate descriptive extrema from independently checked values. Align documentation, test thresholds and the actual claim being certified. Distinguish first-four-filler transfer from the complete ten-filler audit.

---

### P2-C03 — Stage 6 reconciliation remains an M2 integration dependency

**References** — T:19 · P:136,145 · U:10975,12430–12435,12739–12757 · `tests/test_unified_v35.py:2099–2131`.

The main audited worktree retains the historical auxiliary partition construction.

I reproduced the 50-row outer complement and 24-row auxiliary subset. **Ten of the 24** auxiliary fold assignments differ from the production partition.

The Track A version at `e0ea5d43` uses the production helper and retains the isolation structure.

**Required fix.** Integrate the existing Track A correction during M2. Run the preserved isolation assertions on the merged implementation. This item is appropriately scheduled for M2 and is not an independent reason to prevent the M1 lock once the substantive findings are resolved.

---

### P2-C04 — Governance synchronization and final lock remain pending

**References** — H:44–50,60–63,71–79 · P:140–145 · M:22–26.

The audited snapshot contained:

- Modified anti-cheating and launcher files.
- An untracked generator and generator-test file.
- Untracked Round 9 documentation.
- A ledger still recording the preceding blocked draft.

I independently verified all nine retired generator-source fingerprints. Seven retired suite manifest hashes reproduced directly.

For the remaining two historical suites, reconstructing the recorded benchmark-schema and pipeline-schema dependencies at `b20d364a` and `03a665c1` reproduced the ledger manifests exactly.

The additional retirement history is therefore internally reconcilable.

I recognize that the ledger is being updated separately and the authoritative M1 commit follows audit clearance.

**Required fix.** Synchronize the final candidate hashes after substantive remediation. Track the complete approved audit and governance package, exclude unrelated scratch, and verify the clean lock commit before granting any approval token.

---

# 4. Independent verification matrix

## 4.1 Suite-wide structural and factual verification

**References** — D:1345–1376,1401–1956,2090–2310,2332–2623,3245–3310,3337–3719.

| Verification | Result |
|---|---:|
| Distinct laws | **52** |
| Development laws | 26 |
| Sealed laws | 26 |
| Generated studies | **312** |
| Unique study IDs | 312 |
| Total context patients | **277,392** |
| Total query patients | **74,048** |
| RMST context event-indicator rows | 83,656 |
| Structurally point-identified studies | 288 |
| Structural partial-identification studies | 24 |
| ATE-feasible studies | 252 |
| Powered CATE studies | 132 |
| ATE-feasible null/underpowered studies | 120 |
| Explicit negative-control studies | 72 |
| Clean-control studies, including wide laws | 108 |
| Distinct tested base random streams | 11,232/11,232 |
| Assignment replay discrepancies | **0** |
| Coupled factual treatment-reversal discrepancies | **0** |
| Coupled event-indicator discrepancies | **0** |
| Query arm-contrast discrepancies | **0** |
| Query ATE mean discrepancies | **0** |
| Tested query-prefix discrepancies | **0** |

The coupled factual check reuses the same innovations while exchanging treatment labels and arm response laws. It verifies reversal of the actual sampled outcomes, including the event indicators.

## 4.2 Discrete census and survival oracle verification

I independently recomputed the probability-weighted arm moments, allocation bias, marginal treatment-effect moments, overlap coefficient, EIF variance and bounded endpoints from the generating census and response distributions.

The structural census inputs were read from the generator. The probability integrations and reference aggregations were independently calculated.

| Discrete verification | Result |
|---|---:|
| Discrete-observable laws | **38** |
| Joint census cells | **2,180** |
| RMST census cells | **376** |
| Finite EIF laws | 34 |
| Infinite EIF structural-wall laws | 4 |
| Maximum ATE error / outcome SD | \(2.68\times10^{-16}\) |
| Maximum CATE SD discrepancy / outcome SD | \(1.36\times10^{-16}\) |
| Maximum outcome-scale relative error | \(5.67\times10^{-15}\) |
| Maximum overlap-coefficient discrepancy | \(3.33\times10^{-16}\) |
| Maximum finite EIF SE relative discrepancy | \(2.31\times10^{-16}\) |
| Maximum allocation-bias error / outcome SD | \(3.54\times10^{-15}\) |
| Maximum finite Robinson reference-z discrepancy | \(5.33\times10^{-15}\) |
| Maximum RMST mean absolute discrepancy | \(1.71\times10^{-13}\) |
| Maximum RMST variance absolute discrepancy | \(4.55\times10^{-11}\) |
| Maximum RMST residual-moment absolute discrepancy | \(2.91\times10^{-11}\) |

All tested discrete numerical discrepancies satisfy the scale-adjusted tolerance.

I additionally checked **687** shifted F2 query rows by independently marginalizing the withheld latent component conditional on the observed prefix.

| Shifted-query diagnostic | Maximum absolute discrepancy |
|---|---:|
| Propensity | 0 |
| Arm mean | \(2.84\times10^{-14}\) |
| Arm variance | \(1.64\times10^{-11}\) |

No shifted-query oracle discrepancy was found.

## 4.3 Continuous-observable MC verification

**References** — D:1997–2310,2530–2621 · X:1388–1450.

I used independent random streams and 250,000 sampled rows per continuous-observable law, totaling **3.5 million** rows.

For wide tests I generated complete panels in batches, including correlated inactive coordinates, clipping, rounding and missingness. The numeric-note verification used scalar formatting and canonical parsing checks alongside the independent population aggregation.

The conditional response functions were reused. This verifies numerical integration and consistency of the observable input map. It does not constitute an independently authored second implementation of every generating response function.

| MC diagnostic across 14 laws | Maximum discrepancy |
|---|---:|
| ATE / outcome SD | 0.002201 |
| ATE / combined MC SE | 2.973 |
| CATE SD / outcome SD | 0.001382 |
| Outcome-scale relative error | 0.002981 |
| EIF SE relative error | 0.001549 |
| Overlap coefficient | 0.001025 |
| Bounded Manski endpoint / horizon | 0.000894 |
| Allocation bias / outcome SD | 0.004449 |
| Wrong correlation-block degree among 2,748 checked coordinates | 0 |

The active, shared and censoring-only feature roles were consistent with their intended response channels in the inspected perturbation checks.

The observed MC differences do not establish a material numerical oracle failure. The omitted exact dense-law ATE remains P2-C01.

## 4.4 Sharp bounds, schedule bounds and treatment reversal

**References** — D:2332–2405 · X:1194–1209.

| Verification | Result |
|---|---:|
| Structural wall laws | 4 |
| Maximum sharp endpoint discrepancy / horizon | \(\le4.45\times10^{-17}\) |
| Maximum schedule-sharp discrepancy / horizon | \(\le4.45\times10^{-17}\) |
| Sharp endpoint reversal discrepancy | 0 |
| Schedule-sharp reversal discrepancy | 0 |
| Maximum discrete Manski reversal discrepancy | \(2.84\times10^{-14}\) |
| Sharp population intervals excluding zero | 3/4 |
| Forced missing-arm schedule checks | 376/376 passed |

The population sharp oracles are internally consistent.

The operational empirical estimator and its confidence procedure remain separate issues under P0-C06 and P0-C07.

## 4.5 Encounter and manual shortcut verification

**References** — D:2640–2700,2787–2895,2940–2947,3174–3216 · X:709–756 · M:84–85.

### Structural positivity wall

The pooled query sample contains 2,848 patients, including 867 unsupported patients.

| Code-blind statistic | Context AUROC | Query AUROC |
|---|---:|---:|
| 30-day visit count | 0.50840 | 0.53158 |
| 60-day visit count | 0.50103 | 0.54314 |
| 90-day visit count | 0.49801 | 0.52722 |
| 30-day unspecified availability | 0.50091 | 0.53488 |
| 60-day unspecified availability | 0.49516 | 0.52933 |
| 90-day unspecified availability | 0.49195 | 0.52383 |
| 30-day dual-system unspecified availability | 0.50088 | 0.53608 |
| 60-day dual-system unspecified availability | 0.49421 | 0.52950 |
| 90-day dual-system unspecified availability | 0.49105 | 0.52809 |

The prior large deterministic chronology/availability shortcut has been removed. The maximum query deviation merits a prespecified sampling-variation tolerance. These empirical values do not establish exact independence.

### Other encounter-state checks

| Task | Independent finding |
|---|---|
| Actual RMST unsupported status, count and availability panel | Context AUROC 0.49746–0.50569, query 0.49581–0.50632 |
| Sparse RMST control, encounter phenotype | Query 0.48313–0.51308 |
| Sparse positivity control, nuisance panel | Query 0.48930–0.53265 |
| F1 encounter-state, 90-day unspecified availability | Query 0.49127 |
| F4 encounter-state, 90-day unspecified availability | Query 0.48896 |
| F2 observed sign, 90-day unspecified availability | Query 0.49407 |
| F1/F4 unintended procedure-only presence | **1.000** |

### F3 rare encounter pairing

The pooled sample includes 13,056 context and 2,848 query patients. There are 9,431 and 2,047 nonzero pair states respectively.

The single-system counts of the relevant positive/negative pair components are invariant across pair states.

| Single-system order diagnostic | Context AUROC | Query AUROC |
|---|---:|---:|
| Diagnosis-only pair presence | 0.50089 | 0.51137 |
| Procedure-only pair presence | 0.49942 | 0.51601 |
| Diagnosis-only sign among present pairs | 0.50228 | 0.51382 |
| Procedure-only sign among present pairs | 0.49889 | 0.49363 |

Opposite-system ordinary-code and missingness statistics had the following ranges.

| Rare-state target | Context range | Query range |
|---|---:|---:|
| Diagnosis-defined rare state | 0.48139–0.51427 | 0.46603–0.53602 |
| Procedure-defined rare state | 0.47944–0.52418 | 0.45018–0.53186 |

The old deterministic opposite-system companions are absent. No substantive F3 single-system presence or sign recovery was demonstrated by these controls.

### Small-manual verification

All 42 active roles passed independent six-decimal midpoint calculations. The maximum analytic TV was **\(1.99563988945\times10^{-7}\)**.

The exact numerical result satisfies the requested stronger tolerance.

## 4.6 Numeric syntax and representation

**References** — D:1997–2118,2897–2918,3083–3127 · N:156–199,677–684 · X:904–1030.

| Check | Result |
|---|---:|
| Isolated template/unit parsing | 72/72 |
| Paired canonical conversion examples | 36/36 |
| Scalar versus batched formatting comparisons | 2,000,000 |
| Discrepancies exceeding \(5\times10^{-7}\) | 0 |
| Eligible query patient measurements | 11,392 |
| Changed canonical values after genuine within-unit permutation | 11,286 |
| Canonical conditional-map recovery | 1.000 squared correlation |
| Nonlinear decimal-stripped shortcut | **Failed** |
| Unit-blind magnitude reconstruction | **Failed** |
| Full-note token-count control | Passed |
| Fixed TF-IDF and digit-blind controls | Passed |
| Constant numeric subtoken claim | Correctly disclaimed |
| Literal ratio syntax claim | Correctly disclaimed |

The remaining numeric shortcut is sufficient to block release independently of the fitted-control restriction.

## 4.7 Tokenizer parity and frozen semantic transfer

**References** — X:66–102,114–209,432–477,585–657 · M:78–79 · P:20,25.

### Tokenizer inventory and parity

| Diagnostic | Result |
|---|---:|
| Unique nonempty primary tokenizer digests | 35 |
| Previously omitted digest | Included |
| Missing registered primary digests | 0 |
| Unexpected registered-inventory primary digests | 0 |
| Isolated state contrasts | 5,880 |
| Isolated total-count mismatches | **0** |
| Per-word-vector mismatches | **0** |
| Ten fillers × both orders | 117,600 contrasts |
| Full-render mismatches | **0** |
| Three-state concept isolated contrasts | 1,680 |
| Three-state concept full-render contrasts | 33,600 |
| Three-state mismatches | **0** |

All primary representative tokenizers passed.

### Frozen TinyOncBERT no-fit CTX-to-query transfer

I used normalized, attention-masked mean embeddings and the context affirmative-minus-negative prototype direction. The query score was its dot product with the frozen embedding.

| Test across 12 concept/split instances | Minimum overall AUROC | Minimum local-only AUROC |
|---|---:|---:|
| Isolated phrases | 0.972222 | 1.000000 |
| First four fillers, both orders | 0.916667 | 0.933594 |
| All ten fillers, both orders | **0.900069** | **0.925625** |

There were zero matched-polarity direction inversions across 1,440 full-note comparisons.

The semantic-transfer gate passes. The stronger documentation claims and digest-configuration enforcement require correction.

## 4.8 ESS, feasibility and support diagnostics

**References** — T:115–176 · D:1689–1767 · X:1212–1348 · U:4042–4079,4556–4575,8180–8199.

| Diagnostic | Independent result |
|---|---|
| Registered collapse raw ESS | All 12 below ten |
| Registered collapse leave-top-1-out ESS | All 12 below nine |
| Registered collapse raw ratio | All 12 below 0.08 |
| Pooled rare counts | 3–9 |
| Empty rare subcells | 5/36, permitted |
| Supported overlap minimum raw ESS | Approximately 194.0743 |
| Non-tiny trap dimension matches | 8/8 |
| New-control I1 false positives | 0 |
| New-control reconstructed joint I2 false positives | 0 |
| New-control I3 stress | **Failed** |
| New-control univariate/raw lexical I4 false positives | 0 |
| Small-control marginal I5 | **Failed** |
| True positivity-wall reconstruction | 12/12 and 60/60 complements |
| Registered discrete collapse arbitration | Consistent with I3 in oracle reconstruction |
| Smooth positive-propensity arbitration | **Failed** |
| Joint total multiplicity allocation | **Unimplemented in cited API** |

The independent univariate reconstruction used the existing encounter extraction primitives, explicit third-occurrence ages, manual and longitudinal axes, finite-presence indicators, direction-invariant missing-preserving rank keys, strict tie boundaries and the specified practical-overlap threshold.

The joint reconstruction used the raw lexical family and actual patient parsing under the intended 0.025 allocation. Learned sentence factors and fitted OOF corroboration remain unexecuted.

## 4.9 Mathematical controls

| Mathematical check | Result |
|---|---|
| Separate event/non-event Kish ESS | Passed |
| One-event rejection | Passed |
| Constant-outcome affine fallback | Passed |
| Probability-scale averaging | Passed for the averaging operation |
| Final nonlinear deployment equality | **Failed** |
| Maximum positive alpha ratio | 1.50 |
| Maximum positive-grid midpoint discrepancy | 20% |
| HC3 qualification | Passed |
| Exact DR-BLP nuisance statement | **Failed** |
| Physical-arm permutation invariance | Passed |
| Target-scale normalization | Passed |
| Correlated independent-block Type-I claim | **Failed** |
| Three-patient RMST censoring tie | Passed |
| Exhaustive tied residual fixtures | 4,096 passed |
| Low-dimensional direct pair interaction route | Specified |
| General pure three-way detection | **Unsupported** |
| Complete RMST remainder | **Failed** |
| Sharp population RMST assumption alignment | Passed at correct horizon |
| Non-degenerate operational fallback | **Failed** |
| Sparse-boundary scalar coverage | **Failed** |
| Simultaneous identified-set coverage | **Failed** |
| Gate 4 individual zero-width rejection | Passed mathematically |
| Gate 4 aggregate zero-width rejection | **Failed** |

## 4.10 Anti-cheating, execution, historical replay and secrecy

| Verification | Result |
|---|---|
| All 52 law IDs across five literal variants | 260/260 rejected |
| Registered static negative snippets | 58/58 rejected |
| Mixed-case dev symbols and bare tier | Rejected |
| Sensitive alias/private-reflection coverage | **Failed** |
| Direct metadata-key literal coverage | 20/34 rejected |
| Current pipeline static audit | 27 files, 0 violations |
| Active-scope `np.empty(` | 0 |
| All-NaN strict prediction fixture | 9/9 failed correctly |
| Probe 6 dual 0.85 guard | Passed |
| Fixed Probe 6 multiseed and median guard | Passed |
| Prohibited API execution attempts | 34/34 rejected |
| Prohibited CLI execution attempts | 34/34 rejected |
| Mock unauthorized or mismatched truth tiers | 18/18 rejected |
| Missing programmatic confirmation | Rejected |
| Ordinary dirty-worktree confirmation | Rejected |
| Unknown/indeterminate provenance | **Failed** |
| Locked Round 9 merger | Rejected |
| Unknown-suite merger | Rejected |
| Development replay marked active | **Incorrectly accepted** |
| Existing retired artifact replay | 48/48 verified |
| Retired source fingerprints | 9/9 verified |
| Retired manifest integrity | 9/9 reconciled, including two historical dependency reconstructions |
| Round 9 candidate manifests | 2/2 verified |
| Assertion-word separation | Passed |
| Rendered four-gram comparison | Passed against inspected historical source inventory |
| Dev/sealed clinical-bank disjointness | Passed |
| Prior-round clinical-bank disjointness | **Failed** |
| Exact sealed-exclusive units in requested documents | 0 matches |
| Sealed study-parameter secrecy | **Failed** |
| Final clean lock and synchronized ledger | Pending |

---

# 5. Final disposition

## 5.1 Required remediation before reconsideration

The following are mandatory before a renewed Gate 1 clearance.

1. **Eliminate residual encounter and numeric-note shortcuts.** Include nonlinear magnitude, decimal-stripped and genuine order-blind controls on every draw.
2. **Restore prior-round clinical disjointness and remove remaining sealed-design disclosures.** Pin tokenizer configurations in addition to primary material.
3. **Reconcile empirical support arbitration with its actual operating characteristics.** Implement the joint multiplicity budget and deterministic localization rules.
4. **Resolve the negative-control contradiction.** The valid small-sample RMST control currently fails the prescribed follow-up guard.
5. **Repair operational partial-identification fallback and inference.** Require post-projection non-degeneracy and independently validated scalar and simultaneous coverage.
6. **Correct the I2 calibration, DR-BLP, final targeting, interaction-recovery and RMST remainder claims.**
7. **Remove the Gate 4 aggregation bypass and freeze the complete unambiguous scoring contract.**
8. **Close static alias and private-helper access paths.** Enforce positive authorization and clean provenance for active merger status.
9. **Correct analytic symmetry and descriptive documentation.** Preserve the already scheduled M2 isolation and schema-validation work.
10. **Recompute the candidate hashes and synchronize the final governance ledger.** Obtain independent clearance on the resulting clean tracked snapshot.

## 5.2 Gate 1c decision

| Acceptance condition | Disposition |
|---|---|
| All historical P0 findings fully closed | **NO** |
| All historical P1 findings fully closed | **NO** |
| Zero remaining P0 findings across DGP, protocol, math and safeguards | **NO** |
| Zero remaining P1 findings across DGP, protocol, math and safeguards | **NO** |
| Numerical oracle verification substantially successful | **YES** |
| Thirty-five-primary-tokenizer parity established | **YES** |
| Independent semantic-transfer threshold established | **YES** |
| Negative controls demonstrably satisfy all mandatory feasibility gates | **NO** |
| Sparse-boundary inference established | **NO** |
| Active-suite authorization and verification fully fail-closed | **NO** |
| M1 lock commit and ledger synchronization alone sufficient for unlock | **NO** |
| Authorization to unlock `adv_r9_dev` | **DENIED** |
| Authorization to execute `adv_r9_sealed` | **DENIED** |

The successful numerical oracle work and representation repairs are substantial. The outstanding defects affect benchmark validity, inferential correctness and executable governance directly.

**The M1 lock commit and ledger synchronization cannot independently cure these findings.**

## FINAL VERDICT — BLOCK

**`[VETO: R9_DEV_UNLOCK]`**

Maintain the development lock and sealed-suite embargo. Reconsider authorization after substantive remediation and independent verification of the revised candidate.

**Astra — Independent External Adversarial Auditor**  
**Round 9 Audit #1c — Milestone 1c Final Re-Audit**