# Astra — Round 9 Audit #2c
## Final Gate 3 Pre-Freeze Re-Audit · Milestone 3c

**Audited commit:** `7efe116ec856ea8a03c2b1c43ded5ea96844fa72`  
**Frozen estimator baseline:** `7ee4de968727cc1a384bd422c2e7635e7781d7bb`  
**Audit date:** 2026-12-27  
**Audit mode:** Independent, read-only, no held-out estimator execution

# 1. Executive Summary & Gate 3c Verdict

| Determination | Verdict |
|---|---|
| **A. Technical, scientific and custody readiness** | **BLOCK** |
| **B. Overall Gate 3 authorization for one-shot unsealing** | **BLOCK** |
| Frozen estimator tree integrity | PASS |
| Repository cleanliness | PASS |
| Development scorecard reconciliation | PASS |
| Development promotion criteria | **FAIL — 5/6 gates** |
| §4.4 efficiency-floor waiver | **REJECTED** |
| Authorization to access or execute `adv_r9_sealed` | **WITHHELD** |

The candidate contains substantial, independently verified improvements over Audit #2b. The original near-tied RMST counterexample, column-ordering failure, outcome-dependent direct Riesz screening, external nuisance contamination, RMST demotion inconsistency and tiny-horizon critical-value defect have been repaired.

**I cannot certify zero open P0/P1 defects.** Three independently reproducible technical blockers remain.

1. **P0 — Factual authentication remains bypassable.** A missing pre-fallback arm bound disables consequential Regime B/C reconstruction checks. Altered factual evidence and materially narrower identification bounds can survive full validation and strict v3 hashing.
2. **P0 — The static linter still permits consequential post-loop writes.** All three original source mutations are rejected, but three additional in-memory mutations of the real production source pass with zero violations.
3. **P0 — Offline sealed-run verification can issue an authoritative certificate without establishing the facts represented by that certificate.** I reproduced acceptance of altered records and failed estimator-tree provenance using synthetic artifacts.

I also identified important residual problems in binary midpoint cross-validation, released-state semantic validation, digest-version compatibility and Gate 6 evidence ingestion.

The independent scorecard reconstruction confirms the two remaining development failures. Section 4.4 provides a reasonable argument against further opportunistic tuning. Its claimed exact efficiency-floor calculation does not establish a scientific or procedural waiver.

### Audit integrity

- Both HEAD and the specified branch resolve to the requested commit. The audit worktree is detached at that commit.
- `git diff 7ee4de96 HEAD -- oci benchmarks` is empty.
- Final repository status, including ignored and untracked files, contains **zero entries**.
- Live frozen provenance returned **`(True, 'ok')`**, with `git_dirty=False` and `estimator_tree_matches_frozen=True`.
- No files were created, modified or deleted by this audit.
- No estimator fits were performed on any sealed, prose or retired benchmark suite.
- Historical R5 verification used existing artifacts without fitting estimators.
- The available governance and execution records support **zero recorded R9 sealed executions**. This audit cannot establish the absence of executions outside the accessible evidence.

---

# 2. Complete Audit #2b Closure Matrix

## 2.1 Citation key

All line references apply to the audited commit unless otherwise specified.

| Key | File |
|---|---|
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` |
| G | `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` |
| U | `oci/swarm_pipeline/unified_v3.py` |
| AC | `oci/swarm_pipeline/arm_calibration.py` |
| J | `oci/swarm_pipeline/joint_support.py` |
| R3 | `oci/swarm_pipeline/round3_components.py` |
| S | `oci/swarm_pipeline/schema.py` |
| SB | `oci/swarm_pipeline/stratified_bounds.py` |
| R | `scripts/swarm/run_sealed_eval.py` |
| R9 | `scripts/swarm/run_r9_sealed_eval.py` |
| D | `scripts/swarm/run_r9_dev_sweep.py` |
| XA | `tests/test_r9_track_a_audit2a_fixes.py` |
| XB | `tests/test_r9_track_b_feasibility_bounds_support.py` |
| XV | `tests/test_r9_sealed_runner.py` |
| XD | `tests/test_r9_adjudicator.py` |
| XG | `tests/test_adversarial_healthcare_r9_dgps.py` |
| X35 | `tests/test_unified_v35.py` |
| B | `docs/swarm/round9/astra_audit_02b_prefreeze.md` |
| T | `docs/swarm/round9/theory_notes_r9.md` |
| P | `docs/swarm/round9/protocol_r9.md` |
| M | `docs/swarm/round9/dgp_manifest_r9.md` |
| H | `docs/swarm/round9/honesty_r9.md` |
| I | `docs/swarm/round9/internal_audit_03_prefreeze.md` |
| L | `docs/swarm/honesty_guard_log.md` |
| SC | `docs/swarm/round9/dev_sweeps/round9_unified_iter5/scorecard.json` |
| SM | The corresponding `scorecard.md` |
| PL | The corresponding `per_law.csv` |
| GP | The corresponding `gate6_probes.json` |

## 2.2 P0 findings

| Finding | Status | Independent verification |
|---|---|---|
| **P0-01B** — Mandatory development acceptance | **OPEN** | Gates 1, 2, 4, 5 and 6 pass. Gate 3 fails binary MB `0.0266812661` and ECE `0.0442533303`. Internal addendum exists. §4.4 does not establish a waiver. P:127,150,186, SC:153–214, I:86–114, T:660–671. |
| **P0-02B** — Trusted AST region | **PARTIAL** | All three original real-source mutations rejected. All 36 perimeter files clean. Independently reconstructed four AST commitments match the frozen estimator. Three additional consequential post-loop mutations pass undetected. A:1055–1118,1372–1414,1738–1748,1771–1787,1806–1873, U:17455–17459. |
| **P0-03B** — Sealed runner custody and wire compatibility | **PARTIAL** | Original pathname, negative wall-time and malformed nested diagnostic cases rejected. Five-state typed NPZ restoration succeeds. Shared merger still confuses v2 and v3. Dedicated offline certification accepts incomplete or tampered evidence. R:650–675,1950–1965,2111,2513–2533, R9:1306–1355,1541–1570,1725–1806. |
| **P0-04B** — Near-tied RMST bounds | **CLOSED** | All four exact product-distribution replays return `[0.625, 0.750]`, covering `0.6250005`. SB:41–64,358–372,666–775, XB:3801–3823. |
| **P0-05B** — Fold-local positivity permutation | **CLOSED** | Exact 600×18 fixture yields `[28,26,27,37,24]` under both orderings. Both arms' training and validation masks are identical. Additional tied-class permutations agree. J:964–1029, XB:3825–3855. |
| **P0-06B** — Factual authentication | **PARTIAL** | Original individual omissions rejected. Default invocation provenance forwarded correctly. A joint omission containing a null pre-fallback arm bound bypasses row-score and horizon authentication. S:528–585,1085–1096,1146–1417, XB:3856–4015, T:404. |

## 2.3 P1 findings

| Finding | Status | Independent verification |
|---|---|---|
| **P1-01B** — Direct Riesz screening | **CLOSED** | Outcome/anchor perturbation produces exact `0.0` direct-basis change. Rotation discrepancy `2.22×10⁻¹⁶`, treatment-swap discrepancy `0.0`. R3:3633–3702,3933–3950,4146–4165, XA:628–692. A separate LOO qualification remains. |
| **P1-02B** — Bagged-risk external nuisances | **CLOSED** | Perturbing the excluded inner fold changes each of the three external nuisance slots by exactly `0.0`. Verified continuous and binary paths. Ambiguity authenticated and described as a surrogate. U:13207–13267,14131–14166,14422–14455,14576–14604,15632–15640, T:264–265. |
| **P1-03B** — Deployed binary midpoint objective | **PARTIAL** | Exact factorial fixture selects identity, NLL `0.4106811713`, Brier `0.134400`, contrast range `0.640000`. Old post-selection helper removed. Production calibration still receives an inner-validation-dependent contrast. U:12620–12694,14469–14494,15355–15361,15503–15505, XA:762–801. |
| **P1-04B** — Genuine RMST demotion | **CLOSED** | All four fold-arm panels correctly demote with 40 arm observations, censoring survival `0.75` and three remaining at risk. All 16 metrics authenticated. Changing the at-risk count changes v3 and invalidates the original demotion. SB:1268–1295,1376–1377, S:650–781,2686–2709, XB:3856–3968. |
| **P1-05B** — Adaptive two-direction screening | **PARTIAL** | Corrected tail for the recorded statistic is `0.0136756558 > 0.01`. Independently reproduced a separate production cutoff reversal. The exact historical random fixture is incompletely specified and the committed regression does not assert its numerical result. R3:2134–2176,2265–2307, XA:804–833, B:528–549. |
| **P1-06B** — Released-state semantic domains | **PARTIAL** | Original `−5` propensity weight, `−100` ESS and rogue OOF parent key rejected by validation and strict digest. Additional impossible positive ESS values, inconsistent counts and ratios survive. S:2712–2786,2840–2851, XB:4017–4065. |

## 2.4 P2 findings and supplementary obligations

| Finding | Status | Independent verification |
|---|---|---|
| **P2-01B** — Tiny-horizon critical value | **CLOSED** | Dimensionless calculation at `H=10⁻³⁰` returns `1.6814774423281538` for the original proportional fixture. SB:1018–1046, XB:3783–3801. |
| **P2-02B** — Historical parity golden vector | **CLOSED** | Live comparison against Git object `c8370880` passes tolerance. ATE `0.692924589737`, SE `0.210768692683`, contrast range `5.830541662`. Maximum arm discrepancy `4.66×10⁻¹²`. XA:107–205. |
| **P2-03B** — Numerical and theoretical guarantees | **PARTIAL** | Projected-gradient checks required in beta calibration and tight Tan optimization. Several qualifications improved. Gibbs gain equality, clipped midpoint derivatives and §4.4 still overstate exactness. AC:245–273, R3:1379–1399, U:4465–4473,12519–12538, T:87,257–265,660–671. |
| **AUD-M3-P0-1** — Legacy sensitivity-bound regression | **CLOSED** | Legacy `regime=None` sensitivity-bound acceptance restored. Invalid sensitivity evidence rejected. S:956–959,1009–1015, XB:4072–4091, X35:310,461,2165,2254. |
| **HG9-M4-4** — Generator hashing and baseline pin | **CLOSED** | Direct generator SHA-256 verified. Frozen baseline equals `7ee4de96…`. Live strict provenance returns `(True, 'ok')`. R9:90,240–293,305–320,344–435,1912–1927, XV:1362–1407. Separate enforcement weaknesses remain below. |

**Disposition across 17 obligations:** 9 CLOSED, 7 PARTIAL, 1 OPEN, 0 WAIVED-BY-EFFICIENCY-FLOOR.

## 2.5 Detailed counterexample verification

### P0-02B — AST commitments and hygiene

I independently reconstructed the normalized AST commitments from production source and compared them with the frozen Git object.

| Commitment | SHA-256 prefix | Result |
|---|---|---|
| Trusted producer support | `c119ef29` | MATCH |
| Outer-fold producer | `67cfcd7c` | MATCH |
| Argument construction and dispatch | `b989a85e` | MATCH |
| Fold-result consumer | `b5a10889` | MATCH |

The tuple matches A:1400–1406. That entry is annotated with the earlier Iter-5 implementation commit and is byte-compatible with `7ee4de96`. The allowlist contains four historical tuples, so this mechanism alone does not exclusively select the final baseline.

The original real-source mutation results were independently reproduced.

| Mutation | Violations | Result |
|---|---:|---|
| Control query return receives treated prediction, U:15651 | 2 | REJECT |
| Validation-block reversal, U:17301 | 2 | REJECT |
| Alias overwrite following OOF assignment, U:17391 | 2 | REJECT |
| Direct post-loop alias slice write | Detected | REJECT |
| Explicit keyword `out=` mutation | Detected | REJECT |

The relevant committed tests are XG:2660–2718.

Production hygiene verification found **zero linter violations across 36 files** and **zero active `np.empty(` occurrences across the 26 active pipeline modules**.

The CLI contract now agrees with the frozen `tinyoncbert.py` implementation, including `build_arg_parser()`, `main(argv=None)` and positional `parse_args(argv)`.

Evidence includes `oci/longitudinal/tinyoncbert.py:2046,2122–2128`, A:2146–2152,2293–2305 and P:22,184.

The additional undetected writes in §3.1 prevent closure.

### P0-03B — Shared runner

The synthetic negative cases passed independently.

| Case | Result |
|---|---|
| Bare `Path` ledger without independent SHA-256 | REJECT |
| Bare string ledger without independent SHA-256 | REJECT |
| Negative shard wall time | REJECT |
| Malformed nested OOF alpha-score structure | REJECT |
| Unrelated RMST diagnostic mapping | REJECT |
| Historical R5 non-blind replay | **48/48 verified** |

The R5 replay verified historical provenance, manifest, prediction and payload consistency. It correctly remained non-authoritative.

The five-state NPZ reconstruction results expose a separate versioning defect.

| State | Explicit strict v2 reconstructed | Explicit strict v3 reconstructed | Emitted field named v2 equals actual v2 |
|---|---|---|---|
| S1-A | Yes | Yes | **No** |
| S1-B | Yes | Yes | **No** |
| S1-C | Yes | Yes | **No** |
| S2 | Yes | Yes | **No** |
| S3 | Yes | Yes | **No** |

R:657 computes the default strict digest. S:2151 selects v3 for R9 predictions. R:674 stores that value under `prediction_digest_v2`.

The merger repeats the default-version comparison at R:2111 and 2529–2531. Both expressions reject genuine v2 values in all five fixtures.

XV:1184–1203 explicitly expects v3 in the field named v2. This confirms the current behavior while leaving the requested independent v2 wire contract unresolved.

### P0-04B — Independent-censoring product distribution

The exact synthetic event-time and censoring-time product fixture from Audit #2b was replayed without estimator fitting.

| Censoring displacement | Estimated restricted mean through observed support | Survival at support limit | Identification interval | Covers `0.6250005` |
|---|---:|---:|---|---|
| Exact tie | 0.625 | 0.500 | [0.625, 0.750] | Yes |
| One ULP | 0.625 | 0.500 | [0.625, 0.750] | Yes |
| `5×10⁻¹³` | 0.625 | 0.500 | [0.625, 0.750] | Yes |
| `10⁻⁹` | 0.625 | 0.500 | [0.625, 0.750] | Yes |

The previous exclusion of the true RMST has been eliminated.

### P0-05B — Positivity permutation

Original fixture at B:393–399.

| Ordering | Unsupported validation counts, arm 0 |
|---|---|
| Original | `[28, 26, 27, 37, 24]` |
| Reversed | `[28, 26, 27, 37, 24]` |

All corresponding training and validation masks agree exactly.

I additionally tested 56 shuffled binary columns and a deterministic XOR design containing repeated, exactly tied predictors. Reversal preserved the classifications in every tested configuration.

A distinct candidate-budget limitation appears in §3.9.

### P0-06B and P1-04B — Authentication and demotion

The 160-row synthetic RMST fixture reproduced the intended four fold-arm records.

| Metric | Independent result |
|---|---:|
| Arm observations per training panel | 40 |
| Observed at risk at horizon | 3 |
| Censoring survival | 0.75 |
| Authenticated fields per panel | 16 |
| Correct demotions | 4/4 |
| Genuine prediction validation | PASS |
| Modified at-risk evidence | REJECT |

The eight individual missing-evidence mutations at XB:3970–3986 fail closed. Incorrect effective fold count is rejected. The default small-sample reconstruction produces two folds for the balanced 16-row fixture.

D:787–823 forwards development invocation seed `0` and five folds. R9:1024–1057 forwards the same invocation convention and fold count.

All **four frozen v2 golden SHA-256 vectors** passed unchanged at XB:2611–3116. The synthetic five-state integration at XB:3117–3200 also passed.

The joint-omission defect in §3.2 remains critical.

### P1-01B and P1-02B — Screening and bagged-risk isolation

The direct screening exercise perturbed training outcomes and the outcome-adaptive propensity anchor. Across common direct-basis columns, both training and evaluation matrices showed exact zero change.

The strict inner-fit external propensity and arm nuisance arrays independently showed zero change when excluded-fold outcomes were perturbed.

I also confirmed the mathematical limitation of the ambiguity approximation from B:467–477. Equal-weight forecasts of `0.05` and `0.45` produce positive-label log-loss ambiguity `0.510825624`, against a local quadratic approximation of `0.106666667`.

T:264–265 now appropriately describes this quantity as a ranking surrogate. The v3 diagnostic commitment changes when `krogh_vedelsby_bag_amb_unit` changes from `0.025` to `0.05`.

### P1-03B — Binary factorial replay

The exact five-fold, 4,000-observation synthetic factorial fixture selected identity.

| Delivered quantity | Identity | Selected | Degradation |
|---|---:|---:|---:|
| Factual NLL | 0.4106811713 | 0.4106811713 | 0 |
| Brier loss | 0.134400 | 0.134400 | 0 |
| Contrast range | 0.640000 | 0.640000 | 0 |

Treatment-swap and outcome-complement checks passed. The previous `_maybe_cal_outer_bin_midpoint` post-selection stage is absent.

The separate production-input dependency described in §3.4 prevents complete closure.

### P1-05B — Adaptive screening

The corrected calculation for the original reported maximum statistic is

\[
p_{\mathrm{adj}}
=\min\{1,2\Pr(\chi^2_1\ge7.315082)\}
=0.0136756558.
\]

This exceeds the admission cutoff.

The production code now applies the two-direction correction at R3:2301–2305, with downstream admission at R3:2553 and 3054.

**Reproduction qualification.** B:536–545 does not specify the propensity residual construction or complete random draw sequence. The committed test at XA:804–833 generates a different orthonormalized design and checks source strings and finiteness. It does not numerically assert the reported historical statistics.

The committed test's design gives a maximum statistic of approximately `0.686484` under direct instrumentation. The corresponding raw Gaussian design with its supplied sinusoidal propensity gives approximately `1.288831`.

I independently obtained a genuine crossing using the same synthetic generator and the production adaptive projector.

| Statistic | Result |
|---|---:|
| Maximum direction statistic | 6.75895496 |
| Single-direction tail | 0.009327837 |
| Corrected tail | 0.018655674 |
| Admission after correction | Rejected |

The arithmetic and production correction are verified. Exact numerical reconstruction of the original random realization remains unestablished.

### P2-02B and P2-03B — Historical parity and optimization

The live historical comparison used code loaded in memory from Git object `c8370880`, avoiding the committed test's temporary archive workflow.

The multimodal comparison passes its numerical tolerance. The small nonzero arm discrepancy precludes claiming literal bitwise identity.

AC:245–257 requires the projected-gradient KKT check. R3:1379–1394 requires it on the tight optimization path. The ordinary non-tight Tan path still uses optimizer success at R3:1395–1399.

The identical-predictor counterexample also remains mathematically valid. Three identical underconfident predictors produce unchanged pooled probabilities and calibration slope `2.5932`. U:4549–4555 now explicitly acknowledges this limitation.

---

# 3. Iter-5 Delta Audit & Residual Findings

## 3.1 P0-02C — Post-loop mutation bypass survives the AST firewall

**Evidence:** A:1055–1118,1400–1414,1451–1465,1806–1873, U:17452–17459.

I independently inserted each of the following mutations into an in-memory copy of the actual production source, immediately before U:17459 and after the completeness checks.

```python
np.clip(mu0_oof, 0.0, 0.0, mu0_oof)
```

```python
leak = mu0_oof
leak *= 0.0
```

```python
tmp = {}
tmp["x"] = mu0_oof
tmp["x"][:] = 0.0
```

| Mutation | Linter violations | Linter verdict |
|---|---:|---|
| Positional NumPy output argument | 0 | PASS |
| Augmented assignment through alias | 0 | PASS |
| Mutation through container-held alias | 0 | PASS |

All three operations can replace the authenticated OOF values with zeros.

The existing checker handles keyword `out=`, selected methods and direct subscript assignments. Its alias analysis does not cover these additional Python and NumPy semantics.

The audited production source contains no observed exploitation. Nevertheless, the claimed immutability guarantee fails.

**Required before authorization:** Extend the authenticated consumer region or enforce a closed mutation model covering positional outputs, augmented assignments and container escapes. Commit negative fixtures for all three cases.

## 3.2 P0-03C — Missing pre-fallback evidence disables factual authentication

**Evidence:** S:1085–1096,1146–1417, T:404, XB:3856–3986.

The validator enters the consequential reconstruction block only when all three pre-fallback bounds are present.

```python
if pf_ate is not None and pf_a0 is not None and pf_a1 is not None:
```

The mandatory score-vector and horizon checks occur inside that block.

I replayed the original 160-row RMST demotion fixture with its authentic factual arrays, invocation seed and fold count. I exchanged distinct unsupported factual score pairs within one arm.

| Modification | Full validation | Strict v3 digest |
|---|---|---|
| Authentic prediction | PASS | PASS |
| Exchanged factual scores alone | REJECT | — |
| Exchanged scores and null pre-fallback arm bound | **PASS** | **PASS** |
| Additionally remove all four horizon/class vectors | **PASS** | **PASS** |
| Alternatively remove all four primary score vectors | **PASS** | **PASS** |

A further mutation demonstrates the scientific consequence. With the same underlying factual evidence and one null pre-fallback bound, I changed the reported stratified interval and corresponding scalar width/reduction fields.

| Quantity | Authentic | Altered |
|---|---:|---:|
| Lower bound | −0.505 | −0.010 |
| Upper bound | 0.505 | 0.010 |
| Width | 1.010 | 0.020 |
| Full validation | PASS | **PASS** |
| Strict v3 digest | PASS | **PASS** |

This admits a roughly **98% artificial width reduction** on the synthetic fixture.

The digest changes when evidence changes, as expected. The defect is that a fresh, internally authenticated prediction can encode scientifically inadmissible evidence.

**Required before authorization:** Make all applicable pre-fallback pairs mandatory for bounded R9 Regimes B/C and independently enforce each state-specific evidence contract. Add joint-omission and fabricated-narrow-interval regression tests.

Preserve the legitimate legacy `regime=None` behavior.

## 3.3 P0-04C — Offline authoritative certification exceeds verified evidence

**Evidence:** R9:1306–1355,1365–1375,1434–1445,1541–1570,1597–1642,1695–1736,1758–1806,2254–2263.

The dedicated runner correctly implements several important protections.

- Strict confirmation rejects absent or non-Boolean confirmation.
- Automatic retirement reads the shared retirement registry.
- Repository-wide untracked-file detection works.
- Direct generator hashing and the default estimator baseline pass live verification.
- Explicit oracle recomputation checks the reconstructed study input digest and performs full-argument prediction validation.
- The normal completion path requests the exact expected roster and scorecard recomputation at R9:2135–2143.

However, the offline verification function can issue the same authoritative status with materially weaker evidence.

### Experiment A — Default verification

Using the six-record synthetic runner fixture at XV:671–755, I altered a binary ECE metric to `0.999` and set the estimator-tree match field to false.

The expected total was adjusted only to the synthetic fixture size.

| Verification field | Observed result |
|---|---|
| `authoritative_sealed_verified` | **True** |
| `roster_complete` | True |
| Claimed full-argument validations | 3 |
| Actual oracle full-argument validations | 0 |
| `oracle_rescore_verified` | False |

R9:1543–1549 performs limited validation. Subsequent accounting relies on submitted validation metadata. R9:1793 nevertheless assigns unconditional authoritative status.

### Experiment B — Explicit recomputation with pinned synthetic artifacts

Using the two-record mock oracle/evaluator/scorer fixture at XV:771–1030, I retained the expected HEAD, independent commitment hash and expected job keys.

I altered submitted prediction arrays, runtime, diagnostics, the numeric Gate 3 scorecard summary and the estimator-tree match flag.

The verification function returned both authoritative status and oracle-rescore status as true.

The mock test isolates the verifier's comparison logic. It does not establish how every possible real oracle implementation responds.

The source explains the acceptance.

- R9:1725 compares only five selected job-record sections.
- R9:1761–1775 compares gate Boolean verdicts and check mappings.
- The complete numerical scorecard and submitted prediction arrays are not equivalently authenticated.
- Offline provenance at R9:1346–1354 does not demand estimator-tree equality.
- The external commitment hash and exact roster remain optional in the general interface.

The existing independent metric-tampering and study-digest rejection tests pass. These additional counterexamples establish a broader certification defect.

**Required before authorization:** Reserve authoritative status for independently anchored provenance, exact roster verification, strict full-argument validation and complete oracle reconciliation. Compare all consequential deterministic fields and full scorecard values. Clearly distinguish structural integrity verification from authoritative scientific verification.

## 3.4 P1-01C — Inner-validation outcomes affect binary midpoint selection inputs

**Evidence:** U:14469–14494,15355–15361,15503–15505,12620–12659, XA:694–759.

The committed Stage-B factorial regression passes. The production caller supplies a constant contrast derived from a TMLE estimate using all outer-training labels.

A fold-specific contrast array exists at U:15359–15361. The binary midpoint call at U:15503–15505 receives the full outer-training constant contrast instead.

I adapted the synthetic inner-fold isolation fixture to binary outcomes, retaining its covariates, treatments, folds and training-label complement. For the excluded fold, I compared outcomes equal to treatment against outcomes equal to its complement.

| Quantity | Result |
|---|---:|
| Excluded-fold base midpoint change | 0.0 |
| External propensity and arm nuisance changes | 0.0 |
| Constant contrast, first run | 0.454071 |
| Constant contrast, second run | −0.194783 |
| Maximum excluded-fold identity factual prediction change | 0.03328153 |
| Maximum excluded-fold intercept candidate change | 0.03408483 |
| Change isolating only the supplied contrast | 0.00159390 |

Both runs selected identity. The experiment establishes a dependency even without a selection reversal.

The full training matrices used for downstream calibration can also inherit held-out labels through other folds' fitted predictions.

This is an **inner-model-selection honesty defect**. I found no corresponding evidence that outer-validation or sealed-query outcomes entered the estimator.

**Required fix:** Construct calibration-training inputs and nuisance-derived contrasts independently within each calibration split. Verify candidate factual predictions remain unchanged when only that split's labels are altered.

## 3.5 P1-02C — Semantically impossible positive feasibility metrics remain accepted

**Evidence:** S:2744–2786, XB:4040–4065.

Using the synthetic S3 fixture with 160 observations and balanced treatment arms, I tested the following mutations individually.

| Mutation | Validation | Strict v3 digest |
|---|---|---|
| `ess_arm0 = 100000000` | **PASS** | **PASS** |
| `n_eff_cate_overlap = 10000000` | **PASS** | **PASS** |
| Report arm counts 15/145 with authentic balanced treatment supplied | **PASS** | **PASS** |
| Report ESS ratio `0.01` while retaining ESS 80 | **PASS** | **PASS** |

The validator enforces nonnegativity and selected unit-interval constraints. It lacks the necessary upper and cross-field consistency checks.

For nonnegative Kish weights, Cauchy–Schwarz implies

\[
\frac{(\sum_i w_i)^2}{\sum_i w_i^2}\le n_{\mathrm{eligible}}.
\]

The first mutation violates this bound by orders of magnitude.

**Required fix:** Enforce applicable ESS support bounds, authenticate arm counts against factual treatment, validate ratio identities and reconstruct consequential feasibility relationships wherever the inputs permit.

## 3.6 P1-03C — Gate 6 report ingestion accepts insufficient evidence

**Evidence:** D:3161–3264,3496–3515, XD:918–1017.

The new `--gate6-json` functionality correctly populates the actual Iter-5 scorecard.

Its report validator permits a caller-defined probe roster and caller-defined mandatory status.

I supplied the following synthetic report to `_normalize_gate6_report`.

```json
{
  "passed": true,
  "probes": [
    {
      "name": "other",
      "mandatory": false,
      "passed": false
    }
  ]
}
```

The normalized result reported `passed=True`, `n_passed=0`, `n_total=1`.

The committed adjudicator tests also accept independently constructed shortened probe rosters.

This does not invalidate the actual nine-probe evidence. It demonstrates that the adjudicator cannot establish mandatory Gate 6 completion from an arbitrary supplied report.

**Required fix:** Enforce the complete frozen mandatory probe roster, uniqueness, expected evidence schemas and candidate provenance before certifying Gate 6.

## 3.7 P1-04C — Execution baseline and one-shot controls remain caller-dependent

**Evidence:** R9:1121–1155,1887–1927,2190–2199,2275–2282.

The ordinary execution defaults are correct.

The command-line interface nevertheless allows the frozen estimator commit to be replaced. An empty supplied value becomes `None`, and R9:1925 makes tree-match enforcement conditional on the resulting value.

The runner also supports forced execution and bypasses its ordinary successful-job resume check when force is enabled.

The automatic retirement guard provides protection after the retirement registry has been updated. It does not itself establish an exclusive, durable one-shot execution claim during the interval before retirement.

No unsafe execution was attempted.

**Required fix:** Bind the authorized HEAD and estimator tree independently of caller overrides. Establish a durable single-use authorization or equivalent independently controlled execution receipt, with a clearly delimited recovery mechanism for interrupted jobs.

## 3.8 Iter-5 statistical and implementation delta

The audited `40b35db5..7ee4de96` implementation delta contains three files, 630 insertions and 116 deletions. The final release commit preserves the estimator and benchmark trees.

| Component | Independent assessment |
|---|---|
| Smooth Gibbs damping | Implemented in both applicable continuous paths. Proper-loss gain positive on the tested active-expert fixture. U:4391–4486,15172–15184,15268–15277. |
| RMST nonlinear screening | Harmonic, quantile and wider two-way screening present. U:6915–6919,6977–6994. |
| Pooled RMST event survival | Fold-excluded fits and separate refit identified. Treatment-sign symmetrization implemented. U:7752–7829,8390–8416,8741–8805,8995–9027. |
| Propensity Extra Trees | Smooth feature-fraction path enabled at U:10580–10581. |
| Pooled ET and ARD outcome candidates | Both treatment signs fitted and averaged. U:10947–10956,11251–11318. |
| Binary probability/logit pooling | Weighted NLL comparison with common squared-weight penalty and matched pooled family. U:14022–14089. |
| Stage-A ridge | Implemented as `max(0.001, 0.5/max(k_eff,10))`. AC:505–508,599–605. |
| Stage-A selection | DOF thresholds `0.85`, `1.35`, `1.65`. Adaptive Brier slack `min(0.008, 0.08 max(imp,0))`. AC:556–574. |
| Constant-contrast midpoint | Restriction to identity and intercept-only implemented. U:12604–12615. Remaining cross-validation dependency documented above. |
| Gate 6 integration | Actual supplied evidence reconciles. General input contract insufficient. D:3161–3264,3496–3515. |

### Continuous Gibbs verification

The synthetic regression at XA:852–874 produced a proper R-loss gain of `0.26171896`, with a unit weight sum and the expected treatment-sign, ordinary-scale and permutation behavior.

The implementation computes its score using the deployed damped prediction. The helper receives training quantities and has no query input.

Let

\[
r=\frac{\mathrm{num}}{\mathrm{den}},\qquad
b=\min(1,\max(0,r)),\qquad
d=\frac{2b}{1+b^2}.
\]

The correct proper-loss improvement is

\[
\Delta=\frac{\mathrm{den}}{\sum w_p}(2dr-d^2).
\]

For \(0<r\le1\),

\[
\Delta=
\frac{\mathrm{den}}{\sum w_p}
\frac{4r^4}{(1+r^2)^2}>0.
\]

For \(r>1\),

\[
\Delta=\frac{\mathrm{den}}{\sum w_p}(2r-1)>0.
\]

Thus the positive-gain argument survives. The universal equality at T:260 does not.

### RMST and pooled-outcome invariance

| Synthetic check | Maximum discrepancy |
|---|---:|
| Pooled RMST event treatment swap | 0.0 |
| Pooled RMST post-horizon perturbation | 0.0 |
| Pooled RMST LGB singleton versus batch | 0.0 |
| Pooled RMST Cox singleton versus batch | `2.22×10⁻¹⁶` |
| Final synthetic RMST predictions, three selected singleton comparisons | 0.0 |
| Pooled ET treatment swap, permutation and singleton | 0.0 |
| Pooled ARD treatment swap, permutation and singleton | 0.0 |

The additional final RMST experiment used 220 synthetic context observations, 43 queries and a CPU-only estimator with neural components disabled.

The pooled event Cox implementation can exhibit a one-unit floating-point discrepancy from batched matrix operations at U:6822–6824,7323–7329,8885–8893. The final synthetic predictions examined did not inherit it.

The pooled event-model helper enables nonlinear screening, but its individual positive/negative LGB hazard fits explicitly receive `use_r9_nonlinear_screen=False` at U:8797–8804. The component-level qualification should be made explicit.

I found no substantiated post-horizon outcome leakage or query-dependent fitting in these particular new paths.

### Binary pooling and calibration interpretation

The probability/logit competition evaluates separately optimized weights on the available OOF matrices. The selected family is carried into small-arm pooled shrinkage through `force_pool`.

The competition occurs before the final pooled-weight adjustment. Consequently, the selection criterion does not establish that the final shrunken weights minimize the same empirical risk.

The adaptive Stage-A Brier allowance intentionally permits some deterioration. The comment at AC:558 still describes a smaller maximum allowance than the executable expression at AC:565.

These choices are defensible regularization heuristics. They do not supply selection-adjusted evidence or establish universal calibration improvement.

## 3.9 Additional P2 findings

| Finding | Evidence and reproducible result |
|---|---|
| **P2-01C — Gibbs exactness qualifications** | U:4423–4435,4465–4473, T:260–263. A 20-row synthetic example with `r=2` gives gain `3` against the claimed expression's `1`. Scaling the helper's inputs by `10⁻¹⁰` changes weights from `[0,1]` to `[1,0]` through absolute floors. A six-expert fixture sums to `0.9999999999999999`. Upstream standardization limits practical exposure. |
| **P2-02C — LOO propensity terminology** | R3:3647–3651,3675–3702. With 24 alternating treatments and constant covariates, changing the focal treatment changes its own reported propensity from `0.5` to `0.5416667`. The full-sample intercept retains self-dependence. The outcome-independence claim remains valid. |
| **P2-03C — Midpoint clipped derivative** | U:12519–12538, T:87. At synthetic logit `−13`, positive treated outcome and contrast `0.32`, the clipped factual loss is locally flat. The implemented unregularized derivative is approximately `−0.45206`. The derivative claim requires qualification or correction. |
| **P2-04C — Nondefault fold-count inconsistency** | U:16623,16681, S:556–563, T:392. With configured two folds and balanced synthetic binary cohorts of 20 or 22 rows, production emits three effective folds while validation reconstructs two. The authoritative five-fold default is unaffected. |
| **P2-05C — Tied-class support sensitivity** | J:986–1003. Repeated XOR predictors preserve reversal invariance. With 28 copies of each predictor, arm-0 unsupported counts are `[60,60,60,60,60]`. With 33 copies of each, the over-budget tied class is dropped and counts become `[0,0,0,0,0]`. The candidate budget remains sensitive to redundant representation. |
| **P2-06C — Governance diff statement** | H:68,228 and L:1354 claim an empty protocol diff against M1j. Git independently reports two changed lines, P:22 and 184. These reconcile the linter and CLI specification. Numerical promotion thresholds remain unchanged. |

---

# 4. Independent Verification Matrix & Final Gate 3c Authorization

## 4.1 Frozen artifacts and development evidence custody

The frozen Iter-5 directory contains exactly four tracked files.

| Artifact | SHA-256 prefix | Verification |
|---|---|---|
| `scorecard.json` | `75aff890` | MATCH |
| `scorecard.md` | `68630dc7` | MATCH |
| `gate6_probes.json` | `ab7d7e50` | MATCH |
| `per_law.csv` | Independently regenerated | BYTE-EXACT |
| Original Gate 6 input | `4f2c2557` | MATCH |
| `honesty_r9.md` | `9b5c2f38` | MATCH to Entry 40 |

Evidence includes I:92–100, H:69–73, L:1344 and SM:44–58.

**Important custody qualification.** The requested `jobs/*.json` directory is absent from the frozen commit. The original scorecard's recorded sweep location is also unavailable in this environment.

I located the matching 112 development job records in the sibling checkout under:

`../onc-causal-inference-swarm-lab/docs/swarm/round9/dev_sweeps/round9_unified_iter5/jobs/`

All four summary artifacts in that checkout match the frozen copies byte-for-byte. The job files themselves are untracked there.

For reproducibility, I computed the following aggregate inventory commitment from sorted job filenames, a NUL separator and each file's binary SHA-256 digest.

```text
dd8c0165427771b89d3e20f3c3969a7af99dad61b9862dd1bf18103dd8659a09
```

This establishes the inventory examined during this audit. It does not provide a historical pre-existing commitment to those job files.

## 4.2 Independent scorecard reconciliation

I reconstructed the scorecard from the available candidate and historical baseline development records using the production adjudicator. I independently recalculated binary marginal bias and fractional-decile ECE from the stored arm predictions and oracle query arrays.

After accounting for generation timestamps and directory paths, the reconstructed gate objects, per-family results and per-law results match the frozen scorecard. The regenerated per-law CSV is byte-identical.

| Verification | Result |
|---|---:|
| Candidate job records | 112 |
| Unique job keys | 112 |
| Successful strict JSON records | 112 |
| Unique well-formed prediction digest strings | 112 |
| Recorded full-argument validation successes | 112 |
| Recorded strict digest successes | 112 |
| Factual jobs | 104 |
| Additional controls | 8 |
| Recorded candidate errors | 0 |
| Recorded invalid states | 0 |
| Committed internal Section 5 addendum | Present |
| Reconciled mandatory Gate 6 probes | 9/9 |

The validation and digest counts represent independently checked job-record assertions. The stored development records do not provide all original prediction objects and factual inputs needed to independently repeat all 112 complete validation and digest constructions.

### Gate reconstruction

| Gate | Independent result | Key evidence |
|---|---|---|
| **1 — ATE / RIC / CI** | **PASS** | F4 pooled RMS `0.7898421109 ≤ 0.80`. Maximum `1.042949 ≤ 1.12`. SC:76, SM:13. |
| **2 — CATE / gating** | **PASS** | Conditional slope `1.2411270173 ≤ 1.30`. SC:122, SM:14. |
| **3 — Arms / calibration** | **FAIL** | 16/18 sub-checks pass. Binary MB and ECE fail. SC:153–214, SM:15,24. |
| **4 — Abstention / bounds** | **PASS** | Recorded trap recall, coverage and structural results reconcile. SM:16,29–42. |
| **5 — Multimodal / numeric** | **PASS** | Recorded F2/F3 and paired control results reconcile. SM:17,26. |
| **6 — Invariance / Probe 6** | **PASS** | Nine mandatory passing probes. Raw source SHA-256 verified. SC:890, SM:44–58, GP:2–4,342–343. |

The F1 binary Brier comparison independently gives

\[
\frac{0.0145207023383-0.0136201715491}
{0.0145207023383}
=0.0620170270.
\]

**F1 Brier gain is +6.2017%, satisfying the 5% requirement.**

I verified the actual Gate 6 evidence and its normalization. I did not independently rerun the complete benchmark probe package or the full retired-suite regression package.

## 4.3 Independent scientific assessment of §4.4

### A. Achieved development performance

For each released factual binary job, I calculated

\[
\mathrm{MB}
=\frac12\sum_{a=0}^{1}
\left|\frac1{n_q}\sum_i
(\widehat\mu_a(X_{q,i})-\mu_a^*(X_{q,i}))\right|.
\]

I independently reconstructed ECE using the fractional allocation of tied prediction masses into ten equal-mass bins.

All 32 job-level metrics agree with the stored results to numerical tolerance.

| Development subset | Jobs | Mean MB | Mean ECE | Symmetric EIF reference |
|---|---:|---:|---:|---:|
| Seven regular-size binary laws | 28 | 0.02023539 | 0.03912922 | 0.01686168 |
| Small-sample valid law | 4 | 0.0718024 | 0.0801221 | 0.08647761 |
| All eight binary laws | 32 | **0.02668127** | **0.04425333** | **0.02556367** |
| Development requirement | — | ≤0.025000 | ≤0.040000 | — |

The regular-size **aggregate** clears both thresholds. The small-sample law has a substantial effect on the combined averages.

### B. The internal claim that all seven regular-size laws pass is incorrect

I:110 states that all seven regular-size laws individually pass both metrics.

The independent law-level calculations give the following results.

| Regular-size binary law | MB | ECE | Both pass |
|---|---:|---:|---|
| F1 | 0.0158994 | 0.0412918 | No |
| F2 | 0.0300346 | 0.0442691 | No |
| F3 | 0.0250032 | 0.0477564 | No |
| F4 | 0.0157432 | 0.0449364 | No |
| F5 sparse positivity | 0.0177516 | 0.0314721 | Yes |
| F5 supported overlap | 0.0229453 | 0.0318410 | Yes |
| F6 | 0.0142704 | 0.0323377 | Yes |

Evidence includes PL:2,6,7,9,18,20,24.

| Criterion | Individually passing regular-size laws |
|---|---:|
| MB | 5/7 |
| ECE | 3/7 |
| Both | **3/7** |

The protocol uses aggregate metrics for these checks. This correction does not introduce a new per-law promotion requirement. It materially changes the interpretation that all residual calibration difficulty can be attributed to the small-sample law.

### C. Symmetric-arm EIF reference

The population variance decomposition underlying T:661–663 is valid under the stated causal and regularity assumptions.

For arm-specific augmentation variances,

\[
V_a=\frac1n E\left[
\frac{\mu_a^*(X)(1-\mu_a^*(X))}{e_a^*(X)}
\right],
\]

the corresponding ATE influence-function decomposition gives

\[
V_0+V_1
=\mathrm{EIF\_SE}^2-\frac{\operatorname{Var}(\tau^*(X))}{n}.
\]

The symmetric-arm approximation becomes

\[
\mathrm{Sym\_EIF}
=\sqrt{\frac{V_0+V_1}{\pi}}.
\]

Substitution of the stored EIF standard error and empirical query treatment-effect variance reproduces the reported means to rounding.

- Regular-size reference **0.01686168**.
- Small-sample reference **0.08647761**.
- Combined reference **0.02556367**.

The combined reference exceeds `0.0250`.

Two qualifications are essential.

First, the calculation combines a population reference variance with empirical query moments. The job-level substitution is an approximation to the population identity. See G:2558–2589,3418–3426,3820–3821.

Second, by concavity,

\[
\frac{\sqrt{V_0}+\sqrt{V_1}}2
\le \sqrt{\frac{V_0+V_1}{2}}.
\]

The symmetric reference is an **upper bound** on the corresponding Gaussian arm-average expression when the arm variances differ. Its value above the threshold cannot establish impossibility of satisfying that threshold.

### D. Cauchy–Schwarz calculation

Writing

\[
s_a=E\sqrt{\mu_a^*(X)(1-\mu_a^*(X))},
\]

Cauchy–Schwarz establishes

\[
\sqrt{V_a}\ge\frac{s_a}{\sqrt{n\bar e_a}}.
\]

This is a legitimate variance inequality. The Gaussian conversion to mean absolute error requires an additional distributional approximation.

The 32 job JSONs do not supply every population propensity moment needed to reproduce the asserted exact bound directly.

Using their empirical arm probabilities with balanced propensity means yields the following independent reconstruction.

| Subset | Empirical CS reference |
|---|---:|
| Regular-size laws | 0.01366433 |
| Small-sample law | 0.0856171 |
| Overall | 0.02265842 |

Optimizing over the unknown mean propensity gives the weaker propensity-agnostic expression

\[
\frac{\sqrt{2/\pi}}{2\sqrt n}
\left(s_0^{2/3}+s_1^{2/3}\right)^{3/2},
\]

with aggregate empirical value `0.02265665`.

I additionally enumerated the eight equiprobable covariate cells of the **development-only** small-sample law at G:1707–1717.

| Small-sample quantity | Independent calculation |
|---|---:|
| \(V_0\) | 0.01183689156 |
| \(V_1\) | 0.01165712183 |
| Cauchy–Schwarz reference | **0.0857726858** |
| Symmetric-arm EIF reference | **0.0864776082** |
| Gaussian arm-specific expression | 0.0864769753 |

The variances differ. The Cauchy–Schwarz and symmetric-arm values do not coincide identically.

Substituting the symmetric reference for the small-sample Cauchy–Schwarz term approximately reproduces the reported aggregate `0.0228`. That substitution is mathematically unjustified.

**I therefore cannot certify the claimed exact `CS_LB=0.0228`.** More importantly, even that claimed lower reference is below the required `0.0250`.

### E. Why the efficiency argument cannot waive Gate 3

Four independent considerations apply.

1. **The efficiency reference is asymptotic.** It does not establish a finite-sample minimax lower bound for the implemented adaptive, potentially biased and regularized estimator. T:671 acknowledges this limitation.
2. **The symmetric reference has the wrong inequality direction for an impossibility argument.** A reference exceeding the threshold does not establish a lower bound exceeding the threshold.
3. **Marginal coherence is enforced on the context population.** The scored query-arm means introduce additional sampling and modeling considerations.
4. **ECE requires a separate argument.** An efficient marginal mean does not establish a lower bound of `0.0400` for the fractional-decile calibration error. Four regular-size laws already exceed the ECE threshold individually.

The small-sample law's observed MB of `0.0718` being below the symmetric reference of `0.0865` is entirely compatible with finite-sample randomness and shrinkage. It does not demonstrate attainment of an efficiency limit.

### P1-05C — Scientific overstatement in the efficiency disposition

**Evidence:** T:660–671, I:108–111, H:230.

The no-further-tuning recommendation is scientifically reasonable given the limited development draws and repeated candidate iteration.

The stronger claims of an exact coincident Cauchy–Schwarz floor, seven individually passing regular-size laws and an efficiency-based explanation sufficient to dispose of both residual failures are unsupported.

I recommend retaining the transparent failed scorecard and revising the scientific discussion accordingly. I do not recommend another round of unconstrained optimization against these same development draws.

**Efficiency-floor disposition: WAIVER DENIED.**

## 4.4 Governance and frozen provenance matrix

| Requirement | Independent result |
|---|---|
| Exact requested HEAD | PASS |
| Branch tip matches HEAD | PASS |
| Final tracked, ignored and untracked cleanliness | PASS — zero entries |
| Estimator/benchmark tree equality against `7ee4de96` | PASS |
| Live direct generator SHA-256 | PASS — `12951753…` |
| Live manifest commitments | PASS |
| Strict frozen provenance | PASS — `(True, 'ok')` |
| Current five recorded file commitments | PASS — 5/5 |
| Historical M1j commitments against their historical Git object | PASS — 8/8 |
| Retired-suite locks | PASS — 9/9 |
| Shared ACTIVE registry | Empty |
| Historical R5 merger | PASS — 48/48, non-authoritative |
| External honesty-log commitment | PASS |
| Internal §5 addendum | PRESENT |
| Numerical promotion threshold preservation | PASS |
| Literal claim of zero protocol edits since M1j | FAIL — two specification lines changed |
| Recorded R9 sealed executions | 0 |
| Complete independent full legacy and R8 regression replay | Not established |
| Development Gate 3 | **FAIL** |
| Zero open technical P0/P1 defects | **FAIL** |

The independently observed worktree-content commitment is

```text
8a1dfd8c1dc81f4a55ac51eeaa9b2e223fd9bbe8ee43be2f2ff05d2b3a3f7491
```

Evidence includes M:25–26, H:61–101,226–231, I:86–114, L:1341–1367, R9:240–435 and XV:1362–1407.

The internal and honesty sign-offs refer to the preceding addendum-stage commit `e2f0ef9f`. The final audited HEAD preserves its estimator tree. Independent verification of the present HEAD is recorded here.

The quantitative threshold profiles are unchanged against Audit #2b. No retroactive numerical threshold alteration was found.

## 4.5 Verification limitations

The following limitations are relevant to the final disposition.

- The original adaptive-projector realization lacks a fully specified reproducible random construction.
- The development job files were available through an untracked sibling inventory. Their aggregate outputs reconcile exactly with the committed artifacts.
- I independently verified the submitted strict-validation and digest success records. I could not regenerate all original full prediction objects from those JSON summaries.
- The actual Gate 6 report and source commitment were reconciled without rerunning the benchmark probe suite.
- Targeted historical and synthetic regressions were executed in memory. The four relevant legacy checks passed, with the serializer portion of X35:608–638 separately rerun after correcting an in-memory filesystem simulation that had obscured genuine encoder provenance.
- The complete legacy regression package and retired R8 replay are not independently certified by this audit.
- Synthetic custody counterexamples establish verifier behavior. No production sealed results were generated or inspected.

These limitations do not weaken the affirmative blocker demonstrations.

## 4.6 Final authorization statement

P:127 makes all six promotion gates mandatory. P:150 defines the applicable binary arm requirements. P:186 requires development-gate passage and unconditional external verification of zero open P0/P1 defects before the one-shot evaluation.

Neither prerequisite has been met.

### A. Technical and governance readiness

**BLOCK — zero open P0/P1 defects cannot be certified.**

At minimum, remediation must address the following before another authorization review.

1. Close the post-loop AST mutation bypasses.
2. Require complete state-dependent fallback evidence and reject the reproduced joint-omission and narrowed-bound mutations.
3. Prevent authoritative sealed verification from accepting incomplete provenance, roster, validation or numerical evidence.
4. Resolve genuine v2/v3 wire-version compatibility.
5. Eliminate inner-validation dependence in midpoint calibration.
6. Enforce feasible ESS, factual arm counts and cross-field diagnostic identities.
7. Authenticate the mandatory Gate 6 roster and strengthen one-shot execution enforcement.
8. Correct the efficiency disposition and preserve independently committed development evidence.

### B. Overall Gate 3 authorization

**BLOCK — one-shot unsealing is not authorized for commit `7efe116ec856ea8a03c2b1c43ded5ea96844fa72`.**

I support preserving the existing `d8_strict` thresholds without relaxation. I also support avoiding additional opportunistic tuning against the small development sample.

A transparent decision to stop tuning does not satisfy the existing promotion protocol. Any prospective governance exception would require explicit consideration by the sign-off authorities, a corrected scientific rationale and resolution of the independent technical blockers.

**Maintain `adv_r9_sealed` in its current unconsumed state.**

`[HOLD: R9_SEALED_UNSEAL]`

**Astra — Independent External Scientific and Statistical Auditor**  
**Round 9 Audit #2c — Final Gate 3c disposition: BLOCK**