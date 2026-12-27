# Astra — Round 9 Pre-Freeze Re-Audit #2f

**Milestone 3f | Independent scientific, statistical and verification audit**

| Determination | Verdict |
|---|---|
| **A — Technical, scientific and custody readiness** | **BLOCK** |
| **B — One-shot unsealing authorization** | **[HOLD: R9_SEALED_UNSEAL]** |

I independently reproduced **one genuine valid-producer regression** in the integration between the RMST estimator, the revised schema and both evaluation runners. It satisfies the explicit blocking criterion in the 2026-12-27 13:16 EST capped-audit directive.

The frozen checkout, Track A invariance, Sweep 10 provenance, calibration results and the original positivity regression checks passed. I found no demonstrated outcome, fold or query leakage.

**No sealed, retired or restricted prose estimator fits were conducted. The live claim registry remains absent. The checkout remained spotless.**

---

## 1. Repository identity and frozen custody

| Independent check | Result |
|---|---|
| Exact requested HEAD | PASS |
| Initial `git status --porcelain --ignored` | Empty |
| Final `git status --porcelain --ignored` | Empty |
| Frozen estimator and benchmark diff | 0 bytes |
| Specified Track A diff against `2bbeba8a` | 0 bytes |
| Both frozen Git subtree identities | MATCH |
| Shared live provenance | `(True, 'ok')` |
| Dedicated live provenance, including manifest and estimator-tree requirements | `(True, 'ok')` |
| Development and sealed manifest commitments | MATCH |
| Retired execution locks | 9/9 rejected |
| Shared active fresh-suite registry | Empty |
| Live external claim directory | Absent |
| Recorded R9 sealed executions | 0 |
| Recorded R9 prose sealed executions | 0 |
| Strict promotion thresholds | Unchanged |

**Audited HEAD**

```text
81d250761e0a611de5b4d4584741276eb77619d1
```

**Frozen estimator baseline**

```text
de812e63c16080665e4b991f292b1c42bdcb970b
```

**Independently recomputed worktree commitment**

```text
47e36bc5cfecd059664a5bac14db1497791de8b71a4e01ae86d49de8c445f008
```

**Direct generator SHA-256**

```text
1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783
```

The documented worktree commitment beginning `67e86552` correctly describes `069075ac`. The subsequent commit changed only the three governance documents.

I independently compared the complete threshold-profile syntax trees across `2bbeba8a`, `b6e58b7f` and HEAD. They match. Both dedicated scoring paths retain `d8_strict`.

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:94–117,315–573,3212,3485–3528,3783`, `scripts/swarm/run_sealed_eval.py:58–79,1048–1155,1315–1323`, `scripts/swarm/run_r9_dev_sweep.py:89–209`, `docs/swarm/round9/protocol_r9.md:145–174`, `docs/swarm/honesty_guard_log.md:1443–1453`.

---

## 2. Audit #2e closure matrix

I evaluated both the original counterexamples and the broader claims of closure. Partial findings below include residual defects with revised severity.

| Audit #2e finding | Status | Independent result |
|---|---|---|
| P0-01D — Authoritative verification | **PARTIAL** | Original attacks rejected. Job claim identifiers remain unauthenticated. |
| P0-02D — One-shot recovery | **PARTIAL** | Original recovery attacks rejected. Ledger loss and timestamp validation gaps remain. |
| P1-01E — Valid-producer rejection | **PARTIAL** | Direct fixtures pass. Both runners reject legitimate small-horizon predictions. |
| P1-01D — Structural evidence | **PARTIAL** | Requested mutations rejected. Additional internally impossible evidence survives. |
| P1-02D — Numerical feasibility | **PARTIAL** | Original impossible ESS cases rejected. Joint clipping/share constraints remain incomplete. |
| P1-03D — Gate 6 and candidate identity | **CLOSED** | All requested negative checks rejected. |
| P1-04D — Positivity representation | **CLOSED** | All four fixture families passed, including balanced predictors and finite-float recodings. |
| P2-01D — Generator alias firewall | **CLOSED** | All three mutations rejected by both layers. |
| P2-02D — Theory alignment | **PARTIAL** | Leverage qualification corrected. A numerical tolerance discrepancy remains. |
| P2-01E — Historical commitments | **PARTIAL** | R6/R7 notes corrected. Two independent historical carry-forward claims are inaccurate. |

**Total — 3 CLOSED, 7 PARTIAL, 0 wholly OPEN.**

The historical P0 classifications do not carry forward automatically. I reassessed the residual defects under the capped-audit rule.

---

## 3. Category A — Scientific and valid-producer findings

### P1-01F — Both evaluation runners reject valid RMST producer outputs after the M3f schema change

**Severity — P1 major, blocking under directive #1185**

The direct P1-01E schema remediation succeeds. The production integration remains defective.

#### 3.1 Original producer fixtures

The binary boundary fixture reproduced exactly.

| Quantity | Independent result |
|---|---:|
| Mean arm-0 augmented score | 1.0000083646499172 |
| Maximum arm-0 augmented score | 1.0006405473662359 |
| Clipped arm-0 bound | `[1.0, 1.0]` |
| Full validation | PASS |
| Strict v3 digest | PASS |

The original 160-row synthetic RMST demotion fixture also passes both direct interfaces at every requested horizon.

| Synthetic horizon | Direct validation | Strict v3 | Runner-derived validation |
|---:|---|---|---|
| `1e-30` | PASS | PASS | **REJECT** |
| `1e-14` | PASS | PASS | **REJECT** |
| `1e-10` | PASS | PASS | PASS |
| `1.0` | PASS | PASS | PASS |
| `1000.0` | PASS | PASS | PASS |

The correctly normalized interval was `[-0.505, 0.505]` at all five scales.

At the two smallest horizons, both runners reconstructed `[-0.82, 0.82]` instead. They assigned incorrect upper outcome bounds to **144 of 160 observations**.

#### 3.2 Independent end-to-end regression against Audit #2e HEAD

I constructed a separate, valid synthetic RMST study using:

- 16 observations with alternating treatment.
- One constant manual predictor and two queries.
- All events observed at `0.3 × H`.
- The production `UnifiedCausalPipelineV35.round9_unified()` constructor with sequential CPU folds.

This produces a legitimate global-abstention prediction with normalized Manski bounds `[-0.5, 0.5]`.

I loaded the prior schema directly from Git into memory and compared the same unmodified prediction under both revisions. I also verified that the relevant runner helper implementations are unchanged between revisions.

| Horizon | `b6e58b7f` runners | M3f runners | M3f strict v3 | In-memory corrected runners |
|---:|---|---|---|---|
| `1e-30` | PASS | **REJECT** | PASS | PASS |
| `1e-14` | PASS | **REJECT** | PASS | PASS |
| `1e-12` | PASS | **REJECT** | PASS | PASS |
| `1e-10` | PASS | PASS | PASS | PASS |
| `1.0` | PASS | PASS | PASS | PASS |
| `1000.0` | PASS | PASS | PASS | PASS |

At `H=1e-14`, the producer emitted `[-5e-15, 5e-15]`. The runner reconstructed `[-8.5e-15, 8.5e-15]`.

All 16 factual upper bounds were incorrect.

I additionally reproduced the regression at `H=1e-6` with observed events occurring `5e-13` before the horizon.

#### 3.3 Root cause

The estimator determines horizon membership using normalized time.

```python
t_raw_norm >= 1.0 - 1e-12
```

Both evaluation runners instead use an absolute subtraction in outcome-time units.

```python
t >= h_val - 1e-12
```

Consequently, whenever `H <= 1e-12`, every nonnegative event time satisfies the runner condition.

M3f appropriately tightened the schema's outcome-unit tolerances. This exposed the existing runner inconsistency and introduced a reproducible rejection of predictions the previous revision accepted.

**Exact evidence**

- `oci/swarm_pipeline/unified_v3.py:16674–16682`
- `oci/swarm_pipeline/stratified_bounds.py:1057–1085`
- `oci/swarm_pipeline/schema.py:525–531,705–764`
- `scripts/swarm/run_r9_dev_sweep.py:267–276,906–929`
- `scripts/swarm/run_r9_sealed_eval.py:1153–1162,1182–1199`
- Prior `b6e58b7f:oci/swarm_pipeline/schema.py:849–871`

#### 3.4 Required correction

Use one shared, normalized RMST context-bound reconstruction consistent with the producer in both runners. Preserve the tightened schema tolerances.

The following calculation passed all my affected fixtures when substituted in memory.

```python
t_norm = np.asarray(study.event_time_ctx, dtype=np.float64) / H
y_lo = np.clip(t_norm, 0.0, 1.0) * H
observed = (
    (np.asarray(study.event_indicator_ctx) == 1)
    & (t_norm < 1.0 - 1e-12)
)
y_hi = np.where(observed, y_lo, H)
```

The correction requires regression coverage through the actual adjudicator and dedicated full-argument validation entry points.

**Scientific disposition:** This defect occurs on unmodified, valid producer output without filesystem interference. It therefore qualifies for the capped audit's blocking exception. I established no incidence rate on the confidential suite.

---

## 4. Category B — Secondary harness and evidence hardening

These findings are appropriate for Round 10 tracking under directive #1185. None independently drives my unsealing hold.

### 4.1 P0-01D — Full-roster authoritative verification replay

I constructed a separate 432-job synthetic inventory with genuine serialized prediction objects, emission commitments, temporary claims, completion ledger entries and note-bearing synthetic studies. Study generation, evaluation and scoring dependencies were replaced in memory.

The production verifier executed without caller-supplied verification hooks.

| Synthetic experiment | Result |
|---|---|
| Clean canonical registry | Authoritative verification TRUE |
| Clean offline pinned receipt | Authoritative verification TRUE |
| Full-argument candidate validations | 224 |
| Altered receipt without independent anchor | Authoritative verification FALSE |
| Altered receipt with original pinned hash | REJECT |
| Incorrect job suite | REJECT |
| Incorrect study ID | REJECT |
| Non-null error | REJECT |
| Non-null traceback | REJECT |
| Deleted prediction artifact | REJECT |
| One-second interval with `1e12` seconds reported | REJECT |
| Missing workers or resumed count | REJECT |
| Incorrect Gate 6 pin | REJECT |
| Jointly modified Gate 6 error and reference | REJECT |

**Residual P2-01F — Job-level claim identity.** Changing either `claim_id` or `claim_nonce` in an individual job still produced authoritative verification TRUE with all 224 validations completed.

The corresponding emission commitments and original receipt remained unchanged.

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:1410–1428,1538–1570,2266–2269,2371–2406,2700–2742,3120–3139,3267–3350`.

### 4.2 P0-02D — Interrupted-run recovery

The original negative cases passed independently.

| Recovery check | Result |
|---|---|
| Fresh nonempty output directory | REJECT |
| Fresh worker adopting existing jobs | REJECT |
| Missing or moved output directory | REJECT without recreation |
| Recreated empty directory with intact ledger | REJECT |
| Invalid interruption string | REJECT |
| Incorrect ledger claim ID | REJECT |
| Missing/corrupt job, commitment or NPZ | 12/12 acquisition and worker checks rejected |
| Estimator-construction attempts during those 12 checks | 0 |
| Registry parent-directory fsync | Observed |
| Terminal `scoring_locked` preceding scorecard emission | Confirmed |
| Interruption downgrade after scoring lock | REJECT |

**Residual P1-02F — External progress loss.** The ledger loader returns an empty inventory when the file is absent. It also accepts a truncated empty file.

I independently removed the temporary checkpoints and separately simulated each ledger-loss condition. Both recovery acquisitions succeeded. Both reached the estimator-construction sentinel.

No estimator was constructed or fitted.

A modified ledger `run_nonce` was also accepted while the stable claim ID remained unchanged.

The current ledger protects retained entries, but its completeness during interruption has no independently retained commitment.

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:1275–1369,1668–1704,1747–1779,1895,2043–2044,2157–2161,3556–3584`.

**Residual P2-02F — Timestamp validation.** The literal `"invalid"` is rejected. I also obtained successful recovery using a nonstandard timestamp separator and an invalid `+00:75` offset. The parser normalizes the latter.

**Evidence:** `scripts/swarm/run_r9_sealed_eval.py:294–304,2014–2025`.

**Residual P2-03F — Order-dependent regression test.** Running `test_audit2e_p0_01d_and_p0_02d_closures` alone fails with `ImportError`. Its synthetic generator module omits dependencies required by the lazily imported development adjudicator. The combined test invocation passes.

**Evidence:** `tests/test_r9_sealed_runner.py:2469–2496`, `scripts/swarm/run_r9_sealed_eval.py:1226–1231`, `scripts/swarm/run_r9_dev_sweep.py:58–62`.

---

## 5. Structural and numerical validation

### 5.1 P1-01D — Structural evidence

| Mutation family | Full validation rejected | Strict v3 rejected |
|---|---:|---:|
| Single deletion/null | 32/32 | 32/32 |
| Double deletion/null | 240/240 | 240/240 |
| **Complete omission matrix** | **272/272** | **272/272** |
| Four RMST arm substitutions | 4/4 | 4/4 |
| Additional reported structural contradictions | 11/11 | 11/11 |

The requested contradictory counts, overlap diagnostics, extreme fractions, demotion flags, negative weights, horizon classes, non-nesting intervals and removed-section cases all failed.

All four arm substitutions changed the encoded v3 digest. Strict v3 correctly raises before returning a digest for those malformed objects, so digest inequality was independently demonstrated using the same v3 encoder with strict validation disabled.

The explicit legacy `regime=None` sensitivity-bound fixture passed. Its inconsistent counterpart failed.

**Residual P2-04F — Coupled training-evidence contradictions.**

On the original synthetic demotion fixture, both interfaces accepted `f_ext_tr=1.0` while retaining `ess_rb_tr=1.0` and 40 supported arm observations among at most 80 training observations.

If every fitted propensity is below 0.05, the producer's overlap-ratio formula requires a value below 0.1. The submitted value of 1.0 is impossible.

Both interfaces also accepted a zero overlap ratio with zero extreme fraction in the same eligible training configuration.

Strict v3 additionally accepted an unsupported training count of 41 where factual validation established an arm count of 40.

These mutations changed the digest. They demonstrate incomplete semantic validation of altered evidence.

**Evidence:** `oci/swarm_pipeline/stratified_bounds.py:1284–1317`, `oci/swarm_pipeline/schema.py:2719–2933,3020–3168,3703–3778,3872–4106`.

### 5.2 P1-02D — Numerical feasibility

All requested negative cases failed under both interfaces.

| Synthetic mutation | Both interfaces |
|---|---|
| Positive leave-one-out ESS `1e-10` with matching ratio | REJECT |
| Effective rank `0.5` with matching ratio | REJECT |
| Zero IPW ESS with positive arm population | REJECT |
| IPW ESS `1`, maximum share `1`, arm population 80 | REJECT |
| Legitimate RMST ESS `0` | PASS |
| Legitimate RMST ESS `1` | PASS |
| Legitimate discrete minimum ESS boundary | PASS |

The independently enumerated discrete Kish minimum agreed exactly with the implementation across eight tested populations. For 80 observations, the computed minimum was `1.01586160746933`.

**Frozen v2 golden vectors — 4/4 byte-exact.**

**Residual P2-05F — Incomplete joint ESS/share constraint.**

Both interfaces accepted the following internally adjusted synthetic evidence:

- Arm population 80.
- ESS 2.0.
- ESS ratio 0.025.
- Maximum normalized weight share 0.5.

The stated clipping ratio implies that every normalized weight must be at least `0.00005` when the maximum share is 0.5. Concentrating the remaining mass as strongly as possible gives

\[
ESS \ge
\frac{1}{0.5^2+0.4961^2+78(0.00005)^2}
=2.01566004587.
\]

The accepted ESS of 2.0 is therefore impossible for that clipped producer.

The issue affects fabricated evidence. I found no corresponding valid-producer rejection.

**Evidence:** `oci/swarm_pipeline/feasibility.py:60–86,775–805`, `oci/swarm_pipeline/schema.py:2687–2718,3343–3398,3407–3455`, `tests/test_r9_track_b_feasibility_bounds_support.py:3175–3182`.

---

## 6. Positivity, leakage and anti-cheating

### 6.1 P1-04D — Positivity screening

All required fixture families passed.

| Synthetic fixture | Unsupported counts per arm | Representation/swap discrepancies |
|---|---|---:|
| XOR, 1 copy | `[60,60,60,60,60]` | 0 |
| XOR, 28 copies | `[60,60,60,60,60]` | 0 |
| XOR, 33 copies | `[60,60,60,60,60]` | 0 |
| XOR, 50 copies | `[60,60,60,60,60]` | 0 |
| Unbalanced 70 noisy predictors | `[60,60,60,60,60]` | 0 |
| Balanced 70 noisy predictors | `[60,60,60,60,60]` | 0 |
| All three specified three-level recodings | `[60,60,60,60,60]` | 0 |
| Extreme finite and adjacent floating-point recodings | `[60,60,60,60,60]` | 0 |

I independently executed the previous implementation from Git.

- The balanced fixture recovered all **600 previously missed validation-mask entries**.
- The unbalanced fixture improved from `[42,43,46,48,43]` to complete detection, recovering 156 entries across both arms.
- The three-level coding counterexample reproduced against the previous revision and disappeared at HEAD.
- The randomized balanced null control produced zero unsupported observations.
- Perturbing held-out treatment assignments changed zero corresponding held-out masks.

**Evidence:** `oci/swarm_pipeline/joint_support.py:825–870,936–1169`, `tests/test_r9_track_b_feasibility_bounds_support.py:4492–4545,4772–4818,5075–5150`.

### 6.2 Outcome, fold and query isolation

Independent synthetic checks produced the following results.

| Diagnostic | Maximum absolute change |
|---|---:|
| Held-out propensity after outcome perturbation | 0.0 |
| Held-out arm-0 prediction | 0.0 |
| Held-out arm-1 prediction | 0.0 |
| Both held-out Riesz predictions | 0.0 |
| Excluded-fold calibration inputs | 0.0 |
| Reversed-query arm predictions and CATE | 0.0 |
| Singleton-query arm predictions and CATE | 0.0 |
| Duplicated-query arm predictions and CATE | 0.0 |
| Subset-query arm predictions and CATE | 0.0 |

The four selected Track A pytest regressions passed. The additional direct fold instrumentation also passed.

I found no demonstrated outcome leakage, fold contamination, query dependence or deliberate benchmark shortcut. These finite checks cannot establish universal absence of conceptual overfitting.

**Evidence:** `tests/test_r9_track_a_audit2a_fixes.py:278–378,631–696,938–1084`, `tests/test_r9_track_b_feasibility_bounds_support.py:1445–1493,2620–2680`.

### 6.3 P2-01D — Static firewall

| In-memory mutation | Full firewall | Standalone Layer 2 |
|---|---|---|
| Nested generator `yield` | REJECT | REJECT |
| Nested generator `yield from` | REJECT | REJECT |
| Generator-expression alias | REJECT | REJECT |

Each full-firewall mutation produced two violations.

- Clean perimeter — **36 files, zero violations**.
- Active pipeline — **26 modules, zero `np.empty(` calls**.
- Active benchmark imports — **zero**.

**Evidence:** `benchmarks/swarm_bench_v1/anti_cheating.py:1031–1039,1168–1176,2852–2878`, `tests/test_adversarial_healthcare_r9_dgps.py:2760–2779`.

---

## 7. Gate 6 authentication and Sweep 10

### 7.1 P1-03D — Public probe authentication

Both `_normalize_gate6_report` and `_load_gate6_json` rejected every requested mutation.

| Mutation | Result |
|---|---|
| Joint error and reference inflation to 999 | REJECT |
| Query component `5e-13` with reported zero maximum | REJECT |
| Treatment-swap component exceeding tolerance by `5e-10` | REJECT |
| Fractional total count `9.9` | REJECT |
| Fractional passing count `9.8` | REJECT |

The actual `--score-only` path also rejected mixed synthetic commit identities across all 112 copied development records.

I independently regenerated 16 public reference quantities using the public study constructors, with **maximum discrepancy 0.0**.

| Gate 6 property | Result |
|---|---|
| Raw candidate stamp | MATCH |
| Raw variant stamp | MATCH |
| Passing probes | 9/9 |
| `roster_verified` | True |
| `evidence_verified` | True |
| Normalized artifact regeneration | Byte-exact |

Raw report SHA-256:

```text
bf5a4e71b69ef18abc4251d2bf1f10655230c3a4fe6a93073d6f76e5cc321a19
```

Normalized report SHA-256:

```text
b494360f3f7e54e0991689796ac332613754f1620c0e57e6cdde5c3344ccd7f9
```

**Evidence:** `scripts/swarm/run_r9_dev_sweep.py:2919–2946,3324–3348,3374–3393,3443–3455,3499–3516,3845–3890,4153–4216`.

### 7.2 Uniform Single-Commit Sweep 10

The frozen checkout contains the six committed companion files. I independently read the 112 underlying job JSONs from the sibling `onc-causal-inference-swarm-lab` inventory, following the same custody arrangement documented in Audit #2e.

**Exact candidate commit**

```text
8798705dc6b8beb91de08b7e18c13b7b88cd191f
```

**Independently recomputed aggregate jobs SHA-256**

```text
55d6a66cb7ec151c4fd56a8c83d0e7b153dac57e4ea46e4f25659a788be0e62e
```

| Independent reconciliation | Result |
|---|---:|
| Job hashes matching manifest | 112/112 |
| Unique job keys | 112 |
| Successful jobs | 112/112 |
| Full-argument validation recorded | 112/112 |
| Strict digest success recorded | 112/112 |
| Factual coverage | 104/104 |
| Invalid states | 0 |
| Distinct candidate commits | 1 |
| Released binary arms replayed | 64/64 |
| Null slopes | 0 |
| Null CITLs | 0 |
| Degenerate arms | 0 |
| Maximum calibration discrepancy | 0.0 |
| Maximum independently computed KKT residual | `2.5673411746e-9` |
| Mean binary calibration slope | `1.092126139451` |

All six companion files matched their sibling copies byte-for-byte.

I regenerated the scorecard JSON and jobs manifest using their original generation timestamps. Both matched byte-for-byte. The Markdown, per-law CSV and normalized Gate 6 report also matched byte-for-byte.

Run metadata reconciled with the inventory, candidate identity, job counts, worker count, recorded runtime bounds and generation chronology. Historical wall-clock timing cannot be independently recovered from static records alone.

The first five gate payloads are identical to Sweep 9.

**Evidence:** `scripts/swarm/run_r9_dev_sweep.py:494–678,1187–1205,3083–3100,3666–3721`, `docs/swarm/round9/dev_sweeps/round9_unified_m3f/jobs_sha256_manifest.json:2–120`, `run_meta.json:2–10`, `scorecard.json:153–214,1230`.

### 7.3 Development gate results

| Gate | Verdict |
|---|---|
| 1 — ATE | PASS |
| 2 — CATE | PASS |
| 3 — Arm calibration and accuracy | **FAIL** |
| 4 — Abstention and bounds | PASS |
| 5 — Multimodal and numeric controls | PASS |
| 6 — Invariance | PASS |

Gate 3 passed **16/18** checks. Its only failures were:

| Development metric | Observed | Dev limit |
|---|---:|---:|
| `bin_ece` | 0.044214 | 0.040 |
| `bin_marginal_bias` | 0.026700 | 0.025 |

The seven regular-size development laws independently reconciled to ECE `0.039084` and marginal bias `0.020256`, with 3/7 satisfying both individual limits.

I recognize the explicit prospective USER exception for these two development metrics. The technical hold arises exclusively from the valid-producer regression.

**Evidence:** `docs/swarm/round9/dev_sweeps/round9_unified_m3f/scorecard.md:10–28`, `scorecard.json:153–214`, `scripts/swarm/run_r9_dev_sweep.py:116–119,2274–2299`.

---

## 8. Theory and historical commitments

### 8.1 P2-02D — Leverage qualification

The revised leverage qualification is correct.

| Synthetic fixed-penalty diagnostic | Result |
|---|---:|
| Raw focal leverage | 0.912878787879 |
| Implemented ceiling | 0.90 |
| Original focal propensity | 0.454545454545 |
| Flipped focal propensity | 0.583333333333 |
| Absolute shift | 0.128787878788 |
| Constant-design shift | 0.0 |

The theory correctly limits exact fixed-penalty cancellation to unclipped leverage and separately qualifies adaptive penalty selection.

The new discrete partition description also matches the implemented centered, normalized spectral construction.

**Residual P2-06F — Theory tolerance mismatch.** The theory specifies `1e-9` for dimensionless width reduction. Both validation implementations use `1e-7`.

An additive `5e-8` mutation passed both interfaces. An additive `2e-7` mutation failed both.

The unconditional “100% parity” wording also overstates the demonstrated equivalence, particularly when factual observations are unavailable to the standalone digest.

**Evidence:** `docs/swarm/round9/theory_notes_r9.md:121,233,403,423`, `oci/swarm_pipeline/round3_components.py:3720–3731`, `oci/swarm_pipeline/schema.py:1370–1372,3948–3950`.

### 8.2 P2-01E — Historical commitment reconciliation

The corrected R6/R7 recomputation notes matched all three labeled dependency revisions.

| Revision | R6 prefix | R7 prefix |
|---|---|---|
| `f6421215` | `86d12c64bf01` | `3ca66a5d3e7b` |
| `b6e58b7f` | `58133f374e30` | `eb1269b45403` |
| `069075ac` | `dc7f04848a3f` | `19f55ab7bc39` |

Both historical closing commitments reproduced using their historical dependency trees.

| Document | SHA-256 occurrences verified |
|---|---:|
| `internal_audit_03_prefreeze.md`, Section 8 | 17/17 |
| `honesty_r9.md` | 46/46 |
| `honesty_guard_log.md`, Entry 43 | 4/4 |
| **Total** | **67/67** |

**Residual P2-07F — Historical carry-forward wording.**

`honesty_r9.md:77–85` describes the listed M1j commitments as carried untouched from `c8370880` into `14895d96`.

Two files changed between those commits.

| File | Documented earlier prefix | Actual `14895d96` prefix |
|---|---|---|
| `tests/test_unified_v35.py` | `8dfa46184a` | `73eff787a7` |
| `theory_notes_r9.md` | `c1e637d2fe` | `2b13ff83e0` |

The listed hashes correctly describe `c8370880`. The carry-forward assertion is inaccurate. Current M3f commitments remain correct.

**Evidence:** `docs/swarm/round9/honesty_r9.md:77–86,102–103`, `docs/swarm/round9/internal_audit_03_prefreeze.md:223–269`, `docs/swarm/honesty_guard_log.md:1433–1455`.

---

## 9. Final consolidated defect register

I classify the residual issues according to their demonstrated impact. The secondary category includes local custody, fabricated-evidence validation, regression-test isolation and documentation accuracy.

| ID | Severity | Category | Open defect |
|---|---|---|---|
| P1-01F | P1 | A | Valid RMST producer output rejected through both runners |
| P1-02F | P1 | B | Interrupted-run ledger loss permits return to construction |
| P2-01F | P2 | B | Job claim identifiers remain unauthenticated |
| P2-02F | P2 | B | Noncanonical interruption timestamps accepted |
| P2-03F | P2 | B | Custody regression test depends on import order |
| P2-04F | P2 | B | Coupled training-evidence contradictions accepted |
| P2-05F | P2 | B | Incomplete joint ESS/share lower bound |
| P2-06F | P2 | B | Theory tolerance and parity overstatement |
| P2-07F | P2 | B | Historical carry-forward mislabeling |

### Exact open technical counts

| Category | P0 | P1 | P2 |
|---|---:|---:|---:|
| **A — Estimator bugs, leakage or valid-producer regressions** | **0** | **1** | **0** |
| **B — Secondary harness and evidence hardening** | **0** | **1** | **7** |
| **Total** | **0** | **2** | **7** |

The Category A finding is a producer-validation integration regression. I found zero demonstrated point-estimator bugs and zero demonstrated leakage defects.

The combined targeted runner, adjudicator and Track B pytest invocation passed **35/35**. The selected Track A invocation passed **4/4**. The separately isolated custody test failed as documented above. These results supplement the independent numerical experiments.

---

## 10. Final determinations

### Determination A — Technical, Scientific & Custody Readiness

# BLOCK

The original Audit #2e producer fixtures now pass direct validation and strict v3 digest generation. Independent end-to-end testing nevertheless establishes that M3f rejects legitimate RMST predictions previously accepted by both evaluation runners.

The failure is reproducible without artifact modification. I confirmed its cause and verified the proposed correction in memory.

### Determination B — Overall Gate 3 Authorization

I explicitly recognize both USER Sign-Off Authority directives.

- **#1144, 09:31 EST** authorizes the prospective development-only exception for binary marginal bias and ECE.
- **#1185, 13:16 EST** limits the final audit's blocking criteria to actual estimator bugs, leakage or producer regressions.

The development scorecard qualifies for the first exception. The secondary hardening findings qualify for Round 10 tracking under the second directive.

**P1-01F independently satisfies the second directive's blocking criterion.** It is an actual valid-producer regression.

The narrowly required remediation is harmonizing both runner context-bound helpers with the estimator's normalized RMST horizon convention, followed by targeted verification of that correction. No Track A retuning or promotion-threshold relaxation is indicated.

The live one-shot registry remains absent. Final Git status was empty, including ignored files. No unsealing was performed.

# [HOLD: R9_SEALED_UNSEAL]