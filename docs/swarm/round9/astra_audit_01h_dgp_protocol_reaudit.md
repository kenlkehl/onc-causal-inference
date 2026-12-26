# Astra Round 9 Audit #1h
## Milestone 1h Verification Audit

**Audit date:** 2026-12-25  
**Auditor:** Astra, independent scientific and statistical audit  
**Repository HEAD:** `f6421215abbd3c6510b3519de9b94210a2b91da3`  
**Decision:** **BLOCK**  
**Authorization:** **`[VETO: R9_DEV_UNLOCK]` REMAINS ACTIVE**

---

# 1. Executive Summary & Gate 1h Verdict

Milestone 1h contains substantial, independently confirmed improvements. The population oracle calculations, coupled treatment reversal, numeric-wave smoothness, paired randomization, patient-literal masking, scaled Euclidean norms, and three cross-fitted projector fixtures all survived their principal verification checks.

However, **three P0 and two P1 findings remain unresolved**. A clean tracked commit and synchronized ledger alone would not resolve them.

| Severity | Findings entering M1h | Closed | Partial | Open, including partial |
|---|---:|---:|---:|---:|
| P0 | 3 | 0 | 3 | **3** |
| P1 | 4 | 2 | 2 | **2** |
| P2 | 3 | 0 | 3 | **3** |
| **Total** | **10** | **2** | **8** | **8** |

One additional P2 numerical-domain qualification is documented below.

The decisive findings are as follows.

1. **P0-D01.** Applying the frozen missing-value rule changes one additive negative control from \(r^2=0.0497497120\) to **\(0.0500665277\)**, exceeding the requested additive ceiling. The population test also implements only 11 of the 58 prescribed transformations.
2. **P0-D02.** The expanded linter rejects the previously demonstrated attacks, but additional executable source mutations still receive a clean audit, including replacement of the trusted fold-result container.
3. **P0-D04.** The authoritative merger accepts coordinated diagnostic alterations when submitted commitments are refreshed. It also accepts a placeholder v2 digest when v2 verification is explicitly mandatory.
4. **P1-D08.** A new synthetic treatment-reversal fixture changes the screening decision with both scores outside the specified numerical boundary margin.
5. **P1-D09.** The revised adjudication specification leaves important primary evidence unauthenticated or unreconstructible. Its context-scale opening rule also remains sensitive to additive outcome shifts.

I found no evidence requiring wholesale regeneration of the 52-law benchmark suite. The outstanding findings concern statistical acceptance, verification integrity, and mathematical specification.

## 1.1 Execution integrity

| Constraint | Audit result |
|---|---|
| Repository files created, modified or deleted by this audit | **0** |
| Retired benchmark estimator fits | **0** |
| `adv_r9_dev` estimator fits | **0** |
| `adv_r9_sealed` estimator fits | **0** |
| Live benchmark evaluation authorizations | **0** |
| Registered DGP draws reconstructed | **312/312** |
| Historical prediction artifacts replayed | **48/48** |
| Synthetic evaluation fixtures | In memory only |
| Hugging Face access | Local-only, remote code disabled |
| Standalone prose-bank and long-document theory work | Excluded |

All Python checks used the specified interpreter and environment restrictions. I evaluated statistical identities, generated population and factual draws, inspected source, replayed archived predictions, and exercised synthetic evaluation fixtures.

I did not execute the fit-containing portions of the benchmark tests. In particular, fitted BoW, Ridge, spline, GBDT, encounter-classifier, and benchmark ablation performance remain empirically unverified in this audit. Their source-level thresholds and coverage were inspected separately.

## 1.2 Citation key

All line numbers refer to the audited working-tree versions.

| Key | File |
|---|---|
| G | `docs/swarm/round9/astra_audit_01g_dgp_protocol_reaudit.md` |
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` |
| L | `scripts/swarm/run_sealed_eval.py` |
| X | `tests/test_adversarial_healthcare_r9_dgps.py` |
| W | `tests/test_unified_v35.py` |
| T | `docs/swarm/round9/theory_notes_r9.md` |
| P | `docs/swarm/round9/protocol_r9.md` |
| M | `docs/swarm/round9/dgp_manifest_r9.md` |
| H | `docs/swarm/round9/honesty_r9.md` |
| U | `oci/swarm_pipeline/unified_v3.py` |
| R | `oci/swarm_pipeline/round3_components.py` |
| S | `oci/swarm_pipeline/schema.py` |
| F | `docs/swarm/round8/public/closing/probes.json` |

---

# 2. Complete Remediation Disposition Matrix

| Finding | Disposition | Independent verification evidence |
|---|---|---|
| **P0-D01** — Numeric-note negative controls | **PARTIAL** | P:28–46,117–120. X:1267–1501,1547–1642. All 58 families reconstructed. Correct missing-row exclusion produces **1/3,888 additive exceedances**, maximum `.0500665277`. Overall maximum `.0526318603`, pooled mean maximum `.0066896356`. Independent population battery passes. Paired randomization and digit masking agree on 24/24 partitions each. |
| **P0-D02** — Static benchmark linter | **PARTIAL** | A:981–1200,1407–1499,1890–1945,2014–2048. X:2245–2455. Existing attack fixtures rejected. **0/27 production false positives**. Additional container capture, producer replacement, producer-result mutation and scope-dictionary access accepted. |
| **P0-D04** — Runner and authoritative merger | **PARTIAL** | L:193–222,532–577,775–901,1492–1690,1771–1778,1907–1915. X:2860–3020,3226–3278. Canonical live resolution repaired. Historical replay 48/48. Synthetic positive fixture 3/3. Coordinated diagnostic changes, missing nullable fields and placeholder mandatory-v2 digest still certified. |
| **P1-D02** — Outcome numerical invariance | **CLOSED** | T:129–141,143–156. Scaled norm restores tiny-scale behavior. Original and transformed location bounds exclude the previous large-offset counterexample. 216 registered transformation checks passed. Additional P2 wording qualification below. |
| **P1-D08** — Treatment reversal and block selection | **PARTIAL** | T:493–495,510–511,526–527. R:1354–1357. Symmetric residual, guard distinction and repeated-pool tie key repaired. New synthetic reversal changes the decision outside the specified \(10^{-11}\) relative margin. |
| **P1-F01** — Cross-fitted adaptive projectors | **CLOSED** | T:500–504,512–525. Independent 2,000-trial reconstruction gives nominal counts **13, 5, 19** and maximum-budget counts **0, 0, 0**. Linear fallback is no longer annihilated. |
| **P1-D09** — Independent adjudication | **PARTIAL** | T:281–285,304–305,315–367,382–406,449–457. P:107,126. U:8486–8535,13600–13735. S2 subtraction fixed. Fold arithmetic largely reconciled. Remaining shift sensitivity, incomplete fallback evidence and incompatible digest schema. |
| **P2-F01** — Rounded-grid precision | **PARTIAL** | D:2036–2150,2188,2620–2639. M:85–87. P:43–46. Independent maxima \(3.1052\times10^{-7}\), \(2.7627\times10^{-6}\), \(1.6188\times10^{-6}\). All tolerances pass. One continuous-expectation identity remains incorrectly written. |
| **P2-F02** — R-loss excess expectation | **PARTIAL** | T:87–88,228. Correct negative expectation reproduced for an oracle constant comparator. The deployed learned comparator requires an additional term. Public Probe 6 provenance independently verified. |
| **P2-D03** — Commitments and governance | **PARTIAL** | H:56–73,172–177,202–210. M:22–28. W digest correct. Both suite manifests unchanged. Other M1h source commitments and final clean lock SHA remain pending. |

A partial disposition counts as unresolved for release-gate purposes.

---

# 3. Remaining and Newly Introduced Findings

## 3.1 P0-D01 — Numeric controls disagree with the frozen missing-value contract

**Severity:** P0  
**Evidence:** G:404–415. P:28–46,117–120. M:85–88. X:1267–1501,1547–1642.

### A. Independently reconstructed transform inventory

I independently regenerated the requested diagnostic battery from rendered notes, using context-only distractor discovery and context-only empirical reference distributions.

| Transform group | Additive \(B_j\) | Same-unit \(C_j\) |
|---|---:|---:|
| Five magnitude bases | 20 | 15 |
| Centered middle-rank indicators | 4 | 4 |
| Rank cosine | 1 | 1 |
| Discrete centered folded rank | 1 | 1 |
| Continuous absolute folded rank | 1 | 1 |
| Centered individual leading-digit indicators | 9 | 0 |
| **Total** | **36** | **22** |

The reconstructed battery contains **58 families × 108 comparisons = 6,264 comparisons**.

The five magnitude bases, centered squares, strict middle-band widths, tie-averaged empirical midranks, folded-rank discretization and leading-digit centering agree with the intended definitions on complete observations.

The implementation correctly counts distractor document frequency once per context note at X:1311–1319 and excludes nonfinite context values from its centering and empirical rank pools at X:1394–1411.

All 12 draws recovered the required three unit pairs.

Two smaller implementation discrepancies remain. X:1334 counts occurrences when determining unit frequency, whereas P:30 specifies patient-visits. X:1376–1382 averages multiple same-unit entries, whereas P:31 requires ambiguous slots to remain missing.

### B. Decisive missing-query discrepancy

P:31 explicitly excludes missing slots from correlations.

X:1413–1423,1425–1485 instead replaces missing transformed values with zero. X:1488–1500 then calculates correlations on every query row.

Consequently, an incomplete additive pair retains the surviving visit's contribution. An incomplete same-unit pair contributes zero.

I identified **64 missing slots** across the combined context/query template-free extraction after recurrence filtering. These arise despite complete recovery by the separate template-aware clinical parser.

I independently calculated correlations using the validity condition

\[
I_i =
\mathbf 1\{
D_{e,i}\text{ finite},
D_{r,i}\text{ finite}
\}.
\]

Both the feature and corresponding outcome vector were restricted to \(I_i=1\) before centering and correlation.

| Diagnostic | Current test | Frozen missing-row interpretation |
|---|---:|---:|
| Maximum additive \(r^2\) | .0497497120 | **.0500665277** |
| Additive comparisons exceeding .050 | 0/3,888 | **1/3,888** |
| Same-unit middle-10% maximum | .0503231881 | .0503231881 |
| Same-unit middle-20% maximum | .0526318603 | .0526318603 |
| Overall comparisons exceeding .075 | 0/6,264 | 0/6,264 |
| Maximum pooled family mean | .0066872232 | .0066896356 |
| Maximum individual leading-digit \(r^2\) | .0410345298 | .0410345298 |

The failing additive statistic is the centered middle-25% empirical-rank indicator against propensity. Excluding one incomplete query pair causes the change.

I reproduced the result a second way by evaluating the test's existing transformation block in memory with only the complete-pair correlation mask changed. That calculation returned **.05006652766152232**.

This discrepancy is small statistically, but decisive against the requested hard acceptance rule.

P:41 currently specifies `.075` across all 58 families. X:1492 and the audit requirements retain the stricter `.050` additive ceiling. M:88 reports that all additive comparisons pass `.050`.

These three commitments must be reconciled before authorization.

### C. Population and aggregate coverage

X:1267–1296 claims complete population verification. Its `pop_feats` dictionary contains **11 transformations**, using unrounded draw values and analytic log positions.

The prescribed battery requires 58 transformations, including displayed-value precision, context centering and empirical midranks.

I independently generated fresh population samples of 250,000 observations per numeric law, together with independent reference samples for the context statistics.

| Population calculation | Result |
|---|---:|
| Family-pair-target calculations | 1,044 |
| Maximum additive \(r^2\) | .0000376906 |
| Maximum same-unit \(r^2\) | .0000262854 |
| Comparisons exceeding .001 | **0** |

Constant features were assigned zero explanatory correlation under the test's degeneracy convention.

The independent population calculations support the DGP's intended orthogonality. The executable regression test remains incomplete.

Additionally, X:1307 initializes the family accumulator separately for each parameterized law. X:1547–1549 therefore checks split-specific averages. Their respective maximum values were `.00805826` and `.00756158`. Both pass and imply the pooled bound, although the explicit 108-comparison statistic is absent from the test.

### D. Bonferroni calibration remains insufficiently specified

P:38–41 describes `.075` as a Bonferroni-calibrated comparison ceiling.

Using its own asymptotic reference calculation,

\[
\Pr(\chi^2_1>15)=0.0001075112.
\]

The resulting union bounds are approximately

\[
108p=0.01161,\qquad
6264p=0.67345.
\]

Using the corresponding exact Gaussian independent-correlation reference distribution gives a single-comparison probability of `.0000870939` and a 6,264-comparison union bound of `.54556`.

The latter calculations are reference calculations only. The transformations are highly dependent, and the actual feature-target distributions need not satisfy the Gaussian independent-null model.

The current wording establishes neither a suite-wide 5% familywise error guarantee nor a specified alternative error budget. Zero population correlation alone does not establish the reference null distribution.

The general `.075` ceiling passes empirically. Its inferential description requires qualification.

### E. Paired randomization and patient masking verified

The paired procedure has been successfully repaired.

I independently reconstructed patient measurement spans, separated context and query RNG streams, ordered the visit-role-unit pools, and permuted patient-index-ordered literals. I compared the resulting rendered strings directly with the test helper.

| Check | Result |
|---|---:|
| Independent randomized-note byte agreement | **24/24 partitions** |
| Independent patient-only digit-mask agreement | **24/24 partitions** |
| Context-query pool mixing | 0 |
| Patient measurement parser coverage | 100% |
| Converted measurement errors above \(10^{-6}\) | 0 |
| Canonical query-target reconstruction error | 0 |
| Maximum randomized-oracle \(r^2\) | .01052571 |

The active protocol algorithm is now located at P:117–120. References to P:98–101 in X:1561–1565 and elsewhere are stale.

### F. Additional statistical controls

| Diagnostic | Independent maximum | Ceiling |
|---|---:|---:|
| 64-state unit-blind conditional variance fraction | .0006591552 | .005 |
| Joint visit-order conditional variance fraction | .0027687306 | .005 |
| Visit-order fixed-statistic \(r^2\) | .014478116 | .050 |
| Fractional-log contrasts \(r^2\) | .032800207 | .050 |
| Full-note tokenizer-length fixed statistics \(r^2\) | .025150538 | .050 |

Each listed diagnostic passed across all registered numeric draws.

X:1099–1107,1131–1139,1251–1265,1551–1559,1644–1674 now contains the tightened `.050` fitted-control thresholds. Those sections operate primarily on the initial draw established at X:981. P:42 requires all-draw coverage.

The fit prohibition prevents independent empirical certification of those fitted controls. The source-level coverage discrepancy is independently established.

### Required corrections

1. Apply exactly the same complete-pair validity mask to each diagnostic and its target.
2. Freeze ambiguous-slot and repeated-visit counting semantics.
3. Explicitly unify the additive and same-unit acceptance rules across P, M and X.
4. Resolve the observed additive exceedance through independently reviewed statistical governance. Preserve registered draws and avoid outcome-driven seed selection.
5. Implement all 58 population transformations and the pooled 108-comparison family statistic.
6. Define the multiplicity family, intended error budget and assumptions underlying the calibration.
7. Extend all mandatory fitted-control test loops to the registered draw inventory, with execution governed by the applicable no-fit restrictions.
8. Refresh the manifest's quantitative claims from the corrected calculations.

---

## 3.2 P0-D02 — Trusted AST exemptions remain bypassable

**Severity:** P0  
**Evidence:** G:417–487. A:240–281,414–456,934–1200,1407–1499,1890–1945,2014–2048. U:13003–13010,14179–14199. X:2245–2455.

### A. Confirmed repairs

| Static verification | Result |
|---|---:|
| Production pipeline files | 27 |
| Production false positives | **0** |
| Active-source `np.empty(` occurrences | 0 |
| Generator-private callable inventory | 65 |
| Unblocked checked private helpers | 0 |
| Law-identifier variants rejected | 260/260 |
| Metadata-container combinations rejected | 222/222 |
| Existing source-attack snippets rejected | 127/127 |
| Existing real-source fold-loop mutations rejected | 10/10 |

The expanded checks cover the previously reported `inspect` helpers, indirect method callers, scope dictionaries, shadowed builtin paths and `_round_np`.

These are substantial improvements.

### B. Additional accepted mutations

I evaluated independent in-memory variations of the actual U source.

| Accepted mutation | Relevant source locations | Consequence |
|---|---|---|
| Capture `fold_results` with a structural pattern between dispatch and iteration | U:14179–14192. A:1159–1188 | Replaces the reviewed result container before iteration |
| Reassign the dispatch helper at module scope | A:1018–1047,1125–1127 | The reviewed call can invoke a different producer |
| Replace an element of the producer's local result list before return | U:13006–13007. A:1076–1110 | Substitutes a fold result while retaining the reviewed consumer syntax |
| Rebind a parsed CLI namespace before dynamically indexing `vars(args)` | A:1430–1455 | Reads arbitrary supplied object state |
| Shadow an allowlisted factual-schema class name in a permitted module | A:1480–1499 | Broadens the field-enumeration exemption |

The pre-loop capture can be reproduced by placing this synthetic statement immediately before U:14192.

```python
match replacement:
    case fold_results:
        pass
```

The structural capture binds an AST string field. A:1163–1165 searches only `ast.Name` nodes for pre-loop references. The more complete bound-name analysis at A:1184–1188 protects `fk` within the loop.

The independent CLI fixture was

```python
def main(p, z, k):
    args = p.parse_args()
    args = z
    return vars(args)[k]
```

The linter accepted it. Execution on a synthetic namespace returned the sentinel array by object identity.

### C. Frozen-pattern claim

A:981–992 freezes the iteration target, iterator expression and two specific assignment trees. A:1190–1200 grants exemptions by matching those assignments.

This does not authenticate the complete reviewed loop region, its producer lineage, or the integrity of every intermediate container. P:181 promises the stronger invariant.

I found no evidence of an actual oracle read in the audited production files. The failure concerns what the governance check will permit in a future implementation.

### Required corrections

- Apply complete lexical binding analysis to every trusted producer, container, builtin and schema-class exemption.
- Reject structural captures, shadowing, mutations and unresolved aliases across the full producer-to-consumer region.
- Authenticate a reviewed normalized AST region that includes the producer and positional mapping.
- Restrict CLI namespace exemptions to verified, unmodified parser results.
- Add all accepted mutations as permanent negative fixtures.
- Preserve the independently verified 0/27 production false-positive result.

---

## 3.3 P0-D04 — Authoritative merger still certifies inconsistent evidence

**Severity:** P0  
**Evidence:** G:489–610. L:156–222,247–327,532–577,775–901,1091–1107,1450–1690,1716–1778,1907–1915. X:2860–3020,3226–3278. W:3163–3174.

### A. Live preflight repairs

I exercised preflight using an isolated synthetic registry, authenticated synthetic roster, and a sentinel boundary that prevented estimator construction.

| Verification | Result |
|---|---|
| Nonboolean `include_text_controls` | Rejected |
| Nonboolean clean-head confirmation | Rejected |
| Nonboolean retired-regression flag | Rejected |
| Missing callable `manifest_fn` | Rejected |
| Caller-supplied replacement generator sampled | **No** |
| Recursive bool versus int comparison | Rejected |
| Recursive int versus float comparison | Rejected |
| String versus numeric comparison | Rejected |
| Actual ACTIVE registry | Empty |
| Nine retired suites plus both R9 suites tested through guarded API | All refused |

The live manifest and canonical roster resolution at L:850–901 address the principal previous live-runner defect.

L:567 still treats lists and tuples as mutually comparable. This matters for claims of exact Python-type identity, although JSON deserialization normally produces lists.

### B. Historical and synthetic replay

I replayed the historical artifacts through the merger using in-memory output sinks.

| Replay | Result |
|---|---:|
| Historical artifact completeness | 48/48 |
| Historical prediction rescoring | 48/48 |
| Independently recomputed historical MIL summaries | 48/48 |
| Historical artifacts originally carrying the new v1 diagnostic payload | 0/48 |
| In-memory augmented ACTIVE replay | 48/48 |
| Separate synthetic ACTIVE fixture | 3/3 |
| Live estimator fits | 0 |

The augmented historical replay used reconstructed diagnostics, preserved archived predictions, copied archived control evidence and synthetic provenance. It tests merger compatibility. It cannot establish original emission-time authentication for historical artifacts.

The separate synthetic fixture exercised current artifact serialization and fresh synthetic text-control verification.

### C. Confirmed rejection paths

The merger correctly rejected the following.

- Four missing mandatory plan headers.
- Empty diagnostic dictionaries.
- Missing mandatory diagnostic keys.
- Stale diagnostic, bundle or file commitments.
- Boolean-valued configuration fields replaced with integers.
- Integer study dimensions replaced with floats.
- Null or altered MIL fold counts.
- Null MIL weight and tokenizer commitments.
- Record-only modifications to alpha, neural-numeric activation, balance SMD and MIL summaries.
- Contradictory submitted OOF alpha values.

The 13-key minimum schema at L:193–209 and pinned MIL checks at L:1609–1679 materially improve the previous implementation.

### D. Coordinated manipulations still certified

I independently altered the synthetic artifact payload, corresponding record and submitted commitment fields. I recomputed the documented diagnostic, bundle and file hashes using their specified algorithms.

The following cases returned **`authoritative_sealed_verified=True`**.

| Synthetic modification | Outcome |
|---|---|
| Selected alpha changed from `.5` to `.99`, including matching OOF selection | **Certified** |
| Neural-numeric activation flipped | **Certified** |
| Balance SMD changed from `.04` to `999.0` | **Certified** |
| MIL stack weights changed to `-1.0` and `2.0`, with recomputed summary | **Certified** |
| Unrecognized diagnostic field added | **Certified** |
| Nullable Riesz primary field removed | **Certified** |
| Artifact inventory `n_q` changed independently | **Certified** |
| Artifact inventory abstention flag changed independently | **Certified** |

L:1563–1607 validates selected fields primarily through generic ranges and within-submission consistency. The weight dictionaries need only contain finite floating-point values.

X:3262–3263 tests coordinated alpha alteration with `rehash_art=False`. It therefore verifies stale-commitment detection. It does not establish resistance to coordinated replacement of the submitted evidence.

The SHA-256 calculations behaved correctly. The problem is the location of the trust boundary. All relevant submitted copies can be refreshed together.

### E. Mandatory prediction v2 verification fails open

At L:1681–1690, the merger checks agreement between record and artifact v2 strings. It recomputes the digest only when the reconstructed prediction exposes a callable `digest_v2`.

S:550–573 currently provides the legacy digest.

I enabled the synthetic registry's mandatory-v2 flag and tested both conditions.

| Submitted v2 evidence | Merger result |
|---|---|
| Missing v2 value | Rejected |
| Matching 64-character all-zero placeholder | **Authoritatively certified** |

All three synthetic artifacts were accepted under the latter condition.

The M2 encoder implementation can remain scheduled for M2. The current mandatory-v2 branch must refuse authoritative certification whenever verification is unavailable.

### F. Nullable presence remains unenforced

L:1771–1778 uses `.get()` for both fresh and submitted records. An absent submitted field therefore compares equal to an explicitly submitted null.

Removing each of the following nullable fields separately from the synthetic record still resulted in authoritative certification.

- `abstention_reason`
- `manski_ate_bound`
- `qini_ratio`
- `cont_r2_ratio`
- `arm_r2_ratio`
- `rmst_r2_ratio`

This directly reproduces an outstanding requirement from G:597–608.

### Required corrections

1. Require an exact versioned schema with explicit required nullable fields, conditional nullability, shapes and allowed keys.
2. Validate every artifact inventory field against the reconstructed prediction, record and study.
3. Refuse mandatory-v2 certification unless the full payload can be reconstructed and its digest recomputed.
4. Establish an independently retained emission-time commitment covering the prediction and diagnostic bundle.
5. Validate activation, alpha, balance and weight evidence against authenticated primary quantities and method-specific constraints.
6. Add coordinated mutation tests that refresh every submitted commitment.
7. Retain the separate, explicitly nonblind historical replay pathway.

---

## 3.4 P1-D02 — Scaled norm and outcome-location repair verified

**Disposition:** CLOSED  
**Evidence:** G:646–727. T:129–156.

The proposed norm

\[
\|v\|_{\rm scaled}
=m\sqrt{\sum_i(v_i/m)^2},
\qquad m=\max_i|v_i|,
\]

with a separate zero-vector branch, removes the prior squared-norm underflow.

On the independent 128-row factorial fixture, scaling the outcome by \(10^{-200}\) produced a within-arm norm of

\[
1.13137085\times10^{-199}.
\]

The original, tiny-scale and \(10^{200}\)-scale fixtures retained both permutation results at \(2/2001\).

I also reproduced G's large-offset counterexample. The shared-test numerator changed from 2 to 2,001 under the one-unit shift. The original and transformed location-to-within-arm-SD ratios were approximately \(4.028\times10^{15}\) and \(4.504\times10^{15}\). Both violate the new \(10^6\) bound.

The 216 registered full-study and fold-complement transformation checks passed for the examined rescalings, permutations, treatment swaps and admissible additive shifts.

The core P1 defect is closed. Section 3.9 records a narrower range-definition correction.

---

## 3.5 P1-D08 — Numerical reversal margin is insufficient

**Severity:** P1  
**Evidence:** G:729–812. T:493–495,498–511,526–527. R:1354–1357.

### A. Confirmed repairs

The new symmetric residual is algebraically correct.

\[
r_{\rm raw}
=(A-0.5)-(\widehat e-0.5).
\]

In exact arithmetic, reversing both treatment and propensity negates this residual.

The previous 128-row fixture reproduced \(Q=6.97125567322\) in both orientations.

The scaled residual guard and its intentional difference from R:1357 are now documented. The Type-2a key places the repeated pool first and distinguishes reversed repeated-pool identities.

The untied five-pool raw budgets also agree with independent counting.

| Per-pool dimension | Raw components |
|---|---:|
| 4 | 1,120 |
| 5 | 2,250 |

The 1,120-block, one-degree-of-freedom cutoff is approximately `19.72795436`.

### B. New synthetic counterexample outside the specified guard

T:495 claims numerical decision invariance whenever

\[
|Q-q_{\rm crit}|>
10^{-11}\max(1,q_{\rm crit}),
\]

away from the residual guards.

Construct an independent synthetic factorial design with 32,768 rows by tiling the lexicographically ordered \(\{-1,1\}^3\) combinations. Denote its columns by \(x,y,z\).

Use

\[
A=(x+1)/2,
\]

\[
\widehat e
=A-0.00012031x
(1+0.014231021826119149yz).
\]

These numerical constants belong exclusively to this synthetic mathematical counterexample.

Use the tied repeated block \([x,y]\), crossed with \(z\), and residualize the Frobenius-isometric symmetric-square interaction against the prescribed lower-order span. Its surviving direction is proportional to \(xyz\), with effective rank one.

| Quantity | Original | Reversed |
|---|---:|---:|
| Residual SD | .0001203221821 | .0001203221821 |
| \(Q\) | 6.634896600939606 | 6.634896601153351 |
| Critical value | 6.634896601021217 | 6.634896601021217 |
| Distance from cutoff | \(8.16\times10^{-11}\) | \(1.32\times10^{-10}\) |
| Decision | Reject block | Admit block |

The required margin is approximately \(6.635\times10^{-11}\). **Both distances exceed that margin.**

I repeated the calculation using standardized SVD pool coordinates. The reversal discrepancy persisted.

The mechanism is residual normalization. A small absolute complement-rounding error can be amplified when the residual direction has small dispersion.

I found no evidence that a registered law triggers this example. It disproves the claimed general numerical sufficiency condition.

### Required corrections

- Use a canonical physical-arm orientation for constructing the propensity and treatment screening directions.
- Alternatively derive a numerical uncertainty bound that incorporates residual conditioning, projection conditioning and the screening statistic.
- Specify deterministic treatment of unresolved boundary cases and near-tied selection scores.
- Add both the previous and new synthetic reversal fixtures.

---

## 3.6 P1-F01 — Cross-fitted projector repair independently reproduced

**Disposition:** CLOSED  
**Evidence:** G:814–932. T:500–504,512–525.

The revised lower-order spans avoid the former linear annihilation.

For the published fixture, with large block \(B\) and scalar companion \(z\), the three held-out directions are proportional to the following cross-half kernel products.

| Projector | Independent kernel representation | Lower-order span |
|---|---|---|
| Degree-three quadratic | \((BB^\top)^{\circ2}\circ zz^\top\) | \(1,z,\|b\|^2,\|b\|^2z\) |
| Degree-two bilinear | \(BB^\top\circ zz^\top\) | \(1,z\) |
| Degree-two linear | \(BB^\top\) | \(1\) |

I used the frozen `default_rng(1901)` construction, 2,000 treatment permutations, prescribed independent half split, centered directions, held-out residualization and signed half-score aggregation.

### Independent null results

| Projector | Median \(Q\) | Maximum \(Q\) | \(Q>6.635\) | \(Q>19.860\) |
|---|---:|---:|---:|---:|
| Degree-three quadratic | .481257264 | 14.76117759 | 13/2,000 | **0/2,000** |
| Degree-two bilinear | .438079342 | 8.59602550 | 5/2,000 | **0/2,000** |
| Degree-two linear | .476637579 | 10.30681314 | 19/2,000 | **0/2,000** |

The published medians, maxima and rejection counts reproduce to the stated precision.

Maximum checked rotation discrepancy was approximately \(1.78\times10^{-14}\). Treatment-swap discrepancy was zero.

The centered fit-half and held-out variance guards, projector norm guard, and explicit zero-, one- and two-usable-half branches are present at T:515–519.

For two usable halves,

\[
\operatorname{Var}(z_{\rm cf})
=
\frac{
\operatorname{Var}(z_0)+
\operatorname{Var}(z_1)+
2\operatorname{Cov}(z_0,z_1)
}{4}
\]

is correct. The finite-population factor \(m/(m-1)\), full-outer-training propensity dependence and additional two-direction selection are appropriately qualified.

The null fixture supports the proposed deterministic screening heuristic. It does not establish a universal chi-square calibration theorem.

---

## 3.7 P1-D09 — Adjudication evidence remains incomplete

**Severity:** P1  
**Evidence:** G:934–1055. T:236–238,265–285,304–305,315–367,382–406,449–457. P:107,126,182. U:838–849,8486–8535,13600–13735.

### A. Confirmed S2 and fold repairs

The alpha grid has maximum 1.00, maximum adjacent positive ratio 1.50 and maximum midpoint relative discrepancy 20%.

I independently executed U's mathematical constant-contrast projection helper on the previous synthetic bounded fixture.

| Quantity | Result |
|---|---:|
| Emitted CATE range | **0.0** |
| Context arm-subtraction range | \(2.77555756\times10^{-17}\) |
| Maximum contrast-coherence error | \(2.77555756\times10^{-17}\) |

The corrected S2 tolerance admits this legitimate result.

The S3 rule permits singleton and homogeneous query batches. The separate benchmark evaluation-population dispersion check at P:107 preserves the distinction between predictor opening and evaluability of a calibration slope.

The effective-fold schedule and `+17` seed offset agree with U's ordinary splitting path. I obtained agreement across 36 checked fold arrays, including treatment reversal.

Two implementation details require explicit wording. U:13623–13625 passes the invocation's `seed` argument, while T:336 refers to `self.seed`. U also returns early on certain sparse-support branches before creating folds. The one-fold representation is a proposed R9 convention for those cases.

### B. Additive shifts can change S2/S3 classification

T:316,324–326 and P:107 use

\[
\max\left(
10^{-7}s_Y,\;
10^{-12}M_{\rm arm}
\right)
\]

as the context opening threshold, where \(M_{\rm arm}\) includes the maximum absolute arm location.

Consider a synthetic continuous-outcome study with outcome SD 1 and positive selected alpha. Let the two distinct projected baseline values be \(-.2,.2\), with corresponding treatment contrasts \(0,4\times10^{-7}\). Repeat these values as needed in a balanced study.

Translate both outcomes and both arm projections by 600,000.

| Quantity | Original | Shifted |
|---|---:|---:|
| Context contrast range | \(4.0000000\times10^{-7}\) | \(4.0000305\times10^{-7}\) |
| Opening threshold | \(10^{-7}\) | \(6.0000020\times10^{-7}\) |
| Opening decision | S3 | Collapse to S2 |

Both can lie within the stated location-to-within-arm-SD domain.

The threshold changes principally because the absolute outcome location changes. This contradicts the shift-equivariance claim at T:324. The asserted five-order separation at T:325 also ceases to hold when the absolute-arm term dominates.

**Required fix.** Separate the scientific heterogeneity threshold, based on centered dispersion, from the numerical subtraction-coherence tolerance. Define explicit reprojection and alpha-reset behavior whenever collapse is necessary.

### C. Fallback trigger reconstruction has improved, but primary evidence remains insufficient

T:282–285 and T:333–346 now correctly distinguish the following.

- Regime B already uses Case U-B.
- Regime C alone can trigger the Tier-1 crossover.
- Raw pre-fallback diagnostic bounds may collapse or invert.
- Released bounds must be ordered and have positive width.
- Primary pre-clamping score vectors determine reconstructed endpoints.

The six-key fold-arm support metric structure at T:336 also provides a reproducible submitted-metric demotion predicate.

Three independent reconstruction gaps remain.

**Supported-row score preservation.** T:341 verifies the Case U-B formula on unsupported rows. It does not explicitly enforce equality of supported lower and upper scores, or preservation of supported scores through Tier-1 crossover.

For an interior synthetic endpoint, changing both supported arm-one Tier-1 scores by `.1` on half the rows shifts both endpoints by `.05`. The unsupported-row formula and submitted endpoint averages can remain internally consistent.

**Effective sample size.** T:305 requires the targeting-weight ESS of each supported arm for the stratified KL boundary floor. The authenticated score vectors and six training-side summary fields do not uniquely determine those targeting weights. Consequently, the full CI cannot be independently reconstructed from the specified payload.

**Support lineage.** The six fields permit verification of the local demotion formula. They do not authenticate the complete training-only unsupported-region eligibility, raw leaf horizons, fallback horizons and final all-full demotion at T:265–272.

The identified-set CI at T:346 also receives a nesting check without a complete equality check against its prescribed reconstructed release branch.

**Required fix.** Bind sufficient primary targeting-weight evidence, supported-row identity constraints, fold-local support decisions and deterministic CI components. Clearly distinguish externally verifiable arithmetic from nuisance-learning decisions that are intentionally outside serializer reconstruction.

### D. Digest v2 schema remains incompatible with required diagnostics

T:349–359 substantially improves primitive encoding, pre-normalization type validation, traversal order, explicit mask packing, sorted map traversal and canonical floating-point representation.

The mandatory nested schema at T:360–366 remains inconsistent with existing evidence.

1. T:363 types `mil_weight_summary` as a string-to-float map. L:156–190 produces four eligibility booleans and four nullable weight values. The historical 48/48 summaries confirm this mixed structure.
2. The mandatory payload omits raw stack weights, neural-text activation and the complete OOF selection evidence needed for the runner's diagnostic checks.
3. T:364 omits feasibility metrics and separate warning fields defined at T:382–406.
4. T:366 omits the `per_stream` capture evidence defined at T:449–457.

A fixed-schema encoder that rejects unexpected fields cannot simultaneously encode the full documented structures without resolving these discrepancies.

The four golden digest vectors remain explicit M2 deliverables under P:182 and T:367. Their current absence alone does not constitute an additional M1h blocker. The incompatible schema definition does.

---

## 3.8 P2-F01 — Grid precision passes, continuous-expectation notation needs correction

**Severity:** P2  
**Evidence:** D:2036–2150,2188,2620–2639. M:85–88. P:43–46. X:964–975.

### A. Independent precision calculations

I integrated the rounded display grid using exact log-uniform bin masses, including clipped endpoint bins, both visit positions and all unit branches.

| Quantity | Independent maximum | Frozen tolerance |
|---|---:|---:|
| Scalar/vector canonicalization difference | 0 ULP | 0 ULP |
| Weighted linear wave moment | \(3.10515773\times10^{-7}\) | \(10^{-6}\) |
| Raw two-visit difference correlation | \(2.76266976\times10^{-6}\) | \(10^{-5}\) |
| Signed-wave identity discrepancy | \(1.61875796\times10^{-6}\) | \(10^{-5}\) |

All pass.

For the ideal wave,

\[
u'(t)=
\frac{4\pi}{\sqrt{2.5}}
\bigl(\cos(2\pi t)-\cos(4\pi t)\bigr).
\]

Both the wave and its derivative vanish at the endpoints. All six positive branch-gap checks and all 36 seam checks passed.

Exchangeability and oddness support the exact development analytic ATE of \(+1.2000\) with zero reference MC SE.

### B. Incorrect density-weighted expectation

D:2139 and M:85 write

\[
E[(1-|T|)Tu(T)]=0.
\]

For the intended difference of independent standardized continuous log displays, \(T\) already has density \(1-|t|\) on \([-1,1]\).

The correct calculation is

\[
E[Tu(T)]
=
\int_{-1}^{1}(1-|t|)tu(t)\,dt
=0.
\]

Independent numerical integration gave \(2.69\times10^{-17}\).

The literally written expectation introduces the density twice. Its independent numerical value is

\[
\int_{-1}^{1}(1-|t|)^2tu(t)\,dt
=
0.0573684226.
\]

This is a mathematical notation defect affecting the stated justification. The intended orthogonality identity survives correction.

D:2188 and X:964–975 also retain obsolete exact-zero or earlier-battery wording.

**Required fix.** Write the integral explicitly, qualify the function class by integrability, distinguish continuous identities from rounded-grid bounds, and refresh stale diagnostic descriptions. M:88 should describe `.0410` as a rounded observation rather than a literal upper bound.

---

## 3.9 P2-N01 — Normal-range condition must apply separately

**Severity:** P2  
**Evidence:** T:136–141.

The core scaled-norm repair passes. The quantitative normal-range formula at T:137 uses the maximum of the original and transformed magnitudes.

That combined maximum can satisfy the lower bound even when one transformed vector consists entirely of subnormal numbers.

For example, use balanced within-arm values \(\pm1\) and multiply them by the smallest positive float64 subnormal. The combined maximum is 1. The original and transformed location-to-SD ratios are both 1 in exact arithmetic, yet representable spacing of the transformed values is one full SD.

The surrounding prose excludes subnormal underflow. The displayed inequality does not enforce that exclusion.

**Required fix.** Apply the representable-range condition individually to each original and transformed nonzero magnitude, retain the explicit zero branch, and state the spacing-preservation condition independently.

---

## 3.10 P2-F02 — R-loss correction needs the deployed-comparator qualification

**Severity:** P2  
**Evidence:** G:1183–1209. T:87–88,228.

For an oracle flat comparator equal to the true constant treatment effect, exact nuisances and an independently constructed deviation \(g\),

\[
E[\Delta L_R]
=
-E[e(X)(1-e(X))g(X)^2].
\]

This reproduces the previous \(-.25\) counterexample and corrects the original zero-expectation claim.

However, T:88 defines the operational comparator through the learned deployed flat rule.

Let that comparator be \(b\), with true constant effect \(\tau_0\). The more general expectation is

\[
E[\Delta L_R]
=
E\left[
e(X)(1-e(X))
\left\{(b-\tau_0)^2-g(X)^2\right\}
\right].
\]

For a synthetic randomized design with propensity `.5`, comparator error 1 and candidate error 0, the expected improvement is **+.25**.

Consequently, the universal non-positive expectation requires an oracle-correct comparator or an equivalent additional assumption. Strict positivity is also needed for the stated equality characterization.

**Required fix.** Present the oracle-comparator result and the learned-comparator result separately. Avoid interpreting the sign of the oracle expectation as a finite-sample Type I error guarantee for the deployed selection procedure.

---

## 3.11 P2-D03 — Governance synchronization remains pending

**Severity:** P2  
**Evidence:** M:22–28. H:56–73,81–89,172–177,202–210. L:728–750.

The audited working-tree SHA-256 commitments are as follows.

| Artifact | SHA-256 prefix | Ledger status |
|---|---|---|
| D | `7b0b567ebc8d34cd` | M matches, H pending |
| A | `15d19eb3d5feb082` | M matches, H pending |
| L | `915f8d958bf9ba19` | M matches, H pending |
| X | `12e1d48b0ed6de0f` | H pending |
| W | `8dfa46184a8b658a` | **Matches H:67** |
| M | `89a496c171922140` | H pending |
| P | `b9d4b807abb79c5e` | H pending |
| T | `0165fa013e8c136b` | H pending |

The complete independently recomputed W digest is

`8dfa46184a8b658ad56e50f27e8a036a741765054281ef46b2f497e162299248`

Both R9 manifest digests match M:25–26 and H:60–61. All nine retired generator-source commitments match H:81–89.

The raw public Probe 6 artifact digest and canonical baseline digest also match their frozen values.

H honestly identifies several remaining entries as M1g commitments awaiting synchronization. The final M1h commit and ledger update are expected after successful tri-audit clearance.

The current working tree has modified tracked core files and untracked core M1h files. The unrelated standalone prose-bank and long-document artifacts were excluded from this scientific disposition.

L:728–750 checks the broader governance and code paths for modified and untracked files. A clean lock checkout must accommodate that existing behavior without weakening the clean-tree guard.

**Required fix.** Synchronize all final M1h fingerprints after the substantive findings are resolved, finish tri-audit review, and record the clean tracked lock commit. Maintain the veto until those conditions are satisfied.

---

# 4. Independent Verification Matrix

## 4.1 Full 52-law suite and population oracles

**Evidence:** D:1281–1392,2214–2400,2454–2727,3360–3390,3452–3832,3867–3914. X:371–448,1745–1855,2048–2077,2161–2234.

| Verification | Independent result | Assessment |
|---|---:|---|
| Registered laws | 52 | Pass |
| Distinct registered law identifiers | 52 | Pass |
| Distinct checked law streams | 52 | Pass |
| Registered draws reconstructed | 312/312 | Pass |
| Unique study identifiers and assignment streams | 312/312 | Pass |
| Treatment-assignment replay | 312/312 | Pass |
| Context treatment-effect arithmetic | 312/312 | Pass |
| Query arm, CATE and ATE arithmetic | 312/312 | Pass |
| Registered truth-tier agreement | 312/312 | Pass |
| Coupled treatment reversal | 312/312 | Pass |
| Reduced query-prefix checks | 52/52 | Pass |
| Observed metadata field inventory | 34 | Reconciled |
| ATE-feasible laws | 42 | Reconciled |
| Powered CATE laws | 22 | Reconciled |
| Null or underpowered feasible laws | 20 | Reconciled |
| Exact discrete census laws | 38 | Pass |
| Independently aggregated census cells | 2,180 | Pass |
| Maximum checked discrete moment discrepancy | \(2.28\times10^{-13}\) | Pass |
| RMST census-arm moment reconstructions | 752 | Pass |
| Maximum survival-moment discrepancy | \(3.16\times10^{-16}\) | Pass |
| Continuous-reference laws | 14 | Pass |
| Fresh population MC observations per law | 250,000 | Pass |
| Maximum normalized ATE discrepancy | .002604 | Pass |
| Maximum standardized ATE discrepancy, nonzero SE | 1.138 | Pass |
| Maximum normalized CATE SD discrepancy | .001849 | Pass |
| Maximum relative randomized-scale discrepancy | .004599 | Pass |
| Maximum relative EIF SE discrepancy | .001053 | Pass |
| Independent numeric conditional-equation reconstruction error | \(2.84\times10^{-14}\) | Pass |
| Wide-panel regression cases | 12/12 | Pass |
| Manual marginal TV designs | 42/42 | Pass |
| Capture-shift and support-wall checks | Passed | Pass |

For the wide-panel checks, I independently generated the population covariates and integrated the DGP's conditional evaluator. The numeric laws additionally received independent harmonic reconstruction.

No new registered population-oracle, assignment, reversal or target-arithmetic defect was identified.

## 4.2 RMST and mathematical verification

**Evidence:** X:1856–2033. T:93–97,129–156,265–285,483–488,493–527.

| Verification | Result | Assessment |
|---|---:|---|
| F5 full-context stress failures | 0/20 | Pass |
| F5 fold-complement stress failures | 0/20,000 | Pass |
| Independent DR-RMST remainder identities | 2,000 | Pass |
| Maximum DR-RMST algebraic error | \(5.33\times10^{-15}\) | Pass |
| Stage-B targeting sufficient-condition violations | 0/2,000 | Pass |
| Registered Gate I2 transformation disagreements | 0/216 | Pass |
| Tiny-outcome norm collapse | 0 | Pass |
| Large-offset counterexample excluded | Yes | Pass |
| Original reversal fixture | 6.97125567 both | Pass |
| New reversal fixture outside numerical guard | Decision changes | **Fail** |
| Symmetric-square effective-rank rotation | Preserved | Pass |
| Four-dimensional raw cubic budget | 1,120 | Pass |
| Cubic fallback nominal null | 13/2,000 | Reproduced |
| Bilinear fallback nominal null | 5/2,000 | Reproduced |
| Linear fallback nominal null | 19/2,000 | Reproduced |
| All three maximum-budget nulls | 0/2,000 each | Pass |
| Maximum fallback rotation discrepancy | \(1.78\times10^{-14}\) | Pass |
| Fallback treatment-swap discrepancy | 0 | Pass |
| S2 projected CATE range | 0 | Pass |
| S2 subtraction discrepancy | \(2.78\times10^{-17}\) | Pass |
| Checked fold arrays | 36 | Pass |
| Continuous-outcome translation opening fixture | S3 to S2 | **Fail** |

The DR-RMST checks support the revised distinction between propensity correctness and censoring-nuisance correctness. They do not resolve the separate fallback authentication issue.

## 4.3 Numeric-note controls

**Evidence:** D:2015–2206,2620–2639. X:962–1674. P:28–46,117–120.

| Verification | Result | Assessment |
|---|---:|---|
| Strict branch gaps | 6/6 | Pass |
| Smooth wave seams | 36/36 | Pass |
| Canonical scalar/vector agreement | 0 ULP | Pass |
| Rounded-grid linear moment | \(3.1052\times10^{-7}\) | Pass |
| Rounded-grid raw difference correlation | \(2.7627\times10^{-6}\) | Pass |
| Rounded-grid wave discrepancy | \(1.6188\times10^{-6}\) | Pass |
| Context-only pair discovery | 12/12 | Pass |
| Template-aware patient parsing | 100% | Pass |
| Canonical query target error | 0 | Pass |
| Frozen transform inventory | 58 | Pass |
| Independent population comparisons | 1,044 | Pass |
| Population maximum \(r^2\) | .0000376906 | Pass |
| Registered query comparisons | 6,264 | Pass for coverage |
| Maximum complete-pair family mean | .0066896356 | Pass |
| Comparisons exceeding `.075` | 0/6,264 | Pass |
| Additive comparisons exceeding `.050` | **1/3,888** | **Fail** |
| Leading-digit comparisons exceeding `.050` | 0/972 | Pass |
| Maximum 64-state variance fraction | .0006591552 | Pass |
| Maximum visit-order variance fraction | .0027687306 | Pass |
| Maximum fractional-log \(r^2\) | .032800207 | Pass |
| Maximum fixed token-length \(r^2\) | .025150538 | Pass |
| Token-length fixed comparisons | 144 | Pass |
| Randomization byte agreement | 24/24 | Pass |
| Patient-only masking agreement | 24/24 | Pass |
| Maximum randomized-oracle \(r^2\) | .01052571 | Pass |
| Fitted negative-control empirical performance | Unexecuted | Restricted |
| Fitted-control all-draw source coverage | Incomplete | **Fail** |

## 4.4 Text, tokenizers, encounters and confidentiality

**Evidence:** D:414–825,2734–3015,3193–3250. X:128–220,449–714,758–935.

| Verification | Result | Assessment |
|---|---:|---|
| Local tokenizer configurations | 50/50 | Pass |
| Distinct primary tokenizer fingerprints | 35 | Pass |
| Slot and filler-order parity mismatches | 0 | Pass |
| Minimum isolated semantic prototype AUROC | .972222 | Pass |
| Minimum restricted-filler prototype AUROC | .916667 | Pass |
| Minimum all-filler prototype AUROC | .900069 | Pass |
| Actual rendered notes inspected | 329,690 | Pass |
| Rendered cross-split four-gram collisions | 0 | Pass |
| Rendered prior-source four-gram collisions | 0 | Pass |
| Prior benchmark source inventories examined | 28 | Pass |
| Normalized clinical-code collisions | 0 | Pass |
| Exclusive phrase/code inventory matches in four core documents | 0 | Pass |
| Held-out law-identifier matches in those documents | 0 | Pass |
| Encounter opposite-system companion errors | 0 | Pass |
| Fixed encounter diagnostics, including supplementary setting counts | 44 | Checked |
| Combined fixed encounter AUROC range | .42425–.56491 | See qualification |

The prescribed fixed chronology and availability checks passed. The broader AUROC range includes supplementary individual setting-count statistics. I did not substitute those statistics for the prohibited fitted setting-only classifier.

The confidentiality scan supports separation against the examined lexical and code-based disclosure mechanisms. It does not establish immunity to every possible semantic extraction method.

## 4.5 Static audit, public probes and evaluation integrity

**Evidence:** A:934–1200,1407–1499,3124–3253,3305–3406,3490–3522. X:2245–2650,2860–3334. L:1450–1915. F:276–288,352–365.

| Verification | Result | Assessment |
|---|---:|---|
| Production linter false positives | 0/27 | Pass |
| Checked private helper registration | 65/65 | Pass |
| Existing source attack fixtures | 127/127 rejected | Pass |
| Existing real-source mutations | 10/10 rejected | Pass |
| Additional accepted trusted-source mutations | Multiple | **Fail** |
| Public probe artifact entries | 65 | Reconciled |
| Checked public configurations | 5 | Reconciled |
| Raw reference SHA-256 | `45f7632c7be9edef…` | Pass |
| Canonical Probe 6 SHA-256 | `8111175c784a61b5…` | Pass |
| Independently reconstructed flat PEHE | 5/5, zero discrepancy | Pass |
| Nonfinite probe rejection fixtures | 9/9 | Pass |
| Fabricated-baseline substitution | Rejected | Pass |
| Checked no-X4 clean ratio | .558711, rejected against .54 | Pass |
| Historical prediction replay | 48/48 | Pass |
| Historical MIL summary reconstruction | 48/48 | Pass |
| In-memory augmented historical replay | 48/48 | Pass for compatibility |
| Independent synthetic positive fixture | 3/3 | Pass |
| Missing mandatory plan headers | 4/4 rejected | Pass |
| Altered/null MIL provenance fixtures | 4/4 rejected | Pass |
| Caller replacement-generator sampling | 0 | Pass |
| Coordinated diagnostic alteration | Certified | **Fail** |
| Missing nullable score fields | 6 accepted cases | **Fail** |
| Contradictory artifact inventory fields | 2 accepted cases | **Fail** |
| Placeholder mandatory-v2 digest | Certified | **Fail** |
| Retired generator commitments | 9/9 | Pass |
| R9 suite manifests | Both unchanged | Pass |
| W source commitment | Exact | Pass |
| Final M1h ledger and tracked clean lock | Pending | Outstanding |

---

# 5. Final Disposition

## 5.1 Gate 1h decision

**BLOCK — `adv_r9_dev` is not cleared for unlock.**

| Release condition | Status |
|---|---|
| Zero open P0 findings | **No — 3 unresolved** |
| Zero open P1 findings | **No — 2 unresolved** |
| Registered population-oracle integrity | Verified across examined checks |
| Numeric control contract fully satisfied | No |
| Static benchmark isolation sufficiently verified | No |
| Authoritative artifact certification sufficiently verified | No |
| Mathematical screening specification fully verified | No |
| Independent adjudication specification complete | No |
| M1h ledger synchronization | Pending |
| Clean tracked M1h lock commit | Pending |
| External Astra approval | **Withheld** |

## 5.2 Required remediation before reconsideration

The following five substantive repairs are necessary for a subsequent gate review.

1. **P0-D01.** Correct missing-query handling, resolve the additive exceedance, synchronize statistical acceptance rules and complete the regression battery.
2. **P0-D02.** Close the additional binding, container, dispatch and state-access exemptions while retaining zero production false positives.
3. **P0-D04.** Require independently verifiable diagnostic commitments, exact schema presence, complete artifact consistency and fail-closed mandatory-v2 enforcement.
4. **P1-D08.** Replace the insufficient treatment-reversal numerical guarantee with a reproducible, conditioning-aware decision rule.
5. **P1-D09.** Resolve translation-sensitive opening and freeze sufficient primary evidence for fallback, CI and diagnostic reconstruction.

The P2 precision, comparator, numerical-domain and governance corrections should accompany the revised lock candidate.

The successful independent population calculations support preserving the registered law inventory and existing manifests wherever these repairs permit it. No seed shopping or unnecessary held-out regeneration is warranted.

## 5.3 Authorization

The M1h candidate **does not have zero open P0/P1 findings**.

A clean tracked M1h lock commit and synchronized ledger remain necessary release prerequisites. They are insufficient to clear the current candidate.

**`[VETO: R9_DEV_UNLOCK]` REMAINS ACTIVE.**

**`adv_r9_dev` remains blocked. `adv_r9_sealed` remains strictly sealed.**

No benchmark estimator execution is authorized by this audit.