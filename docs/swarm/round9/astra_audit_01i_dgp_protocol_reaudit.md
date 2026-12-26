# Astra Round 9 Audit #1i
## Milestone 1i Verification Audit

**Auditor** — Astra, independent external scientific and statistical auditor  
**Audited repository** — `onc-causal-inference-swarm-lab`  
**Base HEAD** — `f6421215abbd3c6510b3519de9b94210a2b91da3`  
**Audit scope** — Working-tree M1i candidate, excluding the standalone realistic-prose bank and long-document theory work

---

# 1. Executive Summary & Gate 1i Verdict

## **BLOCK — `[VETO: R9_DEV_UNLOCK]` REMAINS ACTIVE**

The M1i candidate makes substantial, independently reproducible improvements over M1h. Both R9 manifests remain unchanged, all nine retired generator commitments match, and the independently reconstructed population and registered-draw diagnostics support retaining the existing 52-law suite.

However, **three P0 and two P1 findings remain incompletely remediated**. A clean tracked commit of the current candidate would therefore be insufficient to authorize development-split evaluation.

| Severity | Reviewed | Closed | Partial | Open without remediation |
|---|---:|---:|---:|---:|
| P0 | 3 | 0 | 3 | 0 |
| P1 | 2 | 0 | 2 | 0 |
| P2 | 4 | 2 | 2 | 0 |
| **Total** | **9** | **2** | **7** | **0** |

Partial findings remain outstanding at their assigned severity.

The decisive findings are:

1. **P0-D01.** The population negative-control implementation uses unrounded measurements for 28 of the 58 prescribed displayed-value transformations. Independent correction passes the acceptance threshold, but the frozen test does not currently implement the promised experiment.
2. **P0-D02.** The static linter still accepts modifications that change the authenticated fold-result consumer, replace producer behavior, or obtain arbitrary object contents through trusted exemptions.
3. **P0-D04.** The authoritative merger accepts coordinated replacement of the caller-supplied emission ledger. It also publishes independently demonstrated contradictory record fields with the original ledger intact.
4. **P1-D08.** Both previously required reversal fixtures now satisfy the revised numerical qualification. A new synthetic fixture demonstrates a residual-guard discontinuity outside the stated uncertainty margins.
5. **P1-D09.** The revised state machine and primary evidence considerably improve independent adjudication. Deterministic Regime C score reconstruction and the proposed digest schema remain incomplete.

I found **no evidence requiring regeneration of the R9 laws, replacement of registered draws, or further adjustment of numerical screening ceilings**.

## 1.1 Execution integrity

| Constraint | Audit result |
|---|---:|
| Repository files created, modified or deleted by this audit | **0** |
| Retired benchmark estimator fits | **0** |
| `adv_r9_dev` estimator fits | **0** |
| `adv_r9_sealed` estimator fits | **0** |
| Registered DGP draws reconstructed | **312/312** |
| Historical prediction artifacts rescored | **48/48** |
| Live evaluation authorizations | **0** |
| Held-out design details disclosed in this report | **0** |

All Python verification used the specified interpreter and restricted environment. Tokenizer verification used local resources with remote code disabled. Static-source mutations, synthetic artifact mutations and merger outputs were held in memory.

Fitted negative-control performance was reviewed through source inspection only. The audit does not certify empirical results requiring those fits.

## 1.2 Citation key

All line numbers refer to the audited working-tree versions.

| Key | File |
|---|---|
| B | `docs/swarm/round9/astra_audit_01h_dgp_protocol_reaudit.md` |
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
| E | `scripts/swarm/eval_multimodal_mil_baseline.py` |
| F | `docs/swarm/round8/public/closing/probes.json` |

---

# 2. Complete Remediation Disposition Matrix

| Audit #1h finding | Status | Independent verification evidence |
|---|---|---|
| **P0-D01 — Numeric negative controls** | **PARTIAL** | P:27–43, M:88, X:963–1204,1423–1478,1549–1737. Distinct-visit counting, strict missingness, common masks, 58-family inventory and pooled coverage pass. All 6,264 registered comparisons pass `.075`. Maximum pooled mean `.006689636`. Population features remain incorrectly unrounded in 28 families. |
| **P0-D02 — Static benchmark linter** | **PARTIAL** | A:838–934,1029–1071,1203–1345,1348–1485,1547–1702,1729–1760. Zero production false positives across 27 files. All 94 checked private identifiers blocked. Existing negative fixtures pass. Independent producer, consumer, CLI, metadata and lazy-import mutations remain accepted. |
| **P0-D04 — Authoritative evaluation merger** | **PARTIAL** | L:193–264,300–348,602–647,846–927,1126–1147,1526–1569,1688–1816,1820–2069,2095–2167. All 46 diagnostic-key omissions rejected. All six previously accepted nullable omissions rejected. Historical replay 48/48. Coordinated replacement of the unpinned ledger and contradictory submitted record fields remain certifiable. |
| **P1-D08 — Treatment reversal and selection** | **PARTIAL** | T:512–517,525–549, R:1342–1359. Canonical physical-arm construction is correct. Both required reversal fixtures pass the revised qualification. A new guard-crossing example changes admission with both statistics outside their respective uncertainty zones. |
| **P1-D09 — Adjudication and digest v2** | **PARTIAL** | T:262–311,318–384,400–478, P:108,127,183. Translation and bounded S2 fixtures pass. Fold reconstruction 36/36. Supported scores, Tier-1 preservation, targeting weights and regular-branch CI evidence are substantially repaired. Regime C deterministic fallback checks and digest compatibility remain incomplete. |
| **P2-F01 — Continuous expectation notation** | **CLOSED** | D:2124–2152,2189–2190,2622–2643, M:84–88, P:44–47. Correct single-density integral and integrability qualification. Independent quadrature gives \(2.32\times10^{-17}\). Rounded-grid tolerances pass. |
| **P2-N01 — Numerical domain** | **PARTIAL** | T:135–143. Separate original/transformed vector bounds and spacing conditions exclude the original counterexample. The displayed inequalities still constrain vector maxima rather than every nonzero entry. |
| **P2-F02 — R-loss expectation** | **CLOSED** | T:87–88,230–236, U:8798–8817. Oracle and learned comparators distinguished correctly. Independent examples reproduce \(-0.25\) and \(+0.25\). No universal deployed Type I error guarantee asserted. |
| **P2-D03 — Ledger and commitments** | **PARTIAL** | H:60–74,82–90,214–220, M:22–28, D:3840–3916. All eight listed core source/document hashes match. Both manifests and 9/9 retired sources match. The ninth core file lacks an independent commitment in H. Final tracked lock remains pending. |

---

# 3. Remaining and Newly Introduced Findings

## 3.1 P0-D01 — Population transformations still diverge from the displayed-value contract

**Severity — P0**  
**Evidence —** B:100–263, P:27–47, M:88, D:2036–2056,2091–2121, X:963–1204,1423–1478,1549–1737.

### A. Confirmed repairs

I independently implemented the template-free extraction and transformation procedure, including context-only recurrence removal, pair discovery, finite reference pools, empirical midranks and validity masking.

| Check | Independent result |
|---|---:|
| Numeric draws examined | 12/12 |
| Context-discovered pair instances | 36/36 |
| Missing or ambiguous slots across context/query extraction | 64 |
| Additive families | 36 |
| Same-unit families | 22 |
| Total families | 58 |
| Registered comparisons | 6,264 |
| Maximum discrepancy against X | \(5.31\times10^{-16}\) |
| Maximum individual \(r^2\) | .0526318603 |
| Maximum additive \(r^2\) | .0500665277 |
| Maximum individual-digit \(r^2\) | .0410345298 |
| Maximum pooled family mean | .0066896356 |
| Individual comparisons exceeding `.075` | **0** |

X:1084–1123 counts each retained unit at most once per patient-visit, using the required threshold.

X:1125–1155 marks zero mentions, competing units and repeated same-unit mentions as missing. Its zero sign sentinel is excluded before feature construction.

X:1160–1197 applies the same complete-pair mask to the feature and target.

X:1723–1737 explicitly enforces 108 comparisons per family, the pooled mean and the 6,264-comparison total.

The previous additive `.050` failure remains numerically reproducible. The revised three-tier protocol explicitly retires that sub-cap. The existing draws pass the revised contract without changing their manifests.

One residual synchronization issue remains. X:1215–1218 and X:1475–1478 impose an additional split-specific mean threshold. P:37–41 and M:88 specify the pooled mean. Either identify the split-level check as an additional diagnostic or include it explicitly in the acceptance contract.

### B. Population implementation defect

D:2047–2056 generates continuous log-uniform measurements.

D:2091–2121 constructs a separate array of rounded, clipped and converted measurements. It does not replace the original measurement arrays.

X:1427–1431 correctly evaluates the outcome targets using the canonicalized array. However:

- X:1435–1441 constructs the centering and rank-reference pool from unrounded values.
- X:1444–1458 supplies unrounded raw measurements and fractional logarithms.
- X:1463–1466 supplies unrounded means and sorted reference values.

Consequently, the population diagnostic and the registered diagnostic measure different features.

I independently recomputed the population experiment using the existing test streams, preserving the generated observations and targets. I applied the prescribed display rounding to both the reference and evaluation measurements before constructing features.

| Population comparison | Result |
|---|---:|
| Independent population observations per numeric law | 250,000 |
| Independent reference observations per numeric law | 250,000 |
| Total comparisons | 1,044 |
| Families affected by display rounding | **28/58** |
| Individual results changing by more than \(10^{-14}\) | **504/1,044** |
| Largest absolute change in \(r^2\) | \(2.40292\times10^{-6}\) |
| Maximum discrepancy reproducing current X calculations | \(1.92\times10^{-19}\) |
| Corrected displayed-value maximum \(r^2\) | approximately \(4.060\times10^{-5}\) |
| Corrected comparisons exceeding `.001` | **0** |

The affected families comprise the raw-value and fractional-log transformations and the empirical-rank transformations.

The documented `3.77e-5` observation at P:39 and M:88 is consistent with an earlier independent sample. It does not reproduce the maximum from the present X population streams.

**Required correction.** Apply one shared display-rounding operation before constructing all population features, centering means, empirical pools and rank ties. Add a regression fixture containing distinct continuous observations that become identical after display rounding. Record the measured maximum with its experiment provenance.

### C. Multiplicity and population interpretation

P:42 correctly withdraws the suite-wide 5% familywise-error claim.

Independent reference calculations reproduce:

| Reference calculation | Result |
|---|---:|
| Asymptotic single-comparison tail | .0001075112 |
| Exact independent Gaussian correlation tail | .0000870939 |
| Asymptotic 6,264-comparison union bound | .67345 |
| Exact-reference 6,264-comparison union bound | .54556 |

These values support treating `.075` as a screening ceiling.

However, P:42 and X:1424 still describe Monte Carlo thresholds as certifying or proving exact population orthogonality. Finite Monte Carlo estimates establish empirical agreement with a tolerance. Exact orthogonality requires an analytical identity or an appropriately qualified statistical assertion.

The analytical component-wave result is valid. Extending exactness to all nonlinear final targets from these empirical checks would be unjustified.

### D. Fitted-control coverage

X:1207–1208 and X:1553–1720 now place the implemented fitted-control loops inside every registered numeric draw.

The source-level coverage is substantially improved.

| Control | All-draw loop | Target coverage in source |
|---|---|---|
| Naive text Ridge | Yes | Three targets |
| Patient-literal digit masking | Yes | Three targets |
| Date-free chronology | Yes | Chronology |
| Unit-blind GBDT | Yes | Three targets |
| Value-blind GBDT | Yes | Three targets |
| Unit-blind spline | Yes | Three targets |
| Value-blind spline | Absent | — |
| Leading-digit Ridge | Yes | Propensity |
| Decimal-stripped Ridge | Yes | Propensity |
| Token-count Ridge | Yes | Propensity |
| Canonical and randomized spline/GBDT | Yes | Three targets |

Relevant locations are X:1559–1599,1632–1646,1674–1719.

M:88 describes unit-blind/value-blind GBDT and splines without this distinction. The exact control-by-target matrix should be frozen explicitly. The missing value-blind spline must either be implemented or removed from the asserted completed inventory.

The obsolete P:98–101 references have been removed. X:1221 and X:1549 now refer to P:42, although the mandatory additional-control provision is P:43.

No fitted-control empirical result was executed in this audit.

### E. Continuous mathematical identity

**P2-F01 is closed.**

For independent continuous standardized log displays \(X_e,X_r\), the difference \(T=X_r-X_e\) has triangular density. The corrected expectation is

\[
E[Tu_2(T)]
=
\int_{-1}^{1}(1-|t|)tu_2(t)\,dt
=0.
\]

The component harmonics have integer frequencies. Integration separately on the positive and negative intervals gives zero. The independent numerical integral was \(2.315\times10^{-17}\).

The formerly doubled-density calculation remains approximately `.0573684226`, confirming that the notation repair was necessary.

The \(L^2\) qualification and distinction between ideal continuous identities and rounded-grid residuals are now appropriate.

---

## 3.2 P0-D02 — Trusted AST exemptions remain incompletely authenticated

**Severity — P0**  
**Evidence —** B:264–338, P:22,182, A:838–934,1029–1071,1203–1485,1547–1760, X:2299–2616.

### A. Confirmed repairs

The revised binding analysis recognizes structural pattern captures and comprehension targets. The normalized worker and executor checks reject the previous local-result substitution and dispatch-rebinding examples.

Independent results:

| Verification | Result |
|---|---:|
| Production files checked | 27 |
| Production false positives | **0** |
| Checked private functions | 65/65 blocked |
| Checked private constants | 29/29 blocked |
| Law-identifier and case/embedding variants | 260/260 blocked |
| Generated sensitive-metadata access combinations | 102/102 blocked |
| Existing negative source fixtures | 447 rejected |
| Existing real U mutations within those fixtures | 14 rejected |
| Active production `np.empty(` occurrences in checked inventory | 0 |

The existing binding and shadowing regression tests are useful and should be retained.

### B. Fold-result consumer remains mutable

A:1296–1321 authenticates a single dispatch assignment, adjacency, fallback statement, loop target and iterator.

A:1323–1345 subsequently checks selected names and recognizes two exact assignment statements. It does not authenticate the complete intervening consumer body.

The following independently tested modifications to the actual U source all passed `audit_estimator_source`:

| Accepted modification | Location | Consequence |
|---|---|---|
| Reverse the fold-argument list immediately before dispatch | U:14179 | Breaks positional agreement with fold metadata |
| Reverse `va` immediately before the first arm assignment | U:14197 | Changes OOF row placement |
| Set `k` to a fixed index inside the consumer | U:14192–14199 | Changes query-fold placement |
| Replace the contents of `fk.mu0_va` with `fk.mu1_va` | U:14197 | Substitutes arm predictions |
| Zero the contents of a returned fold array | U:14193–14199 | Changes authenticated result contents |
| Bind `fk` before dispatch | U:14179 | Contradicts whole-function single-binding language |

These examples establish that the claimed complete consumer freeze at P:22 is stronger than the actual AST check.

In particular, recognizing a frozen assignment does not establish the integrity of the array being assigned.

### C. Producer and dispatch provenance remains incomplete

A:1206–1219 counts producer and pool bindings. A:1268–1275 checks direct producer returns. A:1277–1281 freezes the worker and executor.

Two independently accepted changes were:

- Decorating `_fit_outer_fold_universe` at U:10549 with a wrapper returning replacement behavior.
- Changing the module import supplying `ProcessPoolExecutor` at U:18 while preserving its local binding name.

Both modifications preserve the counted symbol inventory.

The first can substitute a different callable while retaining the inspected producer body. The second demonstrates that a unique binding does not verify its import provenance.

### D. CLI exemption accepts arbitrary supplied namespaces

**Evidence —** A:1647–1702, `oci/longitudinal/tinyoncbert.py:2128–2130`.

A:1670–1683 checks the parser variable and target binding count. It leaves the arguments supplied to `parse_args` unrestricted.

The following isolated synthetic source passed the linter:

```python
def build_arg_parser():
    import argparse
    return argparse.ArgumentParser()

def main(z, k):
    parser = build_arg_parser()
    args = parser.parse_args([], namespace=z)
    return dict(vars(args).items())[k]
```

I executed the isolated namespace operation using a synthetic object. The returned sentinel was identical to the original object by identity.

The analogous change to the real CLI source also passed static inspection.

### E. Lazy exports, metadata and schema imports

Additional accepted cases were:

| Exemption | Evidence | Accepted condition |
|---|---|---|
| Lazy module exports | A:1547–1613 | A separate function mutates `_LAZY_EXPORTS` and then invokes the reviewed resolver |
| Block metadata | A:1348–1485 | A replacement `BlockFeatures` callable and annotation-compatible merge function retain the trusted metadata copy/update pattern |
| Schema field enumeration | A:1729–1760 | An alternative import bound as `dataclasses`, or a relative import with the same module string, passes the exemption |

The original direct schema-class shadowing fixture is now rejected. Import provenance and mutation of the trusted objects themselves remain insufficiently constrained.

### Required corrections

1. Authenticate the complete reviewed dispatch and consumer region, including fold metadata, indexing variables, result-array mutation and the correspondence between submitted jobs and returned results.
2. Verify the origins and decorator policy of trusted producer, executor and schema symbols.
3. Require the actual reviewed CLI parser invocation, excluding externally supplied namespaces and other unreviewed parser forms.
4. Reject writes and escaping mutable aliases to trusted lazy-export dictionaries.
5. Require genuine reviewed `BlockFeatures` definitions and imports.
6. Add the independent accepted cases above to the regression suite and retain the zero-false-positive production requirement.

I found no evidence that the current production estimator intentionally exploits these gaps.

---

## 3.3 P0-D04 — Authoritative certification remains possible with inconsistent evidence

**Severity — P0**  
**Evidence —** B:339–466, L:156–264,290–417,602–647,846–927,1126–1147,1526–1569,1688–2167,2296–2345, X:2999–3602, W:3163–3174.

### A. Confirmed repairs

I exercised the actual merger using archived artifacts and an isolated in-memory synthetic ACTIVE registry. Synthetic predictions were supplied directly. The synthetic control service returned fixed canonical-family evidence, preventing any fitted control execution.

| Verification | Result |
|---|---:|
| Closed diagnostic schema | 46 keys |
| Individual diagnostic-key omissions rejected | 46/46 |
| Unexpected diagnostic key | Rejected |
| Previously accepted nullable score omissions | 6/6 rejected |
| Contradictory inventory `n_q` and abstention | 2/2 rejected |
| Standard inventory-key omissions | 10/10 rejected |
| Unexpected inventory key | Rejected |
| Missing mandatory plan headers | 4/4 rejected |
| Altered or null MIL provenance | 4/4 rejected |
| Invalid negative/greater-than-one MIL weights | Rejected |
| Strict recursive type mismatches | 4/4 rejected |
| Missing emission ledger with prediction verification | Rejected |
| Coordinated alteration with original emission ledger | Rejected |
| Mandatory matching all-zero v2 placeholders | Rejected |
| Synthetic positive records | 3/3 |
| Historical R5 artifacts | 48/48 |
| Independently reconstructed historical MIL summaries | 48/48 |

The historical replay was correctly classified `RETIRED_CONSUMED_NOT_BLIND`. Its authoritative flag remained false.

L:2055–2069 now fails closed when mandatory v2 verification is unavailable. The previous placeholder-digest defect is repaired.

### B. The emission ledger lacks a mandatory independent trust anchor

L:1126–1147 creates an emission commitment immediately after artifact serialization. Its default location is inside the prediction directory.

L:846–927 supports checking an independently supplied file fingerprint. However, the fingerprint is optional.

L:1538–1559 permits a caller-supplied ledger when no independently pinned source is registered.

I reproduced the coordinated alteration at X:3461–3466, including matching OOF selection, and exercised the existing refreshed-commitment construction at X:3440–3453.

| Synthetic experiment | Authoritative verification |
|---|---|
| Original artifacts and original ledger | True |
| Changed alpha and refreshed artifact hashes, original ledger | Rejected |
| Changed alpha and refreshed artifact hashes and caller ledger | **True** |
| Changed neural-numeric activation and refreshed caller ledger | **True** |
| Changed balance diagnostic and refreshed caller ledger | **True** |
| Original artifacts with independently pinned original ledger | True |
| Coordinated replacement against independently pinned original ledger | Rejected |

The last two results establish that the existing optional pin mechanism can supply the missing protection.

The problem is that L:2166–2167 sets `emission_commitments_verified=True` after matching the supplied ledger, even when its independent retention has not been established.

L:2296–2304 then permits authoritative certification.

This is a custody and verification-policy defect. The digest calculations themselves behaved correctly.

**Required correction.** Require an independently authenticated emission receipt or trusted ledger fingerprint for every authoritative ACTIVE merge. Bind it to the suite, run, frozen provenance and complete artifact roster. A caller-supplied unpinned ledger may support consistency checks, but must never independently establish authoritative status.

The trusted receipt must be retained separately from the mutable submission before adjudication.

### C. Contradictory records survive even with the original pinned ledger

This finding is independent of the ledger replacement issue.

L:1820–1826 compares selected diagnostic record fields with a numerical tolerance. L:2095–2163 checks the designated oracle-score inventory. L:2312–2345 publishes the submitted records.

I independently pinned the original synthetic emission ledger, preserved every prediction artifact and then modified one record at a time.

| Record-only change | Authoritative result |
|---|---|
| Added conflicting `oof_selection` containing a different selected alpha | **True** |
| Added malformed `riesz_weights_arm0` | **True** |
| Supplied a stack weight of `1.0000000005` in place of `1.0` | **True** |

The published records retained each altered value.

The third example arises because the simplex checks are applied to the artifact dictionary while the record copy is compared approximately. The resulting published record violates the stated \([0,1]\) domain.

I also confirmed that individually omitting record-level `suite`, `seed`, `runtime_sec` or `peak_vram_gib` remains accepted in the synthetic case. L:1373–1374 supplies fallback values for the first two. Negative runtime and VRAM values are also accepted.

The timing cases do not establish alteration of a causal estimate. They demonstrate that the claimed record-level verification remains incomplete.

**Required correction.** Define a closed ACTIVE record schema. Require exact equality for duplicated serialized fields and independently regenerate published deterministic fields from authenticated artifacts and oracle evidence. Validate required runtime metadata separately for type, finiteness and domain.

### D. Closed diagnostic key sets do not establish semantic validity

L:1753–1769 correctly enforces the top-level key set.

Nevertheless, with matching emission evidence, the following malformed synthetic diagnostic values remained certifiable:

| Field | Accepted malformed value |
|---|---|
| `riesz_weights_arm0` | String |
| `rmst_support_lrt_diag` | Boolean |
| `oof_selection` | Integer |
| `neural_mil_mode` | Arbitrary nonempty string |
| `neural_mil_integration_mode` | Arbitrary nonempty string |

A nonmapping `oof_selection` bypasses the conditional validation at L:1841–1848. The extended nullable checks at L:1902–1969 do not validate the full nested schemas.

L:1876–1900 correctly checks the range and sum of nonempty authenticated stack-weight dictionaries in the nonabstained branch. L:1982–2032 improves method-specific activation and provenance checks.

The remaining implementation must define valid nullable/empty stack cases, validate the Riesz dictionaries and nested diagnostics, enforce permitted MIL modes against the actual method configuration, and cover abstained states explicitly.

### E. ACTIVE merge without prediction inputs

L:1526 places the commitment requirement inside the prediction-directory branch.

The isolated ACTIVE fixture merged without a prediction directory or ledger and returned:

| Output field | Value |
|---|---|
| `status` | `complete` |
| `payloads_verified` | `True` |
| `emission_commitments_verified` | `False` |
| `authoritative_sealed_verified` | `False` |

The authoritative flag correctly prevents this path from being a successful authoritative evaluation. Its other labels are misleading under a contract requiring emission commitments on ACTIVE merges.

Require the evidence on every ACTIVE merge or explicitly classify incomplete-evidence output as an unverified administrative summary.

### F. Preflight and historical compatibility

The actual ACTIVE registry remains empty.

Independent checks rejected all eleven guarded suite requests covering the retired suites and both R9 splits without sampling or fitting. Nonboolean execution flags, an unauthorized law, missing manifest callable and live manifest mismatch were rejected. The caller replacement generator was never sampled.

Canonical registry resolution at L:948–1046 is a genuine repair.

The future M2 schema implementation remains necessary. S:550–573 implements the existing digest, and L:400–417 restores legacy prediction metadata. Full v2 reconstruction will require the complete typed v2 payload.

---

## 3.4 P1-D08 — External-complement uncertainty does not cover all selection discontinuities

**Severity — P1**  
**Evidence —** B:498–580, T:512–517,525–549, R:1342–1359.

### A. Canonical orientation is mathematically correct

For binary treatment,

\[
A_{\mathrm{phys},i}
=
\mathbf 1\{A_i\ne A_0\}
=
\mathbf 1\{1-A_i\ne1-A_0\}.
\]

Consequently, fitting propensity directly against this canonical representation supplies identical training labels under treatment reversal.

Provided the remaining training inputs, ordering and deterministic numerical execution are identical, the fitted physical representation and residual calculation are identical.

This addresses the central end-to-end reversal problem.

R:1342–1359 still contains the earlier implementation. The end-to-end construction is an M2 implementation obligation.

### B. Both mandated mathematical fixtures pass

I reconstructed the complete symmetric-square interaction, residualized it against the prescribed lower-order span, and retained the effective rank by SVD.

| Fixture | Original \(Q\) | Externally complemented \(Q\) | \(\Delta_{\rm num}\) | Result |
|---|---:|---:|---:|---|
| 128 rows | 6.9712556732224 | 6.9712556732224 | \(1.445\times10^{-12}\) | Pass |
| 32,768 rows | 6.6348966009360 | 6.6348966011498 | \(8.605\times10^{-8}\) | Correctly unresolved |

The one-degree-of-freedom critical value is `6.634896601021217`.

In the larger fixture, the two raw strict decisions still differ. Both observations fall inside the newly specified uncertainty zone, as intended.

The repeated-pool-first tie key is injective for the reviewed orientations. The deterministic ordering and whole-block oversized-skip policy are substantially clarified at T:549.

### C. New counterexample at the residual inclusion guard

T:514 either omits or normalizes the residual direction. That dispatch is discontinuous.

T:515–517 bounds changes in the statistic without separately protecting the decision to include the residual direction.

The following is an independent synthetic mathematical fixture. All constants below belong solely to this fixture.

Take 128 rows formed by repeating the lexicographically ordered factorial design on \(\{-1,+1\}^3\). Let the columns be \(x,y,z\), define \(A=(1+x)/2\), and retain the rank-one interaction direction proportional to \(xyz\).

Construct

\[
e=A-
10^{-12}x\frac{1+0.28yz}{\sqrt{1+0.28^2}}.
\]

For the rows where \(A=0\), add \(3\times10^{-18}\) twice in float64 arithmetic.

Compare the canonicalized original input with the externally generated complement, including the round trip \(1-(1-e)\).

| Quantity | Original | External complement |
|---|---:|---:|
| Residual SD | \(1.0000021671\times10^{-12}\) | \(9.9998506136\times10^{-13}\) |
| Residual direction used | Yes | No |
| Selected \(Q\) | 9.305709043 | Approximately 0 |
| Specified uncertainty | .766335605 | .251218546 |
| Distance from cutoff | 2.670812442 | 6.634896601 |
| Decision | Admit | Reject |

**Both distances exceed their computed uncertainty bounds.**

The example also survives the 45-degree rotation of the tied pool.

The canonical end-to-end construction avoids this issue by eliminating external complement rounding. The standalone external-helper qualification remains incomplete.

### D. Adaptive projector conditioning

The uncertainty formula at T:516 includes residual dispersion and retained SVD conditioning. It does not include the inverse norm of a treatment-adaptive projector learned on the opposite half.

I constructed a separate 256-row, 25-dimensional tied-block fixture using orthogonal Hadamard columns and the exact split rule at T:536.

One fitted-half projector was close to zero while remaining usable. The full residual dispersion was well above the guard.

The two complemented inputs produced:

\[
Q_{\mathrm{cf}}=6.6348966801
\quad\text{and}\quad
6.6348957150.
\]

The fixed rank-one formula would give an uncertainty of approximately \(4.33\times10^{-12}\).

This demonstrates why the fixed-subspace expression cannot be applied universally to treatment-adaptive normalized projectors. Their fitted-direction conditioning introduces an additional sensitivity.

### E. Other block-selection results

The original rotation and adaptive-null repairs survive independent verification.

| Check | Result |
|---|---:|
| 32-row symmetric-square rank before/after rotation | 1/1 |
| 32-row statistic before/after rotation | 32/31.999999999999993 |
| Five-pool raw budget at dimension 4 | 1,120 |
| Five-pool raw budget at dimension 5 | 2,250 |
| One-degree-of-freedom cutoff at 1,120 | 19.727954 |
| Cubic nominal null exceedances | 13/2,000 |
| Bilinear nominal null exceedances | 5/2,000 |
| Linear nominal null exceedances | 19/2,000 |
| Maximum-budget exceedances | 0/2,000 in each route |
| Maximum rotation discrepancy | \(2.13\times10^{-14}\) |
| Treatment-swap discrepancy | 0 |

T:542–547 appropriately describes the adaptive calculations as screening heuristics.

### Required corrections

1. Add uncertainty checks for the propensity-dispersion and residual-dispersion guards themselves.
2. Define the uncertainty calculation when the residual direction is omitted, including exactly zero residual dispersion.
3. Restrict the stated bound to fixed, consistently retained subspaces unless a separate adaptive-projector conditioning analysis is supplied.
4. Explicitly define the full-block \(Q_B\) statistic alongside its cutoff.
5. Add guard-crossing and nearly degenerate projector fixtures to the M2 tests.

---

## 3.5 P1-D09 — Independent adjudication and digest schema remain incomplete

**Severity — P1**  
**Evidence —** B:630–726, T:262–311,318–384,400–478, P:108,127,183.

### A. Translation and bounded S2 repairs

The revised scientific opening rule separates context dispersion from the scale used to check subtraction rounding.

Independent reproduction of the previous additive-shift example gave:

| Quantity | Original | Shifted by +600,000 |
|---|---:|---:|
| Context outcome SD | 1 | 1 |
| Context contrast range | \(4\times10^{-7}\) | \(4\times10^{-7}\) |
| Opening threshold | \(10^{-7}\) | \(10^{-7}\) |
| State | S3 | S3 |

The shifted arm-subtraction discrepancy was approximately \(3.05\times10^{-12}\), comfortably inside the separate coherence tolerance.

The actual bounded projection helper at U:8486–8535 reproduced a constant CATE vector with zero range and an arm-subtraction range of \(2.776\times10^{-17}\).

T:332 now explicitly specifies collapse, alpha reset and constant-contrast reprojection. T:333 and P:108 correctly separate standalone query-batch invariance from the multirow benchmark slope diagnostic.

These are substantive repairs.

A smaller qualification remains. T:321 and T:327 claim unconditional 100% shift invariance in float64. An outcome vector consisting of balanced values \(\pm1.00000000004\), with context contrast range \(1.00000000002\times10^{-7}\), changes its threshold decision after adding 600,000. Its computed SD changes from `1.00000000004` to `1.0`.

That case is arbitrarily close to the scientific threshold. The claim should explicitly distinguish mathematical translation invariance from float64 boundary behavior.

### B. Fold evidence and ordinary CI reconstruction

U:13623–13625 and U:13711–13735 establish that the fold seed derives from the invocation argument.

I independently reconstructed 36 fold arrays over treatment-count boundaries and both orientations. All matched `_swap_symmetric_folds` exactly.

T:342 correctly distinguishes the new one-fold sparse convention from the existing early-return behavior.

The following evidence is now specified:

- Primary Stage-0 arm scores.
- Supported-row endpoint equality.
- Preservation of supported scores during Regime C crossover.
- Primary Tier-1 scores.
- Targeting weights for both arms.
- Fold IDs and support masks.
- Thirteen fold-local metrics.
- Released-branch EIF standard errors, Kish effective sample size, scalar and simultaneous CI calculations.

T:352–363 provides sufficient arithmetic inputs for ordinary nondegenerate branches with defined positive targeting-weight sums.

The explicit nuisance-learning trust boundary at T:363 is appropriate.

### C. Deterministic Regime C Case U-B checks are missing

T:265–269 routes a Regime C unsupported region to Case U-B when training eligibility fails.

T:278 separately requires Case U-B for an eligible fold's zero-horizon validation rows.

T:355 requires raw-data verification on Regime B Stage 0 and Regime C Tier-1 crossover. It omits both mandatory Regime C Stage-0 cases.

For a validation row with \(A_i\ne a\), an ineligible unsupported arm must contribute

\[
(\xi_{a,i}^{\mathrm{lo}},\xi_{a,i}^{\mathrm{hi}})=(0,H).
\]

The submitted pair \((0.25H,0.75H)\) can retain endpoint ordering, avoid crossover and produce internally consistent recomputed means and CIs.

I verified the arithmetic on a synthetic bounded 40-row score fixture with \(H=1\). The supported factual targeting ESS values were 20 and 15.

| Reconstructed quantity | Correct scores | One altered unsupported score |
|---|---:|---:|
| Stage-0 lower endpoint | −.250000 | −.243750 |
| Stage-0 upper endpoint | .312500 | .306250 |
| Lower EIF SE | .040032 | .039516 |
| Upper EIF SE | .038761 | .038489 |
| Scalar CI lower | −.748269 | −.744319 |
| Scalar CI upper | .786551 | .782824 |
| Simultaneous CI lower | −.785042 | −.781432 |
| Simultaneous CI upper | .819867 | .816491 |

Both score collections permit internally consistent downstream arithmetic. Only the first satisfies the required raw-data rule for the altered row.

This is a specification counterexample. The M2 adjudicator has yet to be implemented.

There is also a direct wording conflict. T:355 conjoins the Tier-1 endpoint equality with its Regime B rule, while T:287 and T:352 require Tier-1 evidence to be absent in Regime B.

### D. Thirteen metrics do not reconstruct the complete horizon dispatch

T:343 defines exactly thirteen keys. The count is correct.

The deterministic horizon construction at T:270–276 additionally requires the raw eligible-leaf minimum, the conservative fallback minimum, and the validation-row conditional horizon.

The present metric dictionary and T:348 establish only an inequality of the form

\[
0\le t_{\mathrm{fb}}\le t_{\mathrm{pool}}.
\]

This does not establish the required minimum equality.

The schema also lacks the evidence needed to distinguish validation rows routed to zero, interior and full horizons. Consequently, the adjudicator cannot independently enforce the zero-horizon raw-data formula or the full-horizon equal-endpoint rule.

Additional boundary ambiguities include:

- T:345 and T:347 require explicit precedence when initial global demotion and subsequent all-full demotion conflict.
- T:352 and T:361 permit nonnegative targeting weights without defining Kish ESS when the selected factual weights are empty or all zero.
- T:296 uses a sample-variance denominator undefined at \(n=1\), although T:306 discusses all \(n\ge1\).
- T:288 and T:360 require an explicit consistent full-domain CI override when an arm has no observations.

The nuisance learner need not be re-executed to correct these deficiencies. The deterministic dispatch inputs and arithmetic can be authenticated separately.

### E. Digest v2 remains inconsistent with actual diagnostics

The seven-section organization at T:376–383 is materially improved.

| Schema component | Disposition |
|---|---|
| Seven mandatory sections | Correctly enumerated |
| Eight-key `mil_weight_summary` | Matches L:156–190 |
| Four eligibility booleans | Correct |
| Four nullable MIL weights | Correct |
| Raw stack weights | Included |
| Neural activation flags | Included |
| Feasibility warnings | Included |
| Twenty-seven feasibility metrics | Correct count and grouping |
| Six per-stream capture summaries | Included |
| Complete OOF selection | **Incomplete** |
| Nested support diagnostics | **Incompatible** |
| Identification-bound field coverage | **Incomplete** |

#### OOF selection

T:380 fixes `oof_selection` to a five-key structure.

U:8820–8826,8883–8909,15667 emits a materially different structure containing the gate margin, orthogonal-loss requirement and per-alpha records with loss differences, uncertainty estimates, arm checks, gate decisions and orthogonal diagnostics.

The proposed five-key structure cannot represent the full existing evidence. It also needs an explicit distinction between the initially selected alpha and the final alpha after deterministic S2 collapse.

#### RMST support diagnostics

T:380 restricts `rmst_support_lrt_diag` values to scalar types.

R:2140–2153 and R:2440–2454 contain lists and potentially nested `best_observed` evidence. Those structures cannot be represented by the stated type.

#### Identification bounds

T:466 specifies `stratified_assumptions`. The mandatory digest structure at T:382 omits it.

The claim of complete harmonization with the later `pred.extra` specification is therefore inaccurate.

#### Serialization and validation

T:365–375 adequately distinguishes primitive encodings, typed arrays and packed Boolean masks. The remaining problem is which evidence must occupy the encoded structure.

L:290–348 and L:400–417 do not yet provide a complete transport for the seven-section payload.

T:384 and P:183 correctly reserve golden vectors and executable mutation tests for M2. Their absence alone is not an M1i defect. The contradictory schema definition must be corrected before it can be frozen.

### F. Confidence-interval mathematical qualification

The empirical Manski argument at T:300–306 is mathematically sound under independent bounded observations.

Each normalized endpoint score lies in \([0,1]\), and the interval contains zero deterministically. For a fixed-sign scalar target, only the corresponding outward endpoint can cause noncoverage. The one-sided error budget of `.05` is therefore justified. The simultaneous identified-set region uses `.025` per side.

I independently enumerated an 11-sample-size by 2,005-probability grid using evenly spaced probabilities and KL inversion.

| Independent grid | Minimum scalar coverage | Minimum simultaneous coverage |
|---|---:|---:|
| Binary endpoints | .950079 | .970637 |
| Two-point bounded RMST-style endpoints | .953023 | .970886 |

The precise extrema depend on the probability grid. These calculations support the claimed lower bound. They do not reproduce every displayed extremum at T:306.

The independently calculated half-width at \(n=200,\ p=.5\) was `.0858968`.

T:310 appropriately limits the unconditional finite-sample theorem to the empirical Manski setting.

### Required corrections

1. Extend raw-data Case U-B authentication to every applicable Regime C Stage-0 row.
2. Restrict Tier-1 endpoint reconstruction to actual crossover branches.
3. Authenticate the minimum-horizon calculation and validation-row dispatch, including zero and full horizons.
4. Define empty targeting-weight, zero-arm, singleton and conflicting-demotion branches.
5. Harmonize OOF selection, nested RMST evidence and all identification fields across T, L and the actual producers.
6. Specify deterministic pre-collapse and post-collapse alpha relationships.
7. Qualify the float64 translation claim at numerical decision boundaries.
8. Preserve the M2 requirement for four golden vectors and comprehensive single-field and joint-inconsistency tests.

---

## 3.6 P2-N01 — The normal-range condition still applies to maxima

**Severity — P2**  
**Evidence —** B:794–810, T:126–143.

The revised specification independently constrains original and transformed vector maxima and independently checks representable spacing.

The original whole-vector subnormal counterexample is excluded.

However, T:137 still permits individual subnormal nonzero entries.

Consider an identity transformation with each physical arm containing

\[
(-1,\ 1,\ 2^{-1074}).
\]

Both original and transformed vectors have maximum magnitude 1. Their within-arm SD is approximately \(\sqrt{2/3}\), and their maximum-magnitude spacing is much smaller than the prescribed spacing threshold.

Every displayed vector-level condition passes despite the presence of a subnormal nonzero entry.

I found no registered Gate I2 disagreement from this defect.

**Required correction.** Apply the representable-range condition to every nonzero original and transformed entry. Preserve exact-zero handling, and retain the separate spacing and location-to-dispersion conditions.

---

## 3.7 P2-F02 — R-loss expectation verified

**Severity — P2**  
**Disposition — CLOSED**  
**Evidence —** B:811–846, T:87–88,230–236, U:8798–8817.

Write the exact Robinson residual under the constant-effect null as

\[
Y-m^*(X)=(A-e^*(X))\tau_0+\varepsilon,
\]

with conditional mean-zero residual and independently constructed comparison rules.

For \(w(X)=e^*(X)(1-e^*(X))\), expansion of the squared losses gives

\[
E[L_R(b)-L_R(\tau_0+g)]
=
E\left[w(X)\{(b-\tau_0)^2-g(X)^2\}\right].
\]

Setting \(b=\tau_0\) yields

\[
-E[w(X)g(X)^2]\le0.
\]

Under strict positivity, equality holds exactly when \(g=0\) almost surely.

The numerical examples reproduce both signs:

| Comparator | Expected contrast |
|---|---:|
| Oracle flat comparator with unit squared candidate error | −.25 |
| Learned flat comparator with unit squared error and correct candidate | +.25 |

T:232 now clearly distinguishes the deployed learned-comparator interpretation. T:236 separately recognizes the conditional dependence created by treatment-stratified folds.

The oracle identity is correctly qualified and does not establish a finite-sample Type I error guarantee for adaptive selection.

---

## 3.8 P2-D03 — Commitments match, final governance lock remains outstanding

**Severity — P2**  
**Evidence —** B:847–882, H:60–74,82–90,214–220, M:22–28, D:3840–3916, L:784–821.

I independently recomputed the working-tree SHA-256 values.

| Core file | SHA-256 prefix | Commitment result |
|---|---|---|
| D | `1295175314edaf57` | Matches H:64 |
| A | `a628f3fb4b1e56c8` | Matches H:65 |
| L | `60a912cf5ba34630` | Matches H:66 |
| X | `42a5ec7c0dc979f1` | Matches H:67 |
| W | `8dfa46184a8b658a` | Matches H:68 |
| M | `783d04ce0fe937e9` | Matches H:69 |
| P | `a471d8ef8294e67c` | Matches H:70 |
| T | `9dfe39f56d2319d5` | Matches H:71 |
| H | `10bc7f6b9cb55f6a` | Independently measured, no corresponding source commitment in H |

All eight listed source and document commitments match in full.

H:72 is the frozen public-probe commitment. It is not a ninth M1i source-file commitment. H:220 itself correctly describes eight commitments.

The independently measured complete digest of H is:

`10bc7f6b9cb55f6a0d35bdf848e27ce0753bd856213318bfa5d507b507e8afaa`

A ninth-file commitment should be recorded in a separate lock manifest, signed receipt or subsequent tracked governance record. A self-referential digest inside the same file would be inappropriate.

### Manifest and retired-suite integrity

| Commitment | Independent result |
|---|---|
| `adv_r9_dev` manifest | `7c42fc1688eb2e80…` — exact match |
| `adv_r9_sealed` manifest | `0d15c20691e0d56e…` — exact match |
| Previously recorded M1g manifest commitments | 2/2 exact |
| Previously recorded M1h manifest commitments | 2/2 exact |
| Retired generator source commitments | **9/9 exact** |
| Public Probe 6 raw artifact | Exact |
| Public Probe 6 canonical baseline | Exact |

The manifest comparisons include `docs/swarm/round9/internal_audit_01g_dgp.md:38–39` and `internal_audit_01h_dgp.md:26–27`.

The generator is untracked at the audited HEAD. Consequently, historical source-only changes cannot be established through a direct Git comparison against that HEAD. D:3845–3866 also uses rounded numerical summaries for portions of the population commitments. Manifest equality establishes the frozen manifest agreement without proving that every source edit was exclusively a comment or docstring edit.

No tracked `oci` implementation differences were found.

The current core inventory contains three modified tracked files and six untracked core files. The unrelated standalone work was excluded from the scientific disposition.

H:74,216 retains the earlier clean-guard line reference. The current guard is L:784–821.

**Required correction.** Refresh the affected commitments after remediation, independently bind the final ledger, obtain tri-audit approval and record the clean tracked M1i lock commit. Preserve the broader clean-worktree enforcement on the eventual evaluation checkout.

---

# 4. Independent Verification Matrix

## 4.1 Full 52-law suite and population oracles

**Evidence —** D:1281–1392,2214–2400,2454–2727,3360–3390,3452–3832,3840–3916. X:372–448,1758–1918,2111–2298.

| Verification | Independent result | Assessment |
|---|---:|---|
| Registered laws | 52 | Pass |
| Distinct law identifiers | 52 | Pass |
| Distinct checked law streams | 52 | Pass |
| Registered draws reconstructed | 312/312 | Pass |
| Unique study identifiers | 312/312 | Pass |
| Unique assignment streams | 312/312 | Pass |
| Treatment-assignment replay | 312/312 | Pass |
| Context effect arithmetic | 312/312 | Pass |
| Query arm, CATE and ATE arithmetic | 312/312 | Pass |
| Truth-tier agreement | 312/312 | Pass |
| Coupled treatment reversal | 312/312 | Pass |
| Reduced query-prefix cases | 52/52 | Pass |
| Metadata inventory | 34 fields | Reconciled |
| ATE-feasible laws | 42 | Reconciled |
| Powered CATE laws | 22 | Reconciled |
| Other feasible laws | 20 | Reconciled |
| Exact discrete census laws | 38 | Pass |
| Independently aggregated census cells | 2,180 | Pass |
| Maximum normalized discrete-moment discrepancy | \(6.36\times10^{-15}\) | Pass |
| RMST census-arm reconstructions | 752 | Pass |
| Maximum normalized survival-moment discrepancy | \(3.33\times10^{-16}\) | Pass |
| Continuous-reference laws | 14 | Pass |
| Fresh MC observations per continuous-reference law | 250,000 | Pass |
| Maximum normalized ATE discrepancy | .00317115 | Pass |
| Maximum standardized ATE discrepancy | 2.6373 | Pass |
| Maximum normalized CATE SD discrepancy | .00195179 | Pass |
| Maximum relative randomized-scale discrepancy | .00268230 | Pass |
| Maximum relative EIF SE discrepancy | .00134757 | Pass |
| Numeric harmonic conditional-equation reconstruction | \(4.26\times10^{-14}\) | Pass |
| Wide-panel regression cases | 12/12 | Pass |
| Manual marginal TV designs | 42/42 | Pass |
| Capture-shift and support-wall checks | Passed | Pass |

The census calculation independently aggregated treatment-specific means, effect dispersion, randomized outcome scale, naïve bias, identifiable EIF variance and overlap quantities.

For the continuous-reference cases, I independently sampled population inputs and integrated conditional evaluator outputs. The numeric laws additionally received an independent trigonometric reconstruction.

No new registered population-oracle failure was identified.

## 4.2 RMST and mathematical verification

**Evidence —** X:1866–2146, T:93–97,126–153,230–236,262–311,318–363,503–549.

| Verification | Independent result | Assessment |
|---|---:|---|
| F5 full-context stress failures | 0/20 | Pass |
| F5 fold-complement failures | 0/20,000 | Pass |
| DR-RMST remainder identities | 2,000 | Pass |
| Maximum DR-RMST algebraic discrepancy | \(8.88\times10^{-15}\) | Pass |
| Stage-B targeting sufficient-condition violations | 0/2,000 | Pass |
| Registered Gate I2 transformation disagreements | 0/216 | Pass |
| Tiny-outcome scaled-norm collapse | 0 | Pass |
| Original whole-vector subnormal example | Excluded | Pass |
| Mixed normal/subnormal vector example | Admitted | **P2-N01** |
| Symmetric-square rotation | Rank and statistic preserved | Pass |
| Original 128-row reversal | 6.9712556732 both | Pass |
| Prior 32,768-row reversal | Within uncertainty bounds | Pass |
| New guard-crossing reversal | Opposite unflagged decisions | **P1-D08** |
| Adaptive projector conditioning example | Uncovered sensitivity | **P1-D08** |
| Cubic nominal null | 13/2,000 | Reproduced |
| Bilinear nominal null | 5/2,000 | Reproduced |
| Linear nominal null | 19/2,000 | Reproduced |
| Maximum-budget nulls | 0/2,000 each | Pass |
| Maximum fallback rotation discrepancy | \(2.13\times10^{-14}\) | Pass |
| Fallback treatment-swap discrepancy | 0 | Pass |
| S2 projected CATE range | 0 | Pass |
| S2 subtraction discrepancy | \(2.78\times10^{-17}\) | Pass |
| Original additive-shift S3 fixture | S3 retained | Pass |
| Fold arrays | 36/36 | Pass |
| Regime C unsupported-score counterexample | Changed reconstructible CIs | **P1-D09** |
| Independent binary KL grid | Minimum scalar .950079 | Pass |
| Independent bounded two-point KL grid | Minimum scalar .953023 | Pass |
| Oracle and learned R-loss examples | −.25 and +.25 | Pass |

## 4.3 Numeric-note verification

**Evidence —** D:2036–2208,2622–2643, X:963–1737, P:27–47,118–120.

| Verification | Independent result | Assessment |
|---|---:|---|
| Strict branch gaps | 6/6 | Pass |
| Component-wave endpoint value and derivative | Zero | Pass |
| Canonical scalar/vector agreement | 0 ULP | Pass |
| Continuous weighted integral | \(2.315\times10^{-17}\) | Pass |
| Incorrect doubled-density comparison | .0573684226 | Confirmed |
| Rounded-grid linear moment | \(3.10516\times10^{-7}\) | Pass |
| Rounded-grid raw difference correlation | \(2.76267\times10^{-6}\) | Pass |
| Rounded-grid signed-wave discrepancy | \(1.61876\times10^{-6}\) | Pass |
| Context-only pair discovery | 12/12 | Pass |
| Patient measurement-span masking | 100% checked | Pass |
| Canonical query target error | 0 | Pass |
| Transform inventory | 58 | Pass |
| Population comparisons | 1,044 | Pass for coverage |
| Incorrect population display transformations | 28/58 | **P0-D01** |
| Corrected population maximum \(r^2\) | .00004060 | Pass |
| Registered complete-pair comparisons | 6,264 | Pass |
| Maximum pooled family mean | .006689636 | Pass |
| Maximum registered comparison | .052631860 | Pass |
| Individual comparisons exceeding `.075` | 0/6,264 | Pass |
| Former additive `.050` exceedances | 1 | Retired criterion |
| Leading-digit maximum | .041034530 | Pass |
| Maximum 64-state variance fraction | .00065916 | Pass |
| Maximum visit-order variance fraction | .00276873 | Pass |
| Maximum visit-order fixed-statistic \(r^2\) | .01447812 | Pass |
| Maximum fractional-log \(r^2\) | .03280021 | Pass |
| Maximum fixed token-length \(r^2\) | .02515054 | Pass |
| Fixed token-length comparisons | 144 | Pass |
| Paired randomization byte agreement | 24/24 | Pass |
| Patient-only masking byte agreement | 24/24 | Pass |
| Maximum randomized-oracle \(r^2\) | .01052571 | Pass |
| Implemented fitted-control draw coverage | All draws | Source verified |
| Fitted-control empirical performance | Unexecuted | Restricted |

X:1320–1344 establishes successful masking of the expected patient measurement spans. Its literal-absence assertion alone does not establish numerical equivalence of every extracted value and unit conversion. The independent canonical target reconstruction supplies a separate positive check of generator arithmetic.

## 4.4 Text, tokenizer, encounter and confidentiality verification

**Evidence —** D:414–825,2734–3015,3193–3250, X:128–220,450–717,759–936.

| Verification | Independent result | Assessment |
|---|---:|---|
| Local tokenizer configurations | 50/50 | Pass |
| Distinct primary fingerprints | 35 | Pass |
| Slot and filler-order parity mismatches | 0 | Pass |
| Minimum isolated semantic prototype AUROC | .972222 | Pass |
| Minimum restricted-filler prototype AUROC | .916667 | Pass |
| Minimum all-filler prototype AUROC | .900069 | Pass |
| Actual rendered notes inspected | 329,690 | Pass |
| Rendered cross-split four-gram collisions | 0 | Pass |
| Rendered prior-source four-gram collisions | 0 | Pass |
| Prior benchmark source inventories | 28 | Checked |
| Normalized clinical-code collisions | 0 | Pass |
| Exclusive inventory matches in four core documents | 0 | Pass |
| Held-out law-identifier matches in those documents | 0 | Pass |
| Encounter companion errors | 0 | Pass |
| Fixed encounter diagnostics | 44 | Checked |
| Combined fixed encounter AUROC range | .42425–.56491 | Qualified |

The combined encounter range includes supplementary individual setting-count statistics. The prescribed fixed chronology and availability checks passed.

The fitted setting-only classifier and other fitted empirical text controls were excluded under the execution restriction.

The confidentiality checks support separation against the examined lexical and identifier inventories. They cannot establish immunity to all possible semantic extraction mechanisms.

## 4.5 Static verification, public probes and evaluation integrity

**Evidence —** A:838–934,1203–1760,2995–3019,3386–3508,3730–3780, F:276–288,352–365, L:846–927,948–1147,1526–2167,2296–2345, X:2299–2616,2999–3602, W:3163–3174.

| Verification | Independent result | Assessment |
|---|---:|---|
| Production linter false positives | 0/27 | Pass |
| Private helper registration | 65/65 | Pass |
| Private constant registration | 29/29 | Pass |
| Law string variants | 260/260 rejected | Pass |
| Generated metadata access combinations | 102/102 rejected | Pass |
| Existing negative AST fixtures | 447 rejected | Pass |
| Additional trusted-region mutations | Multiple accepted | **P0-D02** |
| Public probe artifact entries | 65 | Reconciled |
| Relevant persisted configurations | 5/5 | Pass |
| Raw Probe 6 SHA-256 | `45f7632c7be9edef…` | Pass |
| Canonical baseline SHA-256 | `8111175c784a61b5…` | Pass |
| Independently reconstructed flat PEHE | 5/5, exact | Pass |
| Nonfinite probe rejection | 9/9 | Pass |
| Altered self-digested baseline | Rejected | Pass |
| No-X4 clean-to-flat ratio | .5587112131 | Correctly exceeds .54 |
| Historical prediction replay | 48/48 | Pass |
| Historical MIL summaries | 48/48 | Pass |
| Historical blind classification | Non-blind | Pass |
| Synthetic positive records | 3/3 | Pass |
| Strict recursive type cases | 4/4 rejected | Pass |
| Nonboolean execution flags | 3/3 rejected | Pass |
| Guarded suite requests | 11/11 refused | Pass |
| Caller replacement-generator sampling | 0 | Pass |
| Required plan-header omissions | 4/4 rejected | Pass |
| Closed diagnostic-key omissions | 46/46 rejected | Pass |
| Nullable oracle-score omissions | 6/6 rejected | Pass |
| Standard inventory-key omissions | 10/10 rejected | Pass |
| Contradictory inventory fields | 2/2 rejected | Pass |
| Altered/null MIL provenance | 4/4 rejected | Pass |
| Invalid MIL simplex | Rejected | Pass |
| Mandatory v2 placeholder | Rejected | Pass |
| Coordinated alteration with original ledger | Rejected | Pass |
| Coordinated alteration with replacement caller ledger | Certified | **P0-D04** |
| Replacement against independently pinned ledger | Rejected | Pass |
| Contradictory record fields with pinned ledger | Certified | **P0-D04** |
| Malformed nested diagnostic types | Certified | **P0-D04** |
| Listed M1i source/document commitments | 8/8 exact | Pass |
| R9 manifest commitments | 2/2 exact | Pass |
| Retired generator commitments | 9/9 exact | Pass |
| Independent ninth-file commitment | Absent | **P2-D03** |
| Clean tracked M1i lock | Pending | Outstanding |

---

# 5. Final Disposition

## 5.1 Gate 1i decision

**BLOCK.**

| Authorization criterion | Disposition |
|---|---|
| Population-oracle integrity across the 52-law suite | Supported by independent verification |
| Existing registered draws and manifests | Retain |
| Numeric negative-control implementation fully synchronized | No |
| Static benchmark linter fully authenticated | No |
| Authoritative evaluation evidence independently authenticated | No |
| Treatment-reversal numerical qualification complete | No |
| Independent adjudication and digest schema complete | No |
| Zero outstanding P0 findings | **No — 3 remain** |
| Zero outstanding P1 findings | **No — 2 remain** |
| Final tracked M1i lock complete | No |
| `adv_r9_dev` cleared upon committing current candidate | **No** |
| `adv_r9_sealed` evaluation authorized | **No** |

## 5.2 Required remediation before reconsideration

1. **P0-D01** — Correct population display transformations, synchronize acceptance and fitted-control inventories, and distinguish empirical tolerances from analytical guarantees.
2. **P0-D02** — Close the independently demonstrated producer, consumer, import, CLI, metadata and mutable lazy-export exemptions.
3. **P0-D04** — Require independently authenticated emission custody for authoritative certification, close the submitted-record schema, and validate nested diagnostic semantics.
4. **P1-D08** — Extend numerical qualifications to discontinuous inclusion guards and treatment-adaptive projector conditioning.
5. **P1-D09** — Complete deterministic Regime C reconstruction, sparse boundary conventions and the harmonized digest schema.
6. **P2-N01** — Enforce the intended per-nonzero-entry numerical domain.
7. **P2-D03** — Refresh commitments after remediation, independently bind the governance ledger, and complete the tracked lock after successful tri-audit review.

The verified repairs to P2-F01 and P2-F02 should be retained.

## 5.3 Authorization

The core DGP population checks support continued development of the existing benchmark design. The outstanding defects concern the implementation of its acceptance tests, the integrity of its verification mechanisms and the mathematical specification of independently adjudicated decisions.

A clean commit is necessary under P:182 and H:214–220. It cannot resolve the substantive findings documented above.

**`[VETO: R9_DEV_UNLOCK]` REMAINS ACTIVE.**

**`[APPROVED: R9_DEV_UNLOCK]` IS WITHHELD.**

**`adv_r9_sealed_runs` MUST REMAIN ZERO.**

---

**Astra — Independent External Scientific and Statistical Auditor**  
**Round 9 Audit #1i — Final disposition: BLOCK**