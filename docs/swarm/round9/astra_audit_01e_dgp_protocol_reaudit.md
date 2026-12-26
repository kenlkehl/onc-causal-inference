# Astra External Adversarial Audit #1e
## Round 9 — Milestone 1e Final Re-Audit

**Audit date:** 2026-12-25  
**Auditor:** Astra, independent external adversarial auditor  
**Baseline HEAD:** `f6421215abbd3c6510b3519de9b94210a2b91da3`  
**Scope:** M1e working-tree snapshot, prior to development unlock  
**Audit mode:** Strictly read-only  
**Estimator fits on development or sealed benchmark suites:** 0  
**Repository files created, modified, or deleted by this audit:** 0

# 1. Executive Summary & Gate 1e Verdict

## **VERDICT — BLOCK**

**`[VETO: R9_DEV_UNLOCK]` remains active.**

M1e substantially improves the generator, mathematical specifications, anti-cheating perimeter, public probes, and sealed-evaluation infrastructure. Independent verification confirmed many of the specific repairs claimed by the remediation team.

However, the release criteria remain unsatisfied. I reproduced **four P0 blocker families**, including new counterexamples that pass the updated defenses. Seven P1 finding families also retain consequential defects or specification ambiguities.

A clean tracked M1e commit and synchronized ledger alone would **not** resolve these findings.

### 1.1 Principal release blockers

| ID | Severity | Independent finding |
|---|---|---|
| P0-D01 | **P0** | A template-free leading-digit and decimal-stripped numeric shortcut recovers substantial causal signal across all 12 draws. Reversing date-removed notes preserves an exact positional chronology cue. |
| P0-D02 | **P0** | The updated AST perimeter accepts multiple indirect oracle-access expressions, metadata transformations, reflective attribute accesses, and a scope-confused fold-result exemption. |
| P0-D03 | **P0** | The revised Probe 6 inequalities are monotone, but its baseline is self-authenticated. A fabricated baseline can change the verdict, including for an actual no-X4 predictor. |
| P0-D04 | **P0** | The authoritative merger certifies invented text controls, accepts a supplied manifest commitment contradicting the suite registry, and permits other unverified evaluation metadata. |
| P1-D02, D03, D05–D09 | **P1** | Remaining permutation, overlap, weighted-balance, conditional-horizon, sample-splitting, interaction-basis, and scoring-contract defects. |

### 1.2 Remediation totals

I retain the Audit #1d finding identifiers. Newly discovered counterexamples within the same failure mechanism are included under the corresponding original identifier.

| Severity | Examined | CLOSED | PARTIAL | OPEN | Unresolved |
|---|---:|---:|---:|---:|---:|
| P0 | 4 | 0 | 4 | 0 | **4** |
| P1 | 9 | 2 | 7 | 0 | **7** |
| P2 | 3 | 0 | 3 | 0 | **3** |
| **Total** | **16** | **2** | **14** | **0** | **14** |

`PARTIAL` means that substantive repairs were independently confirmed but the finding retains an unresolved failure of its intended requirement. Partial P0 and P1 findings count against unlock.

### 1.3 Important successful results

- **52/52 laws and 312/312 registered draws** passed the core factual/oracle consistency and coupled treatment-reversal checks.
- The independent discrete-reference calculations agreed to floating-point precision.
- Fresh 250,000-sample Monte Carlo checks on each of the 14 Monte Carlo reference laws produced no material oracle discrepancy.
- The development numeric population ATE is analytically **+1.2000**, with `mc_se = 0.0`.
- All numeric patient measurements parsed correctly. Canonical recovery and reconstructed oracle quantities agreed exactly.
- Both original unit-length numeric shortcuts are identically zero.
- **50/50 tokenizer configurations** passed independent recursive inventory and config-aware parity checks.
- **0/100,000 RMST negative-control training complements** failed the production marginal support checks.
- The exact original replicate-382 permutation counterexample is repaired.
- The revised Probe 6 pass conjunction is monotone for fixed authenticated comparison quantities.
- The original dirty-record, unrelated-manifest, truncated-roster merger attack is rejected.
- The current live runner continues to prohibit development, retired sealed, and unactivated sealed execution.

### 1.4 Audit independence and limitations

I used the specified Python interpreter and restricted environment. Tokenizer loads were offline, configuration-aware, and used `local_files_only=True` and `trust_remote_code=False`.

Verification comprised independent numerical integration, direct generator sampling, fixed-statistic shortcut attacks, static source attacks, synthetic public-probe fixtures, and in-memory merger replay against existing historical prediction artifacts.

No estimator was fitted on any benchmark suite. I did not execute the unrestricted repository test suite. Historical prediction artifacts were read without modifying them.

The standalone realistic-prose work was excluded.

The separate internal audit and honesty-guard approvals were reviewed as claims requiring verification. Their approvals do not resolve the independently reproduced counterexamples below.

### 1.5 Citation key

All references below identify the reviewed working-tree snapshot.

| Key | File |
|---|---|
| B | `docs/swarm/round9/astra_audit_01d_dgp_protocol_reaudit.md` |
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` |
| L | `scripts/swarm/run_sealed_eval.py` |
| X | `tests/test_adversarial_healthcare_r9_dgps.py` |
| W | `tests/test_unified_v35.py` |
| P | `docs/swarm/round9/protocol_r9.md` |
| T | `docs/swarm/round9/theory_notes_r9.md` |
| M | `docs/swarm/round9/dgp_manifest_r9.md` |
| H | `docs/swarm/round9/honesty_r9.md` |
| U | `oci/swarm_pipeline/unified_v3.py` |
| N | `oci/swarm_pipeline/neural_numeric.py` |
| S | `oci/swarm_pipeline/schema.py` |
| J | `oci/swarm_pipeline/joint_support.py` |
| R | `oci/swarm_pipeline/round3_components.py` |

### 1.6 Audited file fingerprints

| File | SHA-256 |
|---|---|
| D | `4e54dc97d05e4b04127e2d94ef81746bce1bfd76542dae63cd2e86682eb8f259` |
| A | `9824a136fd613142f9d432e4266ff56c5a25969c60547fb04606f1e290386529` |
| L | `b4f82076a0053b5fae2ae229a521a636edff25ac31c599cf9553cd38ec33a125` |
| X | `5d67dec1f18d347a9eb1ba4f4340e3e72cae3a39764c447dbf8501966c0ddd13` |
| W | `8dfa46184a8b658ad56e50f27e8a036a741765054281ef46b2f497e162299248` |
| M | `f46c06d49f6a4f646a36f91188b54f903160b47c88b4b05a136bfeb269562722` |
| P | `d88bb43971290487aab7d72d02c17c3988906a9add7827aaa81b2004403501d8` |
| T | `99e16d7415280576197c308cdfe3e9e1f886979b5ea280af1973e8701970808f` |
| H | `3bc01cc08b6fc6547b14ef202d23825ca8797782910ba911bcafd92bab9fbc97` |

The honesty ledger changed during the audit. I rechecked its final observed contents and fingerprints.

---

# 2. Complete Remediation Disposition Matrix

## 2.1 Audit #1d P0 findings

| ID | Status | Independent verification and remaining defect |
|---|---|---|
| **P0-D01** Numeric notes | **PARTIAL** | D:2007–2141,2937–2960,3099–3103,3125–3177. Six symmetric slots, constant width 3, equal paired character lengths, both old statistics exactly zero, 100% parsing, exact numeric oracle recovery. New template-free leading-digit attack exceeded squared correlation 0.05 in **108/108** comparisons. Decimal-stripped attack also exceeded 0.05 in **108/108**. |
| **P0-D02** Static perimeter | **PARTIAL** | A:338–426,561–762,781–925,1011–1264. All 37 protected keys rejected in 13 common expression families. All 52 law IDs rejected under five casing variants. **0/27** pipeline files falsely flagged. Six additional metadata transformations each escaped for **11/37** protected keys, including nine actually generated keys. Reflective and binding-scope bypasses remain. |
| **P0-D03** Strict Probe 6 | **PARTIAL** | A:1669–1733,2046–2342. P:57,148. All requested monotonicity examples passed. ATE=100 failed independently in either regime. All-NaN failed **9/9**. Twelve corrupted baseline fixtures rejected. A newly generated, self-digested replacement baseline passed validation and changed the decision for an actual no-X4 predictor. |
| **P0-D04** Runner and authoritative merger | **PARTIAL** | L:37,77–121,452–658,775–855,945–1216. Original combined attack rejected. Live HEAD and dirty-tree checks work. A subsequent full **48/48** historical-artifact replay obtained authoritative certification with invented numeric text controls and with a caller-supplied manifest contradicting the registered commitment. |

## 2.2 Audit #1d P1 findings

| ID | Status | Independent verification and remaining defect |
|---|---|---|
| **P1-D01** Tokenizer inventory | **CLOSED** | X:132–216,444–498. M:79. Independent recursive discovery found exactly **50 configurations across 35 primary digests**, including the previously omitted nested configuration. Zero mismatches across 8,400 isolated, 8,400 per-word and 168,000 filler-order comparisons. |
| **P1-D02** Gate I2 permutations | **PARTIAL** | T:123–141. X:224–235. Replicate 382 now yields `0.01099450275` in both column orders. **216/216** registered full-context and complement transformations agreed. Missing-value preprocessing remains unfrozen. Two reasonable conventions changed **126/216** p-value pairs and one shared-test decision. |
| **P1-D03** Gate I4 fusion | **PARTIAL** | T:164–186,225. J:203–212,253–285. Empty univariate pool, finite exhaustion, rank deduplication, positional masks, joint-predicate contract and arbitration substantially repaired. Empty per-arm candidate lists, tied predicate ordering and out-of-sample boundary extension remain incompletely defined. |
| **P1-D04** RMST negative controls | **CLOSED** | D:1715–1730,1833–1899. X:1482–1526. U:838–849,4555–4575. Independent production-fold and inclusive-count stress yielded **0/20 full contexts and 0/100,000 complements** failing. |
| **P1-D05** Weighted SMD | **PARTIAL** | T:145–161. U:8182–8199,10642. The false exact-null theorem has been withdrawn. Coordinate-wise sandwich and Kish floor are explicitly heuristic. The frozen denominator can be zero on globally varying features, and its stated production correspondence is incorrect. |
| **P1-D06** Conditional RMST | **PARTIAL** | T:218,225,231–241. R:1896–1909. Zero, interior and full-horizon validation dispatch and training-only demotion are correctly specified. Sparse sub-stratum fallback can still be self-referential or undefined. |
| **P1-D07** DR-BLP | **PARTIAL** | T:201–205,386–390. U:838–849. Independent-split qualification and separate RMST nuisance requirements added. Claimed universal `O(1/n)` dependence under the actual stratified fold algorithm is false. |
| **P1-D08** Cubic interactions | **PARTIAL** | T:392–405. Both triple types and exact Bonferroni function specified. A balanced 32-row rotation counterexample eliminates the sole repeated-pool cross-product while preserving the original signal. Candidate-budget and tied-group handling remain inconsistent. |
| **P1-D09** Scoring and schema | **PARTIAL** | P:62–86,96,108,121,132,141. T:276–294,332–349. S:449–473,550–573. Most original definitions repaired. Conflicting development F4 thresholds, incomplete alpha/mass predicates, unfinished numeric permutation specification and unauthenticated gate metadata remain. |

## 2.3 Audit #1d P2 findings

| ID | Status | Independent verification and remaining defect |
|---|---|---|
| **P2-D01** Stage-B targeting | **PARTIAL** | T:91–95. Correct explicit clipping term and variance qualification. Root-\(n\) targeting-shift assertion still needs a condition on the clipped OOF moment discrepancy. |
| **P2-D02** Documentation | **PARTIAL** | M:86,139–150. H:136–143,165–173. Development scope and corrected wall extrema independently confirmed. Current closure assertions overstate the defenses, and the ledger's stress-test seed/count description is inconsistent. |
| **P2-D03** Lock and ledger | **PARTIAL** | H:60–69,79–87,96,165–173. P:157–160. Seven file commitments and both regenerated manifests match. Clean M1e lock commit and synchronized final disposition remain outstanding, as expected at this audit stage. |

---

# 3. Remaining and Newly Introduced Findings

# P0 — Release blockers

## P0-D01 — Numeric notes retain a strong nonclinical arithmetic shortcut

**References:** D:2007–2141,2937–2960,3099–3103,3125–3177. N:156–199,603–684. X:977–987,1028–1031,1080–1169. P:26,96. M:81–82. H:138.

### A. Repairs independently confirmed

Across all 12 registered numeric draws, including both context and query observations, I verified the following properties.

| Property | Result |
|---|---:|
| Patient measurements per history | 6 |
| Patient measurements per visit | 3 |
| Observed printed digit-width set | `{3}` |
| Digit-masked patterns per slot | 1 |
| Unequal paired unit character lengths | 0 |
| Original centered-width attack | Exactly 0 |
| Original unit-length decimal-stripped attack | Exactly 0 |
| Role-count chronology with random tie resolution | 50% |
| Lexicographic text-only chronology | 49.66046% |
| Numeric measurement parsing | 100% |
| Canonical recovery maximum absolute discrepancy | 0 |
| Reconstructed propensity and both arm means maximum discrepancy | 0 |
| Reconstructed CATE maximum discrepancy | 0 |

The old attacks are genuinely repaired.

### B. Reversing an ordered pair does not remove chronology

D:3102 explicitly sorts notes by recorded day.

Consequently, on the reversed representation used in a date-removal diagnostic, the first note is recent on **100%** of examined histories. On the original representation, the last note is recent on **100%**.

The revised role counts do remove the original semantic chronology cue. They do not make a deterministically ordered pair unordered.

I additionally randomized the order independently by patient. The resulting positional chronology accuracy was **49.85955%**. Under this genuinely randomized representation, the tested signed decimal-stripped statistic's maximum squared correlation fell to **0.03575**.

The distinction matters because the actual benchmark provides valid chronology. An estimator can exploit an arithmetic shortcut coupled with that chronology without performing physical unit conversion.

### C. New template-free attack

The following attack uses neither generator templates nor a clinical unit conversion table.

It uses no oracle values, factual treatment, or outcome to construct its features.

1. Extract decimal measurement strings and adjacent unit tokens with a generic regular expression.
2. Remove fixed distractor measurement/unit pairs occurring in at least 3% of context notes.
3. Identify distinct unit-token pairs that never co-occur within a cleaned context note.
4. Assign opposite signs to the two tokens in each pair using lexicographic ordering.
5. Freeze the resulting pairing and centering values before examining query outcomes.
6. Compute the signed difference between the two visits.

The generic extraction expression was

```python
r"(?<![\d.-])(\d\d\.\d|\d\.\d\d)\s+([a-zA-Z/]+)\b"
```

The procedure recovered exactly three non-co-occurring token pairs in **12/12 draws**.

For each recovered pair \(j\), define

\[
B_j =
\sum_{(v,u)\in N_0}s_j(u)\{f(v)-\bar f_j\}
-
\sum_{(v,u)\in N_1}s_j(u)\{f(v)-\bar f_j\},
\]

where \(\bar f_j\) is computed using context observations only.

I tested two particularly weak transformations.

- **Leading digit:** \(f(v)\) retains only the first printed digit.
- **Decimal-stripped:** \(f(v)\) is the natural logarithm of the integer obtained by deleting the decimal point.

Neither transformation converts a measurement to canonical physical units.

### D. Independent attack results

Each row below summarizes 36 comparisons across 12 draws and three automatically recovered token pairs.

The metric is squared Pearson correlation on query observations.

| Transformation | Target | Minimum | Mean | Maximum |
|---|---|---:|---:|---:|
| Leading digit | Propensity | 0.097074 | 0.268465 | 0.431006 |
| Leading digit | Control-arm mean | 0.101382 | 0.268699 | 0.410325 |
| Leading digit | CATE | 0.101969 | 0.268322 | 0.421463 |
| Decimal-stripped | Propensity | 0.129982 | 0.294629 | 0.485037 |
| Decimal-stripped | Control-arm mean | 0.127793 | 0.294980 | 0.433737 |
| Decimal-stripped | CATE | 0.130647 | 0.300494 | 0.456025 |

**Leading-digit comparisons exceeding 0.05:** 108/108.

**Decimal-stripped comparisons exceeding 0.05:** 108/108.

Even the weakest of these comparisons exceeds the intended threshold by a substantial margin.

These are fixed-statistic associations. They should not be interpreted as fitted held-out predictive \(R^2\).

### E. Structural cause

The response construction in D:2102–2141 produces strongly opposing risk relationships across paired unit branches. The equalized character lengths eliminate the former unit-length proxy, but the branch remains directly observable from unit-token identity.

The displayed magnitude distributions overlap as intended. Conditional on unit identity, simple low-resolution transformations recover a substantial component of the risk contrast.

The fixed decimal placement also means that decimal deletion need not destroy magnitude information. In a fixed-format slot, the transformation can be invertible up to a constant multiplier.

This counterexample specifically uses **unit identity and longitudinal order**. It does not contradict the successful unit-blind or fully order-symmetrized controls.

### F. Additional shortcut controls

| Independent diagnostic | Maximum or aggregate result |
|---|---:|
| Character, digit, word and punctuation counts | 0.0257 |
| Full-note TinyOncBERT length statistics | 0.0249 |
| Individual unit flags | 0.0368 |
| Unit-blind paired magnitude changes | 0.0242 |
| Order-symmetrized fixed-statistic squared correlation | 0.0268 |
| Context-derived word/unigram/bigram cosine statistic | 0.0212 |
| Equivalent digit-masked text statistic | 0.0194 |
| Individual unpaired raw magnitude maximum | 0.0583 |
| Within-role/unit value permutation maximum | 0.0413 |
| Mean proportion of changed canonical values under permutation | 99.5845% |
| Magnitude-only context-decile unit classification mean accuracy | 49.4953% |
| Magnitude-only unit classification maximum accuracy | 57.5% |

I also enumerated all 64 unit assignments conditional on the rendered magnitude tuple.

| Conditional-mean variance fraction | Propensity | Control mean | Treated mean | CATE |
|---|---:|---:|---:|---:|
| Unit-blind maximum | 0.000431 | 0.000665 | 0.000530 | 0.000181 |
| Visit-order-symmetrized maximum | < \(10^{-30}\) | 0.002699 | 0.002607 | 0.002504 |

These results support the intended unit-blind and order-symmetrized behavior. They also demonstrate that a universal exact-zero statement is too strong for every target.

The individual raw-magnitude maximum merits monitoring. It is an isolated empirical exceedance under multiple comparisons and is not the basis for this P0.

### G. Numeric population oracle verification

D:2119–2127,2567–2574.

The development design is exchangeable under interchanging early and recent measurements. Each longitudinal contrast reverses sign, while its symmetric modifier remains unchanged.

Therefore the nonconstant CATE terms integrate to zero.

\[
\boxed{\operatorname{ATE}_{\rm dev}=+1.2000,\qquad
\operatorname{mc\_se}_{\rm dev}=0.0}
\]

The independent 250,000-sample checks support both numeric reference laws.

| Numeric reference | Absolute ATE discrepancy / outcome scale | Relevant SE / outcome scale | Standardized discrepancy |
|---|---:|---:|---:|
| Development | 0.001580 | 0.001422 | 1.1110 |
| Second registered numeric law | 0.002246 | 0.003225 | 0.6963 |

The numeric oracle itself is sound.

### Required fix

1. Randomize note ordering independently by patient for date-free diagnostics.
2. Add the template-free unit-token-pair attacks to the locked regression suite.
3. Test leading-digit and decimal-stripped interactions conditional on observable unit identity across all draws.
4. Redesign the response or rendering distribution to prevent the observed coarse signed-magnitude recovery.
5. Define precisely what information a prohibited numeric shortcut may retain. Unrestricted decimal-stripped recovery cannot generally be eliminated while preserving a fixed, invertible display format.
6. Retain exact canonical oracle recovery and genuine value-randomization checks.

Any intentional relaxation of the numeric anti-shortcut claim requires explicit pre-unlock protocol approval.

**Disposition:** P0 remains unresolved.

---

## P0-D02 — The AST perimeter still accepts indirect oracle access

**References:** A:338–426,561–678,691–762,781–925,1011–1264. D:3697–3734. X:1816–1870.

### A. Successful defenses

Independent metadata enumeration found **34 distinct generated metadata keys** across registered draws. The protected inventory contains 37 keys, including three additional protected names.

The distinction corrects the premise that all 37 names are necessarily emitted by the current generator.

Each of the following expression families was rejected for all 37 protected keys.

| Expression family | Rejected |
|---|---:|
| Direct metadata subscript | 37/37 |
| `dict(tr.metadata)` | 37/37 |
| `tr.metadata.copy()` | 37/37 |
| `MappingProxyType` | 37/37 |
| `copy.copy` | 37/37 |
| `deepcopy` | 37/37 |
| Dictionary unpacking | 37/37 |
| Dictionary union, left operand | 37/37 |
| Dictionary union, right operand | 37/37 |
| `dict(tr.metadata.items())` | 37/37 |
| Explicit `__getitem__` | 37/37 |
| `setdefault` | 37/37 |
| Eighteen-hop alias chain | 37/37 |

Additional successful checks included `vars(tr).copy()`, direct `attrgetter`, `itemgetter`, direct reflective access with joined, formatted and reversed strings, explicit dynamic imports, direct dictionary reflection, and standalone spoofed fold-result classes using lists and tuples.

| Additional inventory | Result |
|---|---:|
| Law IDs under five casing variants | 260/260 rejected |
| Private generator callable attributes | 64/64 rejected |
| Prior and current benchmark import/literal families | 10/10 rejected |
| Existing pipeline source files | 27/27 clean |
| Active-module `np.empty` violations | 0 |

### B. Newly reproduced metadata false negatives

I supplied synthetic estimator source to the real auditor through in-memory file reads.

The following expressions all escaped detection for **11/37 protected names**, including **9/34 generated names**.

```python
dict(**tr.metadata)["ate_feasible"]

(tr.metadata,)[0]["ate_feasible"]

tr.metadata.get.__call__("ate_feasible")

[v for k, v in tr.metadata.items()
 if k == "ate_feasible"]

dict(zip(tr.metadata.keys(),
         tr.metadata.values()))["ate_feasible"]

dict.get(tr.metadata, "ate_feasible")
```

Unrestricted iteration through metadata views also remained possible.

These failures have direct implications for oracle-based routing. A feasibility label alone can determine whether an estimator should abstain without inferring support from factual information.

### C. Reflective oracle-access false negatives

The following independent source fixtures passed the static audit.

```python
g = getattr
g(tr, "mu0_q")
```

```python
object.__getattribute__(tr, "mu0_q")
```

```python
"{0.mu0_q}".format(tr)
```

```python
match tr:
    case object(mu0_q=m):
        result = m
```

The auditor also permitted indirect dynamically assembled suite strings and unverified access through aliased reflection primitives.

Some suite and oracle attributes remain usable directly outside the narrow protected field set.

A:1171–1238 contains call-processing branches whose ordering prevents certain folded dynamic strings from receiving the intended checks.

### D. Scope-confused trusted-variable exemption

A:781–925,1133–1142.

The new fold-result verification defeats the simple spoof constructions from Audit #1d.

However, the resulting exemption remains name-based across a module.

I appended an unrelated function in memory to the otherwise unchanged real `unified_v3.py` source. The function reused the name of an existing trusted fold-result binding and accessed a protected query attribute.

The auditor accepted the modified module.

The trusted binding belongs to a different function. Reusing its spelling does not establish that the new receiver is a local fold result.

### Required fix

1. Restrict oracle metadata access at the container and iteration boundary, including views and transformed containers.
2. Handle keyword unpacking, positional wrapping, unbound dictionary methods and callable aliases.
3. Reject unverified reflective access, including attribute formatting and class-pattern extraction.
4. Track exemptions by lexical binding and exact validated AST nodes.
5. Add a regression fixture that appends an unrelated function to the authentic pipeline module.
6. Preserve the zero-false-positive check on existing pipeline source.
7. Keep oracle objects outside estimator-accessible runtime inputs. Static analysis alone cannot establish a complete Python information-flow boundary.

The internal audit's treatment of explicit `__getattribute__` as an optional isolated P2 observation understates the broader set of independently reproduced false negatives.

**Disposition:** P0 remains unresolved.

---

## P0-D03 — Probe 6 is monotone but its baseline lacks independent authentication

**References:** A:1267–1327,1669–1733,2046–2195,2198–2342. P:57,144–148. X:1886–1924,1947–2008.

### A. Frozen invocation and monotonicity

The strict public interface is correctly restricted to

```python
run_r9_strict_invariance_probes(
    estimator, *, baseline_probe6
)
```

Independent invocation tests rejected an absent baseline and attempts to supply `seed`, `seeds`, `tol`, `p_noise`, or `vary_study_seed`.

I also tested 12 invalid baseline mutations covering missing rows, incomplete fields, invalid seeds, nonfinite numbers, Boolean values, inconsistent means, negative errors, stale digests and re-digested incorrect truth-reference quantities.

**All 12 were rejected.**

The following synthetic fixtures exercise the actual strict pass conjunction.

| Clean PEHE / flat | Noisy PEHE / flat | Additional condition | Result |
|---:|---:|---|---|
| 0.45 | 0.55 | Fixed comparison baseline | PASS |
| 0.40 | 0.55 | Same baseline | PASS |
| 0.20 | 0.55 | Same baseline | PASS |
| 0.64 | 0.64 | Same baseline | FAIL |
| 0.40 | 0.55 | Clean ATE=100 | FAIL |
| 0.40 | 0.55 | Noisy ATE=100 | FAIL |
| 0.40 | 0.55 | Both ATEs=100 | FAIL |
| 0.45 | 0.55 | Stronger clean baseline | FAIL |
| 0.45 | 0.55 | Stronger noisy baseline | FAIL |

The all-NaN dummy failed **9/9 probes**.

The revised pass inequalities are coordinate-wise monotone for fixed truth and baseline quantities. Their conjunction contains upper bounds on individual errors, mean errors, and a count of successful noisy comparisons. Reducing any candidate error cannot invalidate a satisfied upper bound or reduce the successful count.

The former degradation-ratio defect is closed.

### B. The digest authenticates internal consistency only

A:2111–2123 constructs the baseline record and computes its digest.

A:2137–2139 requires only a nonempty baseline identifier.

A:2167–2178 independently checks the flat and EIF reference quantities.

A:2181–2194 checks arithmetic consistency and recomputes the record's own digest.

There is no independently frozen expected digest for the baseline's actual PEHE measurements, nor an enforced identity tying the record to the required baseline implementation and run.

I constructed a new record with accurate public truth-reference quantities, fabricated positive baseline error measurements, consistent means and a newly computed digest.

The strict wrapper accepted it.

An unrelated nonempty baseline identifier was also accepted.

### C. Actual no-X4 fixture

The existing regression test at X:1978–1983 injects a normalized error of 0.64. This checks whether that particular error fails the threshold.

I independently exercised a predictor that omits X4 and uses only the two relevant remaining public-probe coordinates.

For the public synthetic probe, the prediction was

\[
\widehat\tau(X)=
0.15+
\frac{0.55}{\sqrt{1.16}}
(0.8X_2+0.4X_0),
\qquad
\widehat{\operatorname{ATE}}=0.15.
\]

It reads only the publicly supplied manual covariates and is unchanged by the additional noise columns.

| Public probe seed | PEHE / flat | Absolute ATE error |
|---:|---:|---:|
| 0 | 0.573056 | 0.011694 |
| 1 | 0.549325 | 0.006012 |
| 2 | 0.522193 | 0.036416 |
| 3 | 0.554857 | 0.027746 |
| 4 | 0.597581 | 0.006432 |

Mean PEHE divided by mean flat PEHE was **0.558711**. Mean absolute ATE error was **0.01766**.

The actual no-X4 construction satisfies the absolute mean clean ceiling of 0.58.

| Supplied baseline clean/noisy ratios | Baseline name | Result |
|---|---|---|
| 0.55 / 0.80 | Expected name | FAIL |
| 0.58 / 0.80 | Expected name | **PASS** |
| 0.90 / 0.90 | Unrelated name | **PASS** |

Only the supplied comparison record changed.

This establishes a reproducible certification defect. It does not establish that the predictor beats the genuine frozen V35 baseline, whose real execution was outside this audit.

### Required fix

1. Commit an independently generated baseline record or independently controlled digest before evaluating candidates.
2. Bind the commitment to the exact baseline identity, source revision, configuration, probe implementation, seeds and public study truths.
3. Reject caller-generated alternative baseline records even when internally consistent.
4. Add the actual no-X4 construction as a negative control.
5. Recalibrate the independent clean criterion if rejection of that construction is an unconditional requirement.
6. Preserve the existing monotone inequalities and separate ATE accuracy ceilings.

**Disposition:** P0 remains unresolved.

---

## P0-D04 — The authoritative merger can still certify unauthenticated evidence

**References:** L:37,77–121,124–150,452–579,582–658,775–855,945–1031,1033–1216,1308–1348. X:2127–2204. W:3125–3129.

### A. Successful runner and provenance repairs

| Check | Independent result |
|---|---|
| `REPO_ROOT` | Defined and resolves correctly |
| Genuine clean live-HEAD simulation | Accepted |
| Different live HEAD | Rejected |
| Failed HEAD resolution | Rejected |
| Failed Git status command | Rejected |
| Dirty governance ledger | Rejected |
| Round 9 documentation path included | Confirmed |
| Honesty guard log included | Confirmed |
| Malformed encoder digest strings | Rejected |
| Independent dirty/count provenance mutations | Three distinct signatures |
| Locked runner API combinations | 24/24 rejected |
| Locked runner CLI combinations | 24/24 rejected |
| Unactivated, retired or unknown merger routes tested | Rejected |

The current activation registry is empty.

The original `NameError` and original missing-live-HEAD check are repaired.

### B. Exact original active-merger attack

I replayed existing historical artifacts through an in-memory synthetic active-suite registration. The actual suite loader was represented by historical-law proxies, and all output writes were mocked.

The original 24-record, one-draw-per-law attack used dirty record provenance, clean shard provenance, an unrelated manifest and a truncated roster.

The updated merger rejected it.

Separately, the clean-provenance truncated roster failed authoritative completeness. Incorrect manifest keys, missing provenance, disabled controls, absent controls, incorrect truth tier, and incorrect expected seed combinations were also rejected or left uncertified.

### C. Full-roster counterexample with invented text controls

L:469–498 requires a nonempty family dictionary containing a finite `prop_r2`. It does not establish the expected family roster, score ranges, semantic identity, or provenance of the control computation.

L:958–973 reduces text-control verification to structural validation and study-ID coverage.

I retained the complete historical prediction roster and existing prediction files. For each study, I replaced both control blocks with the following synthetic payload.

```python
{
    "families": {
        "invented": {
            "prop_r2": 100.0
        }
    }
}
```

The corresponding synthetic text-control records also contained an incorrect law identifier, a negative draw index and no within-context result.

The merger returned authoritative verification.

The same attack succeeded with a superficially plausible `prop_r2 = 0.0`.

| Complete replay | Records | Authoritative verification |
|---|---:|---|
| Existing historical control blocks | 48 | True |
| Invented families, score 0.0 | 48 | **True** |
| Invented families, score 100.0 | 48 | **True** |
| Inconsistent plan and fold metadata | 48 | **True** |
| Caller overriding registered manifest commitment | 48 | **True** |
| Altered outcome scale and power metadata | 48 | **True** |

The historical prediction files and scalar predictions remained unchanged throughout.

The failure concerns the merger's certification logic. No historical evaluation was rerun.

### D. Caller-controlled manifest commitment

L:1184–1204 now correctly selects the authorized manifest key.

However, L:1188–1192 gives the caller's `expected_manifest_sha256` priority over the frozen registry commitment.

I kept the authorized key, supplied a different digest in the submitted provenance, and supplied that same alternative digest as the expected argument.

The synthetic registered specification retained its original, contradictory digest.

The merger certified the evaluation.

This defeats the intended independence of the registry commitment.

### E. Further incomplete verification

1. L:1181–1183 permits the merger to validate clean provenance without a mandatory independently pinned expected HEAD.
2. L:1071–1129 recomputes a selected score subset. Altering `outcome_scale`, reference dispersion and power-regime fields escaped the checks.
3. L:582–658 accepted an inconsistent synthetic active empty plan with altered seed and fold settings during preflight.
4. L:530–538 converts encoder values to strings before applying the hexadecimal regular expression. A 64-decimal-digit integer was accepted as a digest.
5. L:796–801 retains outdated development-replay terminology relative to W:3128–3129.

### Required fix

- Require an immutable active-suite registry containing the source HEAD, generator and manifest commitments, encoders, candidate configuration, exact variants, draw roster, seeds, truth tiers and evaluation plan.
- Every supplied expected value must agree with that registry.
- Validate the immutable plan before any evaluation starts.
- Require exact one-to-one text-control joins on study, law and draw.
- Require the complete canonical control-family and metric schema.
- Independently recompute controls during certification or compare against a separately authenticated commitment.
- Recompute or authenticate every score and metadata field consumed by the adjudicator.
- Require actual string types for cryptographic digest fields.
- Add all full-roster substitution attacks to the negative regression suite.

**Disposition:** P0 remains unresolved.

---

# P1 — Major remaining issues

## P1-D01 — Recursive tokenizer inventory

**Status: CLOSED**

**References:** X:132–216,444–498. M:79.

I independently enumerated the local cache roots using a broader recursive traversal than the test's snapshot-pruning traversal.

The resulting configuration inventory agrees with the M1e registry, including `diffusiongemma-26B-A4B-it-NVFP4`.

| Check | Result |
|---|---:|
| Registered configuration tuples | 50 |
| Independently discovered configuration tuples | 50 |
| Distinct primary digests | 35 |
| Unregistered configurations | 0 |
| Missing registered configurations | 0 |
| Configuration-aware loads | 50/50 |
| Isolated comparison mismatches | 0/8,400 |
| Per-word comparison mismatches | 0/8,400 |
| Ten fillers in both orders | 0/168,000 |

All tokenizers were loaded through the configuration-aware `AutoTokenizer` interface with remote code and remote retrieval disabled.

The implementation would benefit from retaining full digests and treating unreadable cache subtrees explicitly. The currently observed inventory and parity requirements are satisfied.

---

## P1-D02 — Gate I2 remains sensitive to unspecified preprocessing and outcome scale

**References:** B:627–646. T:123–141. X:224–235.

### A. Successful original counterexample repair

I regenerated the binary repeated-column construction with `default_rng(84)` at zero-based replicate 382.

| Calculation | Original columns | Reversed columns |
|---|---:|---:|
| Previous strict-comparison implementation | 0.00899550225 | 0.01099450275 |
| Canonical order and specified tolerance | 0.01099450275 | 0.01099450275 |

The repaired shared p-value was `0.48575712144` under the checked column, treatment and ordinary negative-affine transformations.

The revised specification correctly provides the following.

- Canonical standardized column ordering.
- Explicit zero-rank, zero-treatment and zero-outcome branches.
- Consistent `p_shared` naming.
- Fixed global then within-physical-arm permutation order.
- Plus-one Monte Carlo arithmetic.
- Tie tolerance \(10^{-11}\max(1,|S_{\rm obs}|)\).

### B. Negative-affine verification

B:640 reports the earlier negative-affine p-values without publishing the complete balanced construction or its generating seed. I could not identify the exact underlying matrix from that statement alone.

I independently generated balanced repeated-column counterexamples.

One reproduced a pre-repair change from `0.62868566` to `0.62968516`. Both repaired calculations returned `0.63468266`.

Across 228 balanced synthetic constructions, two previous-calculation differences were observed. The revised calculation produced zero such differences.

### C. Registered-law verification

For the relevant registered high-dimensional draws, I evaluated all full contexts and five production-fold complements using the specified permutation construction.

| Diagnostic | Result |
|---|---:|
| Full contexts | 36 |
| Training complements | 180 |
| Joint column reversal, arm reversal and ordinary negative-affine invariance | 216/216 |
| Dense positive-control conjunctions under zero imputation | 62/72 |
| RCT and strong-instrument negative-control conjunctions | 0/144 |

These are mathematical gate calculations without estimator fits.

### D. Missing-value preprocessing changes decisions

T:123 defines a standardized varying manual matrix but leaves its missing-value handling unclear.

I reran the same computations under zero imputation and training-column median imputation.

| Difference | Count |
|---|---:|
| Any p-value pair changed | **126/216** |
| Treatment cutoff changed | 0/216 |
| Shared cutoff changed | **1/216** |

At least one gate decision therefore depends on an unspecified implementation choice.

There is a separate scale issue. T:125 uses an absolute \(10^{-12}\) outcome-norm threshold. Multiplying nonconstant outcomes by \(10^{-16}\) changed the shared-test threshold decision in **70/216** comparisons.

### Required fix

Freeze missing-value imputation, missingness indicators, preprocessing order, rank tolerance and numerical dtype. Use a scale-aware degeneracy rule or explicitly restrict the invariance claim to a defined numerical domain.

Preserve the successful canonical-order and permutation repairs.

**Disposition:** P1 remains unresolved.

---

## P1-D03 — Gate I4 still lacks unique out-of-sample predicates and complete fusion behavior

**References:** T:164–186,225. J:203–212,253–285.

### A. Successful repairs

The revised theory now specifies an empty univariate-pool skip, finite-exhaustion behavior, rank-based deduplication, source priority, tied-group intersection, position-preserving training masks, a joint predicate-level return contract, and the intended healthy-complement checks.

I independently examined the intended structural-wall training masks across the full contexts and production-fold complements. All **72/72** were pure in the intended missing arm. The largest unadjusted hypergeometric probability was approximately \(5.61\times10^{-55}\).

### B. Empty arm-specific list

T:179 initializes the unsupported region using the first candidate \(P_1\).

An univariate pool can be nonempty while the list of corroborated candidates for one arm is empty. The same situation occurs when only the opposite arm has a joint hit.

The first candidate does not exist in that case.

The unaffected-arm discussion in T:225 does not completely define the preceding predicate-fusion algorithm.

### C. Interior finite-boundary ambiguity

Consider a synthetic training set with 200 observations, balanced treatment, 80 observations at feature value zero receiving control, and the remaining observations at value one.

With one univariate axis, the specified multiplicity formula gives \(k_{\min}=61\). The empty prefix of size 80 qualifies, with adjusted hypergeometric probability approximately \(1.30\times10^{-36}\).

Both of the following rules recover exactly the same training mask.

```python
x_query <= 0
```

```python
x_query < 1
```

They disagree at `x_query = 0.5`.

The training mask, its positional digest, its cardinality, and its hypergeometric probability cannot determine the query result.

T:175 specifies an interior tie boundary but does not uniquely define this extension.

### D. Residual ties

Sign-invariant rank keys can coincide for reversed axes with identical sorted training values. Rules from different predicate families can also share every specified training ordering key while disagreeing on query rows.

The ordered incremental fusion needs a defined behavior for such ties.

### Required fix

1. Initialize an empty arm-specific candidate list to an empty unsupported region.
2. Specify the exact finite interior query threshold and comparison operator.
3. Define missing-query behavior for every predicate type.
4. Define a deterministic group operation for complete ordering ties, including their query masks.
5. Provide executable fixtures for unaffected arms, equivalent training masks with divergent query masks, and sign-reversed rank ties.

**Disposition:** P1 remains unresolved.

---

## P1-D04 — RMST negative-control fold feasibility

**Status: CLOSED**

**References:** D:1715–1730,1833–1899. X:1482–1526. U:838–849,4555–4575.

I independently used production `_swap_symmetric_folds`, production `_compute_sharp_rmst_bounds`, and the inclusive production count predicate.

The count check included the exact nonterminal-censoring condition, strictly positive terminal count below five, and inclusive comparison against the KM-derived threshold.

The additional KM failure and low-survival branches were also evaluated.

| Check | Independent result |
|---|---:|
| Full negative-control contexts | 20 |
| Production fold-seed schedules | 1,000 |
| Training complements | 100,000 |
| KM failure occurrences | 0 |
| Inclusive terminal-count failures | 0 |
| Low-survival failures | 0 |
| Overall failed complements | **0/100,000** |

The separate deterministic small-valid-control terminal-risk lower bound held in all 16 checked arm/draw combinations.

This closes the original registered-design counterexample and expanded stress requirement. It makes no claim about fitted nuisance estimators.

---

## P1-D05 — The revised SMD heuristic remains undefined on valid inputs

**References:** T:145–161. U:8182–8199,10642.

### A. Successful mathematical correction

T:151–154 now explicitly describes the coordinate-wise Hájek sandwich with a Kish floor as an empirically calibrated asymptotic corroboration heuristic.

This corrects the earlier invalid exact-null theorem.

The treatment-weight clipping separation and resolved-row RMST compound-weight conventions are materially clearer.

### B. Zero pooled within-arm SD

The specified pooled denominator is

\[
s_{\rm pool}=
\sqrt{\frac{s_0^2+s_1^2}{2}}.
\]

Consider a balanced synthetic sample with 20 observations in each treatment arm and one coordinate \(X=A\).

The feature varies globally and satisfies the global varying-column requirement.

Within each arm, it is constant.

\[
s_0=s_1=0,\qquad s_{\rm pool}=0.
\]

The weighted mean difference is nonzero, while the sandwich residual numerator is zero. The resulting formulas contain both division by zero and \(0/0\).

The Kish floor does not resolve an undefined first argument.

### C. Incorrect production correspondence

T:147 says that the pooled within-arm sample-standard-deviation formula matches U:8191–8197.

The production code computes `np.std(M, axis=0)` across the full matrix.

For the preceding construction, production obtains approximately 0.5. The theory's stated denominator is zero.

The conventions produce materially different diagnostics under treatment separation.

### D. Independent oracle-ESS checks

Using the supplied propensity references and production adaptive clipping arithmetic, the ESS and clipping branches that do not depend on fitted SMD or MMD diagnostics produced the following.

| Check | Result |
|---|---:|
| Intended ESS-collapse contexts/complements triggered | 72/72 |
| Four relevant negative-control groups triggered | 0/288 |

The generator's intended ESS separation appears sound.

### Required fix

Specify a unique denominator, exact zero-variance and singleton-arm branches, the treatment of all-missing columns and the weight population used for SMD calculations.

Correct the production citation or mandate an explicit production change.

Retain the heuristic qualification.

**Disposition:** P1 remains unresolved.

---

## P1-D06 — Conditional RMST row dispatch is repaired, but sparse-stratum fallback is incomplete

**References:** T:218,225,231–241. R:1896–1909.

The three validation-row branches are now well motivated.

| Conditional horizon | Required behavior | Assessment |
|---|---|---|
| Zero | U-B fallback | Correct |
| Interior | DR-RMST plus remaining gap weighted by post-event survival | Correct |
| Full horizon inside heterogeneous fold | Equal DR-RMST endpoints | Correct |
| Entire unsupported training set sparse or empty | U-B fallback | Correct |
| Every training horizon full | Training-only demotion | Correct index set specified |

For a synthetic horizon of 10 with a boundary time of 4 and event mass 0.25 at the boundary, post-event survival gives remaining width 4.5. Pre-event survival would incorrectly give 6.

T:239–241 correctly uses the former convention.

### Remaining counterexample

T:234 permits a supported overall training set to be divided into sparse sub-strata. It specifies fallback to the minimum stratum horizon.

Consider two sub-strata, each containing six arm-specific observations with equal weights. The combined set has 12 observations and ESS 12.

The overall eligibility check passes. Both sub-strata independently fail the stated minimum count.

If the fallback minimum is taken over eligible sub-strata, the set is empty. If it includes already-fallback-adjusted horizons, the definition is circular.

A sub-stratum with no arm-specific observations also lacks a defined raw KM horizon.

The contract further needs an unambiguous rule for overlapping detected withdrawal leaves.

### Required fix

- Compute raw training-only horizons before applying any fallback.
- Define explicitly which raw horizons enter the fallback minimum.
- Specify the result when no valid stratum exists.
- Define a deterministic partition or intersection policy for overlapping leaves.
- State whether eligibility and demotion are recalculated after fallback.

**Disposition:** P1 remains unresolved.

---

## P1-D07 — The stratified cross-fitting dependence rate is false

**References:** T:201–205,386–390. U:838–849.

The revised theory correctly distinguishes independent sample splitting from treatment-stratified cross-fitting.

It also correctly identifies the separate RMST nuisance requirement. Correct treatment propensity alone generally cannot remove the censoring and event-hazard remainder.

However, T:203 asserts that the production stratification introduces \(O(1/n)\) conditioning dependence that vanishes asymptotically.

### Exact counterexample

U:842–846 generates a public deterministic permutation, extracts each treatment arm's subsequence and assigns fold indices cyclically within each arm.

Let \(i\) and \(j\) be the first and second rows in this permutation.

The first row belongs to validation fold zero regardless of its treatment.

The second row is in fold zero exactly when its treatment differs from the first row's treatment.

Therefore

\[
j\in\mathcal D_{-0}
\quad\Longleftrightarrow\quad
A_i=A_j.
\]

When the second row appears in training, its treatment is observed and reveals the first held-out row's treatment exactly.

Under independent fair treatment assigning, this occurs with probability \(1/2\), independently of sample size.

Direct enumeration confirmed the relationship.

| Synthetic sample size | Assignments with the relevant event | Exact recovery |
|---:|---:|---:|
| 6 | 32 | 32/32 |
| 10 | 512 | 512/512 |
| 16 | 32,768 | 32,768/32,768 |

The claimed universal conditional dependence rate is therefore invalid for the actual split algorithm.

This counterexample concerns the asserted conditional guarantee. It does not imply that ordinary average cross-fitting errors necessarily remain order one.

T:203 also presents training independence as strictly necessary. With exact outcome regression and the corresponding conditional residual-mean assumptions, treatment dependence alone need not induce conditional DR bias.

### Required fix

Remove the universal conditional \(O(1/n)\) claim unless a valid theorem specifies a weaker averaging quantity and sufficient assumptions.

State independent splitting as a sufficient condition for the clean conditional identity. Explain separately which guarantees survive the production treatment-stratified construction.

**Disposition:** P1 remains unresolved.

---

## P1-D08 — Repeated-pool cubic products are not rotation-safe

**References:** T:392–405.

### A. Successful specification improvements

The revised theory explicitly includes both interactions across three distinct pools and interactions involving two coordinates from one pool and another coordinate from a different pool.

It also introduces complete tied-group treatment at both cutoffs and the correct functional form of the Bonferroni threshold.

### B. Exact rotation counterexample

Construct a balanced 32-row synthetic design from the complete factorial combinations of three independent Rademacher variables \(X,Y,Z\), repeated four times.

Place \(X,Y\) in one tied two-dimensional pool and \(Z\) in a second pool.

The intended interaction is

\[
g=XYZ,\qquad \|g\|_2=\sqrt{32}.
\]

The two-dimensional pool has equal covariance eigenvalues. Rotate it by 45 degrees.

\[
U=\frac{X+Y}{\sqrt2},\qquad
V=\frac{X-Y}{\sqrt2}.
\]

The sole distinct-coordinate repeated-pool product becomes

\[
UVZ=\frac{X^2-Y^2}{2}Z=0.
\]

The interaction disappears completely.

Yet the original signal remains recoverable from the full symmetric quadratic block.

\[
XYZ=\frac{U^2-V^2}{2}Z.
\]

Keeping the linear tied group intact cannot repair the exclusion of the squared-coordinate directions in T:403.

The proposed repeated-pool cubic space is not closed under a rotation of the tied subspace.

### C. Candidate-budget ambiguity

With five pools and equal retained rank \(k\), the distinct-pool route contributes

\[
{5\choose3}k^3
\]

and the repeated-pool route contributes

\[
5\cdot4{ k\choose2}k.
\]

| Retained rank | Distinct-pool triples | Repeated-pool triples | Total |
|---:|---:|---:|---:|
| 4 | 640 | 480 | 1,120 |
| 5 | 1,250 | 1,000 | 2,250 |

The total cap of 1,200 is already exceeded at rank five on all pools.

A tied block crossing the threshold can force a choice between dropping the block, violating the stated minimum rank, or exceeding the candidate budget.

The current specification does not uniquely allocate the available budget among pools and indivisible groups.

### D. Bonferroni verification

The specified function is correct as arithmetic.

| \(M_{\rm valid}\) | `chi2.isf(0.01 / M_valid, 1)` |
|---:|---:|
| 640 | 18.659704 |
| 1,120 | 19.727954 |

The second example printed in T:404 as 19.77 is inaccurate.

The cutoff formula also requires an explicit definition of the valid joint block and its effective degrees of freedom. A scalar product count cannot automatically substitute for an orthogonally invariant block count.

### Required fix

1. For repeated tied pools, retain the complete symmetric-square interaction space, including diagonal directions.
2. Residualize and screen the full block jointly against an invariant lower-order span.
3. Freeze candidate-budget allocation, tie expansion, tie deferral and effective rank.
4. Define the projection convention and dimensions for the large tied-block fallback.
5. Add the 32-row rotation counterexample as a mandatory regression fixture.
6. Correct the numerical Bonferroni example.

**Disposition:** P1 remains unresolved.

---

## P1-D09 — Scoring and digest specifications still permit inconsistent adjudication

**References:** B:970–1009. P:62–86,96,108,121,132,141. T:276–294,332–349. S:449–473,550–573. L:207–218,252–259,276–292.

### A. Disposition of the ten original scoring conflicts

| Original conflict | Verification | Status |
|---|---|---|
| Abstention field path | Uses `pred.extra.get("abstained", False)` | Repaired |
| Duplicated CATE abstention state | Equality and reason agreement required | Repaired |
| `selected_alpha` | Explicit opening predicate and finite-domain restrictions | Partial |
| Mass, width, reduction and fallback | Detailed width and nesting arithmetic introduced | Partial |
| Regime A versus B/C denominators | P:132 separates bounded abstentions and structural walls | Repaired |
| Withheld NaN exemption | P:72,75 and T:282 distinguish valid withholding | Substantially repaired |
| F4 common-release RMS | P:78 defines matching laws and draws | Partial |
| RMST ECE normalization | P:63,82 normalize once | Repaired |
| F2/F3 arm RMSE | P:62,141 specifies outcome-scale normalization | Repaired |
| Numeric control randomization | P:96 fixes a seed but leaves material execution choices | Partial |

### B. Contradictory F4 development thresholds

P:78 explicitly requires candidate absolute pooled RMS at most 0.55 and per-law bias at most 0.80 across all three F4 laws.

P:108 provides separate development limits of 0.80 pooled RMS and 1.12 per-law bias.

For three development biases each equal to 0.70, the pooled RMS is 0.70.

The development table passes this result. The absolute comparison table fails it.

The common-release denominator is now defined correctly. Threshold selection remains ambiguous.

### C. Alpha and abstention inconsistencies

T:283 establishes the implication

\[
\texttt{cate\_abstained}
\implies
(\alpha=0\ \land\ \operatorname{ptp}(\widehat\tau)=0).
\]

It does not establish the converse or explicitly define the meaning of a released, flat, zero-alpha result with `cate_abstained=False`.

P:86 excludes such a draw from opening. Its classification in other abstention and feasibility metrics needs to be frozen.

S:449–473 also requires the existing withholding marker for legitimate withheld predictions. That marker should appear explicitly in the complete authenticated Round 9 contract.

### D. Mass and fallback arithmetic

T:288–293 specifies important range, width, nesting, reduction and fallback checks.

It still permits the reported supported masses to be arbitrary values inside \([0,1]\) without requiring recomputation from the actual fold-specific supported-row masks.

Further inconsistencies can arise when Regime A, empty-arm behavior, crossover fallback, active interval selection and the reported support masses disagree.

Range validation alone does not resolve these cases.

### E. Numeric randomization remains nonunique

P:96 freezes a `SeedSequence`, but its RNG output depends on the order of operations.

The following choices still require exact specification.

- Whether context and query observations enter a single pool or separate pools.
- Whether early and recent visits share a role pool.
- Canonical ordering of role and unit pools.
- Stable ordering of patients and measurements inside a pool.
- Whether the same permutation is applied to each rendered repetition of a patient measurement.
- Treatment of distractors and non-patient values.

A toy example with eight measurements, repeated labels and the same initial RNG seed produced seven different assignments when the pool-processing order was reversed.

Both tested registered-draw implementations substantially changed the patient measurements and reduced the fixed-statistic shortcut signal. They nevertheless generated different ablated studies.

A frozen RNG seed is insufficient to establish a unique paired control.

### F. Prediction digest remains incomplete

T:294 explicitly defers authenticated metadata implementation to M2.

I independently constructed valid current-schema prediction objects that agreed on their prediction arrays but differed in gate-critical metadata, including alpha and support-mask values.

Their current `CausalPrediction.digest()` values were identical.

This confirms that the current digest cannot independently authenticate the future Round 9 adjudicator inputs.

Deferring implementation to M2 is consistent with P:158. The M1 specification must still exhaustively identify the fields and evidence the future implementation must authenticate.

The current list omits or incompletely describes fields needed for support-mass reconstruction, numerical-feature activation, context coherence, complete fallback verification and some capture-state predicates.

### Required fix

1. Define all absolute thresholds by evaluation split, including partial-baseline cases.
2. Define an exhaustive alpha, opening, abstention and flatness truth table.
3. Include the existing withholding marker in the frozen schema.
4. Require supported masses and relevant fallback states to be recomputed from authenticated masks and eligibility data.
5. Freeze the complete numeric permutation algorithm, including pool and observation ordering.
6. Define versioned canonical serialization covering every gate-critical field and any additional evidence required to recompute the gates.
7. Require the planned M2 digest mutation tests before any authoritative evaluation.

**Disposition:** P1 remains unresolved.

---

# P2 — Minor defects and verification debt

## P2-D01 — Stage-B targeting still needs a clipped-moment convergence assumption

**References:** T:91–95.

The pointwise perturbation inequality is correct.

\[
|\widehat\mu-\bar u|
\le
|\operatorname{clip}(\bar u)-\bar u|
+\frac{|\lambda|}{4}.
\]

The variance inequality for fold averaging is also valid. Its exchangeability qualification is materially improved.

The remaining issue is the assertion that convergence of fold-local and full-sample TMLE target means, together with positive average logistic curvature, implies

\[
\lambda^{\rm final}=O_p(n^{-1/2}).
\]

Consider a deterministic sequence with half of the OOF probabilities equal to \(10^{-6}\) and half equal to \(0.5\). Let the original fold-local and global target means agree exactly.

Pre-logit clipping to \(10^{-5}\) introduces a fixed moment discrepancy of \(4.5\times10^{-6}\).

The logistic curvature remains approximately 0.125005.

The resulting targeting shift is approximately

\[
\lambda^{\rm final}\approx-3.599856\times10^{-5},
\]

which does not shrink with sample size.

### Required fix

Explicitly require

\[
\left|
\frac{1}{n}\sum_i
\operatorname{clip}(u_i)-\widehat\psi
\right|=O_p(n^{-1/2}),
\]

together with appropriate positive curvature along the targeting path.

Alternatively, retain a separate asymptotic clipping-bias term.

**Disposition:** P2 remains unresolved.

---

## P2-D02 — Documentation and verification claims require reconciliation

**References:** M:79–86,139–150. H:136–143,165–173. X:1482–1526.

### A. Corrected development extrema

The development-scoped statement at M:86 is appropriate.

I independently reproduced the relevant development extrema.

| Development diagnostic | Verified range or value |
|---|---:|
| Tiny-law minority count | 4–8 |
| Rare-code count | 3–9 |
| Raw ESS | 3.99569–8.53695 |
| Leave-largest-out ESS | 3.27988–7.79383 |
| Maximum relevant ESS ratio | 0.060978 |
| Full structural-wall count | 324–353 |
| Stride-fold training wall count | **255–291** |
| Sparse terminal count | 6–9 |
| Valid small-control minority count | 13–18 |

The original M:142 discrepancy is corrected.

### B. Ledger claims

H:142 describes 20,000 complements across 100 seeds. The registered negative-control contexts and five-fold schedule yield 10,000 complements for 100 seeds.

X:1482–1526 correctly documents and executes the 200-seed, 20,000-complement construction.

My independent check used 1,000 seeds and 100,000 complements.

H:138–143 and H:171–173 also require revision following the current counterexamples. Several assertions of complete closure describe successful individual regression fixtures while overlooking stronger attacks.

### C. Secrecy

Independent structural scans did not identify a newly introduced explicit sealed-exclusive disclosure in the four Round 9 governance documents or the relevant portion of `docs/swarm/honesty_guard_log.md`, beginning at Entry 37, line 1261.

The inspection covered protected roots, law identifiers, clinical terminology, unit identifiers, template components, channel and setting vocabulary, and codebook entries.

Incidental numeric coincidences were assessed separately. No explicit sealed design-size disclosure was identified by these checks.

This finding concerns the inspected documents and exact or structural matches. It is not a proof against all possible indirect inference.

### Required fix

Correct the seed/count description and synchronize residual finding statuses after remediation. Preserve the successful development-only scope and secrecy conventions.

**Disposition:** P2 remains unresolved.

---

## P2-D03 — Clean lock and final ledger integration remain outstanding

**References:** H:60–69,79–87,96,165–173. M:21–25. P:157–160. D:3773–3849.

The final observed registry commitments agreed with the reviewed working-tree files.

| Commitment | Independent result |
|---|---|
| M1e generator and auxiliary file digests | 7/7 match |
| Canonically regenerated development and sealed manifests | 2/2 match |
| Recorded retired generator commitments | 9/9 match |
| Historical dependency qualifications | Present |
| Final M1e lock commit | Outstanding |
| Synchronized final external disposition | Outstanding |

The separate internal audit now records an approval in `docs/swarm/round9/internal_audit_01e_dgp.md:9–14`. The final observed honesty ledger still described that audit as in progress at H:165.

The baseline HEAD remains `f6421215`. The M1e changes have not been assembled into the final clean tracked lock.

This is consistent with the anticipated sequencing. It is not an independent reason to halt remediation.

I did not independently regenerate historical retired manifests under changed historical dependencies. The retired-generator checks concern the source commitments.

### Required fix

After all substantive findings are resolved, create the clean tracked lock, include the final audit dispositions, regenerate applicable commitments, synchronize the ledger, and independently verify the resulting HEAD.

Keep the separate realistic-prose work outside this lock as planned.

**Disposition:** P2 remains pending integration.

---

# 4. Independent Verification Matrix

## 4.1 Population oracles, generator behavior and treatment symmetry

**References:** D:1273–1289,1353–1382,2149–2659,3295–3765.

| Verification | Independent result |
|---|---:|
| Registered laws traversed | 52/52 |
| Registered draw identities | 312/312 unique |
| Correct truth tier | 312/312 |
| Exact `mu1_q - mu0_q == cate_q` | 312/312 |
| Exact query mean CATE/ATE agreement | 312/312 |
| Coupled factual treatment reversal | 312/312 |
| Query-prefix and context independence checks | 52/52 |
| Distinct registered law roots | 52 |
| Discrete-reference laws | 38 |
| Enumerated discrete support cells | 2,180 |
| RMST support cells | 376 |
| RMST arm-cells | 752 |
| Fresh Monte Carlo reference laws | 14 |
| Fresh MC draws per reference law | 250,000 |

The prefix checks independently shortened the first registered query draw while retaining its initial rows. Context treatment and outcomes and the corresponding query CATE prefixes were unchanged.

Coupled treatment reversal preserved the appropriate factual outcomes and event indicators under the exchanged potential-outcome construction.

### Maximum discrete-reference discrepancies

| Quantity | Maximum discrepancy |
|---|---:|
| Scaled discrete aggregate checks, including reversal | \(2.32\times10^{-15}\) |
| RMST moment residual normalized by \(H^2\) | \(3.37\times10^{-16}\) |
| Bounded identification endpoints normalized by \(H\) | \(2.22\times10^{-16}\) |
| EIF standard error, relative | \(1.11\times10^{-16}\) |
| Power z-statistic | \(3.55\times10^{-15}\) |
| Kappa | \(2.22\times10^{-16}\) |
| Capture-shift unseen-state arm means | 0 |
| Capture-shift unseen-state conditional variances | \(1.64\times10^{-11}\) |

The capture-shift check reintegrated the latent support over the observed query state rather than assuming that the unobserved capture component was fixed.

### Fresh Monte Carlo maximum discrepancies

| Quantity | Maximum |
|---|---:|
| Absolute ATE discrepancy / outcome scale | 0.002246 |
| ATE discrepancy in combined Monte Carlo SE units | 1.58131 |
| CATE SD discrepancy / outcome scale | 0.002510 |
| Relative outcome-scale discrepancy | 0.003086 |
| Relative EIF-SE discrepancy | 0.000971 |
| Normalized confounding-bias discrepancy | 0.003198 |
| Kappa discrepancy | 0.000605 |

For the numeric references, I independently reconstructed the printed-value distributions and response calculation. For the wide-panel references, I used fresh independently generated panels and independently calculated reference summaries while retaining the declared panel and conditional-law construction.

**Result:** No material population-reference discrepancy detected in these checks.

## 4.2 Encounter, manual, and cross-modal shortcut checks

**References:** D:1615–1639,1970–1999,2673–2695,2815–2822,2862–2935,2976–2989,3022–3077. X:818–945.

| Verification | Result |
|---|---:|
| Small-manual role comparisons | 42 |
| Maximum analytical marginal TV | \(1.99564\times10^{-7}\) |
| Maximum absolute pure-interaction marginal covariance | \(1.735\times10^{-17}\) |
| Former procedure companion presence AUROC | 0.500000 |
| Ordinary procedure and availability counts AUROC | 0.485209–0.529322 |
| Rare diagnosis-only/procedure-only ordering diagnostics | 0.454824–0.504051 |
| Unintended specialty companions | 0 |
| Structural-wall count and setting diagnostics AUROC | 0.459516–0.548493 |
| Relevant non-tiny traps with matching feasible counterparts | All examined |
| Minimum feasible counterparts per examined non-tiny trap | 2 |

The checked unintended encounter companions and simple availability statistics do not reproduce the earlier high-signal shortcuts.

These finite-sample diagnostics do not establish universal independence against arbitrary feature constructions.

## 4.3 Numeric verification

| Verification | Result |
|---|---:|
| Registered numeric draws | 12/12 |
| Symmetric patient-slot inventories | 12/12 |
| Constant three-digit width | 12/12 |
| Constant digit-masked format per slot | 12/12 |
| Equal paired unit character lengths | 12/12 |
| Old centered-width attack | Exactly zero |
| Old unit-length decimal-stripped attack | Exactly zero |
| Role-count chronology | 50% |
| Deterministically reversed position chronology | **100%** |
| Independently randomized position chronology | 49.85955% |
| Measurement parsing | 100% |
| Canonical and oracle reconstruction error | 0 |
| Unit-blind conditional enumeration | 64 assignments per tuple |
| Maximum unit-blind variance fraction | 0.000665 |
| Maximum order-symmetrized variance fraction | 0.002699 |
| Maximum full-note tokenizer-length squared correlation | 0.0249 |
| Mean randomized-value change | 99.5845% |
| Maximum randomized-value squared correlation | 0.0413 |
| New leading-digit association failures | **108/108** |
| New decimal-stripped association failures | **108/108** |

## 4.4 Text separation, tokenizer inventory and secrecy

**References:** D:698–864. X:132–216,444–498,524–623.

| Verification | Result |
|---|---:|
| Rendered notes scanned | 329,690 |
| Cross-split rendered alphabetic four-gram overlap | 0 |
| Prior benchmark source files inspected | 28 |
| Prior source four-gram overlap against checked generated components | 0 |
| Prior polarity inventory words examined | 1,154 |
| Prior polarity overlap | 0 |
| Cross-split polarity overlap | 0 |
| Normalized clinical-code overlap against prior banks | 0 |
| Cross-split normalized clinical-code overlap | 0 |
| Local tokenizer configurations | 50 |
| Primary tokenizer digests | 35 |
| All isolated mismatches | 0/8,400 |
| All per-word mismatches | 0/8,400 |
| All filler/order mismatches | 0/168,000 |
| Protected exact-token disclosures in checked governance scope | 0 identified |

## 4.5 Anti-cheating and public probes

| Verification | Result |
|---|---:|
| Generated metadata union | 34 |
| Protected metadata inventory | 37 |
| Common protected-key expression checks | 481/481 rejected |
| Additional transformation variants | **6 vulnerable families** |
| Escaping protected keys per new family | **11/37** |
| Escaping generated keys per new family | **9/34** |
| Law-ID casing checks | 260/260 rejected |
| Private generator callable checks | 64/64 rejected |
| Existing pipeline source false positives | 0/27 |
| Standalone spoofed list and tuple fold-result cases | Both rejected |
| Authentic-module unrelated-function exemption | **Accepted** |
| Strict Probe 6 invalid baseline mutations | 12/12 rejected |
| Strict all-NaN probes | 9/9 rejected |
| ATE=100 clean/noisy/both | 3/3 rejected |
| Requested monotone improvement chain | PASS → PASS → PASS |
| Independent paired-dominance perturbations | Both rejected |
| Self-digested unrelated baseline | **Accepted** |
| Actual no-X4 fixture under replacement baseline | **PASS** |

## 4.6 Gate mathematics and negative controls

| Verification | Result |
|---|---:|
| Original replicate-382 p-value discrepancy | Reproduced |
| Repaired replicate-382 discrepancy | 0 |
| Ordinary registered permutation-invariance checks | 216/216 |
| Alternative imputation p-value differences | **126/216** |
| Alternative imputation shared decision flips | **1/216** |
| Extreme outcome-rescaling shared decision flips | **70/216** |
| Synthetic balanced affine cases | 228 |
| Repaired balanced affine discrepancies | 0 |
| Structural-wall masks verified | 72/72 |
| Oracle ESS-collapse trigger checks | 72/72 |
| Oracle ESS negative-control false triggers | 0/288 |
| RMST full contexts failing | 0/20 |
| RMST production complements failing | **0/100,000** |
| Small-control deterministic risk-count checks | 16/16 |
| Tied repeated-pool interaction norm before rotation | \(\sqrt{32}\) |
| Same selected interaction norm after rotation | **0** |
| Complete repeated-pool signal recovered with diagonal directions | Yes |

## 4.7 Runner, merger and governance

| Verification | Result |
|---|---|
| Live repository root | Correct |
| Live exact-HEAD comparison | Correct |
| Dirty governance and failed Git commands | Rejected |
| API locked combinations | 24/24 |
| CLI locked combinations | 24/24 |
| Original active-merger combined attack | Rejected |
| Clean truncated roster | Uncertified |
| Wrong authorized manifest key | Rejected |
| Wrong frozen truth tier | Rejected |
| Absent/disabled required text controls | Rejected |
| Complete historical-artifact positive replay | Verified |
| Invented text controls | **Verified incorrectly** |
| Contradictory caller-supplied manifest commitment | **Verified incorrectly** |
| Altered scoring metadata | **Verified incorrectly** |
| M1e file commitments | 7/7 |
| Regenerated manifest commitments | 2/2 |
| Retired source commitments | 9/9 |
| Final tracked M1e lock | Pending |

---

# 5. Final Disposition

## 5.1 Release decision

| Release requirement | Status |
|---|---|
| Zero open P0 findings | **FAIL — 4 unresolved** |
| Zero open P1 findings | **FAIL — 7 unresolved** |
| Population-oracle integrity under independent checks | PASS |
| Original numeric-width shortcut closure | PASS |
| Broader numeric anti-shortcut requirement | **FAIL** |
| AST perimeter closure | **FAIL** |
| Probe 6 monotonicity | PASS |
| Independently authenticated Probe 6 baseline | **FAIL** |
| Original active-merger attack closure | PASS |
| Authoritative certification integrity | **FAIL** |
| Recursive tokenizer parity | PASS |
| Expanded RMST negative-control stress | PASS |
| Complete mathematical and scoring specification | **FAIL** |
| Reviewed governance document secrecy | PASS within inspected scope |
| Clean M1e lock and synchronized final ledger | Pending |

## 5.2 Required release sequence

Before reconsidering development unlock, the remediation team must resolve the four P0 and seven P1 finding families, add the corresponding adversarial regression fixtures, reconcile the mathematical and scoring specifications, and update the governance claims.

The resulting artifacts require independent re-verification and a clean tracked lock with synchronized commitments.

The successful population-oracle, tokenizer, treatment-symmetry, numerical parsing and RMST stress results should be preserved during remediation.

## 5.3 Explicit authorization status

**`[VETO: R9_DEV_UNLOCK]` — ACTIVE**

**`[APPROVED: R9_DEV_UNLOCK]` — WITHHELD**

**`adv_r9_dev` remains locked, including after a clean commit of the currently reviewed M1e snapshot.**

**`adv_r9_sealed` remains strictly sealed.**

This audit performed zero estimator fits on any development, retired sealed, or fresh sealed benchmark suite. No repository file was modified by the auditor.

**Final Gate 1e verdict — BLOCK.**