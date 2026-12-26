# Astra Round 9 Audit #1f — Milestone 1f Final Re-Audit

**Audit date:** 2026-12-25  
**Auditor:** Astra, independent external adversarial auditor  
**Reference HEAD:** `f6421215abbd3c6510b3519de9b94210a2b91da3`  
**Candidate:** M1f working-tree artifacts, prior to lock commit  
**Gate 1f verdict:** **BLOCK**  
**Authorization:** **`[VETO: R9_DEV_UNLOCK]` REMAINS ACTIVE**

---

# 1. Executive Summary & Gate 1f Verdict

M1f substantially improves the generator, static perimeter, Probe 6 adjudication, historical-artifact authentication and mathematical specifications. Several important Audit #1e counterexamples have been eliminated.

Independent adversarial verification nevertheless identified surviving release blockers and newly introduced defects.

**A clean tracked M1f commit and synchronized honesty ledger would still be insufficient to authorize `adv_r9_dev` execution.**

## 1.1 Disposition of the 14 outstanding Audit #1e findings

| Severity | Reviewed | CLOSED | PARTIAL | OPEN |
|---|---:|---:|---:|---:|
| P0 | 4 | 1 | 3 | 0 |
| P1 | 7 | 4 | 3 | 0 |
| P2 | 3 | 1 | 2 | 0 |
| **Total** | **14** | **6** | **8** | **0** |

`PARTIAL` means that material remediation was independently confirmed, with at least one remaining defect preventing full closure.

## 1.2 Principal release blockers

| Finding | Severity | Independent result |
|---|---|---|
| P0-D01 | **P0** | A new template-free, signed, single-bit magnitude statistic exceeds the shortcut threshold in **108/108** comparisons. |
| P0-D02 | **P0** | New reflection, serialization, comprehension-shadowing and trusted-loop bypasses survive the AST perimeter. |
| P0-D04 | **P0** | A complete 48-record merger replay certifies manipulated control summaries, altered evaluation metadata and missing plan commitments. |
| P0-F01 | **P0** | Mandatory CATE flatness closure contradicts exact singleton-query independence and makes general nonconstant CATE release impossible. |
| P1-D02 | **P1** | An explicitly permitted additive outcome shift changes Gate I2's shared-subspace decision. |
| P1-D08 | **P1** | The written interaction-screening residual can change the selection result under treatment reversal. |
| P1-D09 | **P1** | The proposed authentication contract cannot reconstruct all required fallback and context-coherence decisions. |
| P1-F01 | **P1** | The treatment-adaptive large-block projector passes its nominal null screen in **2,000/2,000** randomized null trials. |

The principal positive finding is **P0-D03 CLOSED**. The immutable Probe 6 commitment and tightened absolute clean threshold independently defeat the specific Audit #1e attacks.

## 1.3 Execution purity and evidentiary limits

- **Zero estimator fits** on retired sealed benchmark suites, Power, `adv_r9_dev` or `adv_r9_sealed`.
- No repository files created, modified or deleted.
- Read-only Python verification used the prescribed interpreter, thread restrictions, offline environment and bytecode suppression.
- Hugging Face tokenizers were loaded locally with `local_files_only=True` and `trust_remote_code=False`.
- AST mutation experiments used in-memory source substitutions.
- Merger experiments used in-memory output destinations and archived prediction artifacts.
- Actual text-control recomputation was exercised separately on synthetic, nonbenchmark data. Historical replay used independently retained archived control payloads because recomputing those controls would fit models on a retired suite.
- No sealed-exclusive generator details are disclosed below.
- The standalone prose-bank and long-document work were excluded from the core lock assessment.

The audit distinguishes independent numerical verification, source inspection, synthetic guard experiments and future M2 implementation obligations throughout.

---

# 2. Complete Remediation Disposition Matrix

## 2.1 Citation key

All line numbers refer to the audited working-tree versions.

| Key | File |
|---|---|
| B | `docs/swarm/round9/astra_audit_01e_dgp_protocol_reaudit.md` |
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
| N | `oci/swarm_pipeline/neural_numeric.py` |
| J | `oci/swarm_pipeline/joint_support.py` |
| S | `oci/swarm_pipeline/schema.py` |
| E | `scripts/swarm/eval_multimodal_mil_baseline.py` |
| F | `docs/swarm/round8/public/closing/probes.json` |

Baseline disposition references are B:120–144.

## 2.2 P0 blockers

| ID | Status | Independent verification and remaining defect |
|---|---|---|
| **P0-D01** Numeric notes | **PARTIAL** | D:2010–2169,2583–2602,2965–2988,3153–3205. P:26–28. M:81–83. All requested signed linear and centered-quadratic statistics pass across all 108 comparisons per statistic. Maximum requested linear \(r^2=0.032965\), maximum requested quadratic \(r^2=0.037995\). Exact 64-state and visit-symmetrized variance fractions pass. Public parser coverage 100%. Dev analytic ATE `+1.2000`, MC SE `0.0`. New signed middle-quintile indicator yields \(r^2=0.077530\)–\(0.334131\), exceeding 0.05 everywhere. Scalar/vector canonicalization also differs. |
| **P0-D02** Static perimeter | **PARTIAL** | A:340–433,788–979,1222–1589. X:1969–2028. All six requested metadata paths rejected across 37 keys, all four reflective examples rejected, original unrelated-function bypass rejected. Zero production false positives across 27 files. Imported reflection aliases, unpacked calls, dataclass serialization, state extraction and lexical-shadowing bypasses remain. |
| **P0-D03** Strict Probe 6 | **CLOSED** | A:2358–2440,2490–2512,2563–2669,2694–2777. P:59,153. Frozen digest independently reproduced. All 35 shared archived per-seed fields match exactly. Five flat-reference values independently recovered. Both self-digested replacement baselines rejected. Exact no-X4 ratio `0.5587112131` fails independent `0.54` guard. All monotonicity, extreme-ATE, all-NaN and frozen-signature fixtures pass. Minor provenance clarification remains under P2-F02. |
| **P0-D04** Runner and merger | **PARTIAL** | L:301–343,477–543,595–743,885–939,1130–1196,1266–1431,1463–1467. W:3125–3129. Original invented-control and contradictory-registry attacks rejected. Complete 48/48 prediction-artifact replay still accepts extra control metrics that change published summaries, Boolean record identifiers, missing plan metadata and altered scoring fields. Synthetic live-control authentication reproduces the summary corruption. |

## 2.3 P1 major findings

| ID | Status | Independent verification and remaining defect |
|---|---|---|
| **P1-D02** Gate I2 | **PARTIAL** | T:125–146. Median imputation, finite-column exclusion, zero appended indicators and rank tolerances now explicit. Independent 2,000-permutation reconstruction across 216 contexts/complements found zero mismatches under \(10^{-16}\) outcome rescaling. Zero imputation changed 126 results, including one shared-cutoff decision, confirming the importance of the frozen convention. A permitted additive shift changes \(p_{\rm shared}\) from `2/2001` to `1`. |
| **P1-D03** Gate I4 | **CLOSED** | T:175–201. J:202–212,253–285. Empty arm initialization, strict tie boundaries, closed training-support predicates, finite exhaustion, presence/missingness, joint-predicate behavior, sign alignment and complete-tie intersections are specified. Independent synthetic rank reversal and boundary fixtures agree. The explicitly scheduled M2 implementation remains necessary. |
| **P1-D05** Weighted SMD | **CLOSED** | T:154–165. U:8182–8197. Full-cohort unweighted population SD resolves the \(X=A\) denominator failure. Balanced fixture gives SD `0.5`, absolute SMD `2`. Imbalanced prevalence `0.25` gives SD `0.4330127`, SMD `2.309401`. Empty, all-missing, constant and singleton branches and RMST weight populations are specified. Minor wording corrections remain. |
| **P1-D06** Conditional RMST | **CLOSED** | T:257–273. The four-step dispatch removes circularity. Two ineligible six-row leaves use the pooled eligible horizon. Eligible overlaps and mixed eligible/ineligible hits conservatively take minima. All-full demotion occurs once after conditional capping. R:1896–1909 requires an explicit minimum-at-risk extension in M2. |
| **P1-D07** DR-BLP | **CLOSED** | T:224–230,432–436. U:838–849. The universal \(O(1/n)\) conditional-dependence assertion is removed. Exact-outcome and exact-propensity paths are separated correctly. Independent discrete-time remainder verification across 2,000 randomized configurations produced maximum absolute error `4.89e-15`. Minor qualification of the illustrative probability remains. |
| **P1-D08** Cubic interactions | **PARTIAL** | T:438–455. Independent 32-row rotation yields repaired effective rank `1`, \(Q=32\) in both bases, projector error `5.90e-17`, out-of-sample cross-projection error `2.00e-15`. Budget `2250 → 1120` and cutoff `19.72795436` verified. Written screening residual remains treatment-asymmetric. The adaptive projector also exhibits severe null over-selection. |
| **P1-D09** Scoring and schema | **PARTIAL** | P:80,88,98–101,113–114,120,126. T:309–334. Split thresholds, withholding marker, three nominal states, mask means, expanded digest field list and deterministic ablation ordering are materially improved. All 24 independently constructed context/query randomizations reproduced exactly. Singleton closure conflict, missing fallback reconstruction evidence and incomplete canonical serialization prevent closure. |

## 2.4 P2 findings

| ID | Status | Independent verification and remaining defect |
|---|---|---|
| **P2-D01** Stage-B targeting | **PARTIAL** | T:95–97. The clipped OOF moment condition and uniform positive Fisher curvature now support the intended mean-value bound. The earlier fixed-shift example gives `−3.599856008e-5` and is excluded. The stated equivalence with separate convergence of unclipped error and clipping bias is mathematically false. |
| **P2-D02** Documentation | **CLOSED** | H:137–143,167–174. Corrected `100 seeds = 10,000 training complements = 20,000 arm complements`, reconciled Audit #1e BLOCK verdict and active veto. Independent 200-seed replay confirms zero failures across 20,000 training complements. Newly identified documentation defects are recorded separately. |
| **P2-D03** Clean lock and ledger | **PARTIAL** | M:20–27. H:56–71,168–176. Three current source commitments and both regenerated manifests match M. The honesty ledger continues to identify M1e and pending M1f synchronization. Three scoped files modified and six untracked at reference HEAD. Final tracked lock and ledger synchronization remain pending as anticipated. |

---

# 3. Remaining and Newly Introduced Findings

# P0 — Release blockers

## P0-D01 — A single-bit, template-free numeric shortcut survives the v6 redesign

**Status: PARTIAL**

**Evidence:** B:195–219. D:2010–2169,2965–2988. P:26–28. M:81–83. H:48.

### A. Exact replay of the requested Audit #1e attacks

I independently reconstructed the original generic extraction expression.

```python
r"(?<![\d.-])(\d\d\.\d|\d\.\d\d)\s+([a-zA-Z/]+)\b"
```

The attack used only context-note frequencies to remove fixed measurement/token pairs appearing in at least 3% of context notes. Distinct non-co-occurring tokens were paired, lexicographic signs assigned, and feature centering frozen before query scoring.

The procedure recovered exactly **three token pairs in all 12 draws**.

The table reports squared Pearson correlations against the three requested oracle targets. These are diagnostic correlations, without fitted predictors.

| Signed statistic | Comparisons | Mean \(r^2\) | Maximum \(r^2\) | Above 0.05 |
|---|---:|---:|---:|---:|
| Centered leading digit | 108 | 0.003463 | 0.032965 | 0 |
| Centered log integer | 108 | 0.003608 | 0.025681 | 0 |
| Centered displayed value | 108 | 0.003537 | 0.031319 | 0 |
| Squared centered leading digit | 108 | 0.003908 | 0.037995 | 0 |
| Squared centered log integer | 108 | 0.005662 | 0.027410 | 0 |
| Squared centered displayed value | 108 | 0.003653 | 0.037129 | 0 |
| Centered fractional log | 108 | — | 0.025681 | 0 |
| Squared centered fractional log | 108 | — | 0.027410 | 0 |
| Width and centered squared width | 216 | 0 | 0 | 0 |

Uncentered signed leading digit, log integer and displayed value also pass, with respective maxima `0.047747`, `0.034724` and `0.046797`.

This is a genuine remediation of the previous attacks.

### B. New one-bit arithmetic attack

For each automatically recovered token pair, construct the empirical context midrank of its decimal-stripped printed value.

\[
p(d)=
\frac{\#\{D_{\rm ctx}<d\}+
\tfrac12\#\{D_{\rm ctx}=d\}}
{\#\{D_{\rm ctx}\}}.
\]

Retain one indicator identifying the middle quintile.

\[
b(d)=\mathbf 1\{|p(d)-0.5|<0.10\}-0.20.
\]

Use the same signed chronological difference as Audit #1e.

\[
B_j =
s_j(u_{\rm recent})b(d_{\rm recent})
-
s_j(u_{\rm early})b(d_{\rm early}).
\]

Missing matched measurements contribute zero.

The statistic requires no template bank, conversion table, physical-unit interpretation, treatment, outcome, oracle, learned coefficients or fitted nonlinear estimator.

| Statistic | Minimum \(r^2\) | Mean \(r^2\) | Maximum \(r^2\) | Above 0.05 |
|---|---:|---:|---:|---:|
| Signed middle 10% | 0.059650 | 0.146731 | 0.275391 | **108/108** |
| Signed middle 15% | 0.072805 | 0.189142 | 0.308694 | **108/108** |
| **Signed middle 20%** | **0.077530** | **0.202083** | **0.334131** | **108/108** |
| Signed middle 25% | 0.090941 | 0.180009 | 0.350564 | **108/108** |
| Signed cosine of empirical rank | 0.068611 | 0.209033 | 0.343881 | **108/108** |
| Three-level folded rank statistic | 0.096693 | 0.263216 | 0.419634 | **108/108** |

Even a signed, context-centered indicator for a single leading-digit category exceeded 0.05 in **91/108** comparisons.

Counting repeated distractors once per context note reproduced the same middle-quintile results.

The harmonic redesign suppresses selected low-order moments while retaining substantial information within coarse magnitude partitions. The new attack isolates that information directly.

P:28 appropriately acknowledges unrestricted nonlinear joint modeling. That qualification does not resolve this specific failure against a fixed, one-bit, conversion-free arithmetic statistic, particularly given the stronger surface-shortcut commitments in H:48 and M:81.

### C. Chronology, information removal and canonical recovery

| Check | Independent result |
|---|---:|
| Independently shuffled positional chronology accuracy | 50.3647% |
| Lexicographic date-free chronology accuracy | 49.6605% |
| Role-inventory chronology accuracy | 50% |
| Maximum 64-state unit-blind variance fraction | 0.000409935 |
| Maximum jointly visit-symmetrized variance fraction | 0.002788962 |
| Maximum tested unsigned magnitude/flag-change \(r^2\) | 0.044289 |
| Maximum full-document TinyOncBERT token-count \(r^2\) | 0.026296 |
| Public numeric parser patient-span recognition | 100% |
| Public extraction discrepancies against recognized spans | 0 |
| Scalar canonical rendered-note oracle error | 0 |

The 64-state enumeration covered the registered context and query measurements, using actual scalar rendering conversions for both possible branches in every slot.

The generator physically stores notes in day order at D:3130. The independent randomization belongs to the date-free diagnostic. Removing dates without shuffling still leaves deterministic positional chronology.

### D. Independent Monte Carlo verification

Both numeric laws received fresh 250,000-observation integrations, using independently reconstructed harmonic arithmetic and actual display rounding.

| Diagnostic | Dev numeric law | Other numeric law |
|---|---:|---:|
| Absolute ATE discrepancy / outcome scale | 0.000232 | 0.001010 |
| Combined MC SE / outcome scale | 0.001473 | 0.003755 |
| Absolute standardized discrepancy | 0.157 | 0.269 |

The development analytic ATE is independently confirmed as **`+1.2000` with reference MC SE `0.0`**.

The development mean follows from exchangeability of the paired visits and antisymmetry of each longitudinal increment. Display rounding preserves that exchangeability.

### E. Regression coverage is materially weaker than advertised

X:1147–1154 discovers pairs from query notes with a different distractor cutoff. X:1214–1228 centers using query measurements and omits the squared raw-value attack.

X:986–995 limits the parser check to initial patient subsets. X:1109–1122 performs the exact enumeration on only 60 query rows.

X:1268–1292 implements a different query-only randomization from the newly frozen P:98–101 contract.

These discrepancies were independently bypassed through direct verification during this audit. They remain regression-test weaknesses.

### Required fixes

1. Extend the prohibited shortcut battery to signed coarse magnitude bins, categorical leading-digit indicators and a prespecified empirical-rank basis.
2. Remediate the new shortcut and rerun all 12 draws, three pairs and three targets.
3. If the intended scientific endpoint permits conversion-free, coarse magnitude interactions, explicitly revise and independently approve the narrower endpoint before unlocking development.
4. Make the regression fixtures implement the context-only discovery and centering contract exactly.
5. Expand parser and conditional-enumeration checks to all registered observations.
6. Resolve the canonicalization discrepancies documented under P2-F01.

**Disposition: P0 remains unresolved.**

---

## P0-D02 — The hardened AST perimeter still permits direct oracle extraction

**Status: PARTIAL**

**Evidence:** A:340–433,788–979,1222–1589. U:14192–14198. X:1969–2028.

### A. Original closure checks

| Attack family | Independent result |
|---|---|
| `dict(**tr.metadata)` | 37/37 blocked |
| `(tr.metadata,)[0]` | 37/37 blocked |
| `.get.__call__` | 37/37 blocked |
| `.items()` comprehension | 37/37 blocked |
| Reconstructed dictionary from paired views | 37/37 blocked |
| `dict.get(tr.metadata, ...)` | 37/37 blocked |
| Original four reflective bypasses | 4/4 blocked |
| Constant-folded join, concatenation, formatting and reversal | 4/4 blocked |
| Appended unrelated function using the trusted variable name | Blocked |
| Law identifiers under five casing transformations | 260/260 blocked |
| Production pipeline | **0/27 files flagged** |

The original container-boundary remediation is effective against the nominated examples.

### B. Newly accepted oracle access

The auditor accepted the following independent source fixtures.

```python
from builtins import getattr as g
x = g(tr, "mu0_q")
```

```python
x = getattr(*(tr, "mu0_q"))
```

```python
def read_field(tr, name):
    return getattr(tr, name)

x = read_field(t, "mu0_q")
```

```python
import dataclasses
x = dataclasses.asdict(tr)["mu0_q"]
```

```python
x = tr.__getstate__()["mu0_q"]
```

The positional dataclass conversion also permits retrieval of the same field.

The imported alias, unpacked call, dictionary serialization and state extraction were checked against an actual development truth object and returned the protected array.

A:1440–1460 recognizes the literal `getattr` callee with at least two positional arguments. That syntactic condition misses imported aliasing and argument unpacking. A:1291–1301 does not completely resolve those aliases.

### C. Metadata exposure returns through alternate containers

Replacing direct `.metadata` access with state extraction, dataclass serialization or unpacked attribute retrieval restores access to **11/37 protected metadata keys**, including **9/34 generated keys**.

Direct access to other truth-level attributes also remains possible under generic receiver names, including feasibility-relevant study descriptors.

These are static-auditor failures. The experiments establish that the detector accepts the expressions when truth is available to the source. They do not establish that a current production estimator receives a truth object.

### D. Trusted-loop exemption remains scope-confused

The original appended unrelated-function example is rejected.

Two stronger in-memory changes to the real `unified_v3.py` source passed.

First, a comprehension locally rebinds the trusted loop variable inside the authentic production loop.

```python
[fk.mu0_q for fk in [tr]][0]
```

Second, an appended unrelated function supplies a parameter shadowing the trusted fold executor and places `fold_results` in the wrong positional slot.

```python
def unrelated(tr, _execute_outer_fold_universes):
    fold_results, x, y = _execute_outer_fold_universes()
    for i, fk in zip(fold_results, [tr]):
        return fk.mu0_q
```

A:917–925 checks the callee spelling. A:938–948 accepts `fold_results` in any `zip` position while trusting the second loop target. A:964–978 does not comprehensively model comprehension binders and other lexical rebinding constructs.

### Required fixes

1. Reject unresolved reflective calls, imported reflection aliases and unpacked reflection arguments.
2. Cover dataclass serialization, state extraction and equivalent object-to-container conversions.
3. Resolve bindings lexically across comprehensions, nested loops, function parameters and imports.
4. Require the exact trusted fold-executor binding and positional correspondence between the iterator and trusted result variable.
5. Add mutation fixtures against the real production module for each demonstrated bypass.
6. Preserve the factual-only runtime boundary independently of static inspection.

**Disposition: P0 remains unresolved.**

---

## P0-D03 — Immutable Probe 6 authentication and tightened clean threshold

**Status: CLOSED**

**Evidence:** A:2358–2440,2490–2512,2563–2669,2694–2777. P:59,153. F:276–288,374–386,472–484,570–582,668–680.

Independent canonical JSON hashing reproduced the frozen baseline commitment.

```text
56c72080479cd01556245e0cf7ea1aefebe5d70f5a28a2634e7a5f1c845f178c
```

All directly shared archived per-seed values match bit-exactly. The five flat-reference values omitted from the archived JSON were independently reconstructed from the public probe studies with zero ULP discrepancy.

| Check | Result |
|---|---|
| Archived shared numeric fields | 35/35 exact |
| Independently reconstructed flat references | 5/5 exact |
| Frozen mean clean PEHE | 0.31310005287978326 |
| Frozen mean noisy PEHE | 0.49620132089455904 |
| Fabricated baseline with changed identifier and fresh digest | Rejected |
| Fabricated baseline retaining frozen identifier and fresh digest | Rejected |
| Actual no-X4 clean/flat ratio | 0.5587112131048875 |
| Independent clean/flat maximum | 0.54 |
| Actual no-X4 result | **Rejected** |
| Clean errors 0.45, 0.40, 0.20 at noisy 0.55 | PASS, PASS, PASS |
| ATE 100 on clean only, noisy only, both | 3/3 rejected |
| All-NaN predictor | 9/9 failed |
| Caller attempts to override six frozen settings | 6/6 rejected |

The authoritative signature exposes only the estimator and keyword-only baseline record.

The no-X4 rejection survives hypothetical relaxation of the baseline-relative criterion because the independent clean accuracy criterion fails.

The binary acceptance rule is monotone under improving errors with other inputs fixed. Calling this a strictly increasing binary verdict is imprecise, although the intended anti-regression behavior is present.

**Disposition: Original P0-D03 closed.**

---

## P0-D04 — Authoritative certification remains vulnerable to control-summary and metadata manipulation

**Status: PARTIAL**

**Evidence:** L:301–343,477–543,546–743,885–939,1156–1196,1266–1431,1463–1467.

### A. Historical replay methodology

I reconstructed the complete archived historical roster from four shard artifacts and their prediction files, using the archived R5 artifact directories under `docs/swarm`.

The replay used an in-memory ACTIVE registry surrogate, original law generation, original prediction-digest verification and actual oracle rescoring.

All 48 prediction artifacts were available.

Historical text-control matching used untouched copies of the archived canonical controls. The production control evaluators contain fitted Ridge-based operations. Executing them on the retired suite would violate this audit's execution restrictions.

A separate synthetic fixture exercised the live control-recomputation path without accessing any benchmark suite.

No current ACTIVE suite was actually enabled.

### B. Requested merger attacks

| Attack | Result |
|---|---|
| Untampered complete replay | **48/48 artifacts verified, authoritative `True`** |
| Invented control family with value 100 | Rejected |
| Invented control family with value 0 | Rejected |
| Incorrect text-control law | Rejected |
| Text-control draw `−1` | Rejected |
| Altered genuine propensity control | Rejected |
| Contradictory caller manifest commitment | Rejected |
| Contradictory caller HEAD commitment | Rejected |
| Altered outcome scale | Rejected |
| Altered HTE power regime | Rejected |
| Altered abstention | Rejected |
| Altered plan version | No authoritative certification |
| Altered seed | Rejected or uncertified |
| Altered MIL folds | No authoritative certification |
| Integer encoder digest with 64 digits | Rejected |
| Boolean shard draw count, seed or folds | Rejected |
| Boolean outcome scale | Rejected |
| `require_text_controls=False` on ACTIVE | Rejected |
| `verify_against_suite_oracles=False` on ACTIVE | Rejected |
| Incomplete 24-record roster | No authoritative certification |
| Dirty record provenance | Rejected |

The obsolete development-replay wording has been corrected at L:885–890. Development replays retain a nonblind classification.

### C. Newly demonstrated control-summary corruption

L:531–534 verifies optional partial-note delta metrics only when the independently recomputed family contains those metrics.

L:321 classifies the submitted family as partial whenever the submitted dictionary contains a delta key.

Consequently, adding the following keys wherever absent changes the control classification while passing authentication.

```python
family.setdefault("delta_prop_r2_above_has_notes", 0.99)
family.setdefault("within_ctx_delta_prop_r2_above_has_notes", 0.99)
```

The complete historical replay returned the following results.

| Published summary | Original | Manipulated |
|---|---:|---:|
| Content-free full-note maximum | 0.010100 | `null` |
| Content-free partial-note maximum | 0.006972 | 0.99 |
| Tokenizer full-note maximum | 0.003966 | `null` |
| Tokenizer partial-note maximum | 0.004226 | 0.99 |
| Prediction artifacts verified | 48 | 48 |
| Authoritative verification | `True` | **`True`** |

The full-note maxima disappear because the submitted payload controls family classification.

The separate synthetic live-recomputation fixture confirmed the same defect. Three genuine callback invocations produced the expected baseline acceptance, accepted injected-delta manipulation and rejected genuine propensity-score manipulation.

The synthetic full-note maximum changed from approximately `−0.06338` to `null`, with the partial-note maximum changing from absent to `0.99`.

The submitted control `cate_r2` also accepted an independent alteration.

This establishes that successful independent recomputation of selected fields does not authenticate the eventual published summary.

### D. Record metadata and plan omissions

The following independent mutations retained authoritative certification on the complete replay.

| Mutation | Verified |
|---|---|
| Record `seed=False` replacing integer zero | **True** |
| Record `draw_idx=False` replacing integer zero | **True** |
| Record `selected_alpha=0.999` | **True** |
| Altered `is_null_cate` | **True** |
| Record `ate_eif_se_n=999` | **True** |
| Record `neural_mil_inner_folds=99` | **True** |
| Record `cate_r2=0.99` | **True** |
| Record `qini_ratio=999` | **True** |
| Omitted shard plan version, seed and MIL fold metadata | **True** |
| Consistently substituted valid-looking encoder digest | **True** |

These are existing historical record fields.

A deliberately changed `centered_pehe` was rejected, confirming that the positive controls exercised functioning rescore validation.

The principal causes are:

- L:971,1005,1026,1130,1203,1244 coerce identifiers through `int`.
- L:926–939 treats key plan metadata as optional.
- L:1358–1363 explicitly allows absent metadata sets.
- L:1266–1316 checks a subset of the emitted scoring record.
- L:583–594 establishes digest format and consistency without independently pinning the expected encoder weights.

### E. Live runner preflight remains incomplete

The registered ACTIVE inventory is empty at L:77–105. This is appropriate for the current lock stage.

The live execution path checks HEAD, cleanliness, seed, fold count, draw count, prohibited variant overrides and truth tier.

However, L:669–706 does not authenticate the actual generator manifest against the ACTIVE commitment before proceeding. L:713–725 accepts caller-provided law objects subject principally to their returned truth tier.

An isolated synthetic registry with a deliberately contradictory manifest reached an intercepted estimator-construction call. No estimator was executed.

Boolean execution parameters also passed integer coercion in compatible cases.

These weaknesses matter because rejecting a subsequent merge cannot restore an already consumed sealed evaluation opportunity.

### Required fixes

1. Require exact nested key sets for submitted and independently recomputed control families.
2. Generate summaries from independently recomputed controls, or authenticate every summary-affecting field and its presence.
3. Pin the actual comparison tolerance. L:521 describes `1e-9`, while L:541 uses `1e-7`.
4. Require strict integer types excluding Boolean values for all shard, record and artifact identifiers.
5. Require all ACTIVE plan fields on every shard.
6. Reconstruct and compare every authoritative score and gate input, including selected alpha, nullness, EIF normalization and effective configuration.
7. Bind the expected encoder digest to an independently committed value.
8. Authenticate the actual suite manifest and canonical allowed shard roster before estimator construction.
9. Require prediction-artifact and prescribed control output in authoritative execution.
10. Add the full-roster injected-delta and omitted-header attacks as permanent regression fixtures.

**Disposition: P0 remains unresolved.**

---

## P0-F01 — The new S2/S3 flatness rules make nonconstant batch-independent CATE predictions impossible

**Status: OPEN — newly identified blocker**

**Evidence:** T:7,113,314–317. P:88,120,152. H:41. A:1836–1881.

The protocol simultaneously requires:

1. Exact query-batch independence.
2. Estimator-level S2 closure whenever query CATE range is below a positive threshold.
3. Exact S2 prediction equal to the context ATE for every query row.
4. A substantial positive S3 opening rate on powered laws.

For every single-row query,

\[
\operatorname{ptp}(\widehat\tau([x]))=0.
\]

Therefore the mandatory estimator rule forces S2 and

\[
\widehat\tau([x])=\widehat\psi_{\rm ctx}.
\]

Exact query-batch independence then requires, for every batch \(Q\) containing \(x\),

\[
\widehat\tau(x;Q)
=
\widehat\tau(x;[x])
=
\widehat\psi_{\rm ctx}.
\]

Applying this argument to every member of the batch gives

\[
\operatorname{ptp}(\widehat\tau(Q))=0
\]

for every batch.

Consequently, a generally batch-independent implementation satisfying the mandatory singleton closure rule cannot produce an S3 draw.

### Minimal counterexample

Take a fixed context ATE of `0.1` and two valid row-level CATE predictions `[0.0, 0.2]`.

The combined query has range `0.2`. The second row considered alone has range `0.0` and therefore must become `0.1`.

The row-level discrepancy is `0.1`, contradicting the required exact zero.

A:1836–1881 directly exercises the singleton-versus-expanded-batch comparison. P:120 simultaneously requires positive opening rates.

### Required fixes

1. Freeze CATE gate selection and degeneracy testing exclusively from context or outer-OOF evidence.
2. Permit a released heterogeneous rule to produce a constant vector on a particular singleton, duplicated or homogeneous query batch.
3. Distinguish the estimator's context-derived opening state from the adjudicator's dispersion requirement on a designated evaluation population.
4. Remove the standalone schema biconditional tying the existence of a heterogeneous rule to the realized query-vector range.
5. Add singleton, repeated-query, subset, permutation and shifted-batch fixtures for an independently verified nonconstant predictor.

**Disposition: Independent P0 blocker.**

---

# P1 — Major mathematical and protocol defects

## P1-D02 — Gate I2's numerical invariance domain is too broad

**Status: PARTIAL**

**Evidence:** T:125–146.

The revised preprocessing is sufficiently specific to reproduce the intended median-imputed, float64, value-only diagnostic.

Independent reconstruction produced:

| Test | Result |
|---|---:|
| Full contexts plus production training complements | 216 |
| \(10^{-16}\) outcome rescaling discrepancies | 0 |
| Joint column reversal, treatment reversal and negative affine outcome transformation discrepancies | 0 |
| Median-versus-zero imputation differences | 126 |
| Shared-cutoff changes under alternative imputation | 1 |
| All-nonfinite matrix | Both p-values 1 |

The remaining defect concerns T:136's asserted additive-shift domain.

### Reproducible counterexample

Construct a balanced synthetic 128-row factorial design by repeating all four combinations of \(A\in\{0,1\}\) and \(Z\in\{-1,1\}\).

Use 128 identical covariate columns

\[
X_j=2A-1+Z
\]

and outcome

\[
Y=A+10^{-8}Z.
\]

Apply the prescribed centering, degeneracy threshold, SVD and permutation order.

| Outcome | \(p_{\rm treat}\) | \(p_{\rm shared}\) |
|---|---:|---:|
| \(Y\) | 2/2001 | 2/2001 |
| \(10^{-16}Y\) | 2/2001 | 2/2001 |
| \(Y+10^9\) | 2/2001 | 1 |

The additive shift satisfies the documented bound because its ratio to overall outcome SD is approximately \(2\times10^9\).

Float64 representation has already erased the within-arm fluctuations before the centering algorithm receives the shifted values. The subsequent degeneracy branch necessarily changes.

### Required fix

Restrict the numerical invariance guarantee using representability relative to relevant within-arm variation, together with explicit rank and decision-boundary qualifications. Include the counterexample in future Gate I2 tests.

---

## P1-D08 — Rotation repair succeeds, but the written interaction score can violate treatment reversal

**Status: PARTIAL**

**Evidence:** T:438–455. R:1342–1359.

### A. Original rotation counterexample is repaired

The exact repeated factorial fixture has 32 rows.

Before the repair, the unrotated \(XYZ\) interaction has norm \(\sqrt{32}\), while its coordinatewise rotated counterpart vanishes.

The complete Frobenius-isometric symmetric square restores the missing diagonal-square direction.

| Quantity | Original basis | Rotated basis |
|---|---:|---:|
| Effective residual rank | 1 | 1 |
| Joint statistic | 32.000000000000014 | 31.999999999999993 |
| Maximum projector discrepancy | — | \(5.90\times10^{-17}\) |
| Maximum out-of-sample cross-projection discrepancy | — | \(2.00\times10^{-15}\) |

The larger tied-block quadratic projector is algebraically rotation-invariant. Independent relative discrepancies for dimensions `(7,4)` and `(25,4)` were respectively `1.92e-16` and `7.52e-16`.

### B. Component budget and Bonferroni arithmetic

For five untied pools,

\[
N_{\rm comp}(k)
=
10k^3+20\binom{k}{2}k.
\]

| Uniform cap | Raw scalar candidates |
|---:|---:|
| 8 | 9,600 |
| 7 | 6,370 |
| 6 | 3,960 |
| 5 | 2,250 |
| 4 | **1,120** |
| 3 | 450 |
| 2 | 120 |
| 1 | 10 |

For five leading tied blocks of dimension five, retention at cap five gives 2,750 raw candidates. The prescribed straddling-block fallback at cap four reduces this to at most 30 scalar projections.

Independent one-degree-of-freedom critical values are:

- \(M=640\) gives `18.6597038`.
- \(M=1120\) gives `19.72795436`.

The revised `19.73` value is correct.

### C. Treatment-swap counterexample

T:445,453 defines the second screening direction as

\[
t_u-\widehat e_{\rm tr}.
\]

R:1342–1347 defines \(t_u\) as centered, unit-normalized treatment. R:1354–1359 instead constructs a separately centered and normalized residual from raw treatment minus propensity.

The written formula and existing implementation differ materially.

Take the balanced factorial interaction fixture expanded to 128 rows, with

\[
A=(X+1)/2,\qquad g=XYZ,\qquad \widehat e=0.4+0.12g.
\]

The valid propensity takes values `0.28` and `0.52`. The residual block is one-dimensional with direction proportional to \(g\).

Under treatment reversal, use \(1-A\) and \(1-\widehat e\).

| Statistic | Original | Treatment reversed |
|---|---:|---:|
| \(Q(t_u)\) | 0 | 0 |
| \(Q(t_u-\widehat e)\) | 10.115662 | 4.822448 |
| One-block 1% cutoff | 6.634897 | 6.634897 |
| Selection | **PASS** | **FAIL** |

This is a specification-level counterexample. The existing helper's centered raw residual avoids this particular failure.

### Required fixes

1. Specify the second direction as centered raw treatment minus propensity, with separate unit normalization.
2. Define zero residual norm behavior.
3. Freeze deterministic ordering and whole-block routing when passing dimensions exceed the final eight-dimensional allowance.
4. Specify whether oversized passing blocks are skipped or terminate admission.
5. Resolve P1-F01 before retaining the current fallback screening procedure.

---

## P1-F01 — Treatment-adaptive large-block projection severely over-selects under the randomized null

**Status: OPEN — newly identified major finding**

**Evidence:** T:450,452–455.

The large-block fallback estimates a quadratic form from treatment and then screens the resulting one-dimensional projection against the same treatment.

For a scalar second pool \(z\), the proposed projection is algebraically

\[
p=(BB^\top)^{\circ2}\odot(zz^\top)\,t_u
=Kt_u,
\]

where the elementwise operations construct the quadratic interaction kernel.

After residualization against the lower-order matrix \(H\),

\[
p_\perp=(I-P_H)Kt_u.
\]

The subsequent statistic uses the same \(t_u\) that constructed \(p_\perp\).

The claimed one-dimensional screen consequently receives a direction already optimized using the tested treatment assignments.

### Independent randomized-null experiment

Use the following entirely synthetic design.

1. Initialize `np.random.default_rng(1901)`.
2. Set \(n=256\), \(d=25\).
3. Generate an independent Gaussian matrix, center its columns, and take its reduced QR basis multiplied by \(\sqrt n\).
4. Use an alternating balanced second-pool column \(z\).
5. Form the specified fallback lower-order matrix containing the intercept, \(z\), squared row norms and their product with \(z\).
6. Generate 2,000 independent balanced treatment permutations.
7. Construct the proposed quadratic projector separately from each tested assignment, residualize, and compute the stated \(Q\).

All covariates are independent of randomized assignment. The tied basis satisfies the stated norm cap.

| Diagnostic | Observed |
|---|---:|
| Minimum null \(Q\) | 109.428844 |
| Median null \(Q\) | 133.776981 |
| Maximum null \(Q\) | 157.478399 |
| Nominal one-block cutoff | 6.634897 |
| Passing nominal screen | **2,000/2,000** |
| Maximum-budget cutoff | 19.859825 |
| Passing maximum-budget screen | **2,000/2,000** |
| Passing with projection constructed from an independent assignment | **16/2,000** |

The exact quadratic-form rotation invariance is preserved throughout.

The failure arises from adaptive reuse of treatment. Correcting the critical-value arithmetic alone cannot provide the intended null discrimination.

### Required fixes

1. Construct treatment-adaptive projections on independent training observations, with screening on held-out observations.
2. Alternatively, calibrate the full adaptive feature-construction and screening procedure using an appropriate null resampling scheme that reconstructs the projector each time.
3. Explicitly distinguish deterministic heuristic screening from multiplicity-controlled inference.
4. Add randomized-null fixtures across several tied-block dimensions and verify the complete selection procedure.
5. Examine the analogous treatment-adaptive degree-two projection path at T:444.

The current fallback can consume scarce interaction capacity with random-assignment features.

---

## P1-D09 — The scoring contract remains insufficient for independent adjudication

**Status: PARTIAL**

**Evidence:** T:247–279,306–334. P:80,88,98–101,113–114,120,126. S:449–473,550–573.

### A. Split-indexed thresholds are reconciled

The F4 development and sealed absolute thresholds now agree across the common-release and absolute-gate definitions.

For example, pooled RMS `0.70` passes the development absolute threshold and fails the sealed threshold. Relative comparisons continue to require common-release evaluation.

This portion is closed.

### B. Numeric randomization is reproducible

The P:98–101 specification now fixes:

- Independent context and query random streams.
- Visit-specific pools.
- Role-specific pools.
- Lexicographic unit-branch ordering.
- Stable patient-index ordering.
- One permutation per pool.
- Repeated literal consistency.
- Preservation of distractors.

Independent reconstruction produced identical repeated permutations on **24/24 context/query partitions**.

Mean changed-slot fraction was `0.994152`. Maximum corresponding randomized-oracle squared correlation was approximately `0.01252`.

The written randomization algorithm is sufficient. X:1268–1292 still exercises a different algorithm and should be synchronized.

### C. The truth table conflicts with singleton-query invariance

The withholding marker and the nominal S1, S2 and S3 predicates are substantially improved.

The remaining mathematical contradiction is P0-F01. It prevents complete closure of the state contract.

The estimator threshold and adjudicator threshold also use different scaling populations. The stated estimator margin alone cannot prove adjudicator clearance without a bound relating those scales.

### D. Mask means do not authenticate fold construction or fallback decisions

T:322 now correctly requires the reported masses to equal means of the supplied support masks.

This addresses the original unconstrained scalar-mass defect.

However, the specified evidence still permits:

- Arbitrary integer fold identifiers satisfying only the length/type requirement.
- Support masks inconsistent with the actual fold-specific support partitions.
- Identical masks and different pre-projection endpoint calculations.
- Identical post-fallback intervals with different underlying crossover causes.
- Unsupported claims about the eligibility of training leaves.

For example, two four-row masks with alternating complementary support both have mass `0.5`. Replacing their fold identifiers by a single invalid repeated integer leaves the documented mass arithmetic unchanged.

The triggers in T:276–279 depend on pre-fallback arm means, projected endpoints, unsupported-row counts and eligibility conditions. The mask means cannot recover all of those quantities.

### E. Versioned digest coverage remains incomplete

T:328–334 provides a substantially better field inventory.

The current proposed digest nevertheless authenticates a submitted context-coherence error scalar without sufficient evidence to independently reconstruct

\[
\left|
\operatorname{mean}(\widehat\mu_{1,\rm ctx}
-\widehat\mu_{0,\rm ctx})
-\widehat\psi
\right|.
\]

The same problem applies to certain eligibility and fallback triggers.

The digest also needs a single unambiguous byte-level encoding for arrays and nested metadata, including shape framing, optional fields, nonfinite representations where permitted and distinctions between absent and null values.

S:550–573 confirms that the existing legacy digest does not yet authenticate the complete Round 9 contract. Deferring implementation to M2 is consistent with P:163. The M1 specification must identify the full evidence to authenticate.

There is also a legacy integration conflict. T:231–232 permits the upper positive alpha grid value `1.25`, while E:1577–1580 rejects values exceeding `1.0`. L:983 invokes that validator.

### Required fixes

1. Resolve P0-F01.
2. Require canonical fold-ID reconstruction or verified equality against the registered partition.
3. Authenticate the support masks, partition eligibility, pre-projection endpoints and inputs necessary to reconstruct each fallback.
4. Authenticate sufficient context prediction evidence to recompute coherence.
5. Freeze byte-level serialization with golden test vectors for every supported state.
6. Add joint mutation tests for logically inconsistent but individually plausible combinations.
7. Provide an R9-specific record validator consistent with the frozen alpha grid and paired evaluation plan.

---

# P2 — Minor defects and verification debt

## P2-D01 — The Stage-B convergence equivalence is false

**Status: PARTIAL**

**Evidence:** T:95–97.

The corrected mean-value argument is valid under uniform positive curvature and root-\(n\) convergence of the clipped OOF moment discrepancy.

Write the unclipped discrepancy as \(D_n\) and clipping bias as \(\Delta_n\). The relevant condition is

\[
D_n+\Delta_n=O_p(n^{-1/2}).
\]

Separate conditions

\[
D_n=O_p(n^{-1/2}),\qquad
\Delta_n=O_p(n^{-1/2})
\]

are sufficient. Necessity fails through cancellation.

For example, repeat the pair of uncorrected probabilities \((10^{-6},0.5)\), clip the first value to \(10^{-5}\), and take the targeting mean equal to the clipped mean.

The unclipped discrepancy and clipping shift are fixed opposite values of magnitude \(4.5\times10^{-6}\). The clipped discrepancy and targeting shift are exactly zero. Mean Fisher curvature is bounded away from zero.

**Required fix:** Replace the equivalence assertion with a sufficient-condition statement. Express the curvature interval as the segment joining zero and the final targeting parameter, including negative parameters.

---

## P2-F01 — Scalar/vector canonicalization and smoothness claims require correction

**Status: OPEN**

**Evidence:** D:2048–2053,2079–2086,2105–2156,2583–2602,3168–3189.

The scalar renderer and parser employ Python `round`. The vectorized MC canonicalizer uses NumPy rounding.

A development-only reproducible example is:

```python
round(50.0 * 0.45359237, 6)
# 22.679619

np.round(50.0 * 0.45359237, 6)
# 22.679618
```

The registered development contexts contain seven such scalar/vector discrepancies across four draws.

| Diagnostic | Maximum discrepancy |
|---|---:|
| Canonical physical value | \(1.0\times10^{-6}\) |
| Recomputed oracle output | Approximately \(2.60\times10^{-6}\) |

The scalar rendered-note oracle itself recovers the registered values exactly.

The public numeric parser uses its own canonical physical-unit conventions at N:658–671. Every patient measurement was recognized. Direct numerical interchangeability requires appropriate unit normalization and the generator's rounding convention.

The displayed-value distribution also involves rounding and truncation. Integrating the development mass-display grid yields a maximum residual conditional branch-average wave magnitude of approximately \(3.09\times10^{-7}\). The literal exact-zero conditional claim at D:2113 is therefore too strong.

Finally, the harmonic wave is smooth within its branches. The piecewise signed extension at D:2134–2137 is not globally continuous at every branch switching location. One development branch switch in an unattained gap has a jump of approximately `4.535574`.

This does not materially change the demonstrated oracle accuracy or development analytic ATE.

**Required fixes**

- Use one canonical rounding implementation for rendering, parsing and MC population references.
- Add exhaustive attainable-display parity fixtures.
- Qualify exact-zero and smoothness statements according to the actual rounded support and branch domains.

---

## P2-F02 — Probe provenance and minor mathematical wording

**Status: OPEN**

**Evidence:** A:2370–2388,2492–2504. F:352–364. T:156–161,223–228. U:8191–8197.

The embedded Probe 6 `source_sha256` corresponds to the archived job's source tag.

The SHA-256 of the actual `probes.json` bytes is:

```text
45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f
```

The archived settings explicitly include single-worker CPU evaluation. The embedded configuration omits worker count and device.

The authenticated per-seed values and immutable baseline commitment remain valid. The provenance would be stronger with a separate raw-artifact commitment and the complete execution settings.

Further minor corrections are warranted.

- T:161 should state \(\operatorname{SD}(A)=\sqrt{p(1-p)}\). The value `0.5` assumes balanced treatment.
- T:156 matches U:8191–8197 for the population SD convention. The revised scale-relative retention filter differs from the existing helper's absolute filter.
- T:223 should distinguish raw Robinson R-loss from the relevant centered or excess-loss contrast. Raw squared residual loss generally has positive expectation under a constant treatment effect.
- T:227's illustrative neighbor probability `1/2` assumes a balanced independent Bernoulli example. At treatment probability `0.8`, the same-arm probability is `0.68`. The nonvanishing coupling conclusion remains valid.

---

## P2-D03 — Final tracked lock and ledger synchronization remain pending

**Status: PARTIAL**

**Evidence:** M:20–27. H:56–71,168–176. P:162–164. L:611–623.

At the final read-only check, HEAD remained:

```text
f6421215abbd3c6510b3519de9b94210a2b91da3
```

The audited core scope contained three modified tracked files and six untracked files.

| Artifact | Observed SHA-256 prefix |
|---|---|
| Generator | `d8a86821dd47` |
| Anti-cheating | `4db9d320f5ca` |
| Sealed runner | `dc7e0a5c0d42` |
| Generator tests | `aface8f9d48e` |
| Unified tests | `8dfa46184a8b` |
| Protocol | `a0fe9d52939a` |
| Theory | `981dabe7222b` |
| Manifest document | `10b5fc1e3dd7` |
| Honesty document | `8ea1649774e4` |

The three source hashes committed in M:22–24 match the audited bytes.

Both independently regenerated suite-manifest hashes match M:25–26. Neither current manifest commitment appears in the audited honesty ledger.

H:56–71 still identifies the M1e candidate and pending M1f synchronization.

The ledger and commit sequencing is consistent with the user's description of pending final sign-off. No adverse inference is drawn from the lock awaiting clearance.

The runner's live cleanliness check includes broad path scopes at L:611–623. A future clean execution checkout must account for independently developed untracked work under those paths. The standalone prose task remains outside this audit's core lock disposition.

**Required fix:** After substantive remediation and successful re-audit, synchronize all final commitments and verify a clean tracked checkout at the actual candidate revision.

---

# 4. Independent Verification Matrix

## 4.1 Entire 52-law suite

**Evidence:** D:1276–1291,1356–1386,1972–2010,2383–2701,3323–3353,3415–3796.

| Verification | Coverage | Independent result |
|---|---:|---|
| Registered law inventory | 52 | PASS |
| Unique registered study identifiers | 312/312 | PASS |
| Truth-tier consistency | 312/312 | PASS |
| Treatment assignment replay | 312/312 | PASS |
| Context potential-outcome contrast identity | 312/312 | PASS |
| Query CATE equals arm-mean difference | 312/312 | PASS |
| Query ATE equals mean query CATE | 312/312 | PASS |
| Factual outcome/event invariance under simultaneous arm reversal | 312/312 | PASS |
| Query-prefix reconstruction with shortened query design | 52/52 | PASS |
| Distinct audited context stream roots | 52/52 | PASS |
| Generated truth metadata allocation | 34 keys | All covered by protected-key inventory |
| Retired generator commitments | 9/9 | Byte-identical |
| Independently regenerated manifest commitments | 2/2 | Exact match |

The query-prefix check was performed on the first registered draw of every law. The full-draw checks covered all 312 registered studies.

## 4.2 Population oracle and mathematical verification

| Check | Coverage | Maximum discrepancy/result |
|---|---:|---:|
| Independently aggregated discrete laws | 38 laws, 2,180 cells | \(6.44\times10^{-15}\) normalized |
| Discrete mass positivity and normalization | All enumerated cells | PASS |
| RMST moment and observed-data residual verification | 376 cells, 752 arm evaluations | \(3.16\times10^{-16}\) normalized |
| Arm-reversed population interval endpoints | Applicable census laws | \(3.02\times10^{-16}\) normalized |
| Independent population MC integration | 14 laws × 250,000 | PASS |
| MC ATE discrepancy / outcome scale | All MC laws | 0.003520 |
| MC ATE discrepancy / combined MC SE | Nonconstant integrations | 2.3144 |
| MC CATE SD discrepancy / outcome scale | All MC laws | 0.002558 |
| MC relative outcome-scale discrepancy | All MC laws | 0.001991 |
| MC relative EIF SE discrepancy | Applicable MC laws | 0.001951 |
| Manual continuous-to-discrete marginal comparisons | 42 | \(1.996\times10^{-7}\) |
| Minimum matched feasible controls for applicable nontiny traps | All applicable | 2 |
| Independent discrete DR-RMST remainder identity | 2,000 randomized configurations | \(4.89\times10^{-15}\) |

The discrete checks independently reconstructed population ATE, treatment-effect SD, randomized outcome scale, naive bias, overlap coefficient and EIF variance from the generated census ingredients.

The wide-family integrations independently simulated the declared covariate distribution and reused the declared conditional-law evaluator. The numeric integrations independently reconstructed the conditional arithmetic as well.

No material additional population-oracle discrepancy was identified beyond the canonicalization defect in P2-F01.

## 4.3 RMST, support and invariance checks

| Check | Result |
|---|---|
| Registered RMST negative-control full contexts | 0/20 failures |
| Production-fold stress | 0/20,000 training-complement failures |
| Distinct fold seeds | 200 |
| Arm-complement evaluations | 40,000 |
| Treatment-reversed fold assignments | Exact equality |
| Gate I2 rescaling | 216/216 identical |
| Gate I2 combined ordinary transformations | 216/216 identical |
| Gate I2 extreme permitted additive shift | **FAIL** |
| Gate I4 sign-reversed rank-key equality | PASS |
| Gate I4 sign-reversed orientation | PASS |
| Gate I4 finite interior-gap exclusion | PASS |
| Gate I4 missing and finite-presence predicates | PASS |
| Gate I4 complete-tie query intersection | PASS |
| Gate I4 empty candidate arm | PASS by specified initialization |
| Weighted SMD \(X=A\) | Finite |
| Conditional RMST two sparse sub-strata | Pooled fallback |
| Conditional RMST overlap and sparse-leaf mixture | Conservative minimum |
| Cubic 45-degree rotation | PASS |
| Cubic out-of-sample equivariance | PASS |
| Written treatment-reversal screening | **FAIL** |
| Adaptive large-block randomized null | **FAIL, 2,000/2,000 selected** |

For the synthetic conditional-horizon fixtures, pooled horizon `0.60` with no eligible leaves returned `0.60`. Eligible horizons `0.75` and `0.40` returned `0.40` for overlaps and eligible-plus-sparse hits. A sole eligible `0.75` hit preserved `0.75`.

## 4.4 Numeric-note controls

| Diagnostic | Result |
|---|---:|
| Registered numeric draws | 12 |
| Automatically identified pairs per draw | 3 |
| Oracle targets per pair | 3 |
| Comparisons per statistic | 108 |
| Requested linear/centered-quadratic threshold violations | 0 |
| New middle-quintile threshold violations | **108** |
| New middle-10% threshold violations | **108** |
| New middle-15% threshold violations | **108** |
| New middle-25% threshold violations | **108** |
| Signed empirical-rank cosine threshold violations | **108** |
| Three-level folded-rank threshold violations | **108** |
| Independent context/query ablation reproducibility | 24/24 |
| Unit-blind conditional variance maximum | 0.000409935 |
| Visit-order-symmetrized variance maximum | 0.002788962 |
| Public patient-measurement parsing | 100% |
| Scalar rendered-note oracle recovery | Exact |
| Vectorized canonicalization parity | **FAIL** |
| Independent numeric Monte Carlo integrations | 2 × 250,000 |

The no-estimator restriction precluded reproducing fitted GBDT, spline, logistic and TF-IDF regression claims on benchmark studies. The independently executed fixed-statistic and exact-conditional tests do not depend on those claims.

## 4.5 Tokenizer parity, lexical separation and secrecy

**Evidence:** M:79–83. H:41–48. X:132–216,444–498.

| Check | Independent result |
|---|---:|
| Recursively discovered tokenizer configurations | 50 |
| Unique primary tokenizer digests | 35 |
| Inventory symmetric difference | 0 |
| Successful config-aware local loads | 50/50 |
| Isolated sentence length mismatches | 0 |
| Per-word subtoken-vector mismatches | 0 |
| Filler/order comparisons | 168,000 |
| Filler/order mismatches | 0 |
| Rendered notes examined for cross-split lexical overlap | 329,690 |
| Cross-split alphabetic four-gram overlap | 0 |
| Earlier benchmark source files screened | 28 |
| Prior normalized clinical-code collisions | 0 |
| Cross-split normalized routine-code collisions | 0 |
| Actual rendered numeric-note prior four-gram collisions | 0 |
| Sealed-exclusive inventory hits in audited dissemination documents | 0 |
| Sealed-exclusive four-gram hits in audited dissemination documents | 0 |

The secrecy scan covered the four core Round 9 documents and the applicable portion of the honesty guard log. It checked exclusive unit strings, lexical components, clinical channels, encounter settings, routine codes, law identifiers and root-seed representations.

Four potential prior overlaps in unrendered template material disappeared when checking actual numeric-note text.

No newly introduced direct sealed disclosure was identified in the audited dissemination surfaces. This is a bounded inventory-based result. It does not establish immunity against every possible semantic or indirect disclosure.

## 4.6 Anti-cheating, Probe 6 and runner guards

| Verification | Result |
|---|---|
| Production AST scan | 0 violations across 27 files |
| Original six metadata transformations | 222/222 blocked |
| Original four reflection attacks | 4/4 blocked |
| Folded dynamic-string fixtures | 4/4 blocked |
| Case-transformed law identifiers | 260/260 blocked |
| Private generator callable checks | 64/64 blocked |
| Original unrelated-function attack | Blocked |
| New oracle-access paths | **Accepted** |
| New metadata extraction | **11/37 protected keys accessible** |
| New fold-scope attacks | **Accepted** |
| Probe 6 immutable digest | Exact |
| Self-digested replacement baselines | 2/2 rejected |
| Actual no-X4 predictor | Rejected |
| Probe 6 monotonicity fixtures | 3/3 pass |
| Extreme-ATE fixtures | 3/3 rejected |
| All-NaN suite | 9/9 failed |
| Forbidden real suite API execution attempts | 26/26 rejected |
| Forbidden real suite CLI execution attempts | 26/26 rejected |
| Simulated incorrect HEAD, failed HEAD lookup, failed status lookup and dirty tree | Rejected |
| Historical prediction-artifact replay | 48/48 verified |
| Injected partial-note delta summary manipulation | **Authoritatively certified** |
| Synthetic live recomputation manipulation | **Authoritatively certified** |
| Missing plan metadata | **Authoritatively certified** |
| Contradictory manifest runner preflight | **Reached intercepted constructor** |

The real execution inventory remains locked. The successful adversarial certification experiments used controlled in-memory substitutes for activation and output.

---

# 5. Final Disposition

## 5.1 Gate 1f decision

| Release condition | Status |
|---|---|
| All prior P0 findings closed | **FAIL** |
| All prior P1 findings closed | **FAIL** |
| No newly introduced P0 findings | **FAIL** |
| No newly introduced P1 findings | **FAIL** |
| Population oracle integrity | PASS, subject to documented canonicalization correction |
| Immutable Probe 6 authentication | PASS |
| Complete numeric shortcut resistance | **FAIL** |
| Static perimeter closure | **FAIL** |
| Fail-closed authoritative certification | **FAIL** |
| Internally consistent query-batch and CATE release contract | **FAIL** |
| Core manifest/source commitments | PASS |
| Final tracked M1f lock commit | PENDING |
| Final honesty-ledger synchronization | PENDING |
| Sealed execution restriction preserved during audit | PASS |

## 5.2 Required remediation before reconsideration

The next release candidate must address, at minimum:

1. **P0-D01:** Defeat the independently demonstrated signed coarse-magnitude shortcuts.
2. **P0-D02:** Close reflection, serialization and lexical-binding escapes.
3. **P0-D04:** Authenticate all authoritative output fields and enforce complete pre-execution commitments.
4. **P0-F01:** Reconcile CATE gate selection with exact query-batch independence.
5. **P1-D02:** Correct the numerical invariance domain.
6. **P1-D08:** Freeze treatment-symmetric interaction screening and complete budget routing.
7. **P1-D09:** Authenticate the evidence required for independent fallback and coherence reconstruction.
8. **P1-F01:** Remove adaptive self-screening bias from treatment-dependent block projections.
9. Correct the remaining P2 mathematical, canonicalization and provenance defects.
10. Repeat independent audit and subsequently complete the tracked lock and ledger synchronization.

## 5.3 Authorization

**The code, DGP, protocol and mathematical specification do not have zero open P0/P1 findings.**

The present candidate retains three partially remediated P0 findings and three partially remediated P1 findings, together with one newly identified P0 and one newly identified P1 finding.

**Astra Audit #1f verdict: BLOCK.**

**`[VETO: R9_DEV_UNLOCK]` remains active.**

**`adv_r9_dev` is not cleared for unlocking upon the current candidate's clean commit and ledger synchronization.**

**`adv_r9_sealed` remains strictly sealed. No sealed estimator execution was performed during this audit.**