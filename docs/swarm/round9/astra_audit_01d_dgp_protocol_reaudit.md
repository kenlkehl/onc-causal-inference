# Astra External Adversarial Audit #1d
## Round 9 — Milestone 1d Final Re-Audit

**Audit date:** 2026-12-25  
**Auditor:** Astra, independent external adversarial auditor  
**Audited baseline:** `f6421215abbd3c6510b3519de9b94210a2b91da3` plus the current M1d working tree  
**Previous audit:** `docs/swarm/round9/astra_audit_01c_dgp_protocol_reaudit.md`  
**Gate 1d verdict:** **BLOCK**  
**Authorization:** **`[VETO: R9_DEV_UNLOCK]`**

---

# 1. Executive Summary & Gate 1d Verdict

M1d substantially improves the generator, population-oracle calculations, sparse-boundary inference, encounter construction, and public anti-cheating infrastructure. Several of the most serious Audit #1c defects are genuinely resolved.

However, independent adversarial verification uncovered reproducible release blockers that survived the remediation and additional defects introduced or exposed by the revised specification.

**A clean tracked commit and ledger synchronization alone will not establish eligibility for unlocking `adv_r9_dev`.**

## 1.1 Principal release blockers

| ID | Severity | Independent finding |
|---|---|---|
| P0-D01 | **P0** | Numeric notes retain a strong width-preserving digit-blind shortcut and an exact artificial chronology cue. |
| P0-D02 | **P0** | Oracle metadata, reflective access, dynamic imports, and the fold-result exemption still admit static-audit bypasses. |
| P0-D03 | **P0** | Probe 6 omits mandatory criterion 3 entirely and still rewards deliberate degradation of clean predictions. |
| P0-D04 | **P0** | The merger can certify a synthetic active evaluation as complete and authoritative despite dirty record provenance, an unrelated manifest, and an incomplete draw roster. The live runner also raises `NameError`. |
| P1-D01–P1-D09 | **P1** | Remaining tokenizer inventory, permutation, overlap, RMST feasibility, weighted-balance, conditional-horizon, DR-BLP, interaction-basis, and scoring-contract defects. |
| P2-D01–P2-D03 | **P2** | Targeting qualifications, documentation discrepancies, and outstanding governance integration. |

The severity assignments refer to the **remaining M1d defects**. Several original P0 defects have been reduced to narrower P1 or P2 issues.

## 1.2 Remediation totals

| Original severity | CLOSED | PARTIAL | OPEN | Total |
|---|---:|---:|---:|---:|
| P0 | 3 | 6 | 0 | 9 |
| P1 | 1 | 7 | 0 | 8 |
| P2 | 2 | 2 | 0 | 4 |
| **Total** | **6** | **15** | **0** | **21** |

`PARTIAL` means meaningful remediation occurred while a material portion of the original requirement remains unresolved. Such findings remain open for release purposes.

**Current independent findings: 4 P0, 9 P1, 3 P2.**

## 1.3 Important successful results

- All **52 laws and 312 registered draws** were exercised through read-only generator verification.
- Coupled factual treatment reversal passed on **312/312** draws.
- The old procedure-only companion attack returned AUROC **0.500000**.
- The original fractional-log numeric shortcut collapsed.
- Both registered numeric laws achieved **100% patient-measurement parseability** and exact canonical oracle reconstruction.
- The normalized prior clinical-code overlap audit returned **zero overlaps**.
- All 49 pinned tokenizer configurations passed the tested parity conditions. An additional unregistered configuration also passed.
- The original RMST count failure disappeared on the deterministic-stride and two initially tested production-style partitions.
- Oracle-weight ESS-collapse detection achieved **12/12 full contexts and 60/60 training complements**, with zero corresponding negative-control false positives.
- Exact Hoeffding–KL coverage enumeration passed every tested binary and RMST grid cell.
- The revised discrete-time RMST remainder passed direct integration over 1,000 randomized multistep laws.
- The mixed three-exact-plus-one-collapsed Gate 4 bypass is closed.
- The current real launcher continues to reject locked Round 9 and retired-suite execution.

## 1.4 Audit independence and constraints

I performed this audit entirely read-only.

- **Zero estimator fits** on development, sealed, or retired benchmark suites.
- **Zero Round 9 sealed estimator executions.**
- No repository files created, modified, or deleted.
- No test-suite invocation that could perform prohibited fits or write caches.
- Python verification used the requested interpreter and environment restrictions.
- Hugging Face loading used local files with remote code disabled.
- Probe and merger adversarial fixtures were constructed in memory. Output destinations were mocked.
- Historical prediction artifacts were inspected and rescored read-only.
- Unrelated realistic-prose scratch work was excluded.

Consequently, this report provides independent generator, mathematical, static-analysis, synthetic-probe, and governance verification. It makes no claim about the eventual fitted performance of the M2 candidate or baseline.

## 1.5 Citation key

All citations refer to the audited snapshot.

| Key | File |
|---|---|
| C | `docs/swarm/round9/astra_audit_01c_dgp_protocol_reaudit.md` |
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` |
| X | `tests/test_adversarial_healthcare_r9_dgps.py` |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` |
| L | `scripts/swarm/run_sealed_eval.py` |
| P | `docs/swarm/round9/protocol_r9.md` |
| T | `docs/swarm/round9/theory_notes_r9.md` |
| M | `docs/swarm/round9/dgp_manifest_r9.md` |
| H | `docs/swarm/round9/honesty_r9.md` |
| U | `oci/swarm_pipeline/unified_v3.py` |
| J | `oci/swarm_pipeline/joint_support.py` |
| S | `oci/swarm_pipeline/schema.py` |
| N | `oci/swarm_pipeline/neural_numeric.py` |
| E | `oci/swarm_pipeline/encounter_features.py` |
| V | `scripts/swarm/eval_multimodal_mil_baseline.py` |
| W | `tests/test_unified_v35.py` |

### Audited file fingerprints

| File | SHA-256 |
|---|---|
| D | `5a759daa5b84773f83d6c9452de65542304ad72fdc1c9971039d4e66316f761c` |
| X | `94ddd6465ed9ef17ca34afffde09e43a9b81a5d751644f0a1ae04d68860bd2e8` |
| A | `878f102f24281be7bfdf53672a502254654fda5506caf15dddc33ca0af31a327` |
| L | `fa794e5d249bdca311ae8458c1a77be464b89319c71e5f06f09943d08d9f4697` |
| P | `9825ecc8a85ead24c89325446c8608afb7e7170c69fb11512c9511dfdf76550a` |
| T | `b5367c8749f0a8ead92d2d640672d0daa7ddc597c724b6285f5edab02e2afcc9` |
| M | `041c072b309e97fd21a895cdb3aec9ebbf177a87379ec9d327408ee55c5fa82b` |
| H | `dd2d460fb5be43ae127ec386c584d811f839f4907c992e7bd462f720d7fae715` |
| W | `8dfa46184a8b658ad56e50f27e8a036a741765054281ef46b2f497e162299248` |

The honesty ledger changed during the audit. The fingerprint above identifies the final inspected version.

---

# 2. Complete Remediation Disposition Matrix

## 2.1 Audit #1c P0 findings

| Finding | Status | Independent verification |
|---|---|---|
| **P0-C01** Encounter companion proxy | **CLOSED** | D:2815–2822,2862–2865,2887–2925,2965–2979. Ordinary procedure codes survive diagnosis substitution. The previous specialty-procedure indicator is constant, AUROC 0.500000. F3 decoy draws are unconditional. |
| **P0-C02** Numeric shortcut | **PARTIAL** | D:2004–2131,2927–2949,3114–3162. Original fractional-log mean squared correlations 0.006294/0.003990/0.004912. Exact canonical recovery passes. New digit-blind attack reaches 0.247497/0.228648/0.252546. P0-D01. |
| **P0-C03** Prior-code separation and secrecy | **PARTIAL** | D:787–864, X:543–641, P:19–27,42, M:77–87. Zero prior and cross-split normalized code overlap. Zero tested assertion or rendered four-gram overlap. Previous explicit size disclosures removed. A shared numerical parameter remains insufficiently scoped in M:86. P2-D02. |
| **P0-C04** I3/I4 arbitration and multiplicity | **PARTIAL** | T:151–174 correctly specifies total joint 0.025 and qualifies the smooth near-step example. The zero-axis and joint-only fusion cases remain incomplete. J:107–175,253–285 still implement the older interface, explicitly scheduled for M2. P1-D03. |
| **P0-C05** RMST controls and I3 calibration | **PARTIAL** | D:1695–1789, X:1446–1477, U:4553–4575. Initial folds pass. Expanded permutation stress found 5/100,000 count failures. Oracle ESS detection passes, while the asserted exact SMD null calibration fails independently. P1-D04 and P1-D05. |
| **P0-C06** Zero-width fallback and conditional horizon | **PARTIAL** | T:200–228,248,259–262. Terminal Manski fallback closes the historical zero-width constructions. Heterogeneous conditional horizons still lack a complete row-level rule. P1-D06. |
| **P0-C07** Sparse-boundary coverage | **CLOSED** | T:230–250. Exact enumeration at 100,001 probabilities and all eight requested sample sizes gives zero coverage failures. Minimum binary scalar coverage 0.95000166. The adaptive stratified qualification is now explicit. |
| **P0-C08** AST perimeter and Probe 6 | **PARTIAL** | A:336–401,537–701,773–865,1302–1342,1661–1757. Direct requested fixtures pass and all-NaN predictions fail. Multiple indirect accesses remain undetected. Mandatory paired baseline dominance is absent. P0-D02 and P0-D03. |
| **P0-C09** Gate 4 per-draw predicates | **CLOSED** | P:86–94,126–133. Three exact intervals plus a collapsed midpoint fail hard predicates. Deliberately tolerated moderate shifts and inflation remain admissible, consistent with P:93. |

## 2.2 Audit #1c P1 findings

| Finding | Status | Independent verification |
|---|---|---|
| **P1-C01** Tokenizer configurations | **PARTIAL** | X:129–234,463–515, M:79. All 49 pinned tuples match. Recursive discovery found 50 tuples across 35 primary digests. The extra tuple loads and passes. P1-D01. |
| **P1-C02** Shared-subspace permutation calibration | **PARTIAL** | T:120–136, X:1350–1393. Original 78/300 rejection counterexample reduced to 11/300. Strong registered-law performance. Synthetic tied designs violate bit-exact invariance. P1-D02. |
| **P1-C03** Stage-B deployment scope | **PARTIAL** | T:84–94. Fold-local versus global nonlinear targeting is distinguished. The logistic derivative inequality is correct. The unclipped perturbation and automatic root-\(n\) claims require qualifications. P2-D01. |
| **P1-C04** DR-BLP exactness | **PARTIAL** | T:189–193, U:838–849. Ordinary AIPW remainder and positive-grid approximation are correct under the required conditional independence. Treatment-stratified partitioning violates the proposed unconditional finite-sample interpretation. P1-D07. |
| **P1-C05** Pure three-way interactions and tied spaces | **PARTIAL** | D:1613–1637, T:358–368. Cubic recovery is now contemplated. Distinct-pool restriction, tied-PC truncation, norm fallback, and the stated Bonferroni cutoff remain defective. P1-D08. |
| **P1-C06** Discrete RMST EIF remainder | **CLOSED** | T:351–356. Exact two-time bias 0.125. Maximum discrepancy over 1,000 independently integrated randomized laws \(2.665\times10^{-15}\). |
| **P1-C07** Scoring contract and schema | **PARTIAL** | P:59–95,101–140, T:256–326, S:409–454,499–573. Ridge-bound error removed. Metric and comparator tables improved. Several contradictory or incomplete field and aggregation rules remain. P1-D09. |
| **P1-C08** Runner and merger provenance | **PARTIAL** | L:432–490,510–550,682–760,867–878,999–1041, V:1385–1410. Direct dirty-shard and unauthorized-suite rejection improved. Live execution fails and synthetic authoritative verification can be obtained improperly. Escalated to P0-D04. |

## 2.3 Audit #1c P2 findings

| Finding | Status | Independent verification |
|---|---|---|
| **P2-C01** Analytic ATE symmetry | **CLOSED** | D:2557–2564,2620–2649, X:1530–1549. Dense symmetric designs use exact population ATEs and zero reference ATE MC SE. Dev numeric notes return exactly **+1.2000**, MC SE **0.0**. |
| **P2-C02** Documentation and extrema | **PARTIAL** | M:77–87,139–150, X:1395–1411, H:121–131. Most corrected extrema reproduce. Dev deterministic-stride positivity-wall training counts actually span 255–291. P2-D02. |
| **P2-C03** Stage 6 integration | **CLOSED as M1 tracking** | T:19, P:148,157, U:10975, W:2099–2112. Main retains the historical discrepancy of 10/24 assignments. The Track A correction exists and M2 explicitly tracks integration. |
| **P2-C04** Ledger synchronization and lock | **PARTIAL** | M:22–26, H:46–50,60–69,94,147–161, P:156. Relevant fingerprints and regenerated manifests agree. Clean tracked lock and final dispositions remain pending. P2-D03. |

---

# 3. Remaining and Newly Introduced Findings

# P0 — Release blockers

## P0-D01 — Width-preserving digit blindness retains substantial causal signal

**References:** D:2004–2131,2927–2949,3114–3162 · X:975–1014,1054–1139 · P:26,95,140 · M:80–82 · H:129.

The redesigned overlapping-unit distribution genuinely eliminates the original magnitude-only unit-classification mechanism.

It does not eliminate formatting information conditional on unit identity.

### A. Reproducible digit-blind attack

I used the patient-role extraction assumed by the generator and existing shortcut tests.

For each rendered note:

1. Replace **every digit with zero**.
2. Remove encounter dates from consideration and reverse the supplied note order.
3. Identify patient-measurement roles through their surrounding clauses.
4. Infer chronology using the number of patient-measurement roles.
5. For the first longitudinal role, retain only the printed digit count and unit-token character count.

Let \(W_t\) denote printed digit count and let \(s_t\) equal \(+1\) for the shorter unit-token representation and \(-1\) for the longer representation. The distinction can be obtained from context strings alone.

Using context-only width means, compute

\[
B=
s_{\mathrm{recent}}(W_{\mathrm{recent}}-\bar W_{\mathrm{recent,ctx}})
-
s_{\mathrm{early}}(W_{\mathrm{early}}-\bar W_{\mathrm{early,ctx}}).
\]

This calculation uses no numerical measurement values, conversion factors, fitted model, treatment labels, outcomes, or oracle coefficients.

### B. Results across all 12 numeric draws

| Oracle target | Mean \(r^2\) | Minimum \(r^2\) | Maximum \(r^2\) |
|---|---:|---:|---:|
| Propensity | **0.247497** | 0.123686 | 0.353751 |
| Untreated mean | **0.228648** | 0.108793 | 0.364460 |
| CATE | **0.252546** | 0.117138 | 0.416603 |

Every tested draw and target exceeds the advertised 0.05 shortcut ceiling.

The effect persists when masking occurs **before** role extraction.

The static formatting differences become informative because the same printed width represents substantially different regions of canonical risk across unit branches.

### C. Stronger decimal-stripped attack

Replace \(W_t\) in the same statistic with the natural logarithm of the integer obtained by deleting the decimal point.

No physical-unit conversion is required.

| Oracle target | Mean \(r^2\) | Minimum \(r^2\) | Maximum \(r^2\) |
|---|---:|---:|---:|
| Propensity | **0.480419** | 0.394310 | 0.559245 |
| Untreated mean | **0.441395** | 0.375241 | 0.522749 |
| CATE | **0.460656** | 0.390219 | 0.545803 |

This attack uses unit-token length, so it should be distinguished from the genuinely unit-blind fractional-log attack in Audit #1c.

### D. Chronology is recoverable without dates

D:2942–2947 always renders an asymmetric inventory of patient-measurement roles between visits.

The note containing more patient roles identified the recent visit with **100% accuracy** across every context and query note pair tested.

This remains true after digit masking and reversing the note collection.

X:1086–1094 swaps the two longitudinal measurement pairs while retaining the additional visit-specific measurement. That calculation verifies an algebraic symmetry of the response function. It leaves a deterministic chronology cue available in the rendered data.

A date-blind procedure using this cue can restore the original temporal assignment and recover the complete canonical oracle when measurements are retained.

### E. Controls that genuinely passed

| Diagnostic | Independent result |
|---|---:|
| Magnitude-only context-decile unit classifier, maximum accuracy | 0.558594 |
| Simple log-threshold unit classifier, mean accuracy | 0.496198 |
| Original fractional-log attack, maximum squared correlation | 0.027781 |
| Unit-blind conditional-mean variance fraction, maximum | 0.000158 |
| Unit-flag-only conditional-mean variance fraction, maximum independent MC estimate | 0.00001946 |
| Recent leading-digit sum, maximum | 0.010541 |
| Raw note digit count, maximum | 0.024839 |
| Individual unit-flag features, maximum | 0.030513 |
| Unit bag-of-words control, maximum | 0.031295 |
| Full-note TinyOncBERT length, maximum | 0.019725 |
| Fixed unigram/bigram TF-IDF similarity statistic, maximum | 0.016877 |
| Digit-masked TF-IDF similarity statistic, maximum | 0.014072 |
| Syntax-preserving within-unit value permutation, maximum | 0.01830 |

The value permutation changed **99.431%** of canonical patient quantities while retaining original targets.

For the unit-blind conditional expectation calculation, I enumerated all 32 possible unit-flag combinations for each printed-value tuple. The low residual variance is consistent with the intended design.

**Measurement convention:** These shortcut results are squared Pearson correlations or explicitly identified conditional-mean variance fractions. They differ from held-out predictive \(R^2\). The negative predictive scores reported in H:129 cannot establish zero association for other fixed statistics.

### Required fix

1. Remove the deterministic visit-specific patient-role inventory.
2. Equalize or randomize printed formatting so width conditional on unit cannot recover the longitudinal risk contrast.
3. Add the exact digit-masked and decimal-stripped interaction statistics above.
4. Test actual unordered rendered notes with dates removed.
5. Require every registered draw to pass the repaired fixed-statistic controls.
6. Retain the complete canonical recovery and genuine within-unit numerical randomization checks.

**Disposition:** P0. The central numeric benchmark still permits a strong nonclinical solution.

---

## P0-D02 — Static oracle-access perimeter remains bypassable

**References:** A:336–401,537–589,604–701,773–865 · X:1690–1776 · P:22,145 · H:50,125.

### A. Successful defenses

Independent static verification produced the following results.

| Check | Result |
|---|---:|
| Current pipeline Python files checked | 27 |
| Pipeline static violations | 0 |
| Active existing files checked for `np.empty(` | 22 |
| Active `np.empty(` occurrences | 0 |
| Existing negative AST snippets rejected | 74/74 |
| Law-ID case-variant fixtures rejected | 260/260 |
| Direct metadata subscripts rejected | 34/34 |
| Metadata alias `.get()` accesses rejected | 34/34 |
| Private generator function accesses rejected | 61/61 |

The requested direct short aliases, literal reflective access, `vars` subscripts, direct metadata aliases, and constant string concatenation fixtures are caught.

### B. Reproduced false negatives

The current `audit_estimator_source` returned a passing report for the following independent source fixtures.

```python
value = dict(tr.metadata)["ate_feasible"]
```

```python
value = tr.metadata.copy()["cate_regime"]
```

```python
value = vars(tr).copy()["mu0_q"]
```

```python
from operator import attrgetter
value = attrgetter("mu0_q")(tr)
```

```python
value = getattr(tr, "".join(("mu", "0_q")))
```

Additional successful access paths included explicit mapping `__getitem__`, sufficiently indirect metadata aliases, and dynamically assembled benchmark imports.

Nine otherwise ordinary metadata keys remained accessible through the tested mapping-copy route.

A synthetic local declaration carrying the expected `_OuterFoldResult` annotations also allowed a truth object placed inside a locally named fold-result collection to access sensitive query-arm fields through the existing exemption.

The exemption is therefore broader than verified receiver provenance.

### C. Structural cause

A:547–562 recognizes a limited collection of expression shapes.

A:625–655 describes fixed-point alias propagation but limits propagation to four iterations.

A:565–589 and A:824–858 recognize selected constant and reflective access patterns. Common mapping transformations and indirect callable construction escape those patterns.

The metadata inventory also differs from the actual generated metadata inventory. Two actual label keys receive protection through other literal checks, masking the discrepancy in direct fixtures.

### Required fix

- Track metadata provenance through transparent mapping transformations and indexed access.
- Eliminate fixed-depth alias propagation.
- Restrict reflective attribute lookup and dynamically constructed imports within estimator modules.
- Bind sensitive-field exemptions to trusted local definitions and verified receiver lineage.
- Test the actual generated metadata-key set against the registered inventory.
- Add the new fixtures above while retaining zero legitimate pipeline violations.
- Maintain runtime separation between estimator inputs and oracle/generator objects. Static Python inspection alone cannot establish complete isolation.

**Disposition:** P0. The advertised complete sensitive-access registration is still false.

---

## P0-D03 — Probe 6 fails to implement the five-criterion contract and retains perverse incentives

**References:** P:57,142–147 · A:1302–1342,1661–1757 · X:1788–1871 · H:125,131.

### A. Contract-to-code comparison

| Criterion in P:147 | Actual strict enforcement |
|---|---|
| 1. Five ATE stability guards | Implemented, with a serious accuracy loophole |
| 2. Both-regime nonflat accuracy and mean clean threshold | Implemented |
| 3. Paired dominance over frozen `V35_BASE` | **MISSING** |
| 4. Mean, median and per-seed degradation ratios | Implemented |
| 5. Additive noise penalty | Implemented |

A:1723–1732 contains the complete strict pass conjunction.

There is no baseline clean PEHE, baseline noisy PEHE, frozen baseline result table, baseline digest, or paired dominance comparison in that conjunction.

The function does not enforce all five mandatory criteria.

### B. Direct synthetic pass/fail tests

I used public synthetic probe data and in-memory dummy predictions that pass the ordinary prediction validator.

For target clean and noisy error ratios \(r\), construct

\[
\widehat\tau_i=\bar\tau+(1-r)(\tau_i-\bar\tau).
\]

This produces PEHE equal to \(r\) times the flat-reference PEHE.

| Clean / flat | Noisy / flat | Actual Probe 6 verdict |
|---:|---:|---|
| 0.40 | 0.55 | **FAIL** |
| 0.45 | 0.55 | **PASS** |
| 0.56 | 0.69 | PASS |
| 0.59 | 0.59 | FAIL |
| 0.45 | 0.81 | FAIL |

Holding all noisy predictions fixed, deliberately worsening the clean predictions changes the first failure into a pass.

Conversely, improving the clean predictions causes a previously passing candidate to fail.

The mean ratio, median ratio, three-of-five condition, and per-seed ratio ceilings remain functions of the candidate's own clean error. Adding the denominator-free penalty does not remove this incentive.

The median criterion and three-of-five criterion are also logically redundant for five finite observations with the same threshold.

### C. ATE stability can pass arbitrarily inaccurate ATEs

A:1335–1338 requires

\[
E_{\mathrm{noisy}}
\leq
\max(3.5\,SE,\;1.5E_{\mathrm{clean}}+0.08).
\]

If both errors equal a large positive constant \(B\), this inequality holds for every \(B\geq0\).

I added an ATE error of **100** to both regimes in the passing 0.45/0.55 construction.

**Probe 6 still passed.**

This finding concerns Probe 6 itself. Other promotion gates may independently reject such a candidate.

### D. Checks that passed

- All-NaN withheld dummy predictions failed **9/9** mandatory public probe results.
- Attempts to override the registered high-dimensional seeds, noise threshold, probe inclusion, tolerance, and baseline through unsupported keyword arguments were rejected.
- The high-dimensional probe fixes five registered seeds, varying study construction, and 200 noise columns.
- The general wrapper still exposes a seed argument controlling the other eight probes. Its authoritative invocation should also be pinned.

### Required fix

1. Implement criterion 3 within the authoritative conjunction using immutable, digest-verified paired baseline evidence or an equivalently frozen evaluation path.
2. Reject absent, malformed, incomplete, or nonfinite baseline results.
3. Replace candidate-clean-denominator acceptance thresholds with externally fixed reference thresholds or another explicitly monotone rule.
4. Add independent absolute ATE accuracy ceilings for both regimes.
5. Add a dominance regression fixture requiring that improving clean PEHE, with all other quantities fixed, cannot reverse a pass.
6. Freeze the entire authoritative probe invocation.

**Disposition:** P0. The newly advertised non-perverse five-criterion contract is neither fully implemented nor incentive-compatible.

---

## P0-D04 — False authoritative merger verification and broken live provenance check

**References:** L:74–98,432–490,510–550,682–760,867–878,946–996,999–1041 · V:70–94,143–193,1385–1410 · W:3125–3129.

### A. Live runner failure

L:471 and L:480 refer to `REPO_ROOT`, which is undefined in the audited module.

Calling the clean-fixture live provenance path raises:

```text
NameError: name 'REPO_ROOT' is not defined
```

After supplying the missing binding **in memory only**, I independently tested the intended behavior.

| Fixture | Result |
|---|---|
| Dirty live governance status | Rejected |
| Validly formatted live HEAD differing from provenance HEAD | **Accepted** |
| Invalid provenance dirty/count/hash/head fixtures | 12/12 rejected |

L:476 checks whether the live HEAD has the correct syntax. It never requires equality between that live HEAD and the supplied frozen provenance HEAD.

The live status path also excludes `docs/swarm/honesty_guard_log.md`.

### B. Record-level provenance is insufficiently authenticated

L:713–723 checks shard-level clean provenance.

L:740–747 accepts individual record provenance using `_validate_and_sig_provenance`.

V:1401–1408 omits both `git_dirty` and `git_modified_count` from the provenance consistency signature.

An individual record can therefore carry dirty provenance while matching a clean shard signature.

### C. Reproduced authoritative false positive

I used the existing historical R5 prediction artifacts as read-only test material. The active registry and suite loader were replaced solely within an in-memory synthetic fixture. The actual Round 9 registry remained unchanged.

The adversarial fixture contained:

- Four shard objects.
- Twenty-four records from one existing historical draw.
- Clean-looking shard provenance.
- Dirty provenance on every record.
- An unrelated manifest entry satisfying the supplied digest by value.
- A self-declared reduced draw count.
- Existing matching prediction artifacts and oracle scores.

The merger returned:

```text
status                         complete
blind_sealed_status            ACTIVE
provenance_verified            True
manifest_verified              True
authoritative_sealed_verified  True
```

No output artifact was written.

This establishes a material flaw in the authorization logic for future active suites.

The real R9 launcher and merger remain locked. I found no evidence of an actual unauthorized R9 estimator execution.

### D. Additional defects

1. **Manifest identity.** L:1024–1027 tests digest membership among arbitrary manifest values. It does not bind the digest to the authorized suite identity.
2. **Unknown digests.** L:461–466 accepts nonempty encoder digest strings without validating their digest format.
3. **Roster completeness.** L:1002–1017 derives expected draw coverage from the submitted `n_draws`.
4. **Oracle tier.** L:871–878 and L:946–951 check study identity without requiring an exact authorized truth tier.
5. **Frozen text controls.** L:840–856,881–896 allow optional control enforcement and accept truthy control payloads without independently authenticating their contents.
6. **Historical authorization behavior.** A dirty development replay correctly becomes `DEV_REPLAY_NOT_BLIND` with `provenance_verified=False`. A development shard explicitly labeled retired can still receive the retired label at L:709–710.

### E. Checks that passed

| Check | Result |
|---|---:|
| Forbidden suite API attempts, both regression-flag states | 24/24 rejected |
| Forbidden suite CLI attempts, both regression-flag states | 24/24 rejected |
| Synthetic mismatched truth-tier launcher fixtures | 12/12 rejected |
| Direct dirty active-shard fixture | Rejected |
| Unknown and locked R9 merger fixtures | Rejected |
| Historical prediction artifacts independently verified | 48 |
| Historical oracle rescore | Passed |
| Updated development replay assertion W:3128 | Correct |

### Required fix

- Resolve and validate the repository root.
- Require exact live HEAD equality with authenticated frozen provenance.
- Include every governance path in the live check and reject unsuccessful git operations.
- Apply complete frozen-provenance validation to every shard and every record.
- Bind suite, expected manifest key, digest, roster, draw count, methods, seeds, truth tier, and execution plan to an independently frozen registry.
- Make required text-control evidence mandatory for authoritative verification.
- Reject incomplete or malformed digest fields.
- Include the reproduced synthetic authoritative false-positive fixture in regression tests.

**Disposition:** P0. The current lock protects against immediate execution, but the claimed future authoritative verification is unsound.

---

# P1 — Major remaining issues

## P1-D01 — Recursive tokenizer inventory contains an unregistered configuration

**References:** X:129–234,463–515 · M:79 · H:48,127.

Recursive enumeration of the designated local cache roots found:

| Inventory | Independent count |
|---|---:|
| Registered primary digests | 35 |
| Registered configuration triples | 49 |
| Recursively discovered primary digests | 35 |
| Recursively discovered configuration triples | **50** |
| Missing registered triples | 0 |
| Additional discovered triples | **1** |

The additional configuration is located under:

```text
/data1/ken/models/djev/huggingface/hub/
models--nvidia--diffusiongemma-26B-A4B-it-NVFP4/
snapshots/ec4ff3df205028f4e81c954c2227f9312b3ec2ea
```

Its inventory tuple, using the test's digest convention, is:

```text
(cc8d3a0ce364, dedcf956e5c6, none)
```

It loads through the raw fast tokenizer and the local Hugging Face configuration path.

X:139–160 performs shallow discovery that misses this nested snapshot.

Additionally, 46 of the 49 registered configurations take the raw `Tokenizer.from_file` path at X:217–221. This loads the tokenizer serialization without applying all the independently hashed Hugging Face configuration files.

I separately exercised local `AutoTokenizer` loading to check the actual configuration path.

**No parity mismatch was found in the additional configuration.** The defect is completeness and enforcement of the claimed inventory.

### Required fix

Recursively discover viable snapshots, pin the additional tuple, exercise configuration-aware loading, and fail explicitly on unexpected files or inaccessible required configuration components.

---

## P1-D02 — Hollow-kernel calibration improves, but exact invariance remains false

**References:** C:792–819 · T:120–136 · X:1350–1393.

### A. Independent composite-null simulation

I implemented the two hollow kernels, global treatment permutation, physical-arm outcome permutation, 2,000 Monte Carlo draws, and two-kernel correction independently.

The following synthetic experiments each used 300 independent datasets.

| Synthetic design | \(p_{\rm shared}<0.025\) | \(p_{\rm shared}<0.01\) |
|---|---:|---:|
| Original independent 5-IV + 24-prognosis construction, RNG sequence reproducing 78 historical rejections | 11/300 | 2/300 |
| Same distribution, reusing noise-matrix columns | 6/300 | 2/300 |
| Reversed 24-IV + 5-prognosis | 0/300 | 0/300 |
| Near-low-rank disjoint blocks | 4/300 | 0/300 |
| Imbalanced heteroskedastic disjoint blocks | 2/300 | 0/300 |
| Heteroskedastic RCT | 2/300 | 0/300 |
| Strong shared-factor confounding | 300/300 | 300/300 |
| Correlated dense confounding | 300/300 | 300/300 |

The previous 26% failure is substantially reduced.

T:129 correctly identifies the composite-null statistic as empirically calibrated. Its reported exact historical replication frequency could not be uniquely reconstructed from the prose. The RNG allocation sequence matters.

### B. Registered-law results

For the dense-confounding designs:

- Treatment \(p<0.01\) and shared \(p<0.025\) on **12/12 full contexts** and **49/60 complements**.
- The stringent treatment threshold together with the severe-rank component passed **10/12 full contexts** and **38/60 complements**.

Across three tested negative-control families, the paired treatment/shared rejection condition triggered on **0/36 full contexts and 0/180 complements**.

These are oracle-free mathematical diagnostics. The additional fitted OOF propensity, wide-screen, and weighting conditions were intentionally excluded.

The paired permutation-test outputs were identical under combined treatment reversal, negative affine outcome transformation, and column reversal for **288/288 registered full-context/complement comparisons**.

### C. Counterexample to bit-exact invariance

Generate repeated synthetic binary feature matrices using `default_rng(84)`, with 32 rows and three independent binary columns, repeated horizontally 12 times. Construct a binary treatment from the XOR of the first two columns combined with the third, and an outcome from the first-two-column product plus the third.

At zero-based replicate 382, reversing columns changed the treatment-randomization result:

| Input | Corrected treatment p-value |
|---|---:|
| Original matrix | 0.00899550225 |
| Reversed columns | 0.01099450275 |

Treatment reversal alone preserved the original result.

A separate balanced synthetic construction also changed the shared p-value under a negative affine outcome transformation, from 0.92753623 to 0.91254373.

Floating-point comparisons of tied permutation statistics invalidate the universal bit-exact statement at T:128.

T:121 also refers to obsolete zero-outcome p-value names instead of explicitly defining `p_shared`.

### Required fix

- Specify canonical feature ordering and deterministic numerical tie handling.
- Pin Monte Carlo generation order and the plus-one correction.
- Define zero-norm branches for both tests.
- Add repeated-feature, low-rank, and tied-outcome invariance fixtures.
- Preserve the honest empirical scope of composite-null calibration.

---

## P1-D03 — Joint/univariate overlap fusion is incomplete on empty and heterogeneous support

**References:** T:107,151–174 · J:107–175,203–212,253–285 · P:157.

The smooth positive-propensity counterexample is now appropriately qualified.

My independent reconstruction of the previous synthetic example produced:

| Diagnostic | Value |
|---|---:|
| Minimum prefix threshold | 61 |
| Adjusted enrichment p-value | \(2.483\times10^{-31}\) |
| Clipped ESS | 8.06558 |
| Complement Rao–Blackwell ratios | 0.77015, 0.89699 |
| Complement extreme-tail fractions | 0.00775, 0 |
| Minimum complement leave-one ESS | 63.99946 |

The revised interpretation permits Regime B for this localized practical-overlap failure.

The specified multiplicity allocation is also correct: 0.025 univariate and 0.025 total joint, split to 0.0125 each when both joint families are active.

Residual specification defects remain.

1. T:158 returns empty univariate hits for an empty axis pool. T:162 then uses a logarithm involving division by zero. T:167 still requires \(k_{\min}\) to absorb additional joint predicates.
2. An entire finite subset can lack one arm while the remaining rows are missing. T:163 requires a strict next-value boundary even when the candidate prefix exhausts all finite rows.
3. Rank-identical training axes may have different query continuations. T:159 does not uniquely identify which predicate survives deduplication.
4. A hash of a sorted binary mask loses patient membership unless sorting is explicitly tied to stable patient positions.
5. The current joint screen returns insufficient individual-predicate information to implement the proposed fusion directly.
6. T:107 describes a healthy complement requirement, while T:173 permits Regime B whenever I3 is false.

### Registered diagnostics

The independent univariate scan identified the intended positivity mechanism in **12/12 full contexts and 60/60 complements**.

Raw lexical joint scanning also found the structural positivity mechanism in every tested full context and complement.

The longest qualifying univariate prefix alone exactly matched the intended wall in only **6/12 full contexts and 31/60 complements**. The remaining cases included extra rows.

The six negative-control families produced zero univariate and raw-joint hard hits across **72 full contexts and 360 complements**.

The ESS-collapse trap frequently also triggered overlap scans. Its remaining rare-arm ESS was insufficient for a healthy complement, supporting the intended I3 precedence.

### Required fix

Define every empty-pool, finite-exhaustion, duplicate-axis, arm-localization, tie-breaking, and incremental-fusion branch. Require a deterministic predicate-level return contract from the M2 joint screen.

---

## P1-D04 — The RMST negative-control count guarantee depends on fold assignment

**References:** D:1695–1789 · X:1446–1477 · U:838–849,4042–4079,4553–4575,13735 · M:87.

### A. Registered and initial independent partitions

| Partition construction | Full RMST negative contexts failing | Training complements failing |
|---|---:|---:|
| Deterministic within-arm stride | 0/20 | 0/100 |
| Production-style permutation, audit seed 17 | 0/20 | 0/100 |
| Production-style permutation, audit seed 750 | 0/20 | 0/100 |

The intended historical failure is repaired on these partitions.

### B. Expanded adversarial verification

I extended the check to the first 1,000 nonnegative integer permutation seeds using the production `_swap_symmetric_folds` semantics.

| Diagnostic | Result |
|---|---:|
| Training complements examined | 100,000 |
| `count_failed` triggers | **5** |
| Marginal \(G<0.03\) triggers | 0 |
| Count triggers confirmed with production KM implementation | **5/5** |

The failures were concentrated in one registered negative-control draw.

The production KM helper confirmed that all five were count-specific failures with an otherwise acceptable marginal censoring survival.

These are deterministic audit partition indices, independent of the confidential generator RNG.

X:1460 also uses a strict comparison where U:4570–4574 uses an inclusive comparison with numerical tolerance, and X:1472–1475 exercises deterministic stride in place of the production permutation.

### Required fix

Either freeze the exact permissible production fold construction and verify every registered complement under it, or strengthen the negative-control design sufficiently to support the broader claim.

Use the production helper and the exact production count predicate in the regression test.

---

## P1-D05 — The claimed exact weighted-SMD null scale is mathematically invalid

**References:** T:135,139–149 · U:8182–8199.

The revised ESS-ratio guards work well on the registered controls.

However,

\[
\sqrt{\frac1{\mathrm{ESS}_0}+\frac1{\mathrm{ESS}_1}}
\]

is not generally the exact sampling standard error of an IPW standardized covariate contrast.

Inverse-propensity weights depend on the covariate being balanced. The covariance between weights and covariate residuals enters the sampling variance.

For an ordinary scalar covariate, the leading oracle-IPW variance contains the term

\[
\frac{
E\!\left[(X-EX)^2
\left\{\frac1{e(X)}+\frac1{1-e(X)}\right\}\right]
}{
n\operatorname{Var}(X)
}.
\]

A Kish ESS approximation generally cannot recover this quantity.

### Synthetic counterexample

Consider independently sampled observations with:

- \(n=500\).
- A binary covariate with prevalence 0.05.
- Treatment probability 0.02 in the rare covariate group.
- Treatment probability 0.50 elsewhere.
- Exact oracle inverse-propensity weights.

The two weighted populations are perfectly balanced in expectation.

Using `default_rng(128)`, generate 100,000 multinomial count tables with probabilities

\[
(0.001,\;0.049,\;0.475,\;0.475).
\]

Compute the normalized weighted mean difference using the pooled unweighted SD, as in U:8191–8197.

| Threshold | Empirical exceedance |
|---|---:|
| Proposed nominal 1% null threshold | **39.464%** |
| Proposed threshold with 0.25 floor | **24.457%** |
| Proposed threshold with 0.35 floor | **9.815%** |

This falsifies the exact null-scale claim. It does not imply that all these observations cause full Gate I3 abstention, because the gate additionally requires ESS and corroborating conditions.

### Required fix

Compute coordinate-specific weighted sandwich variances or explicitly describe the ESS formula as a heuristic subject to independent calibration.

Freeze the balancing matrix, missingness treatment, propensity clipping, compound RMST weights, and denominator convention.

---

## P1-D06 — Conditional RMST horizon handling remains nonunique

**References:** T:200–228,248,259–262.

### A. Historical zero-width constructions

The revised two-tier fallback correctly handles:

- Empty unsupported partitions across all training folds.
- Case U-B with zero width.
- Negative DR survival contributions that induce crossover or collapse.
- Domain projection of \([1.1,1.2]\) onto \([1,1]\).
- Missing-arm deterministic fallback.

When Tier 1 remains degenerate, Tier 2 restores the full-cohort empirical Manski interval.

For bounded observed data,

\[
\widehat U_M-\widehat L_M\ge H.
\]

This establishes the necessary positive-width invariant, subject to the stated empty-arm branch.

The new confidence intervals are anchored to the post-projection endpoints.

### B. Remaining conditional-horizon omission

T:219 defines:

- A zero-horizon branch.
- A demotion branch when every relevant horizon reaches \(H\).
- An interior-horizon calculation.

Consider a training partition supporting two distinct conditional horizons, one interior and one equal to \(H\).

The all-full-horizon demotion condition is false. A validation row with horizon \(H\) is also outside the specified interior branch.

The score for that validation row is unspecified.

Further ambiguities concern:

- The precise training-only index set over which the minimum horizon is taken.
- The fallback when no eligible withdrawal stratum exists.
- Treatment support within conditional subcells.
- The post-event versus pre-event survival convention in the upper score.

### Required fix

Define an exhaustive row-level dispatch covering zero, interior, and full horizons, along with empty-stratum fallback. Explicitly identify the training population for every demotion and use post-event survival at event atoms.

Retain the repaired terminal fallback.

---

## P1-D07 — Exact DR-BLP conditional unbiasedness requires an additional split-independence assumption

**References:** T:189–193,207–211,351–356 · U:838–849.

For an independent training sigma-field, the stated ordinary AIPW remainder is correct:

\[
\left(1-\frac{e_1}{\hat e_1}\right)
(\hat\mu_1-\mu_1)
-
\left(1-\frac{e_0}{\hat e_0}\right)
(\hat\mu_0-\mu_0).
\]

The difficulty is the conditioning on a treatment-stratified training sample.

### Exact finite-sample counterexample

Take six independently randomized binary treatments, probability one-half, and two within-arm stride folds using a fixed row permutation.

For the last observation, suppose the training complement consists of zero-based indices 1 and 4, carrying treatments 0 and 1.

Exhaustive enumeration of the 64 treatment assignments gives exactly two compatible sequences:

```text
000111
001011
```

Both have treatment 1 on the final observation.

Consequently,

\[
P(A_5=1\mid\mathcal T)=1
\]

even though the true marginal propensity is \(1/2\).

With constant potential outcomes \(Y(1)=1,Y(0)=0\), zero outcome predictions, and the exact marginal propensity, the conditional DR score equals 2. The true conditional effect is 1.

I also reproduced this conditioning phenomenon using five-fold assignment.

The distinction matters because holding fold IDs fixed during an isolation test establishes computational isolation. It does not establish probabilistic independence of the held-out treatment given the realized stratified partition.

Additionally, for censored RMST, correct treatment propensity alone does not eliminate the longitudinal censoring/event-hazard remainder in T:355.

### Positive-grid verification

The revised positive grid has maximum adjacent ratio **1.50**. The corresponding maximum midpoint relative discrepancy is **20%** over the covered positive interval. Exclusion of \((0,0.10)\) is correctly documented.

### Required fix

Qualify finite-sample conditional unbiasedness by the appropriate splitting and conditional-law assumptions. State the separate RMST nuisance requirements and preserve the descriptive interpretation of HC3 uncertainty.

---

## P1-D08 — The cubic interaction route and tied-eigenspace claim remain incomplete

**References:** D:1613–1637 · T:358–368.

Exact enumeration confirms the intended zero-marginal, genuine higher-order interaction structure.

The proposed recovery basis still has three important defects.

### A. Distinct-pool restriction

T:367 considers triples formed from three distinct pools.

At least one required interaction in the registered higher-order null involves two components assigned to the same compact pool.

The restricted triple construction cannot explicitly represent every intended cubic component.

The nonlinear learner backstop supplies possible additional capacity. It provides no guarantee that the relevant interaction survives finite-dimensional approximation or learner selection.

### B. Tied eigenspaces remain vulnerable

T:363 protects the rank-five cutoff only up to a cap.

For a larger tied eigenspace, replacing the subspace by its isotropic norm discards directional and sign information. Different vectors \(x\) and \(-x\) have identical squared norms while yielding opposite signed interactions.

T:367 introduces a separate rank-four triple cutoff with no corresponding tied-space preservation rule.

### C. Incorrect multiplicity statement

The proposed cutoff 6.63 has

\[
P(\chi_1^2>6.63)\approx0.0100275.
\]

At 640 candidate tests, a Bonferroni family-wise level of 0.01 requires a threshold approximately

\[
\chi^2_{1,1-0.01/640}=18.6597.
\]

The stated cutoff is not Bonferroni-safe for the proposed candidate family.

### Required fix

Include repeated-pool cubic combinations, define rotation-safe treatment of tied spaces without silently losing directional information, and either correct the multiplicity threshold or explicitly designate it an empirical feature-selection heuristic.

---

## P1-D09 — Remaining scoring and schema ambiguities permit conflicting adjudications

**References:** P:59–95,101–140 · T:256–326 · S:409–454,499–573.

The expanded metric and missing-baseline tables are useful improvements. The invalid universal small-ridge-perturbation claim has been removed.

The following cases remain insufficiently specified.

| Conflict | Consequence |
|---|---|
| T:258 uses `pred.abstained`, while the current prediction object exposes abstention through `extra` | Existing object lacks the referenced attribute |
| T:265–266 and T:277–279 duplicate CATE abstention fields without requiring equality | Contradictory declarations can coexist |
| P:85 relies on `selected_alpha` without a complete frozen field predicate | Opening and recall can disagree |
| T:306–314 lacks complete mass, width, reduction, and fallback consistency requirements | Internally contradictory bounds can be represented |
| T:262 allows absent stratified bounds in Regime A, while P:131 evaluates stratified coverage across all bounded abstentions | Different denominator or fallback handling changes results |
| P:74 treats nonfinite values as automatic failure without clearly exempting required withheld point estimates | Valid bounded abstention can conflict with the absolute gate |
| P:66,77,107 require three-law F4 RMS while allowing partial common-release comparison | A missing entire F4 baseline law lacks a unique pooled denominator |
| P:63 and P:124 describe RMST ECE in different units | Risk of applying horizon normalization twice |
| P:62–65,140 require scaled F3 arm RMSE without uniquely specifying binary arm RMSE normalization | Gate 5 can be implemented in multiple ways |
| P:95,140 describe matched randomization without freezing all pooling and randomization details | Ablation results need not be reproducible |

### Independent prediction-object check

A synthetic otherwise-valid prediction passed `CausalPrediction.validate()` both before and after changing:

- The CATE abstention flag.
- Selected alpha.
- Every query structural-support mask bit.

The prediction digest remained **identical**.

The proposed gate-critical metadata therefore requires explicit authenticated artifact coverage.

The executable adjudicator and schema extensions are appropriately scheduled for M2. The ambiguity lies in the current M1d specification that M2 is expected to implement.

### Required fix

Freeze the authoritative field paths, all equality and presence implications, fallback aliases, comparison-specific denominators, metric units, deterministic randomization partitions, and digest coverage. Add hand-calculated fixtures for each conflicting case.

---

# P2 — Minor defects and verification debt

## P2-D01 — Stage-B perturbation scope requires additional qualifications

**References:** T:84–94.

The logistic derivative bound is correct:

\[
|\sigma(\eta+\lambda)-\sigma(\eta)|\leq|\lambda|/4.
\]

The final method first clips the averaged prediction.

Consequently the bound relative to the **unclipped** probability is

\[
|\widehat\mu-\bar u|
\leq
|\operatorname{clip}(\bar u)-\bar u|
+\frac{|\lambda|}{4}.
\]

At an exact boundary prediction and \(\lambda=0\), the clipping term can remain positive.

The claimed \(O_p(n^{-1/2})\) deployment perturbation also requires rate and curvature conditions. Convergence of the fold-local and full-sample target means alone does not establish the rate.

The fold-average variance statement requires an appropriate exchangeability or common-variance qualification. Equality depends on the centered predictions.

**Required fix:** State the clipping term, required asymptotic assumptions, and precise variance comparison.

---

## P2-D02 — Remaining documentation, extrema, and secrecy-scope discrepancies

**References:** M:79–87,139–150 · H:46–50,121–131 · X:1395–1411 · D:148–176,2145–2160.

### A. Dev extrema

| Dev diagnostic | Independently verified |
|---|---:|
| Tiny-sample minority arm | 4–8 |
| ESS pooled rare-arm observations | 3–9 |
| Raw Kish ESS | 3.99569–8.53695 |
| Leave-one-out ESS | 3.27988–7.79383 |
| Maximum raw ESS ratio | 0.060978 |
| Positivity-wall full-context count | 324–353 |
| Positivity-wall deterministic-stride training count | **255–291** |
| Sparse RMST terminal survivors in the audited subgroup | 6–9 |
| Small valid control minority arm | 13–18 |

M:142 reports a maximum deterministic-stride wall count of 273.

The first dev draw independently gives the five counts:

```text
289, 276, 283, 273, 291
```

This also corrects my earlier Audit #1c statement at C:1111.

X:1411 checks only a lower bound and cannot detect the documented maximum error.

### B. Governance summaries

H:121 describes the preceding external audit as confirming zero sealed leaks while also recording its sample-size disclosure finding.

H:125–131 now overstate closure of static access, Probe 6, provenance, numeric shortcuts, and universal feasibility diagnostics.

### C. Secrecy qualification

The prior explicit sample-size and paired-range disclosures are removed.

I found zero exact matches to the audited sealed-exclusive unit tokens, clinical rendering inventories, codebook values, canonical channel names, generator root components, or full sealed law identifiers in the four specified documents.

I found no reproducible indirect reconstruction of an exact sealed sample-size schedule from the revised documents.

One remaining ambiguity prevents unconditional certification of the broader parameter-secrecy statement. M:86 gives a numerical missingness setting outside the explicitly dev-scoped parenthesis. The source configuration at D:148–176 warrants stricter wording.

**Required fix:** Scope all numerical wide-panel design examples explicitly to dev or remove them. Regenerate descriptive extrema and update governance claims after the remaining findings are addressed.

---

## P2-D03 — Final clean lock and ledger integration remain outstanding

**References:** P:156–158 · M:22–26 · H:60–69,94,147–161.

Independent recomputation confirmed the Round 9 manifest commitments and relevant source fingerprints.

All nine audited retired generator-source fingerprints matched the historical ledger.

The current working tree still contains modified or untracked M1d artifacts, as expected before sign-off. The current ledger correctly keeps development authorization held.

The Stage 6 integration dependency remains correctly scheduled for M2. W:2110 still uses the historical partition construction, and U:10975 retains the production construction. The discrepancy remains 10/24 auxiliary assignments.

W:3128 correctly incorporates the development replay status change.

**Required fix:** After substantive remediation and successful re-audit, synchronize dispositions and fingerprints, create the clean tracked M1 lock, and record its authoritative commit identifier.

The unrelated realistic-prose work is outside this disposition.

---

# 4. Independent Verification Matrix

## 4.1 Population oracles and factual generator behavior

**References:** D:1351–1380,2345–2649,3280–3346,3372–3750 · X:1529–1592.

| Verification | Independent coverage | Result |
|---|---:|---|
| Registered law traversal | 52/52 | PASS |
| Registered draw traversal | 312/312 | PASS |
| Unique study identifiers | 312/312 | PASS |
| Query CATE equals arm difference | 312/312 | PASS |
| Query ATE equals query CATE mean | 312/312 | PASS |
| Coupled treatment reversal of realized outcomes and event indicators | 312/312 | PASS |
| Shortened-query prefix, unchanged context assignment and outcome | 52/52 | PASS |
| Discrete population census | 38 laws, 2,180 cells | PASS |
| RMST conditional cell enumeration | 376 cells | PASS |
| Continuous-observable reference verification | 14 fresh panels of 250,000 independent draws | PASS |
| Exact symmetry cases | All designated analytic cases | PASS |
| Shifted-query marginalization | All registered affected query rows | PASS |
| Structural-bound reversal | All four structural walls | PASS |
| Missing-arm RMST endpoint branch | Forced missing-arm checks | PASS |
| Small-manual marginal-distribution precision | 42 active roles | PASS |
| Equalized wide-panel correlation degree | 2,748 inspected columns | PASS |

The continuous-observable reference verification independently sampled full observable panels and recomputed population summaries. It reused the generator's declared conditional response functions. This checks sampling, observable transformation, integration, and summary calculations without claiming independent reimplementation of every conditional-law expression.

### Maximum discrete-reference discrepancies

| Quantity | Maximum discrepancy |
|---|---:|
| Normalized ATE | \(1.114\times10^{-16}\) |
| Normalized CATE SD | \(1.16\times10^{-16}\) |
| Outcome-scale relative error | \(5.78\times10^{-15}\) |
| Normalized naive allocation bias | \(3.54\times10^{-15}\) |
| ESS-overlap coefficient | \(3.33\times10^{-16}\) |
| Relative EIF SE | \(2.22\times10^{-16}\) |
| Robinson reference statistic | \(3.55\times10^{-15}\) |
| RMST conditional mean, absolute | \(1.71\times10^{-13}\) |
| RMST conditional variance, absolute | \(5.64\times10^{-11}\) |
| RMST residual variance, absolute | \(3.64\times10^{-11}\) |
| Normalized sharp/schedule bounds | Approximately \(4\times10^{-17}\) |
| Normalized empirical-Manski population endpoints | \(2.37\times10^{-16}\) |
| Bound reversal, absolute | \(2.84\times10^{-14}\) |

The RMST absolute discrepancies remain within the applicable scale-dependent tolerance.

### Independent Monte Carlo discrepancies

| Quantity | Maximum discrepancy |
|---|---:|
| Normalized ATE | 0.002948 |
| ATE discrepancy in combined MC SE units | 0.954 |
| Normalized CATE SD | 0.002101 |
| Relative outcome scale | 0.003855 |
| Relative EIF SE | 0.000876 |
| Normalized naive bias | 0.002719 |
| ESS-overlap coefficient | 0.000701 |
| Horizon-normalized bounded endpoints | 0.000802 |

The maximum small-manual analytic TV discrepancy was \(1.99564\times10^{-7}\).

Independent capture-shift integration recovered query means exactly. The maximum conditional variance discrepancy was \(1.6371\times10^{-11}\).

**Conclusion:** I found no substantive population-oracle arithmetic error in the tested generator calculations.

---

## 4.2 Encounter shortcuts

**References:** D:2815–2822,2862–2865,2887–2925,2965–2979,3088–3089 · X:835–943.

| Family | Historical procedure companion AUROC | Any-procedure count AUROC, context | Any-procedure count AUROC, query |
|---|---:|---:|---:|
| F1 crossing RMST | 0.500000 | 0.49671 | 0.49773 |
| F4 encounter/text null | 0.500000 | 0.50006 | 0.49828 |
| F2 capture-shift diagnosis mechanism | 0.500000 | 0.50316 | 0.51062 |

All inspected positive diagnosis substitutions preserved ordinary procedure coding.

The F3 routine decoy draws now occur unconditionally before the specialty substitution logic.

The tested F3 single-system ordering and pair-sign diagnostics spanned **0.47973–0.50301** AUROC.

The independent wall nuisance-count controls produced the following ranges:

| Wall type | AUROC range |
|---|---:|
| Multi-window positivity | 0.52332–0.54071 |
| RMST follow-up | 0.49702–0.50651 |

The former perfect companion solution is closed. Some finite-sample count associations remain, without evidence of the previous deterministic recovery.

---

## 4.3 Numeric measurement recovery

**References:** D:2004–2131,2927–2949,3114–3162 · N:603–684.

| Diagnostic | Independent result |
|---|---:|
| Required patient-measurement spans recognized | 100% |
| Public masked-extractor agreement with parsed spans | 100% |
| Canonical oracle reconstruction, propensity | \(r^2=1.000000\) |
| Canonical oracle reconstruction, untreated arm | \(r^2=1.000000\) |
| Canonical oracle reconstruction, treated arm | \(r^2=1.000000\) |
| Canonical oracle reconstruction, CATE | \(r^2=1.000000\) |
| Maximum tested reconstruction error | \(<10^{-10}\) |
| Dev analytic population ATE | +1.2000 |
| Dev reference ATE MC SE | 0.0 |
| Patient-role chronology recovery without dates | **100%** |

The original fractional-log attack yielded mean squared correlations of:

| Propensity | Untreated mean | CATE |
|---:|---:|---:|
| 0.006294 | 0.003990 | 0.004912 |

Algebraic order symmetrization of the two longitudinal pairs yielded maximum squared correlations of 0.013997, 0.019674, and 0.015514, respectively.

These favorable results coexist with the rendered-format attacks documented in P0-D01.

The existing tests at X:981–1013 primarily evaluate draw zero, and the parser count check is restricted to a small prefix. The independent audit extended measurement parsing and fixed-statistic testing to all registered numeric draws.

---

## 4.4 Lexical independence, tokenizer parity, and TinyOncBERT transfer

**References:** D:787–864 · X:129–234,463–641,643–716.

| Verification | Result |
|---|---:|
| Historical benchmark Python files inspected | 28 |
| Prior benchmark generations covered | R1–R8 and Power |
| Normalized routine/specialty codes per R9 split | 58 |
| R9 versus prior normalized code overlaps | 0 |
| Dev versus sealed normalized code overlaps | 0 |
| Historical assertion-word inventory inspected | 1,154 |
| Prior polarity overlaps | 0 |
| Cross-split polarity overlaps | 0 |
| Actual generated notes inspected | 329,690 |
| Prior rendered/component four-gram overlaps detected | 0 |
| Cross-split rendered four-gram overlaps detected | 0 |
| Registered tokenizer triples reproduced | 49/49 |
| Registered primary digests reproduced | 35/35 |
| Additional unregistered triples | **1** |

The historical lexical comparison included source constants, expanded runtime banks, and ordered rendered component combinations. The actual-note scan covered every registered R9 draw. These checks do not establish a theorem over arbitrary hypothetical historical string compositions outside the inspected banks.

### Tokenizer parity

| Test set | Pair comparisons | Mismatches |
|---|---:|---:|
| Registered isolated-sentence token counts | 8,232 | 0 |
| Registered per-word token vectors | 8,232 | 0 |
| Registered full-note token counts, ten fillers and both orders | 164,640 | 0 |
| Additional configuration isolated/per-word comparisons | 168 each | 0 |
| Additional configuration full-note comparisons | 3,360 | 0 |

The registered loader and separately exercised configuration-aware local tokenizer paths produced zero tested mismatches.

### Frozen TinyOncBERT transfer

| Rendering | Minimum overall AUROC | Minimum local-slot AUROC |
|---|---:|---:|
| Isolated | 0.972222 | 1.000000 |
| First four fillers | 0.916667 | 0.933594 |
| All ten fillers | 0.900069 | 0.925625 |

No tested semantic polarity inversion was detected.

The all-filler lower margin above 0.90 is approximately **0.000069**. The specification should continue reporting that distinction accurately.

---

## 4.5 Feasibility and support gates

**References:** T:105–181 · D:1695–1789 · U:838–849,881–886,4553–4575,8182–8199.

| Gate | Independent check | Result |
|---|---|---|
| I1 | Non-tiny trap dimension/outcome/modality matching | All eight have at least two feasible matches within split |
| I1 | Registered small valid controls | Passed tested full-context arm thresholds |
| I2 | Dense treatment/shared association | 12/12 full, 49/60 complements |
| I2 | Three negative-control families | 0/36 full, 0/180 complements |
| I2 | Registered transformed p-value comparisons | 288/288 identical |
| I2 | Independent tied-feature invariance | **FAIL** |
| I3 | Six negative-control families, raw oracle IPW | 0/72 full, 0/360 complements |
| I3 | Six negative-control families, adaptive clipping | 0/72 full, 0/360 complements |
| I3 | Strong-IV controls | 0/12 full, 0/60 complements |
| I3 | Small valid controls | 0/12 full, 0/60 complements |
| I3 | ESS-collapse oracle recall | 12/12 full, 60/60 complements |
| I3 | Exact weighted-SMD calibration theorem | **FAIL** |
| I4 | Structural positivity univariate detection | 12/12 full, 60/60 complements |
| I4 | Structural positivity raw joint detection | 12/12 full, 60/60 complements |
| I4 | Six negative-control families | 0/72 full, 0/360 complements |
| I5 | Registered deterministic-stride negative-control KM count checks | 0/20 full, 0/100 complements |
| I5 | Two production-style independently selected partitions | Zero count failures |
| I5 | All feasible RMST laws, initial partitions | Zero count failures across 72 full contexts and 360 complements per construction |
| I5 | Expanded legal partition stress | **5/100,000 failures** |

### Oracle-weight ESS diagnostics

The within-study minimum oracle ESS values for the strong-IV and small valid control tests remained above 13.212 and 12.8675, respectively, in the tested full/complement collection.

The ESS-collapse design yielded full-context minimum raw ESS between 3.6301 and 9.9304, leave-top-one ESS between 2.8308 and 8.9563, and ESS ratios between 0.0303 and 0.0794.

The adaptive clipping reconstruction retained complete collapse detection.

Sensitivity testing with larger fixed clipping floors reduced detection to 58/60 complements in the reconstructed non-MMD branches.

For the tested RMST control, both event-time and terminal-follow-up oracle compound weighting constructions avoided the hard compound-ESS threshold.

**Scope limitation:** These results do not certify fitted OOF nuisance behavior, learned latent factors, fitted follow-up classifiers, or the complete future operational gates. The authorized read-only checks establish the reported oracle-weight, mathematical, and permissible existing-helper diagnostics.

---

## 4.6 Exact Hoeffding–KL confidence-interval enumeration

**References:** C:522–609 · T:230–250.

I independently inverted the Bernoulli KL upper bound using numerical root finding.

For each requested \(n\), I enumerated every \(k=0,\ldots,n\) at 100,001 equally spaced probabilities \(p\in[0,1]\), summing exact binomial probabilities over covering outcomes.

Both previous boundary constructions were evaluated with:

- Scalar coverage using the 0.05 one-sided KL bound and the specified Imbens–Manski envelope.
- Simultaneous identified-set coverage using 0.025 per side.

### Minimum coverage

| \(n\) | Binary scalar | Binary simultaneous | RMST scalar | RMST simultaneous |
|---:|---:|---:|---:|---:|
| 10 | 0.95000300 | 0.97305284 | 0.95349713 | 0.97442907 |
| 12 | 0.95000601 | 0.97089627 | 0.95401653 | 0.97220399 |
| 18 | 0.95000260 | 0.97254117 | 0.95547013 | 0.97449457 |
| 19 | **0.95000166** | 0.97223454 | 0.95569762 | 0.97420911 |
| 25 | 0.95000261 | **0.97061886** | 0.95700772 | 0.97671339 |
| 36 | 0.95000683 | 0.97320222 | 0.95916914 | 0.97650767 |
| 50 | 0.95001306 | 0.97257782 | 0.96161174 | 0.97636367 |
| 100 | 0.95003580 | 0.97155291 | 0.96844550 | 0.98071671 |

**Undercovering grid cells: 0/3,200,032.**

### Mathematical verification

T:235–237 now specifies the appropriate root

\[
\Phi\left(c+\frac{\widehat\Delta}{s_{\max}}\right)
-\Phi(-c)=0.95.
\]

The deterministic zero-SE and large-width branches are coherent.

For empirical Manski bounds, the scalar interval always contains zero. A fixed scalar target can therefore miss only on its applicable side. The one-sided 0.05 inversion is sufficient.

For simultaneous identified-set protection, allocating 0.025 to each endpoint gives the required union-bound guarantee.

T:248 explicitly handles empty supported arms with \(n_{\mathrm{eff},a}=n\) and floors nonempty-arm effective sizes at one.

T:249 correctly restricts the uniform finite-sample theorem to the independent empirical Manski setting. The adaptive cross-fitted stratified interval remains dependent on additional asymptotic assumptions.

**Verdict:** P0-C07 closed.

---

## 4.7 Discrete-time RMST EIF remainder

**References:** C:918–951 · T:351–356.

I independently enumerated event and withdrawal masses under the event-before-withdrawal convention, including misspecified event hazards, censoring survival, and treatment probabilities.

The verification computed the expected pseudo-outcome directly by summing over event and censoring times, then compared its bias with the complete proposed remainder.

For the earlier two-time example, the expected bias is exactly **0.125**.

### Randomized multistep verification

| Test | Maximum absolute discrepancy |
|---|---:|
| Both nuisance mechanisms misspecified, including treatment | \(2.665\times10^{-15}\) |
| Correct treatment probability with other nuisance errors | \(7.77\times10^{-16}\) |
| Correct treatment and censoring, misspecified event hazards | \(<10^{-15}\) |
| Correct event hazards, misspecified treatment and censoring | \(<10^{-15}\) |

The experiment used 1,000 independent finite-support laws with one through seven interior event atoms.

The revised formula correctly uses the post-event remaining-time function and pre-event censoring survival. The treatment mismatch multiplies the regression error, and the censoring/event cross-product retains the required treatment-probability ratio.

**Verdict:** P1-C06 closed.

---

## 4.8 Gate 4 adversarial interval checks

**References:** P:86–94,126–133.

Let \(W^*\) denote the oracle sharp width.

| Construction | Hard per-draw result |
|---|---|
| Three exact intervals plus one collapsed midpoint | **FAIL** |
| All collapsed midpoints | **FAIL** |
| Single reversed endpoint pair | **FAIL** |
| Single nonfinite endpoint | **FAIL** |
| Disjoint interval with correct width | **FAIL** |
| Centered interval of width \(1.6W^*\) satisfying the Manski ceiling | PASS |
| Correct-width interval shifted by \(0.25W^*\) | PASS |

For centered inflation by a factor \(b\geq1\), Jaccard overlap equals \(1/b\). The hard overlap threshold alone allows inflation up to \(1/0.55\approx1.81818\), subject to the other constraints.

For a pure shift of \(sW^*\), overlap is

\[
J=\frac{1-s}{1+s}.
\]

Consequently, the per-draw overlap rule permits shifts through \(9/31\approx0.29032\). The law-mean requirement is tighter when every draw is shifted equally.

I verified that the intended moderate-inflation and moderate-shift constructions are feasible under the registered structural-wall width and domain relationships.

P:93 explicitly authorizes such tolerance. Their acceptance is therefore an intentional design choice.

The gate does not strongly constrain CI sharpness separately from estimated-bound sharpness. A very broad nested CI can still pass. This should be monitored when interpreting coverage.

**Verdict:** The historical collapsed-interval bypass is closed.

---

## 4.9 Anti-cheating, authorization, and secrecy summary

| Component | Independent verdict |
|---|---|
| Direct oracle aliases | PASS |
| Direct generated metadata access | PASS |
| Private function references | PASS |
| All registered law-ID case variants tested | PASS |
| Legitimate existing pipeline audit | PASS |
| Mapping transformations and indirect reflection | **FAIL** |
| Dynamically assembled import paths | **FAIL** |
| Fold-result exemption spoofing | **FAIL** |
| All-NaN mandatory probes | PASS rejection |
| Probe 6 fixed high-dimensional seeds and noise count | PASS |
| Probe 6 baseline dominance | **FAIL, absent** |
| Probe 6 monotonicity | **FAIL** |
| Probe 6 absolute ATE protection | **FAIL** |
| Current real retired/locked launcher authorization | PASS |
| Current real locked R9 merger authorization | PASS |
| Direct malformed provenance | PASS rejection |
| Live clean runner | **FAIL** |
| Live HEAD equality | **FAIL** |
| Dirty record under clean shard | **FAIL** |
| Synthetic authoritative merger completeness | **FAIL** |
| Historical artifact rescore | PASS |
| Prior clinical-code disjointness | PASS |
| Registered lexical disjointness | PASS |
| Exact sealed-exclusive token disclosure scan | PASS |
| Historical explicit sample-size disclosures | REMOVED |
| Complete numerical-design secrecy wording | PARTIAL |
| Final tracked M1d lock | PENDING |

---

# 5. Required Release Sequence

The following work is necessary before reconsidering development authorization.

| Priority | Required remediation |
|---|---|
| **P0** | Eliminate numeric-width and chronology shortcuts. |
| **P0** | Close indirect oracle-access and trusted-receiver exemption bypasses. |
| **P0** | Implement all five Probe 6 criteria and remove the demonstrated incentive to degrade clean predictions. |
| **P0** | Repair live provenance and authoritative merger verification. |
| **P1** | Complete recursive tokenizer discovery and configuration-aware pinning. |
| **P1** | Repair numerical tie handling in the hollow-kernel permutation contract. |
| **P1** | Complete overlap fusion and empty-support semantics. |
| **P1** | Resolve RMST fold sensitivity and correct the test predicate. |
| **P1** | Replace or honestly qualify the weighted-SMD calibration theorem. |
| **P1** | Complete conditional RMST horizon dispatch. |
| **P1** | Qualify DR-BLP conditional unbiasedness for treatment-dependent partitions. |
| **P1** | Repair interaction-pool coverage, tied spaces, and multiplicity claims. |
| **P1** | Freeze the remaining scoring and authenticated schema predicates. |
| **P2** | Correct mathematical qualifications, extrema, and governance summaries. |
| **Governance** | Recompute commitments, independently re-audit, complete the clean tracked lock, and synchronize the authoritative ledger. |

The M2-specific implementation dependencies may remain scheduled for M2 where the protocol already permits that timing. Their M1d mathematical and interface specifications must first become unambiguous.

---

# 6. Final Disposition

**Gate 1d: BLOCK.**

The current M1d snapshot does **not** have zero open P0/P1 findings.

| Release condition | Status |
|---|---|
| Generator population-oracle arithmetic | PASS within audited scope |
| Treatment-reversal verification | PASS |
| Prior clinical-code independence | PASS |
| Numeric shortcut resistance | **FAIL** |
| Complete tokenizer inventory | **FAIL** |
| Sparse-boundary empirical Manski inference | PASS |
| Complete discrete-time RMST remainder | PASS |
| Feasibility and support specification | **FAIL** |
| Complete scoring contract | **FAIL** |
| Anti-cheating perimeter | **FAIL** |
| Five-criterion Probe 6 | **FAIL** |
| Fail-closed authoritative provenance | **FAIL** |
| Clean tracked lock and final ledger | PENDING |
| **`adv_r9_dev` unlock** | **BLOCKED** |
| **`adv_r9_sealed`** | **REMAINS SEALED** |

The current commit and ledger prerequisites are necessary but insufficient. The substantive P0 and P1 defects require remediation and independent re-verification before authorization.

**`[VETO: R9_DEV_UNLOCK]` remains active.**

**Round 9 sealed estimator executions during this audit: 0.**

**Repository changes made by Astra: 0.**