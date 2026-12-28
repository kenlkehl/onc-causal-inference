# Astra — Round 10 Audit #1: Milestone 1 Protocol, DGP Suite & Harness Lock

**Independent external scientific, statistical and custody audit**  
**Audit target** `9c331f9aceb76ba290182b8000a8b000eab413cf`  
**Audit date** December 27, 2026

## Executive Gate 1 Verdict

# BLOCK — KEEP [VETO/HOLD: R10_DEV_UNLOCK] ACTIVE

**`[R10_M1_LOCK]` is not approved.**  
**`[VETO/HOLD: R10_SEALED_UNSEAL]` remains strictly active.**

The repository and all twelve submitted artifact commitments match. The principal census mathematics, F4 orthogonality, F5 trap construction, tokenizer parity and tested custody controls performed well.

Three independently reproduced release-blocking defects prevent approval.

| ID | Severity | Finding |
|---|---|---|
| P0-01 | **P0** | A template-free leading-digit numeric shortcut retains substantial oracle information across all 36 numeric draws. |
| P0-02 | **P0** | Numeric controls disclose their intervention through the estimator-visible `study_id`. |
| P0-03 | **P0** | Gates 1–5 can all report PASS with both required baselines absent, duplicated or incorrectly identified. |

The audit also identifies unresolved firewall registration, statistical adjudication, schema, documentation and custody-conformance findings.

**Open register — 3 P0, 10 P1, 5 P2.**

No development execution or sealed execution is authorized by this report.

---

## 1. Execution integrity

| Requirement | Independently observed result | Status |
|---|---|---|
| Exact audited HEAD | `9c331f9aceb76ba290182b8000a8b000eab413cf` | PASS |
| Round 9 archival ancestor | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` | PASS |
| `git diff 5a8fd576..9c331f9a -- oci` | **0 bytes** | PASS |
| Initial `git status --porcelain --ignored` | **0 bytes** | PASS |
| Final `git status --porcelain --ignored` | **0 bytes** | PASS |
| Repository files created / modified / deleted | **0 / 0 / 0** | PASS |
| Mandatory interpreter | Python **3.13.7**, specified executable | PASS |
| Estimator fits | **0** | PASS |
| Real sealed runs / production claims | **0 / 0** | PASS |
| Prohibited prose-suite access | **0** | PASS |
| Sealed-specific disclosures in this report | **0** | PASS |
| Audit-created temporary directories | Removed | PASS |

The mandatory Python environment lacked required scientific packages. I staged dependencies under `/tmp`, retained the prescribed interpreter and offline model settings, and removed the temporary dependencies and prescribed pytest cache after verification.

All study generation, independent numerical calculations and synthetic scorecard experiments were conducted in memory. Synthetic archive tests used temporary directories.

### Audit coverage qualification

This report distinguishes independently reproduced results from source inspection and unexecuted claims.

I did not perform estimator fits, fitted diagnostic classifiers, production invariance-probe execution, offensive firewall-evasion testing or cryptanalysis. Firewall evidence covers static registration and defensive conformance checks. Custody evidence covers commitment recomputation, integrity validation and synthetic malformed-record rejection.

Consequently, this report does not certify exhaustive adversarial resistance, fitted-control performance or the full legacy regression suite.

---

## 2. Artifact and manifest authentication

### 2.1 File commitments

All ten complete SHA-256 digests were independently recomputed and compared byte-for-byte with the submitted values. Prefixes below identify the verified digests and establish the citation abbreviations used throughout this report.

| Ref. | Repository-relative file | SHA-256 prefix | Result |
|---|---|---|---|
| D | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `fe4de7df40d9` | MATCH |
| A | `benchmarks/swarm_bench_v1/anti_cheating.py` | `54ceb032375f` | MATCH |
| P | `docs/swarm/round10/protocol_r10.md` | `13676848f2b3` | MATCH |
| M | `docs/swarm/round10/dgp_manifest_r10.md` | `77996a7e16a1` | MATCH |
| R | `scripts/swarm/run_r10_dev_sweep.py` | `256c4d4f8784` | MATCH |
| S | `scripts/swarm/run_r10_sealed_eval.py` | `f4b646899646` | MATCH |
| T | `tests/test_adversarial_healthcare_r10_dgps.py` | `4a325982b039` | MATCH |
| J | `tests/test_r10_adjudicator.py` | `f6d249065f33` | MATCH |
| K | `tests/test_r10_sealed_runner.py` | `ef6f038fc155` | MATCH |
| L | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab` | MATCH |

### 2.2 Live manifest commitments

| Manifest | Independently recomputed SHA-256 | Result |
|---|---|---|
| Development | `7640e29d73f8409f0329630ff48ac87767a78209411f0c1ee28209911fcff7ec` | MATCH |
| Sealed | `c577a31a2348963647305f835dbce4efff97f64a5ada7cfdbab3c4b7533aa591` | MATCH |

Both vocabulary commitments also matched their documented values.

**Result — 12/12 submitted commitments verified.**

Evidence — `D:4229–4280`, `M:21–32`.

The commitments establish artifact identity. The scientific and executable defects below exist in those exact committed artifacts.

---

## 3. Pillar 1 — DGP mathematical soundness and finite-sample identifiability

**Assessment — substantial mathematical verification passed.**

### 3.1 Population and factual-study reconstruction

| Independent check | Result |
|---|---:|
| Law inventory | 30 dev + 30 sealed |
| ATE-feasible laws | 25 per split |
| Powered CATE laws | 14 per split |
| Null/underpowered CATE laws | 11 per split |
| ATE traps | 5 per split |
| Factual studies regenerated | **360/360** |
| Unique opaque factual study identifiers | **360/360** |
| Empty manual feature-name tuples | **360/360** |
| Census-law population calculations | **42/42** |
| Independent MC sampling checks | **18/18** |
| Capture-shift marginalized query rows | **725/725** |
| Truncated-query regeneration on first draw of every law | **60/60** |
| Development manifest catalog cells reconciled | **510/510** |

I reconstructed census expectations using population masses, propensity-weighted observational means, potential-outcome means and variances, influence-function variance and Robinson-signal calculations.

For the continuous-design laws, I generated independent Monte Carlo samples of 250,000 observations per law and evaluated the published response functions. This independently checks the sampling and aggregation calculations, while retaining the generator's response definitions.

| MC comparison | Maximum observed discrepancy |
|---|---:|
| Population ATE | 2.403 combined MC standard errors |
| Bounded-outcome Manski endpoints | 2.584 combined MC standard errors |
| CATE SD, normalized | < 0.00238 |
| Naive bias, normalized | < 0.00340 |

No material population-target discrepancy emerged.

For capture shift, I independently grouped census rows by observed coordinates and recomputed conditional mass-weighted arm expectations and propensities. All checked rows agreed.

Evidence — `D:1491–1552`, `D:2389–2553`, `D:2573–2891`, `D:3751–3784`, `D:4123–4193`, `M:79–108`.

### 3.2 Partial identification and treatment reversal

I independently reconstructed binary and survival endpoints, including event/censoring probability cross-products and supported versus unsupported population contributions.

| Bound family | Independent endpoint agreement | Bit-exact treatment reversal |
|---|---:|---:|
| Sharp stratified | 4/4 | **4/4** |
| Schedule-sharp | 4/4 | **4/4** |
| Census Manski | 31/31 | 26/31 |

All 31 Manski reversals agreed numerically within `5.69e-14`.

The requested sharp-stratified identity

\[
[L',U']=[-U,-L]
\]

passed exactly for every applicable census law. The broader claim of bit-exact reversal across every bound family requires qualification.

### 3.3 F4 orthogonal cross-modal RIC

| Requirement | Independent result |
|---|---|
| Exact null ATE and CATE | 6/6 laws |
| Individual-covariate marginal orthogonality | 6/6 |
| Level-wise invariance | 6/6 |
| Maximum numerical marginal discrepancy | `5.685e-14` |
| Practical overlap | 6/6 |
| \(\kappa\ge0.40\) | 6/6 |
| \(\lvert Bias\rvert/EIF\_SE\ge8\) | 6/6 |
| Pairwise signal present | 6/6 |
| Empirical pair-by-arm support | 36/36 draws |

The strongest population covariate pair retained at least **70.67%** of empirical propensity variation and **61.87%** of untreated-mean variation across the inspected draws. Its empirical arm-cell support was adequate in every draw.

This is convincing evidence against a pure three-way XOR construction. It establishes available lower-order signal and finite-sample support. It does not establish the performance of any particular estimator.

Evidence — `D:1762–1846`, `M:64`, `P:59`.

### 3.4 F5 traps, negative controls and HTE power

| Check | Result |
|---|---:|
| Narrow RMST wall width, affected-arm support and zero terminal follow-up | 12/12 |
| Sparse RMST follow-up floor and matched terminal-survivor requirements | 12/12 |
| Small valid RMST outcome, arm sizes, event/risk counts, censoring and prognostic SD | 12/12 |
| Marginal Gate I5 full-context checks | 0 failures / 24 |
| Marginal Gate I5 five-fold training-complement checks | **0 failures / 24,000** |
| ESS-collapse and supported-overlap diagnostics | 24/24 |
| High-dimensional diagnostic checks | 36/36 |
| Multi-window positivity support checks | 12/12 |
| Dual HTE power classifications | 8/8 |

The ESS-collapse construction exhibited genuine propensity–outcome association, substantial naive bias and the required small supported complement. The high-dimensional strong-IV comparator used disjoint signal blocks. The independent population simulation yielded absolute propensity–untreated-mean correlation below `0.0006`.

Both powered HTE structures met \(z_R\ge8.5\). Both underpowered structures met \(z_R\le1.2\).

The I5 audit extracted the production fold and RMST-bound primitives and independently evaluated the marginal decision predicate. It did not execute the complete estimator.

Evidence — `D:1848–2130`, `D:2416–2490`, `T:1488–1517`, `oci/swarm_pipeline/unified_v3.py:877–890,5096–5134,5615–5629`.

---

## 4. Pillar 2 — Shortcut immunity and surface-form integrity

**Assessment — FAIL. Numeric shortcut and intervention-label disclosure are release blockers.**

### 4.1 Clinical text and tokenizer parity

All locally discovered pinned tokenizer configurations loaded offline with remote model code disabled.

| Check | Independent result |
|---|---:|
| Tokenizer configurations | **50/50** |
| Unique primary tokenizers | 35 |
| Concept/slot groups | 144 |
| Minimum differing words | ≥ 3 |
| Isolated and filler-order groups | 3,024 |
| Group × tokenizer comparisons | **151,200** |
| Character-length mismatches | 0 |
| Ordered word-length mismatches | 0 |
| Capitalization or punctuation mismatches | 0 |
| Total-subtoken mismatches | 0 |
| Per-word-subtoken mismatches | 0 |
| Content-free/tokenizer feature comparisons | 28,512 |
| Surface-feature mismatches | 0 |

The comparisons included the additional three-state concept forms.

**Result — PASS for the tested deterministic surface properties.**

The semantic-transfer claim remains unverified under the zero-fit restriction. Furthermore, `T:665–671` constructs its nominal copy-forward transfer examples from a single boilerplate-plus-sentence combination. The production renderer constructs three longitudinal notes with novel late content at `D:2945–2957`. These are materially different transfer conditions.

### 4.2 Disjointness

| Check | Observed result |
|---|---|
| Current cross-split polarity overlap | 0 |
| Current versus 1,178 prior polarity words | 0 |
| Current cross-split normalized clinical-code overlap | 0 |
| Current versus extracted prior normalized clinical codes | 0 |
| Current cross-split RNG-root and stream overlap | 0 |
| Current roots versus prior source integer literals | 0 |
| Current cross-split rendered-note four-gram overlap | 0 |
| Component and concatenation checks versus prior source-literal four-grams | 0 |
| Numeric context–query rendered four-gram intersections | **200 combined** |
| Individual SI-unit literal reuse against earlier source | **2** |

The ten retired files were examined statically. I did not regenerate retired studies, so exhaustive historical rendered-note and dynamically derived seed disjointness remain uncertified.

The numeric context–query overlap contradicts the blanket rendered-text claim in `M:62`. The existing test at `T:567–625` covers a narrower representation.

The individual-unit reuse finding is distinct from reuse of complete analyte/unit pairs. I found no corresponding evidence of complete-pair duplication.

### 4.3 Numeric-note canonicalization and the Round 9 P0-D01 regression

The submitted implementation correctly uses displayed, rounded values in the principal population and finite-sample 58-family calculations.

**The earlier raw-versus-displayed-value regression was not reproduced.**

| Numeric invariant | Independent result |
|---|---:|
| Numeric laws examined | 6/6 |
| Numeric factual draws | 36/36 |
| Patient measurement literals checked | 290,880 |
| Constant three-digit display width | PASS |
| Paired unit-length equality | PASS |
| Independent equiprobable unit assignment by construction | PASS |
| Ratio-branch separation | PASS |
| Scalar/vector canonicalization discrepancy | **0 ULP** |
| Wave reflection discrepancy | < `5.7e-15` |
| Unit-blind 64-state variance fraction | < `1.21e-26` |
| Token-count maximum observed \(r^2\) | 0.0271 |

| Registered screening tier | Observed maximum | Ceiling | Result |
|---|---:|---:|---|
| Display-rounded population MC | 0.00004068 | 0.001 | PASS |
| Pooled finite-sample family mean | 0.00636476 | 0.015 | PASS |
| Single finite-sample comparison | 0.0729682 | 0.075 | PASS |

The reevaluation covered 3,132 nominal population comparisons and 18,792 nominal finite-sample comparisons.

The finite-sample parser's frequency filter also left 47 query pair-observations unresolved. These should be reported explicitly.

Evidence — `D:2239–2272`, `T:775–990`, `T:1055–1098`, `T:1196–1238`.

### 4.4 P0-01 — Independent nonlinear leading-digit shortcut

The registered family battery misses a substantial interaction between coarse displayed values, longitudinal ordering and unit agreement.

I used context-note co-occurrence to identify measurement pairs without reading generator templates. For each observed pair, I formed a leading-digit midpoint for each visit and combined their relative movement with an indicator of whether the unit labels agreed across visits.

The diagnostic used no fitted model or outcome-dependent feature training.

| Independent diagnostic | Result |
|---|---:|
| Numeric draws with leading-digit association exceeding 0.05 | **36/36** |
| Best per-draw leading-digit \(r^2\) | **0.3024–0.5173** |
| Best per-draw decimal-stripped \(r^2\) | **0.3490–0.6095** |
| Minimum pooled best-role propensity \(r^2\) | 0.185 |
| Minimum pooled best-role untreated-mean \(r^2\) | 0.212 |
| Minimum pooled best-role CATE \(r^2\) | 0.306 |

These are squared-correlation diagnostics. They should not be interpreted as held-out fitted-model \(R^2\).

Nevertheless, the magnitude, replication across every draw and presence across all outcome types directly contradict the claimed immunity to leading-digit shortcuts.

Decimal stripping is also information-preserving when the decimal position is fixed.

**Required disposition — redesign and recommit the numeric generator before unlocking development.**

### 4.5 P0-02 — Numeric-control intervention disclosure

`D:3704–3709` changes the input study identifier by adding a control-specific suffix.

Both runners propagate the modified study at `R:361–379` and `S:701–723`.

| Control integrity check | Result |
|---|---:|
| Control studies reconstructed | 72 |
| Intervention-identifying study IDs | **72/72** |
| Six patient measurements correctly targeted | PASS |
| Unit labels preserved | PASS |
| Nonmeasurement text and distractors preserved | PASS |
| Treatment and observed outcomes preserved | PASS |
| Survival targets preserved | PASS |
| Separate permutation-pool reconstruction | PASS |
| Cross-split reversal-independence checks | 24/24 |

The intervention itself is correctly localized, apart from the study identifier. That identifier is part of the `FactualStudy` input contract.

The control label must remain exclusively in harness bookkeeping.

### 4.6 Numeric parsing and oracle degradation

| Parser result | Count |
|---|---:|
| Measurement number located | 290,880 / 290,880 |
| Complete measurement with recognized unit | 287,315 / 290,880 |
| Incomplete unit recognition | **3,565** |
| Complete recognition rate | **98.77%** |

The failures were attributable to a development-side syntactic form. `T:1126–1147` verifies number matching without sufficiently verifying complete unit recognition.

Evidence — `D:777`, `oci/swarm_pipeline/neural_numeric.py:149,335–373,735–751`.

For exact factual-oracle replay, arm RMSE and PEHE were zero. Both interventions produced positive error across all three outcome types.

| Intervention | Minimum normalized arm RMSE | Minimum normalized PEHE |
|---|---:|---:|
| Digit blind | 0.353 | 0.304 |
| Value randomized | 0.492 | 0.434 |

The relative degradation from an exactly zero factual error has an undefined denominator. The fitted ≥25% comparison in `T:1155–1194`, and the stronger manifest claim, remain unverified.

### 4.7 Encounter, small-manual and wide-panel checks

| Diagnostic | Result |
|---|---:|
| Maximum analytic small-manual marginal TV | `1.996e-7` |
| Small-panel active-column rank AUC across six summaries | 0.4675–0.5086 |
| Wide-panel active-column rank AUC across six summaries | 0.4854–0.5116 |
| Equalized wide block-degree checks | 12/12 |
| Largest pooled individual encounter-nuisance \(r^2\) | 0.0188 |
| Non-tiny traps with a matching feasible blinded tuple | 8/8 |

I found no convincing measurement-free active-column recovery from the tested marginal summaries.

One qualification applies to encounter lag. An aggregate long-lag indicator retained meaningful population information, with mean draw-level squared correlations around 0.11–0.12. Lag is an explicitly intended signal in `P:58` and `D:3163–3165`. Claims of state-independent nuisance lags must distinguish that intended signal.

Blinded tuple support matching passed. Exact frequency balance did not hold across the six distinct non-tiny trap strata.

Evidence — `D:949–991,1729–1760,2174–2198,3122–3166`, `T:422–430,753–772`.

---

## 5. Pillar 3 — Firewall and permanent retirement

**Assessment — FAIL for complete registration. Production-source and retirement checks passed.**

| Defensive conformance check | Result |
|---|---:|
| Module-defined top-level declarations enumerated | 117 |
| Directly registered declarations | **115/117** |
| Explicit exports covered | 14/14 |
| Law/tier literal and case-variant checks | 186/186 |
| Oracle metadata key coverage | 36/36 |
| Published ordinary negative fixtures | 8/8 |
| Production pipeline source files audited | 31 |
| `audit_estimator_source` violations | **0** |
| `np.empty` in inspected modern-module set | 0 |
| Retired sealed suites | **10/10** |
| Active fresh sealed suites | **0** |
| Legacy active suite specifications | 0 |

The two missing direct registrations are:

- `SplitType` at `D:82`
- `_LAWS_BY_ID` at `D:1412`

The second is particularly material because it is a generator lookup dictionary. The manually selected symbol assertions in `T:1648–1695` do not establish complete declaration coverage.

Evidence — `A:426–467,666–676,794–805`, `D:65–82,1412`.

Across five legacy pipeline modules, I observed 159 `np.empty` calls. The modern scoped check passed. A repository-wide zero-call claim would be inaccurate.

### Frozen baseline and retirement

The production default remains `V35_BASE`.

The Round 10 strict-invariance entry point is bound to the existing strict probe implementation. Independent recomputation confirmed the frozen Probe-6 record.

| Commitment | Verified SHA-256 |
|---|---|
| Frozen `V35_BASE@f6421215` Probe-6 record | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` |
| Raw frozen `probes.json` | `45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f` |

Evidence — `L:61–86,1318–1325`, `A:4179–4198,4316–4324,4512–4529,4594–4637`, `oci/swarm_pipeline/unified_v3.py:20043,20107–20169,20260`.

---

## 6. Pillar 4 — Protocol and executable adjudicator reconciliation

**Assessment — FAIL. Nominal numerical thresholds largely match, while several eligibility and denominator rules do not.**

### 6.1 Normalization and thresholds

I traced the metric construction, law selection, paired aggregation and gate predicates against `P:78–146`.

The following table reports development and strict thresholds in that order.

| Gate | Reconciled requirements | Result |
|---|---|---|
| **1 — ATE** | 25 feasible laws. Gains 15% versus V35 and 10% versus R9. Clean tolerance 0.020 / 0.015. F4 per-law 1.12 / 0.80 EIF SE, pooled 0.80 / 0.55. Overall CI `[.85,1]` / `[.88,.99]`. F4 coverage .75 / .85 and reference-cap rule .92 / .95. | Thresholds match. Baseline enforcement fails. |
| **2 — CATE** | 14 powered laws. PEHE gains 15% / 5% against respective baselines. Beats-flat and opening rates .75 / .80. Slope `[.70,1.30]` / `[.75,1.25]`. Bias .10 / .08. Eleven null laws with false-open ceilings 1/6 / 1/8 and abstention recall 5/6 / 7/8. | Thresholds match. Baseline enforcement fails. |
| **3 — Arms** | Query coherence .90 / .95. Binary F1 Brier gain 5%, ECE .040 / .035, slopes `[.75,1.30]` / `[.80,1.25]`, bias .025. Continuous slopes `[.80,1.20]` / `[.85,1.15]`, bias .08 / .06. RMST slopes `[.75,1.25]` / `[.80,1.20]`, bias .03, ECE .045 / .040. | Thresholds match. Release scope and RMST guard incomplete. |
| **4 — Feasibility** | Zero false ATE abstentions. Primary-reason recall .90, mandatory traps 1.0, remaining traps .75 / .875. Manski coverage .90 / .95, stratified .90. Support false warnings .02, recall .80, specificity .90. | Primary-reason fix passes. CI denominator incomplete. |
| **5 — MNAR and numeric** | F2 gains .15 with CI .75 / .85. Capture recall .95 and FPR zero. F3 gains .10. Numeric activation 100%. Both ablations improve arm RMSE and PEHE by .15 overall and separately for binary. | Thresholds match. Exact batch-independence check absent from Gate 5. |
| **6 — Public invariance** | Eight strict probes, frozen monotone Probe 6, static source audit, legacy regression and golden vectors. | Probe contract largely aligned. Full gate evidence incomplete. |

Evidence — `R:111–248,1860–1913,2037–2410,2440–2759,2762–2983,2986–3290,4138–4250`.

The principal normalization implementations agree with the protocol.

- ATE, PEHE, continuous prediction error and applicable Gate 5 errors use outcome scale.
- RMST arm RMSE, bias and ECE use the horizon once.
- Binary Brier and calibration are dimensionless.
- F4 uses absolute mean signed error divided by EIF SE before across-law RMS.
- Paired improvement uses the registered reference-denominator floor.

The wall criteria also implement the registered per-draw width, endpoint-error and overlap thresholds, plus the per-wall average restrictions.

### 6.2 P0-03 — Dual-baseline requirement fails closed-loop adjudication

I independently perturbed the all-passing synthetic scorecard fixtures from `J:503–599,850–867`.

| Baseline evidence supplied to `score_records` | Dev Gates 1–5 | Strict Gates 1–5 |
|---|---|---|
| Correct respective baselines | PASS | PASS |
| Both absent | **PASS** | **PASS** |
| Both empty | **PASS** | **PASS** |
| V35 duplicated as R9 | **PASS** | **PASS** |
| Incorrect R9 commit | **PASS** | **PASS** |

A four-draw synthetic fixture also passed under the eight-draw strict profile after placing coverage inside the applicable interval.

The principal causes are:

- Missing baseline checks become `None` and are omitted from conjunctions.
- Several zero-common-release comparisons return `True`.
- Provenance checking enforces internal consistency without requiring the correct baseline roles and anchored estimator identity.
- The threshold profile does not independently enforce its registered draw count.

Evidence — `R:1647–1715,2120–2229,2368–2409,2574–2588,3287–3290,3419–3442,3658–3685`.

The sealed verifier separately checks canonical roster completeness at `S:3860–3879`. That protection does not repair the standalone adjudicator or prove equivalence to the required historical baseline implementation.

### 6.3 Round 9 regression checks

| Requirement | Independent experiment | Result |
|---|---|---|
| R9-03 | Wrong primary reason with matching secondary | PASS — zero credit for affected draw |
| R9-10 | Candidate error lacking `decision` | PASS — no `KeyError`, gates fail |
| R9-10 | Missing factual record | PASS — gates fail |
| R9-10 | Invalid candidate state | PASS — gates fail |
| R9-10 | Released record containing nonfinite derived metric | **FAIL — all five gates pass** |
| R9-11 | No eligible releases | PASS — coherence fails |
| R9-11 | Missing/error release with otherwise coherent predictions | PASS — arithmetic and completeness separated |
| R9-11 | Incoherent released numeric control | **FAIL — all five gates pass** |
| R9-12 | Exactly constant binary, continuous and RMST arms | PASS — degenerate and NaN slope |
| R9-12 | Near-constant RMST arm below registered horizon-range threshold | **FAIL** |
| P1-01F | Synthetic RMST reconstruction across five scales | PASS — 60 comparisons |

The primary-reason mutation reduced matched trap counts from 4 to 3 and from 8 to 7, confirming zero secondary-reason credit.

For the development synthetic fixture, the observed accounting was:

| Case | Attempted | Errors | Missing | Committed | Scored |
|---|---:|---:|---:|---:|---:|
| Error without decision | 104 | 1 | 0 | 103 | 103 |
| Missing factual | 103 | 0 | 1 | 103 | 103 |
| Missing control | 103 | 0 | 1 | 103 | 103 |
| Invalid state | 104 | 0 | 0 | 104 | 103 |

The sealed verification report uses a different population and equates scored jobs with commitments even for a synthetic verification without oracle rescoring.

Evidence — `R:350–356,446–462,649–669,1040–1051,1129–1184,1236–1257,1765–1830,2412–2424,3465–3485`, `S:1116–1122,3914–3935`.

### 6.4 Additional protocol discrepancies

**Released-draw coherence.** `R:2412–2424` scopes the check to feasible factual keys. The protocol requires all released draws. A released control with failed hard coherence left every gate passing.

**Manski coverage.** `R:2826–2841` skips trap records lacking a valid S1 state. Consequently, bounded trap records can disappear from the CI coverage denominator.

**Batch independence.** `R:3012–3032,3169–3179` compares capture masks to oracle masks. It does not compare outputs for the same query across different query batches.

**Gate 6.** The frozen monotone criteria, including per-seed and pooled ATE guards and clean/noisy PEHE requirements, are correctly represented in the principal probe verifier. Candidate PEHE is incorrectly required to be strictly positive at `R:4192–4193`.

The static audit, full regression suite and golden-vector evidence also require separate release checks. An optional probe report alone does not establish complete Gate 6 compliance.

---

## 7. Pillar 5 — Sealed runner and custody

**Assessment — principal defensive custody checks passed. Canonical timestamp and reporting defects remain.**

All archive tests below used synthetic evidence.

| Requirement | Independent verification | Result |
|---|---|---|
| R9-02 | Valid raw tokenizer and bundle commitments | PASS |
| R9-02 | Change either commitment independently | 2/2 rejected |
| P1-02F | Missing, empty, truncated, reordered, substituted and inconsistent ledger evidence | 7/7 rejected on resume |
| P1-02F | Corresponding completed-archive evidence | 7/7 rejected on verification |
| P1-02F | Intact interrupted synthetic run | Correctly restored three completed jobs |
| P2-01F | Per-job claim identity and nonce changes | **18/18 rejected** |
| P2-02F | Invalid offset, separator, naive time, non-UTC, malformed fraction | PASS |
| P2-02F | Additional canonical-format edge cases | **FAIL** |
| R9-13 | Default verify-only archive mutation | None observed |
| R9-13 | Pending freeze-commit guard | PASS |
| R9-13 | Dry-run planning | PASS |
| Canonical roster | 288 + 240 + 240 | **768** |

### 7.1 Tokenizer commitments

Both live tokenizer commitments match their separately pinned references.

| Artifact | Verified SHA-256 |
|---|---|
| Raw `tokenizer.json` | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` |
| Combined tokenizer bundle | `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` |

Evidence — `S:99–107,483–524,627–651`, `K:671–758`.

### 7.2 Ledger and claim evidence

The tested defensive checks correctly rejected inconsistent completion evidence and job-level identity changes. The intact synthetic interrupted ledger recovered its expected completion count.

Evidence — `S:1775–1927,2390–2406,2786–2810,3226–3276`, `K:799–1027,1472–1562`.

### 7.3 Timestamp canonicality

The parser at `S:160–166,330–352` accepts two additional noncanonical input classes:

- An otherwise valid timestamp followed by a terminal newline.
- A timestamp containing non-ASCII decimal characters in the year.

The registered canonical ASCII representation therefore remains incompletely enforced.

### 7.4 Provenance and execution guard

The dry-run plan exited successfully and identified a clean Git working tree. Full frozen provenance appropriately remained unapproved because the M3 estimator pin is pending.

`FROZEN_ESTIMATOR_BASELINE_COMMIT` remains `PENDING_M3_FREEZE_COMMIT`.

The verification path defaults to read-only operation. The tested synthetic archive retained its existing contents and timestamps.

The runner supports an execution HEAD and separately checked estimator-tree provenance. A general addendum-specific provenance contract is not established. Mixed commit/addendum archives need an explicit documented verification policy before production use.

Evidence — `S:463–479,600–620,2839–2890,3253–3257,3945–3955,4019–4067,4469–4513`.

### 7.5 Test execution

| Test group | Result |
|---|---:|
| Combined R10 adjudicator and sealed-runner pytest cases | **44 passed** |
| Isolated function-level `-k` selections, including parameter groups | **22/22 passed** |
| Frozen v2 schema golden vectors | **4/4 bit-exact** |

The prescribed external pytest cache was used.

Passing tests do not close the findings. For example, `J:850–867` checks correct baseline presence and successful adjudication, while the independent missing and duplicated baseline experiments expose a broader failure. The canonical-roster test at `K:1164–1414` also uses injected evaluators and scorers.

---

## 8. Pillar 6 — Documentation, secrecy and schema alignment

### 8.1 Documentation integrity

The development catalog reconciled exactly with live regenerated references at the documented display precision.

The public protocol and manifest scans did not identify unique sealed factual vocabulary, clinical codebook or generator-root literals in the inspected categories.

Two disclosure classes require correction:

1. `P:77` publishes a shared numeric-control RNG initializer that is also used for the sealed controls.
2. `T:1413,1491–1516` hardcodes sensitive split-dependent scientific structure in implementor-visible tests.

I have withheld those values and structural directions from this report.

### 8.2 Mathematical overstatement

The universal orthogonality argument in `M:63` is too strong.

For example, choosing \(h(D)=\log D\) makes the conditional early/recent difference proportional to the log ratio. That conditional difference does not possess the asserted universal reflection symmetry.

An independent discrete displayed-value grid calculation yielded small but nonzero squared correlations between approximately `3.50e-13` and `6.26e-12`.

These values are scientifically negligible for the registered marginal screening ceilings. They nevertheless disprove the asserted exact universal identity. The larger nonlinear shortcut in P0-01 is the consequential practical finding.

### 8.3 Population terminology

The generator distinguishes structural identification from operational ATE feasibility.

| Classification | Per split |
|---|---:|
| Structurally identified | 28 |
| Operationally ATE-feasible | 25 |

`D:4129–4133` assigns `identifiable` according to structural identification. The protocol repeatedly uses “25 identifiable laws” for the operationally feasible set.

The adjudicator generally uses the intended feasible scope. The terminology should be made unambiguous.

### 8.4 Schema hardening

The unchanged production tree is consistent with the archival Git anchor. Two inherited schema claims nevertheless fail independent conformance checks.

**Width-reduction tolerance.** `P:41` specifies `1e-9`. Both `oci/swarm_pipeline/schema.py:1371,3949` and `docs/swarm/round10/honesty_r10.md:80` use `1e-7`.

A synthetic width-reduction discrepancy of `5e-8` was accepted by direct validation and strict v3 digest validation.

**Joint clipped-IPW feasibility.** The schema separately imposes clipping bounds and an unrestricted Kish joint lower bound. These conditions do not constitute the exact jointly clipping-constrained bound claimed in `P:41`.

A synthetic 20-observation arm with maximum share `0.5` and ESS `2.0` passed the applicable direct validation and strict digest checks. With strictly positive clipped weights, equality at that unrestricted concentration limit is mathematically unattainable.

Evidence — `oci/swarm_pipeline/schema.py:2688–2710,3343–3399`, `K:81–175,395–409`.

The golden v2 digest commitment remains intact.

---

## 9. Complete severity register

Each finding below includes the smallest practical reproduction and required corrective action. All remain open.

### P0 — Release blockers

| ID | Finding and reproduction | Required fix |
|---|---|---|
| **P0-01** | **Numeric leading-digit shortcut.** Regenerate every numeric draw, discover unit pairs from context co-occurrence, calculate signed relative movement from leading-digit midpoints and compare with the three oracle targets. All 36 draws contain substantial association. `T:874–990`, `M:63`. | Redesign the numeric channel. Add joint nonlinear leading-digit, unit-agreement, ordering and decimal-removal controls across every draw and outcome. Recompute manifests and obtain independent re-audit. |
| **P0-02** | **Intervention-identifying study IDs.** Apply each control to every numeric study and compare estimator-visible identifiers. All 72 expose the intervention. `D:3702–3711`. | Preserve the factual opaque ID through both controls. Keep intervention labels solely in harness records. Assert equality of every nonmeasurement field. |
| **P0-03** | **Invalid dual-baseline PASS.** Build the synthetic passing fixtures at `J:852–865` and separately supply absent, empty, duplicated and incorrect-commit baselines. Both profiles pass Gates 1–5. `R:1694–1715,3419–3442`. | Require authenticated respective baseline identities, complete expected keys, valid paired evidence, registered profile size and immutable baseline implementation provenance. Missing required comparisons must make a scorecard ineligible for PASS. |

### P1 — Mandatory before development unlock

| ID | Finding and reproduction | Required fix |
|---|---|---|
| **P1-01** | **Incomplete firewall registration.** Enumerate module declarations and compare directly with the registration predicate. Two omissions at `D:82,1412`. | Register both omissions and add mechanically generated declaration-coverage regression tests. |
| **P1-02** | **Incomplete numeric-unit parsing.** Compare rendered measurement endpoints with recognized parser spans. 3,565 failures. `D:777`, `T:1126–1147`. | Correct the affected development syntax or parser contract. Require complete recognized units and canonical values on every patient span. |
| **P1-03** | **Nonfinite metric omission.** Set one released synthetic candidate's `ate_abs_err_scaled` to NaN. All five gates remain PASS. `R:1652–1657,1708–1713`. | Validate required derived metrics before aggregation. Fail any missing or nonfinite required metric and preserve identical paired denominators. |
| **P1-04** | **Gate 3 release-scope omission.** Mark a released numeric control incoherent. Gate 3 remains PASS. `R:2412–2424`. | Evaluate every released candidate prediction under the registered coherence contract, including interventions and erroneous trap releases. |
| **P1-05** | **Gate 4 coverage denominator.** Examine a bounded trap lacking valid S1 evidence. Its CI record is skipped. `R:2826–2841`. | Construct denominators from the registered bounded-law roster and count absent or invalid evidence as failure. |
| **P1-06** | **Capture-shift batch independence unverified.** Trace Gate 5 inputs and predicates at `R:3012–3032,3169–3179`. Only mask agreement is tested. | Require separately authenticated paired query-batch evidence with exact equality of shared-row outputs and masks. |
| **P1-07** | **R9-10 accounting inconsistency.** Compare the standalone candidate counts with verification without oracle rescoring. `R:3465–3485`, `S:3914–3935`. | Implement one shared accounting definition, distinguishing attempted, failed, missing, committed, validated and genuinely scored jobs. Emit consistent failure reports. |
| **P1-08** | **Checkpoint configuration identity incomplete.** Compare resume eligibility at `R:1488–1504` with task construction at `R:4686–4696`. Configuration overrides are absent from checkpoint identity. | Bind canonical estimator configuration, implementation identity, study input, control and variant to checkpoint eligibility. Reject duplicate or mixed records. |
| **P1-09** | **Public secrecy and disjointness overclaims.** Scan `P:77`, `T:1413,1491–1516`, and compare fully rendered numeric context/query four-grams. The combined intersection is 200. | Remove exposed split-sensitive details, relocate sensitive assertions to independently controlled checks, and enforce complete rendered-note disjointness or narrow and preregister the precise requirement. |
| **P1-10** | **Schema contract mismatch.** Exercise the synthetic width and joint-ESS cases described in §8.4. Both are accepted. `P:41`, `schema.py:1371,3343–3399,3949`. | Reconcile the tolerance contract and implement the exact joint clipping-aware feasibility restriction. Preserve and rerun all four v2 golden vectors. |

### P2 — Required hardening and documentation corrections

| ID | Finding and reproduction | Required fix |
|---|---|---|
| **P2-01** | **Timestamp canonicality.** Test an otherwise valid timestamp with a terminal newline or Unicode decimal year. Both are accepted. `S:160–166,338–352`. | Enforce full-string ASCII matching and add both regression classes. |
| **P2-02** | **Incomplete R9-12 range guard.** Use synthetic RMST predictions with range `8e-8`, scale `1`, horizon `1000` and variable truth. The explicit horizon-range condition is missed. `R:649–669,1236–1244`. | Pass the horizon into calibration and implement both registered near-constant predicates. |
| **P2-03** | **Overstated mathematical exactness.** Recompute discrete displayed-value moments and all Manski treatment reversals. Small nonzero numerical deviations remain. `M:63`, `P:46`. | Supply the correct weighted orthogonality derivation and distinguish algebraic identities, numerical tolerances and bit-exact requirements. |
| **P2-04** | **Ambiguous classification and balance claims.** Compare structural status with feasibility and tabulate blinded tuple frequencies. `D:4129–4133`, `T:422–430`. | Use explicit structural and operational labels. Define whether balance means matched support or equal frequencies. Document intended encounter-lag signal separately. |
| **P2-05** | **Incomplete Gate 6 and transfer-test evidence.** Compare `T:665–671` with `D:2945–2957`, inspect `R:4192–4193` and optional Gate 6 reporting. | Test genuinely concatenated copy-forward histories, permit zero candidate PEHE, and require independently recorded static, probe and regression evidence for promotion. |

---

## 10. Required remediation and re-audit conditions

Before reconsidering `[R10_DEV_UNLOCK]`, Astra requires:

1. **Closure of all three P0 findings**, including fresh numeric-generator commitments.
2. Closure of all ten P1 findings with executable regression evidence.
3. Reconciliation of every changed protocol, manifest and implementation commitment.
4. Repetition of the independent census, displayed-value, disjointness and control-integrity checks.
5. Negative adjudicator tests establishing that absent, incompatible, incomplete and nonfinite evidence cannot earn PASS.
6. Separate verification of outstanding fitted diagnostic and semantic-transfer claims under an appropriately authorized evaluation procedure.
7. A clean, tracked replacement M1 commit and renewed independent sign-off.

The current Git cleanliness, exact artifact hashes, successful population mathematics and passing synthetic custody tests provide a sound foundation for remediation. They do not resolve the observed release blockers.

---

## Final attestation

| Authorization | Astra disposition |
|---|---|
| `[R10_M1_LOCK]` | **WITHHELD** |
| `[R10_DEV_UNLOCK]` | **VETO/HOLD ACTIVE** |
| `[R10_SEALED_UNSEAL]` | **VETO/HOLD ACTIVE** |
| Production default | `V35_BASE` unchanged |
| Retired-suite custody | 10/10 locks intact |
| Estimator fits during audit | **0** |
| Final repository status | **Clean — 0 bytes** |

**Astra — Independent External Auditor**  
**Round 10 Audit #1 · Milestone 1**  
**Final disposition — BLOCK pending remediation and independent re-audit.**